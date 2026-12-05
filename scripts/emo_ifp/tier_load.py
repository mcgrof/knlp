#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Time a three-tier expert store that fetches every missed expert.

tier_sim.py replays a routing trace against a store with the routed
experts in GPU memory, pinned host memory and a drive, and projects the
wait from assumed costs per fetch. This script measures the wait. The
router is not restricted: when a decode step routes to an expert that
is not in GPU memory, the step stops in that layer, fetches the expert
and continues, so the output is that of the full model.

Per layer the GPU holds S + D expert slots:

  S fixed   the S experts a usage profile ranks highest
  D slots   start with the next D profile ranks; a fetched expert
            replaces the least recently used one (never a fixed one)

A missed expert within the first S + M profile ranks is copied from
pinned host memory. Any other missed expert is read from the drive
into GPU memory with io_uring fixed reads on a registered dma-buf.
An evicted expert is dropped: the host set is fixed and read-only, so
eviction copies nothing. For simplicity the process pins every layer
file in host memory and uses the copy only for the host set, so the
run does not show the host memory an M-expert set needs (M x expert
bytes x layers).

Per request the prompt is prefilled on the full weights (a prompt
routes to more experts than the slots hold, see tier_sim.py), then
the continuation is decoded one token at a time, teacher forced, with
the KV cache kept. Every arm decodes the same tokens:

  plain      full weights in GPU memory, no hook
  resident   full weights, with the hook that reads the routed experts
             of each layer (the cost of looking, with nothing to fetch)
  S+D/M      the store above

The added time of an arm is its time per token minus the resident
arm's time on the same token of the same request.

An arm can read ahead A layers. When layer i routes, the routers of
layers i+1 to i+A are applied to the same input, and the experts they
name are fetched without a wait: drive reads stay in flight and host
copies run on a second GPU stream while the layers before compute. A
guess only starts a fetch early. Each layer still fetches what its
own router picks, so the output stays that of the full model. A guess
replaces a least recently used slot, so a wrong guess can cost a
fetch. The added time includes the cost of the guess.

Usage:
    tier_load.py MODEL_DIR OUT_DIR --configs TUNED.json \
        --single-dir DIR --domain NAME ITEMS.json --resident NAME POOL.json \
        --arm S D M [A] [--arm ...] [--requests 16] [--tokens 96]

M of -1 puts every expert outside the GPU set in host memory. A is the
number of layers of read-ahead (default 0).
"""

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_model, runtime_identity, write_json  # noqa: E402
from slot_store import SlotStore  # noqa: E402


class Tier:
    """Slot state of one arm: S fixed and D least-recently-used slots."""

    def __init__(self, store, n_routed, S, D, M, A=0):
        self.store, self.E, self.S, self.D = store, n_routed, S, D
        self.M = n_routed - S if M < 0 else M
        # Read-ahead: A layers. Its host copies run on a second stream
        # so that they overlap the compute of the layers before.
        self.A = A
        self.side = torch.cuda.Stream() if A else None
        self.pend = [[] for _ in store.layers]
        self.copies = [None] * store.nl
        self.pred = [{} for _ in store.layers]
        self.ph = self.pd = self.used = 0
        self.rec = [0] * (A + 1)
        self.recn = [0] * (A + 1)
        self.order = None
        self.sm = [
            torch.zeros(n_routed, dtype=torch.int64, device="cuda")
            for _ in store.layers
        ]
        self.lay = [None] * store.nl
        self.h = self.d = 0
        self.drive_s = 0.0

    def _reap(self, uds):
        t = time.perf_counter()
        for ud, n in uds:
            res = self.store.ring.wait(ud)
            if res < 0:
                raise OSError(-res, os.strerror(-res))
            if res != n:
                raise IOError(f"short read: {res} of {n} bytes")
        self.drive_s += time.perf_counter() - t

    def _fetch(self, li, pairs, wait=True):
        """pairs: [(expert, slot)]. Host set by copy, the rest by read.

        With wait unset the fetch is a read-ahead: the copies go to the
        second stream and the reads stay in flight until need() of the
        layer collects them.
        """
        st, L = self.store, self.store.layers[li]
        rank = self.lay[li]["rank"]
        host = [[L["pos"][e], s, 1] for e, s in pairs if rank[e] < self.S + self.M]
        drive = [[L["pos"][e], s, 1] for e, s in pairs if rank[e] >= self.S + self.M]
        if host and wait:
            st._copy(li, host)
        elif host:
            with torch.cuda.stream(self.side):
                st._copy(li, host)
                # The stream runs in order: this event also covers the
                # earlier copies for the layer, and none for later ones.
                self.copies[li] = torch.cuda.Event()
                self.copies[li].record(self.side)
        if drive:
            uds = st._queue(li, drive)
            st.ring.submit()
            if wait:
                self._reap(uds)
            else:
                self.pend[li] += uds
        return len(host), len(drive)

    def _settle(self, li, block):
        """Collect the read-ahead of layer li before its slots are used."""
        if self.pend[li]:
            self._reap(self.pend[li])
            self.pend[li] = []
        if self.copies[li] is not None:
            if block:
                # A read is about to target a slot: no copy may follow it.
                self.copies[li].synchronize()
            else:
                torch.cuda.current_stream().wait_event(self.copies[li])
            self.copies[li] = None

    def seed(self, order):
        """Start of a request: the profile's first S + D experts."""
        # The arms share the slots of one store: load the whole set
        # again when another arm, or another profile, used them last.
        fresh = order is not self.order or self.store.owner is not self
        self.order = order
        self.store.owner = self
        for li in range(self.store.nl):
            o = order[li]
            if fresh:
                rank = [0] * self.E
                for r, e in enumerate(o):
                    rank[e] = r
                st = {"rank": rank, "slot": {}, "dyn": [None] * self.D}
                st["fly"] = set()
                self.lay[li] = st
                # Untimed: the fixed set, from host memory.
                self.store._copy(
                    li, [[self._pos(li, e), s, 1] for s, e in enumerate(o[: self.S])]
                )
            st = self.lay[li]
            put = []
            for j, e in enumerate(o[self.S : self.S + self.D]):
                if st["dyn"][j] != e:
                    put.append([self._pos(li, e), self.S + j, 1])
                    st["dyn"][j] = e
            if put:
                self.store._copy(li, put)
            st["slot"] = {e: s for s, e in enumerate(o[: self.S])}
            st["slot"].update({e: self.S + j for j, e in enumerate(st["dyn"])})
            # Before the first use, recency is the profile order.
            st["last"] = [-r - 1 for r in st["rank"]]
            self.sm[li].zero_()
            es = torch.tensor(list(st["slot"]), device="cuda")
            self.sm[li][es] = torch.tensor(list(st["slot"].values()), device="cuda")
        torch.cuda.synchronize()

    def _pos(self, li, e):
        return self.store.layers[li]["pos"][e]

    def need(self, li, ids, t):
        """Make the experts ids of layer li resident before they run."""
        st = self.lay[li]
        slot, last = st["slot"], st["last"]
        miss = [e for e in ids if e not in slot]
        want = set(ids)
        if self.A:
            for j, guess in self.pred[li].items():
                self.rec[j] += len(guess & want)
                self.recn[j] += len(ids)
            self.pred[li] = {}
            self.used += len(st["fly"] & want)
            st["fly"] = set()
            drive = any(st["rank"][e] >= self.S + self.M for e in miss)
            self._settle(li, drive)
        for e in ids:
            last[e] = t
        if not miss:
            return
        out = sorted((e for e in st["dyn"] if e not in want), key=last.__getitem__)
        assert len(out) >= len(miss), (li, len(out), len(miss))
        pairs = []
        for e, v in zip(miss, out):
            s = slot.pop(v)
            slot[e] = s
            st["dyn"][s - self.S] = e
            pairs.append((e, s))
        h, d = self._fetch(li, pairs)
        self.h += h
        self.d += d
        es = torch.tensor([e for e, _ in pairs], device="cuda")
        self.sm[li][es] = torch.tensor([s for _, s in pairs], device="cuda")

    def ahead(self, li, j, ids, t):
        """Start to fetch the experts guessed for layer li, j layers early."""
        st = self.lay[li]
        slot, last, fly = st["slot"], st["last"], st["fly"]
        self.pred[li][j] = set(ids)
        miss = [e for e in ids if e not in slot]
        if not miss:
            return
        # Never replace an expert that this token guessed or fetched: a
        # second fetch into its slot could finish before the first.
        keep = set(ids) | fly
        out = sorted((e for e in st["dyn"] if e not in keep), key=last.__getitem__)
        pairs = []
        for e, v in zip(miss, out):
            s = slot.pop(v)
            slot[e] = s
            st["dyn"][s - self.S] = e
            # Newer than every earlier token, older than a routed expert.
            last[e] = t - 0.5
            fly.add(e)
            pairs.append((e, s))
        if not pairs:
            return
        h, d = self._fetch(li, pairs, wait=False)
        self.ph += h
        self.pd += d
        es = torch.tensor([e for e, _ in pairs], device="cuda")
        self.sm[li][es] = torch.tensor([s for _, s in pairs], device="cuda")


def quantile(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--single-dir", required=True)
    ap.add_argument("--domain", nargs=2, action="append", required=True)
    ap.add_argument("--resident", nargs=2, action="append", required=True)
    ap.add_argument(
        "--arm",
        nargs="+",
        type=int,
        action="append",
        required=True,
        metavar="N",
        help="S D M [A]: fixed, slots, host experts, layers of read-ahead",
    )
    ap.add_argument("--requests", type=int, default=16, help="per domain")
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--warmup", type=int, default=1, help="untimed requests")
    ap.add_argument("--host-ms", type=float, default=0.46)
    ap.add_argument("--drive-ms", type=float, default=1.7)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from fused_moe import ConfigTable, install_fused

    model, tok = load_model(args.model_dir)
    layers = model.model.layers
    nl = len(layers)
    res = {"runtime": runtime_identity(), "args": vars(args)}
    res["fused_configs"] = install_fused(model, ConfigTable(args.configs)).source
    m0 = layers[0].mlp
    n_routed = m0.num_routed
    k = m0.top_k - m0.num_shared
    T = args.tokens
    full = [(l.mlp.w13.data, l.mlp.w2.data) for l in layers]
    expert_bytes = full[0][0][0].nbytes + full[0][1][0].nbytes
    if any(len(a) not in (3, 4) for a in args.arm):
        ap.error("--arm takes S D M [A]")
    args.arm = [tuple(a) + (0,) * (4 - len(a)) for a in args.arm]
    for S, D, M, A in args.arm:
        assert S >= 0 and D >= k and S + D <= n_routed and 0 <= A < nl, (S, D, A)
    store = SlotStore(
        args.single_dir,
        {},
        tuple(full[0][0].shape[1:]),
        tuple(full[0][1].shape[1:]),
        host_tier=True,
        slots=max(S + D for S, D, _, _ in args.arm),
    )
    assert store.nl == nl
    for L in store.layers:
        assert sorted(L["pos"]) == list(range(n_routed)), "layout lacks experts"
    res.update(
        routed_experts=n_routed,
        routed_per_token=k,
        expert_bytes=expert_bytes,
        host_fill_s=store.host_fill_s,
        host_modes=store.host_modes,
    )

    # Profile order per domain, as tier_trace.py: experts by falling
    # mean router probability on calibration text without the domain.
    order = {}
    for name, path in args.resident:
        with open(path) as fh:
            pool = json.load(fh)
        rows = []
        for li in range(nl):
            p = pool["layers"][str(li)]["avg_probs"][:n_routed]
            rows.append(sorted(range(n_routed), key=lambda e: (-p[e], e)))
        order[name] = rows

    items = {}
    for name, path in args.domain:
        with open(path) as fh:
            items[name] = json.load(fh)["items"][: args.requests + 1]
        assert len(items[name]) == args.requests + 1, name
    doms = list(items)

    def ids_of(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    live = {"mode": None, "tier": None, "t": 0}

    def gate_hook(li):
        def hook(mod, inp, out):
            if live["mode"] is None:
                return
            # The routed experts, as FusedEmoMoe.route() picks them.
            tier = live["tier"]
            p = torch.softmax(out[:, :n_routed], dim=1, dtype=torch.float)
            pick = torch.topk(p, k, dim=-1).indices[:1]
            rows = []
            # Read-ahead guess: the router of a later layer, applied to
            # the input of this layer's router.
            far = range(li + 1, min(nl, li + 1 + (tier.A if tier else 0)))
            for lj in far:
                g = layers[lj].mlp.gate
                rows.append(F.linear(inp[0][:1], g.weight, g.bias)[:, :n_routed])
            if rows:
                p = torch.softmax(torch.cat(rows), dim=1, dtype=torch.float)
                pick = torch.cat([pick, torch.topk(p, k, dim=-1).indices])
            ids = pick.tolist()
            if tier is not None:
                tier.need(li, ids[0], live["t"])
                for lj, guess in zip(far, ids[1:]):
                    tier.ahead(lj, lj - li, guess, live["t"])

        return hook

    for li, layer in enumerate(layers):
        layer.mlp.gate.register_forward_hook(gate_hook(li))

    def use_full():
        for layer, (w13, w2) in zip(layers, full):
            layer.mlp.w13.data, layer.mlp.w2.data = w13, w2
            layer.mlp.slot_map = None

    def use_slots(tier):
        for layer, L, sm in zip(layers, store.layers, tier.sm):
            layer.mlp.w13.data, layer.mlp.w2.data = L["w13"], L["w2"]
            layer.mlp.slot_map = sm

    def verify(tier):
        for li, L in enumerate(store.layers):
            for e, s in tier.lay[li]["slot"].items():
                if not (
                    torch.equal(L["w13"][s], full[li][0][e])
                    and torch.equal(L["w2"][s], full[li][1][e])
                ):
                    raise RuntimeError(f"layer {li} expert {e}: slot {s} differs")

    @torch.no_grad()
    def decode(prompt, cont, tier, mode, dom):
        """Return logits [T, V], ms per decode step, fetches per step."""
        use_full()
        live.update(mode=None, tier=None)
        out = model(input_ids=torch.tensor([prompt], device="cuda"), use_cache=True)
        past = out.past_key_values
        lg = [out.logits[0, -1].float()]
        if tier is not None:
            tier.seed(order[dom])
            use_slots(tier)
        live.update(mode=mode, tier=tier)
        ms, hs, ds, dw, pf = [], [], [], [], []
        for t in range(T - 1):
            x = torch.tensor([[cont[t]]], device="cuda")
            live["t"] = t
            if tier is not None:
                tier.h = tier.d = tier.ph = tier.pd = tier.used = 0
                tier.drive_s = 0.0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            o = model(input_ids=x, past_key_values=past, use_cache=True)
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1e3)
            past = o.past_key_values
            lg.append(o.logits[0, -1].float())
            if tier is not None:
                hs.append(tier.h)
                ds.append(tier.d)
                dw.append(tier.drive_s * 1e3)
                pf.append((tier.ph, tier.pd, tier.used))
                assert not any(tier.pend) and not any(tier.copies)
        live.update(mode=None, tier=None)
        if tier is not None:
            verify(tier)
        use_full()
        return torch.stack(lg), ms, hs, ds, dw, pf

    def nll(logits, target):
        lp = torch.log_softmax(logits, dim=-1)
        return -lp[torch.arange(len(target)), torch.tensor(target).cuda()]

    store.owner = None
    tiers = {}
    for S, D, M, A in args.arm:
        name = f"{S}+{D}/{'all' if M < 0 else M}" + (f" ahead {A}" if A else "")
        tiers[name] = Tier(store, n_routed, S, D, M, A)
    arms = ["plain", "resident"] + list(tiers)
    rows = []
    for di, d in enumerate(doms):
        nxt = doms[(di + 1) % len(doms)]
        for kk in range(args.requests):
            it = items[d][kk]
            prompt = ids_of(it["context"])
            for c in ("same", "shift"):
                other = items[d][kk + 1] if c == "same" else items[nxt][kk]
                text = it["choices"][it["gold"]] + "\n\n" + other["context"]
                cont = ids_of(text)[:T]
                assert len(cont) == T, (d, kk, c, len(cont))
                row = {"domain": d, "cont": c, "id": it["id"], "arms": {}}
                if kk < args.warmup and di == 0:
                    for a in arms:
                        decode(prompt, cont, tiers.get(a), a != "plain" or None, d)
                    for t in tiers.values():
                        t.rec, t.recn = [0] * (t.A + 1), [0] * (t.A + 1)
                ref = None
                for a in arms:
                    logits, ms, hs, ds, dw, pf = decode(
                        prompt, cont, tiers.get(a), None if a == "plain" else a, d
                    )
                    v = nll(logits, cont)
                    r = {"ms": ms, "nll": float(v.mean())}
                    if a == "plain":
                        ref, ref_v, ref_top = logits, v, logits.argmax(-1)
                    else:
                        r["max_logit_diff"] = float((logits - ref).abs().max())
                        r["max_nll_diff"] = float((v - ref_v).abs().max())
                        r["top_same"] = int((logits.argmax(-1) == ref_top).sum())
                    if a in tiers:
                        r.update(host=hs, drive=ds, drive_wait_ms=dw)
                        if tiers[a].A:
                            r["ahead"] = pf
                    row["arms"][a] = r
                    del logits
                rows.append(row)
        print(f"{d}: {args.requests} requests done", flush=True)

    summary = {}
    for c in ("same", "shift"):
        sel = [r for r in rows if r["cont"] == c]
        base = [x for r in sel for x in r["arms"]["resident"]["ms"]]
        plain = [x for r in sel for x in r["arms"]["plain"]["ms"]]
        s = {
            "plain_ms_mean": statistics.mean(plain),
            "resident_ms_mean": statistics.mean(base),
            "resident_ms_p50": quantile(base, 0.5),
            "resident_ms_p99": quantile(base, 0.99),
        }
        print(
            f"{c}: plain {s['plain_ms_mean']:.2f} ms per token, with the "
            f"routing hook {s['resident_ms_mean']:.2f} (p99 "
            f"{s['resident_ms_p99']:.2f})",
            flush=True,
        )
        for a in tiers:
            ms = [x for r in sel for x in r["arms"][a]["ms"]]
            add = [x - y for x, y in zip(ms, base)]
            h = [x for r in sel for x in r["arms"][a]["host"]]
            dr = [x for r in sel for x in r["arms"][a]["drive"]]
            dw = [x for r in sel for x in r["arms"][a]["drive_wait_ms"]]
            proj = [args.host_ms * x + args.drive_ms * y for x, y in zip(h, dr)]
            A = np.array([h, dr, [1.0] * len(h)]).T
            fit = np.linalg.lstsq(A, np.array(add), rcond=None)[0].tolist()
            v = {
                "ms_mean": statistics.mean(ms),
                "added_ms_mean": statistics.mean(add),
                "added_ms_p50": quantile(add, 0.5),
                "added_ms_p90": quantile(add, 0.9),
                "added_ms_p99": quantile(add, 0.99),
                "added_ms_max": max(add),
                "host_fetches_per_token": statistics.mean(h),
                "drive_fetches_per_token": statistics.mean(dr),
                "drive_wait_ms_mean": statistics.mean(dw),
                "projected_ms_mean": statistics.mean(proj),
                "projected_ms_p99": quantile(proj, 0.99),
                "fit_ms_per_host_fetch": fit[0],
                "fit_ms_per_drive_fetch": fit[1],
                "fit_ms_fixed": fit[2],
                "max_logit_diff": max(r["arms"][a]["max_logit_diff"] for r in sel),
                "max_nll_diff": max(r["arms"][a]["max_nll_diff"] for r in sel),
                "top_same": sum(r["arms"][a]["top_same"] for r in sel),
                "tokens": T * len(sel),
            }
            if tiers[a].A:
                pf = [x for r in sel for x in r["arms"][a]["ahead"]]
                n = len(pf)
                used = sum(x[2] for x in pf)
                got = sum(x[0] + x[1] for x in pf)
                v.update(
                    ahead_host_per_token=sum(x[0] for x in pf) / n,
                    ahead_drive_per_token=sum(x[1] for x in pf) / n,
                    ahead_used_per_token=used / n,
                    ahead_used_fraction=used / max(got, 1),
                    # The fit and the projection of this arm count only
                    # the fetches a layer waited for, not the early ones.
                    fetches_total_per_token=(got + sum(h) + sum(dr)) / n,
                    ahead_early_share=used / max(used + sum(h) + sum(dr), 1),
                )
                print(
                    f"  {a}: read ahead per token {v['ahead_host_per_token']:.2f} "
                    f"host, {v['ahead_drive_per_token']:.2f} drive; used "
                    f"{v['ahead_used_fraction']:.2f} of them; "
                    f"{v['ahead_early_share']:.2f} of the fetches the arm "
                    f"needed came early; {v['fetches_total_per_token']:.2f} "
                    "fetches per token in total",
                    flush=True,
                )
            s[a] = v
            print(
                f"  {a}: added {v['added_ms_mean']:.2f} ms per token (p50 "
                f"{v['added_ms_p50']:.2f}, p99 {v['added_ms_p99']:.2f}, max "
                f"{v['added_ms_max']:.2f}); fetches per token {v['host_fetches_per_token']:.2f} "
                f"host, {v['drive_fetches_per_token']:.2f} drive; projected "
                f"{v['projected_ms_mean']:.2f} (p99 {v['projected_ms_p99']:.2f}); "
                f"fit {fit[0]:.3f} ms per host fetch, {fit[1]:.3f} per drive "
                f"fetch, {fit[2]:.2f} fixed; max logit difference "
                f"{v['max_logit_diff']:.3g}, same top token {v['top_same']}/"
                f"{v['tokens']}",
                flush=True,
            )
        summary[c] = s
    # How well the read-ahead guess names the routed experts, by the
    # number of layers it looks ahead (both continuations together).
    res["guess_recall"] = {
        a: [x / max(n, 1) for x, n in zip(t.rec[1:], t.recn[1:])]
        for a, t in tiers.items()
        if t.A
    }
    for a, v in res["guess_recall"].items():
        print(f"{a}: guess names " + ", ".join(f"{x:.3f}" for x in v), flush=True)
    res.update(summary=summary, arms=arms, rows=rows)
    store.close()
    out = os.path.join(args.out_dir, "tier-load.json")
    write_json(out, res)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
