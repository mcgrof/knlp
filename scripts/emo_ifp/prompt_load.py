#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Time a request that reads its own routed experts from storage (GPU).

prompt_experts.py scores expert sets chosen per prompt with every expert
resident and a mask per request. This script runs the same choice with
the memory limit in place and measures what it costs in time.

Per layer the GPU holds S + R expert slots (slot_store.py). S slots hold
the always-resident set: the first S experts of a pool file's ranked
list, as in prompt_experts.py. For each request the server

  1. runs the prompt once on the resident set alone and ranks, in every
     layer, the experts outside the set by their mean router probability
     over the last question (the ``one-shot`` source);
  2. reads the R best of each layer into the R spare slots, from the
     one-copy layer files (pack_single_copy.py), where every expert sits
     at a fixed offset, so the read covers those experts only;
  3. runs the prompt again on S + R experts and decodes. Each layer of
     this pass waits only for its own read.

An expert the previous request left in a spare slot is not read again.

Arms, all at batch one on the same requests:

  full        the full model, every expert resident, one pass
  masked      steps 1 and 3 on fully resident weights with masks: the
              same computation with no read, so the difference to
              ``drive`` is the cost of the reads alone
  drive       steps 1 to 3 with reads from the drive
  drive-cold  the same with the spare slots emptied first, so every
              request reads all of its R experts per layer
  host        with --host-tier: as ``drive``, copying from a copy of
  host-cold   the layer files in pinned host memory instead

Checks: after each request with reads, every slot the request can route
to is compared with the same expert of the resident full model, and the
tokens and first-token logits are compared with the ``masked`` arm.

With --reselect P the script times reselection during generation
instead. Every P decoded tokens the R experts are ranked again, by the
mean router probability over the question and every token decoded
since (or over the last P tokens with --window), and the new set takes
effect --lag tokens later, with the attention cache kept. Each request
starts with empty spare slots. Arms:

  full          the full model
  fixed         drive or host reads at the prompt, no reselection
  resel-masked  reselection on fully resident weights with masks, the
                reference for the tokens of the two arms below
  resel-stall   S + R slots: at the switch the entering experts
                overwrite the leaving ones, and decode waits for
                the read
  resel-ahead   S + 2R slots: the entering experts are read into the
                R extra slots while decode continues on the old set;
                decode waits only if the read is not done at the switch

Requests run in domain blocks, because each domain has its own
resident set (--resident). Loading that set is timed apart.

Usage:
    prompt_load.py MODEL_DIR OUT_DIR --configs TUNED.json \
        --single-dir DIR --domain NAME ITEMS.json --resident NAME POOL.json \
        [--s 24] [--r 8] [--requests 16] [--decode 16] [--host-tier]
"""

import argparse
import json
import os
import statistics
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_model, runtime_identity, write_json  # noqa: E402
from layer_offload import block_device_of, sectors_read  # noqa: E402
from pool_switch import run_request  # noqa: E402
from slot_store import SlotStore  # noqa: E402


def plan(store, keep, want, cold=False):
    """Give every expert of keep and want a slot; return the reads.

    keep, want: per layer, lists of expert indices. Held experts outside
    both lose their slot; with cold, so do held experts outside keep.
    Returns per layer [[file position, slot, count]] and the number of
    experts read.
    """
    out, n = [], 0
    for li, L in enumerate(store.layers):
        k, w = set(keep[li]), list(want[li])
        ok = k if cold else k | set(w)
        stay = {e: s for e, s in L["slot_of"].items() if e in ok}
        free = sorted(set(range(L["S"])) - set(stay.values()))
        enter = sorted(
            (e for e in dict.fromkeys(list(keep[li]) + w) if e not in stay),
            key=L["pos"].get,
        )
        assert len(enter) <= len(free), (li, len(enter), len(free))
        reads = []
        for e, s in zip(enter, free):
            stay[e] = s
            p = L["pos"][e]
            if (
                reads
                and reads[-1][0] + reads[-1][2] == p
                and reads[-1][1] + reads[-1][2] == s
            ):
                reads[-1][2] += 1
            else:
                reads.append([p, s, 1])
        L["slot_of"] = stay
        out.append(reads)
        n += len(enter)
    return out, n


class SetLoader:
    """Run one plan's reads in a thread; a layer's event fires when done."""

    def __init__(self, store, reads):
        self.store, self.reads = store, reads
        self.events = [threading.Event() for _ in reads]
        self.t_ready = [None] * len(reads)
        self.err = None

    def start(self):
        self.t0 = time.perf_counter()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        st = self.store
        try:
            if st.host_tier:
                with torch.cuda.stream(st.stream):
                    for li, r in enumerate(self.reads):
                        st._copy(li, r)
                        st.stream.synchronize()
                        self.t_ready[li] = time.perf_counter()
                        self.events[li].set()
                return
            uds = []
            for li, r in enumerate(self.reads):
                uds.append(st._queue(li, r))
                st.ring.submit()
            for li in range(len(self.reads)):
                for ud, n in uds[li]:
                    res = st.ring.wait(ud)
                    if res < 0:
                        raise OSError(-res, os.strerror(-res))
                    if res != n:
                        raise IOError(f"short read: {res} of {n} bytes")
                self.t_ready[li] = time.perf_counter()
                self.events[li].set()
        except Exception as exc:  # surfaced to the waiting request
            self.err = exc
            for e in self.events:
                e.set()

    def wait_layer(self, i):
        self.events[i].wait()
        if self.err is not None:
            raise RuntimeError(f"expert load failed: {self.err!r}")

    def join(self):
        self.thread.join()
        if self.err is not None:
            raise RuntimeError(f"expert load failed: {self.err!r}")
        return self.t_ready[-1] - self.t0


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
    ap.add_argument("--s", type=int, default=24)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--requests", type=int, default=16, help="per domain")
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--host-tier", action="store_true")
    ap.add_argument("--reselect", type=int, default=0, help="period in tokens")
    ap.add_argument("--lag", type=int, default=4, help="tokens from pick to switch")
    ap.add_argument("--window", action="store_true", help="rank on the last period")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from fused_moe import ConfigTable, install_fused

    model, tok = load_model(args.model_dir)
    eos = tok.eos_token_id
    layers = model.model.layers
    nl = len(layers)
    res = {"runtime": runtime_identity(), "args": vars(args)}
    res["fused_configs"] = install_fused(model, ConfigTable(args.configs)).source
    m0 = layers[0].mlp
    n_routed = m0.num_routed
    top_free = m0.top_k - m0.num_shared
    S, R = args.s, args.r
    assert top_free <= S and S + R <= n_routed
    full = [(l.mlp.w13.data, l.mlp.w2.data) for l in layers]
    expert_bytes = full[0][0][0].nbytes + full[0][1][0].nbytes
    store = SlotStore(
        args.single_dir,
        {},
        tuple(full[0][0].shape[1:]),
        tuple(full[0][1].shape[1:]),
        host_tier=args.host_tier,
        slots=S + R + (R if args.reselect else 0),
    )
    assert store.nl == nl
    for L in store.layers:
        assert sorted(L["pos"]) == list(range(n_routed)), "layout lacks experts"
    dev = block_device_of(os.path.join(args.single_dir, store.layers[0]["lay"]["file"]))
    res.update(
        routed_experts=n_routed,
        expert_bytes=expert_bytes,
        slot_bytes=store.bytes,
        full_routed_bytes=nl * n_routed * expert_bytes,
        host_tier_bytes=store.host_bytes,
        host_tier_fill_s=store.host_fill_s,
    )

    # Ranked list per domain, as prompt_experts.py builds a server's list.
    resident = {}
    for name, path in args.resident:
        with open(path) as fh:
            pool = json.load(fh)
        rows = []
        for li in range(nl):
            lay = pool["layers"][str(li)]
            p = lay["avg_probs"][:n_routed]
            order = sorted(range(n_routed), key=lambda e: (-p[e], e))
            keep = set(lay["routed"])
            head = [e for e in order if e in keep]
            rows.append((head + [e for e in order if e not in keep])[:S])
        resident[name] = rows

    def encode(context):
        enc = tok(context, add_special_tokens=False, return_offsets_mapping=tok.is_fast)
        ids = enc["input_ids"]
        cut = context.rfind("Question:")
        q = 0
        if cut > 0 and tok.is_fast:
            q = next(
                (j for j, (a, _) in enumerate(enc["offset_mapping"]) if a >= cut), 0
            )
        elif cut > 0:
            q = len(tok(context[:cut], add_special_tokens=False)["input_ids"])
        return ids, min(max(q, 1), len(ids) - 1)

    reqs = {}
    for name, path in args.domain:
        assert name in resident, f"--resident {name} is missing"
        with open(path) as fh:
            items = json.load(fh)["items"][: args.requests]
        reqs[name] = [(it["id"],) + encode(it["context"]) for it in items]

    live = {"on": False}
    planned = {"experts": 0}

    def gate_hook(li):
        def hook(mod, inp, out):
            if live["on"]:
                p = torch.softmax(out[:, :n_routed].float(), dim=-1)
                live["stat"][li] = (p * live["w"]).sum(0)

        return hook

    for li, layer in enumerate(layers):
        layer.mlp.gate.register_forward_hook(gate_hook(li))

    def set_masks(masks, budget):
        for li, layer in enumerate(layers):
            layer.mlp.row_mask = None if masks is None else masks[li][None]
            layer.mlp.config_experts = budget

    def use_full():
        for layer, (w13, w2) in zip(layers, full):
            layer.mlp.w13.data, layer.mlp.w2.data = w13, w2
            layer.mlp.slot_map = None

    def use_slots():
        for layer, L in zip(layers, store.layers):
            layer.mlp.w13.data, layer.mlp.w2.data = L["w13"], L["w2"]
            sm = torch.zeros(n_routed, dtype=torch.int64)
            for e, s in L["slot_of"].items():
                sm[e] = s
            layer.mlp.slot_map = sm.cuda()

    def mask_of(sets):
        m = torch.zeros(nl, n_routed, dtype=torch.bool)
        for li, s in enumerate(sets):
            m[li, s] = True
        return m.cuda()

    @torch.no_grad()
    def select(ids, q, s_mask):
        """The R best experts outside the resident set, per layer."""
        x = torch.tensor([ids], device="cuda")
        w = torch.zeros(len(ids), 1, device="cuda")
        w[q:] = 1.0 / (len(ids) - q)
        set_masks(s_mask, S)
        live.update(on=True, w=w, stat=[None] * nl)
        model.model(input_ids=x, use_cache=False)
        live["on"] = False
        stat = torch.stack(live["stat"])
        live["last"] = stat
        return stat.masked_fill(s_mask, -1.0).topk(R, dim=-1).indices.tolist()

    def verify(sets):
        for li, L in enumerate(store.layers):
            for e in sets[li]:
                s = L["slot_of"][e]
                if not (
                    torch.equal(L["w13"][s], full[li][0][e])
                    and torch.equal(L["w2"][s], full[li][1][e])
                ):
                    raise RuntimeError(f"layer {li} expert {e}: slot {s} differs")

    def run_full(ids, q, keep, s_mask):
        use_full()
        set_masks(None, None)
        r, logits = run_request(model, ids, args.decode, eos)
        r.update(select_s=0.0, first_s=r["ttft_s"], read_experts=0, load_s=0.0)
        return r, logits

    def run_masked(ids, q, keep, s_mask):
        use_full()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        picks = select(ids, q, s_mask)
        t1 = time.perf_counter()
        set_masks(mask_of([keep[li] + picks[li] for li in range(nl)]), S + R)
        r, logits = run_request(model, ids, args.decode, eos)
        r.update(
            select_s=t1 - t0,
            first_s=r["t_start"] + r["ttft_s"] - t0,
            read_experts=0,
            load_s=0.0,
            picks=picks,
        )
        return r, logits

    def run_loaded(cold):
        def run(ids, q, keep, s_mask):
            if cold:
                plan(store, keep, [[]] * nl, cold=True)
            use_slots()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            picks = select(ids, q, s_mask)
            t1 = time.perf_counter()
            reads, n = plan(store, keep, picks)
            planned["experts"] += n
            loader = SetLoader(store, reads)
            loader.start()
            use_slots()
            sets = [keep[li] + picks[li] for li in range(nl)]
            set_masks(mask_of(sets), S + R)

            def hooks():
                return [
                    layer.mlp.register_forward_pre_hook(
                        lambda mod, inp, li=li: loader.wait_layer(li)
                    )
                    for li, layer in enumerate(layers)
                ]

            r, logits = run_request(model, ids, args.decode, eos, hooks)
            load_s = loader.join()
            verify(sets)
            r.update(
                select_s=t1 - t0,
                first_s=r["t_start"] + r["ttft_s"] - t0,
                read_experts=n,
                load_s=load_s,
                picks=picks,
            )
            return r, logits

        return run

    def run_resel(mode):
        """Greedy decode; mode: full, fixed, masked, stall or ahead."""
        P, lag = args.reselect, args.lag
        assert 0 < lag < P
        loaded = mode in ("fixed", "stall", "ahead")
        resel = mode in ("masked", "stall", "ahead")

        @torch.no_grad()
        def run(ids, q, keep, s_mask):
            def sets(pk):
                return [keep[li] + pk[li] for li in range(nl)]

            if loaded:
                plan(store, keep, [[]] * nl, cold=True)
                use_slots()
            else:
                use_full()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            hooks, n_read, load_s, stall, events = [], 0, 0.0, 0.0, []
            if mode == "full":
                set_masks(None, None)
            else:
                cur = select(ids, q, s_mask)
                cnt = len(ids) - q
                tot = live["last"] * cnt
                if loaded:
                    reads, n_read = plan(store, keep, cur)
                    planned["experts"] += n_read
                    loader = SetLoader(store, reads)
                    loader.start()
                    use_slots()
                    hooks = [
                        layer.mlp.register_forward_pre_hook(
                            lambda mod, inp, li=li: loader.wait_layer(li)
                        )
                        for li, layer in enumerate(layers)
                    ]
                set_masks(mask_of(sets(cur)), S + R)
            t1 = time.perf_counter()
            out = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=True)
            for h in hooks:
                h.remove()
            if loaded:
                load_s = loader.join()
            nxt = int(out.logits[0, -1].argmax())
            t_first = time.perf_counter()
            toks, past, pend = [nxt], out.past_key_values, None
            one = torch.ones(1, 1, device="cuda")
            win, wcnt = 0.0, 0
            for t in range(1, args.decode):
                if pend and t == pend["at"]:
                    ts = time.perf_counter()
                    if mode == "stall":
                        reads, n = plan(store, keep, pend["picks"])
                        events[-1]["read"] = n
                        n_read += n
                        planned["experts"] += n
                        pend["loader"] = SetLoader(store, reads)
                        pend["loader"].start()
                    if loaded:
                        sec = pend["loader"].join()
                        use_slots()
                        torch.cuda.synchronize()
                        events[-1].update(read_s=sec, wait_s=time.perf_counter() - ts)
                        stall += time.perf_counter() - ts
                    cur = pend["picks"]
                    set_masks(mask_of(sets(cur)), S + R)
                    pend = None
                if resel:
                    live.update(on=True, w=one, stat=[None] * nl)
                o = model(
                    input_ids=torch.tensor([[nxt]], device="cuda"),
                    past_key_values=past,
                    use_cache=True,
                )
                live["on"] = False
                past = o.past_key_values
                nxt = int(o.logits[0, -1].argmax())
                toks.append(nxt)
                if not resel:
                    continue
                st = torch.stack(live["stat"])
                tot, cnt, win, wcnt = tot + st, cnt + 1, win + st, wcnt + 1
                if t % P == 0 and t + lag < args.decode:
                    rank = win / wcnt if args.window else tot / cnt
                    win, wcnt = 0.0, 0
                    new = rank.masked_fill(s_mask, -1.0).topk(R, dim=-1).indices
                    new = new.tolist()
                    n = sum(len(set(new[li]) - set(cur[li])) for li in range(nl))
                    events.append({"at": t + lag, "enter": n})
                    pend = {"at": t + lag, "picks": new}
                    if mode == "ahead":
                        both = [cur[li] + new[li] for li in range(nl)]
                        reads, n2 = plan(store, keep, both)
                        assert n2 <= n, (n2, n)
                        events[-1]["read"] = n2
                        n_read += n2
                        planned["experts"] += n2
                        pend["loader"] = SetLoader(store, reads)
                        pend["loader"].start()
            torch.cuda.synchronize()
            t_end = time.perf_counter()
            if loaded:
                verify(sets(cur))
            r = {
                "t_start": t0,
                "select_s": t1 - t0 if mode != "full" else 0.0,
                "first_s": t_first - t0,
                "ttft_s": t_first - t1,
                "load_s": load_s,
                "read_experts": n_read,
                "decode_s_per_token": (t_end - t_first) / (args.decode - 1),
                "stall_s": stall,
                "events": events,
                "tokens": toks,
                "picks": [] if mode == "full" else cur,
            }
            return r, out.logits[0, -1].float()

        return lambda ids, q, keep, s_mask: run(ids, q, keep, s_mask)

    tier = "host" if args.host_tier else "drive"
    arms = {
        "full": run_full,
        "masked": run_masked,
        tier: run_loaded(False),
        tier + "-cold": run_loaded(True),
    }
    if args.reselect:
        arms = {
            "full": run_resel("full"),
            "fixed": run_resel("fixed"),
            "masked": run_resel("masked"),
            "resel-stall": run_resel("stall"),
            "resel-ahead": run_resel("ahead"),
        }
    rows = {a: [] for a in arms}
    blocks = []
    sec0 = sectors_read(dev)
    for d, lst in reqs.items():
        keep = resident[d]
        s_mask = mask_of(keep)
        for L in store.layers:
            L["slot_of"] = {}
        reads, n = plan(store, keep, [[]] * nl)
        ld = SetLoader(store, reads)
        ld.start()
        sec = ld.join()
        verify(keep)
        blocks.append({"domain": d, "resident_experts": n, "resident_load_s": sec})
        print(
            f"{d}: resident set {n} experts, {n * expert_bytes / 1e9:.2f} GB, "
            f"{sec:.2f} s",
            flush=True,
        )
        for j in range(-args.warmup, len(lst)):
            rid, ids, q = lst[max(j, 0)]
            ref = None
            for a, fn in arms.items():
                r, logits = fn(ids, q, keep, s_mask)
                if a == "masked":
                    ref = (r, logits)
                elif a not in ("full", "fixed"):
                    r["tokens_match"] = r["tokens"] == ref[0]["tokens"]
                    r["picks_match"] = r["picks"] == ref[0]["picks"]
                    r["logit_max_abs_diff"] = float((logits - ref[1]).abs().max())
                if j >= 0:
                    r.pop("t_start")
                    r.update(domain=d, id=rid, prompt_tokens=len(ids))
                    rows[a].append(r)
    res["drive_bytes_read"] = 512 * (sectors_read(dev)[0] - sec0[0])
    res["drive_bytes_planned"] = expert_bytes * (
        sum(b["resident_experts"] for b in blocks) + planned["experts"]
    )
    res["peak_gpu_bytes"] = torch.cuda.max_memory_allocated() + store.bytes
    use_full()
    set_masks(None, None)

    summary = {}
    for a, v in rows.items():
        s = {
            "requests": len(v),
            "first_token_median_s": statistics.median(x["first_s"] for x in v),
            "first_token_p90_s": quantile([x["first_s"] for x in v], 0.9),
            "select_median_s": statistics.median(x["select_s"] for x in v),
            "load_median_s": statistics.median(x["load_s"] for x in v),
            "load_p90_s": quantile([x["load_s"] for x in v], 0.9),
            "decode_ms_per_token": 1e3
            * statistics.median(x["decode_s_per_token"] for x in v),
            "read_experts_mean": statistics.mean(x["read_experts"] for x in v),
            "read_bytes_mean": expert_bytes
            * statistics.mean(x["read_experts"] for x in v),
        }
        if args.reselect:
            ev = [e for x in v for e in x["events"]]
            s["stall_ms_per_request"] = 1e3 * statistics.mean(x["stall_s"] for x in v)
            s["reselections_per_request"] = len(ev) / len(v)
            if ev:
                s["enter_per_reselection"] = statistics.mean(e["enter"] for e in ev)
            if ev and "read_s" in ev[0]:
                s["reselect_read_median_ms"] = 1e3 * statistics.median(
                    e["read_s"] for e in ev
                )
                s["reselect_wait_median_ms"] = 1e3 * statistics.median(
                    e["wait_s"] for e in ev
                )
                s["reselect_wait_p90_ms"] = 1e3 * quantile(
                    [e["wait_s"] for e in ev], 0.9
                )
            print(f"{a}: " + json.dumps({k: round(x, 2) for k, x in s.items()}))
        if "tokens_match" in v[0]:
            s["tokens_match"] = sum(x["tokens_match"] for x in v)
            s["picks_match"] = sum(x["picks_match"] for x in v)
            s["logit_max_abs_diff"] = max(x["logit_max_abs_diff"] for x in v)
        summary[a] = s
        print(
            f"{a}: first token median {1e3 * s['first_token_median_s']:.0f} ms "
            f"p90 {1e3 * s['first_token_p90_s']:.0f} ms, select "
            f"{1e3 * s['select_median_s']:.0f} ms, load median "
            f"{1e3 * s['load_median_s']:.0f} ms, read "
            f"{s['read_bytes_mean'] / 1e9:.2f} GB per request, decode "
            f"{s['decode_ms_per_token']:.1f} ms per token"
            + (
                f", tokens match {s['tokens_match']}/{len(v)}, picks match "
                f"{s['picks_match']}/{len(v)}, max logit diff "
                f"{s['logit_max_abs_diff']:.4f}"
                if "tokens_match" in s
                else ""
            ),
            flush=True,
        )
    res.update(summary=summary, blocks=blocks, rows=rows)
    store.close()
    out = os.path.join(args.out_dir, "prompt-load.json")
    write_json(out, res)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
