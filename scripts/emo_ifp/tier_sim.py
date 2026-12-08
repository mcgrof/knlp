#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay expert routing traces against a GPU, host-memory and drive store.

The trace (tier_trace.py) lists the routed experts of every token and
layer. This script keeps, per layer, three tiers of routed experts and
counts where each routed expert of each decode step is found:

  GPU     S experts fixed by a usage profile (its S highest ranks) and
          D more slots that a policy fills
  host    a pinned copy of the next M ranks of the profile. The copy
          never changes: weights are read-only, so an expert that
          leaves the GPU needs no write. An expert that leaves the GPU
          stays reachable in host memory only if the profile ranks it
          within the first S + M; otherwise only the drive holds it.
          Under ``static`` the D slots never change, so the host copy
          starts after them (ranks S+D+1 .. S+D+M). Under the other
          policies a slot can hold an expert that host memory also
          holds; those host bytes are then duplicates.
  drive   every expert

M is the knob for host memory. In the exact mode every routed expert
that is not on the GPU is fetched before its layer runs, so the output
equals the full model and the cost is a wait: one host-memory copy or
one drive read per missed expert. The bounded mode of tier_trace.py
restricts the router so that no demand miss reads the drive; the
picks of a window are read at the window boundary.

Policies for the D slots:

  static    the profile ranks S+1 .. S+D, never changed
  prompt    the D experts with the highest routed weight on the
            question of the prompt, held for the request
  window    as prompt, then every P decode steps the D with the highest
            routed weight in the last P steps
  decay     every A steps the D with the highest decayed routed weight
            (factor per step), which starts at the profile
  decay-admit  every fetched expert is a candidate at once: after each
            step the slots hold the D highest decayed weights among
            the slots and the experts just fetched
  lru       every fetched expert is admitted; the least recently used
            of the D slots leaves
  oracle    every fetched expert is admitted; the slots keep the D
            experts whose next use is the nearest. It reads the
            future of the trace, so no real store can run it: it is
            the bound on what a better eviction rule can save. It
            gives the least number of fetches, not the least wait: a
            host copy and a drive read count the same.

Under ``static``, ``prompt``, ``window`` and ``decay`` a fetched expert
is used for its step and then dropped, the worst case for those rules;
``decay-admit`` and ``lru`` keep fetched experts. A refresh of
``window`` or ``decay``, and the picks of a bounded-mode window, depend
on the step that just ended, so their reads are charged to the next
step in the ``with refresh`` wait.
With --batch B, B requests decode in step and share the D slots; a
step waits for the distinct missed experts of the whole batch. The
batch table follows --policy and --host when they are given. It also
counts the layers of a step whose experts outside the fixed set exceed
the D slots. A real store must run such a layer in parts, and the
replay does not count the extra fetches that this causes.

The millisecond inputs are per-expert costs measured elsewhere on
batched reads (a host-memory copy, a drive read, the decode step of
the full model). They scale the counts into a projected wait. The
counts are the result; the milliseconds are a projection, not a timing.

Usage:
    tier_sim.py TRACE_DIR [--out FILE.json] [--batch 1 --batch 4 ...]
"""

import argparse
import json
import os

import numpy as np

POLICIES = ("static", "prompt", "window", "decay", "decay-admit", "lru", "oracle")


def top_mask(score, block, n):
    """Bool [L, E]: the n highest of score per layer outside block."""
    s = np.where(block, -np.inf, score)
    idx = np.argpartition(-s, n - 1, axis=1)[:, :n]
    m = np.zeros(score.shape, dtype=bool)
    np.put_along_axis(m, idx, True, axis=1)
    return m & ~block


def weights_of(ids, w, n_exp):
    """Sum routed weight per expert: ids, w [L, n, k] -> [L, E]."""
    out = np.zeros((ids.shape[0], n_exp))
    li = np.repeat(np.arange(ids.shape[0]), ids.shape[1] * ids.shape[2])
    np.add.at(out, (li, ids.reshape(-1)), w.reshape(-1).astype(np.float64))
    return out


def simulate(group, S, D, M, policy, period=16, every=4, decay=0.9):
    """Replay one batch of requests. Return a dict of counts.

    group: list of dicts with order [L, E] (profile ranks), prob
    [L, E], q_ids/q_w [L, nq, k] (question of the prompt) and ids/w
    [L, T, k] (decode steps). The profile of the first request sets
    the fixed tiers. An optional picks [windows, L, R] of a single
    request adds R GPU slots that hold the picks of each window.
    """
    g0 = group[0]
    L, E = g0["order"].shape
    T = min(g["ids"].shape[1] for g in group)
    rank = np.empty((L, E), dtype=np.int64)
    np.put_along_axis(rank, g0["order"].astype(np.int64), np.arange(E)[None], 1)
    fixed = rank < S
    off = D if policy == "static" else 0
    host = (rank >= S + off) & (rank < S + off + M)
    prof = -rank.astype(np.float64)
    rows = np.arange(L)[:, None]
    cnt = dict(uses=0, gpu=0, host=0, drive=0, steps=0, moved_host=0, moved_drive=0)
    cnt.update(prompt_host=0, prompt_drive=0)
    cnt.update(wait_host=[], wait_drive=[], distinct=[], over=[])
    cnt.update(refresh_host=[], refresh_drive=[])
    pend = [0, 0]

    def swap(dyn, new, first=False):
        ent = new & ~dyn
        h, d = int((ent & host).sum()), int((ent & ~host).sum())
        if first:  # chosen from the prompt, read before the first step
            cnt["prompt_host"] += h
            cnt["prompt_drive"] += d
        else:
            cnt["moved_host"] += h
            cnt["moved_drive"] += d
            pend[0] += h
            pend[1] += d
        return new

    if D == 0:
        dyn = np.zeros((L, E), dtype=bool)
    elif policy in ("prompt", "window"):
        qw = sum(weights_of(g["q_ids"], g["q_w"], E) for g in group)
        # Ties and unseen experts fall back to the profile order.
        dyn = top_mask(qw + 1e-9 * prof, fixed, D)
    else:
        dyn = top_mask(prof, fixed, D)
    score = g0["prob"].astype(np.float64).copy()
    last = prof.copy() - 1.0  # lru: profile order before the first use
    win = np.zeros((L, E))
    pin = np.zeros((L, E), dtype=bool)
    if policy == "oracle":
        # nxt[t]: the first step after t that uses the expert.
        nxt = np.full((T, L, E), np.inf)
        for t in range(T - 2, -1, -1):
            nxt[t] = nxt[t + 1]
            for g in group:
                nxt[t][rows, g["ids"][:, t + 1].astype(np.int64)] = t + 1
    for t in range(T):
        if "picks" in g0 and t % period == 0:
            # Bounded mode: the picks of this window sit in their own
            # GPU slots and were read between tokens.
            new = np.zeros((L, E), dtype=bool)
            pk = g0["picks"][min(t // period, len(g0["picks"]) - 1)]
            np.put_along_axis(new, pk.astype(np.int64), True, axis=1)
            pin = swap(pin, new, first=t == 0)
            fixed = (rank < S) | pin
        used = np.zeros((L, E), dtype=bool)
        wsum = np.zeros((L, E))
        for g in group:
            ids = g["ids"][:, t].astype(np.int64)
            used[rows, ids] = True
            np.add.at(wsum, (rows, ids), g["w"][:, t].astype(np.float64))
            on = (fixed | dyn)[rows, ids]
            cnt["uses"] += ids.size
            cnt["gpu"] += int(on.sum())
            cnt["host"] += int((~on & host[rows, ids]).sum())
            cnt["drive"] += int((~on & ~host[rows, ids]).sum())
        miss = used & ~(fixed | dyn)
        cnt["wait_host"].append(int((miss & host).sum()))
        cnt["wait_drive"].append(int((miss & ~host).sum()))
        cnt["distinct"].append(int(used.sum()) / L)
        # Layers whose experts outside the fixed set exceed the D slots:
        # a store with that many slots must run the step in parts.
        cnt["over"].append(int(((used & ~fixed).sum(1) > D).sum()))
        cnt["refresh_host"].append(pend[0])
        cnt["refresh_drive"].append(pend[1])
        pend[:] = [0, 0]
        cnt["steps"] += 1
        if D == 0:
            continue
        if policy == "lru":
            last[used] = t
            dyn = top_mask(last, fixed, D)
        elif policy == "oracle":
            # Among the slots and the experts just fetched. Where the
            # next use is equal (never again), lru decides.
            last[used] = t
            dyn = top_mask(-nxt[t] + 1e-6 * last, fixed | ~(dyn | used), D)
        elif policy == "window":
            win += wsum
            if (t + 1) % period == 0:
                dyn = swap(dyn, top_mask(win + 1e-9 * prof, fixed, D))
                win[:] = 0
        elif policy == "decay-admit":
            score = decay * score + wsum
            dyn = top_mask(score, fixed | ~(dyn | used), D)
        elif policy == "decay":
            score = decay * score + wsum
            if (t + 1) % every == 0:
                dyn = swap(dyn, top_mask(score, fixed, D))
    return cnt


def load(trace_dir, arm="full", random_profile=None):
    with open(os.path.join(trace_dir, "tier-trace.json")) as fh:
        meta = json.load(fh)
    z = np.load(os.path.join(trace_dir, "tier-trace.npz"))
    reqs = []
    if random_profile is not None:
        # Control: a profile that knows nothing, one order per domain.
        rng = np.random.default_rng(random_profile)
        z = dict(z)
        for name in [n for n in z if n.endswith("/order")]:
            z[name] = rng.permuted(z[name], axis=1)
            z[name[:-5] + "prob"] = np.zeros(z[name].shape, dtype=np.float32)
    for r in meta["rows"]:
        key, n, q = r["key"], r["prompt_tokens"], r["question_start"]
        ids, w = z[f"{key}/full_ids"], z[f"{key}/full_w"]
        g = dict(
            domain=r["domain"],
            cont=r["cont"],
            order=z[f"profile/{r['domain']}/order"],
            prob=z[f"profile/{r['domain']}/prob"],
            q_ids=ids[:, q:n],
            q_w=w[:, q:n],
            p_ids=ids[:, :n],
            ids=ids[:, n:],
            w=w[:, n:],
        )
        if arm != "full":
            g["ids"] = z[f"{key}/{arm}_ids"]
            if f"{key}/{arm}_picks" in z:
                g["picks"] = z[f"{key}/{arm}_picks"]
            g["w"] = np.ones(g["ids"].shape, dtype=np.float32)
            if g["ids"].shape[1] != ids.shape[1] - n:  # whole-sequence arm
                g["ids"], g["w"] = g["ids"][:, n:], g["w"][:, n:]
        reqs.append(g)
    return meta, reqs


def merge(parts):
    out = {
        k: sum(p[k] for p in parts)
        for k in parts[0]
        if not isinstance(parts[0][k], list)
    }
    for k in parts[0]:
        if isinstance(parts[0][k], list):
            out[k] = [x for p in parts for x in p[k]]
    return out


def report(c, host_ms, drive_ms, decode_ms):
    wait = np.array(c["wait_host"]) * host_ms + np.array(c["wait_drive"]) * drive_ms
    full = wait + np.array(c["refresh_host"]) * host_ms
    full = full + np.array(c["refresh_drive"]) * drive_ms
    n = np.array(c["wait_host"]) + np.array(c["wait_drive"])
    return {
        "gpu_share": c["gpu"] / c["uses"],
        "host_share": c["host"] / c["uses"],
        "drive_share": c["drive"] / c["uses"],
        "host_fetch_per_step": float(np.mean(c["wait_host"])),
        "drive_fetch_per_step": float(np.mean(c["wait_drive"])),
        "refresh_host_per_step": c["moved_host"] / c["steps"],
        "refresh_drive_per_step": c["moved_drive"] / c["steps"],
        "prompt_pick_reads_host": c["prompt_host"],
        "prompt_pick_reads_drive": c["prompt_drive"],
        "fetch_per_step_p50": float(np.percentile(n, 50)),
        "fetch_per_step_p99": float(np.percentile(n, 99)),
        "fetch_per_step_max": int(n.max()),
        "distinct_per_layer_step": float(np.mean(c["distinct"])),
        "distinct_per_layer_step_max": float(np.max(c["distinct"])),
        "layers_over_slots_per_step": float(np.mean(c["over"])),
        "projected_wait_ms_mean": float(wait.mean()),
        "projected_wait_ms_p50": float(np.percentile(wait, 50)),
        "projected_wait_ms_p99": float(np.percentile(wait, 99)),
        "projected_wait_ms_max": float(wait.max()),
        "projected_wait_with_refresh_ms_mean": float(full.mean()),
        "projected_wait_with_refresh_ms_p99": float(np.percentile(full, 99)),
        "projected_step_ms_mean": decode_ms + float(full.mean()),
    }


def tail(v):
    return (
        f"{v['projected_wait_ms_mean']:6.1f}/{v['projected_wait_ms_p99']:6.1f}, "
        f"{v['projected_wait_with_refresh_ms_mean']:6.1f}/"
        f"{v['projected_wait_with_refresh_ms_p99']:6.1f}"
    )


def batches(reqs, B, mixed):
    """Groups of B requests: one domain each, or one request per domain
    in turn (mixed). Requests of a group share the first one's profile."""
    if mixed:
        doms = sorted({r["domain"] for r in reqs})
        by = {d: [r for r in reqs if r["domain"] == d] for d in doms}
        n = min(len(v) for v in by.values())
        seq = [by[d][i] for i in range(n) for d in doms]
        return [seq[i : i + B] for i in range(0, len(seq) - B + 1, B)]
    out = []
    for d in sorted({r["domain"] for r in reqs}):
        seq = [r for r in reqs if r["domain"] == d]
        out += [seq[i : i + B] for i in range(0, len(seq) - B + 1, B)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--out")
    ap.add_argument("--cont", default="shift", choices=("same", "shift"))
    ap.add_argument("--gpu", nargs=2, type=int, action="append", metavar=("S", "D"))
    ap.add_argument("--host", type=int, action="append")
    ap.add_argument("--batch", type=int, action="append")
    ap.add_argument("--policy", action="append", choices=POLICIES)
    ap.add_argument("--random-profile", type=int, metavar="SEED")
    ap.add_argument(
        "--keep",
        type=int,
        default=0,
        metavar="K0",
        help="count as if each token used only its K0 most probable "
        "routed experts in the decode steps",
    )
    ap.add_argument(
        "--decay",
        type=float,
        default=0.9,
        help="factor per step of the decay and decay-admit policies",
    )
    ap.add_argument("--host-ms", type=float, default=0.46)
    ap.add_argument("--drive-ms", type=float, default=1.7)
    ap.add_argument("--decode-ms", type=float, default=14.2)
    ap.add_argument("--expert-mb", type=float, default=12.58)
    args = ap.parse_args()
    gpus = args.gpu or [(24, 8), (24, 16), (24, 24), (32, 32)]
    hosts = args.host or [0, 16, 32, 64, 127]
    pols = args.policy or list(POLICIES)
    ms = (args.host_ms, args.drive_ms, args.decode_ms)

    meta, reqs = load(args.trace_dir, random_profile=args.random_profile)
    reqs = [r for r in reqs if r["cont"] == args.cont]
    if args.keep:
        # A batch then needs the union of the K0 most probable experts
        # of its tokens. This gives counts only: the trace holds the
        # routing of the unchanged model, and a changed routing would
        # change the later hidden states.
        for g in reqs:
            o = np.argsort(-g["w"], axis=-1, kind="stable")[..., : args.keep]
            g["ids"] = np.take_along_axis(g["ids"], o, -1)
            g["w"] = np.take_along_axis(g["w"], o, -1)
    L, E = reqs[0]["order"].shape
    gb = lambda n: n * L * args.expert_mb / 1000  # noqa: E731
    P = meta.get("args", {}).get("period", 16)
    res = {"args": vars(args), "requests": len(reqs), "exact": [], "prefill": []}
    res["projection"] = (
        "projected_* values are counts times the per-expert costs in args "
        "(batched-read rates); they are not timings"
    )
    res.update(batch=[], bounded=[])

    # Prefill: one pass over the prompt needs the union of its experts.
    for S, D in gpus:
        un, miss = [], []
        for r in reqs:
            used = np.zeros((L, E), dtype=bool)
            used[np.arange(L)[:, None], r["p_ids"].reshape(L, -1).astype(int)] = True
            rank = np.empty((L, E), dtype=np.int64)
            np.put_along_axis(rank, r["order"].astype(int), np.arange(E)[None], 1)
            un.append(used.sum() / L)
            miss.append((used & (rank >= S + D)).sum() / L)
        res["prefill"].append(
            dict(
                S=S,
                D=D,
                union_per_layer=float(np.mean(un)),
                missed_per_layer=float(np.mean(miss)),
            )
        )
        print(
            f"prefill, GPU {S}+{D} by profile: a prompt routes to "
            f"{np.mean(un):.1f} of {E} experts per layer, "
            f"{np.mean(miss):.1f} of them not on the GPU"
        )

    print(f"\nexact mode, one request at a time, {len(reqs)} requests ({args.cont})")
    print(
        "GPU S+D (GB)  host M (GB)  policy       GPU%  host%  drive%"
        "  projected wait ms mean/p99, with refresh reads mean/p99"
    )
    for S, D in gpus:
        for pol in pols:
            if D == 0 and pol != "static":
                continue
            for M in hosts:
                M = min(M, E - S)
                c = merge(
                    [simulate([r], S, D, M, pol, P, decay=args.decay) for r in reqs]
                )
                v = report(c, *ms)
                v.update(S=S, D=D, M=M, policy=pol, gpu_gb=gb(S + D), host_gb=gb(M))
                res["exact"].append(v)
                print(
                    f"{S:3d}+{D:<3d}({gb(S + D):5.2f}) {M:4d} ({gb(M):5.2f})  {pol:11s}"
                    f" {100 * v['gpu_share']:5.1f} {100 * v['host_share']:5.1f}"
                    f" {100 * v['drive_share']:6.1f}  {tail(v)}"
                )

    print("\nexact mode, batches that share the D slots")
    print(
        "batch mix     GPU S+D  host M  policy   distinct/layer  GPU%  host%  drive%"
        "  projected wait ms mean/p99, with refresh reads mean/p99"
        "  fetches per step: host, drive; layers over the slots per step"
    )
    for B in args.batch or [1, 2, 4, 8, 16]:
        for mixed in (False, True):
            if B == 1 and mixed:
                continue
            grp = batches(reqs, B, mixed)
            if not grp:
                print(f"{B:3d}: no group of this size")
                continue
            for S, D in gpus:
                for pol in args.policy or ("lru", "decay-admit", "window"):
                    for M in args.host or (0, 32, 64, E - S):
                        M = min(M, E - S)
                        c = merge(
                            [
                                simulate(g, S, D, M, pol, P, decay=args.decay)
                                for g in grp
                            ]
                        )
                        v = report(c, *ms)
                        v.update(S=S, D=D, M=M, policy=pol, batch=B, mixed=mixed)
                        res["batch"].append(v)
                        print(
                            f"{B:3d} {'mixed' if mixed else 'one  '}   {S:3d}+{D:<3d} {M:5d}"
                            f"  {pol:11s} {v['distinct_per_layer_step']:8.1f}"
                            f"      {100 * v['gpu_share']:5.1f} {100 * v['host_share']:5.1f}"
                            f" {100 * v['drive_share']:6.1f}  {tail(v)}"
                            f"  {v['host_fetch_per_step']:.2f},"
                            f" {v['drive_fetch_per_step']:.2f};"
                            f" {v['layers_over_slots_per_step']:.3f}"
                        )

    # Bounded mode: the router saw only the first N profile ranks and
    # the picks, so every miss is in host memory when M = N - S.
    print("\nbounded mode: router limited to N profile ranks plus R picks per window.")
    print(
        "GPU holds S by profile, the R picks and D lru slots; host holds ranks S+1..N."
    )
    print(
        "The picks of a window are read at its boundary: the wait with refresh"
        " reads charges them to the first token of the window."
    )
    print(
        "N    GPU S+R+D (GB)  host M (GB)  excess nats/token  GPU%  host%  drive%"
        "  projected wait ms mean/p99, with refresh reads mean/p99"
        "  pick reads per step: host, drive"
    )
    for n in [] if args.random_profile is not None else meta.get("allowed", []):
        arm = f"bound-{n}"
        _, br = load(args.trace_dir, arm)
        br = [r for r in br if r["cont"] == args.cont]
        ex = meta["summary"][args.cont][arm]
        R = br[0]["picks"].shape[2]
        for S, D in sorted({(S, 0) for S, _ in gpus} | {(S, D) for S, D in gpus}):
            if S > n or (S == n and D):
                continue
            M = n - S
            c = merge([simulate([r], S, D, M, "lru", P) for r in br])
            assert c["drive"] == 0, (n, S, D)
            v = report(c, *ms)
            v.update(N=n, S=S, D=D, R=R, M=M, excess=ex["excess"], ci95=ex["ci95"])
            v.update(gpu_gb=gb(S + R + D), host_gb=gb(M))
            res["bounded"].append(v)
            print(
                f"{n:3d}  {S:3d}+{R}+{D:<3d}({gb(S + R + D):5.2f}) {M:4d} ({gb(M):5.2f})"
                f"   {ex['excess']:+.4f} +- {ex['ci95']:.4f}   "
                f"{100 * v['gpu_share']:5.1f} {100 * v['host_share']:5.1f}"
                f" {100 * v['drive_share']:6.1f}  {tail(v)}"
                f"   {v['refresh_host_per_step']:.2f}, {v['refresh_drive_per_step']:.2f}"
            )
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
