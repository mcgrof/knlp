#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Batched serving under random arrivals with K expert pools resident.

batched_union.py shows that a batch can mix requests of different
expert pools when the union of the pools is resident and each request
carries a mask over the union. That costs the memory of the union.
This script measures the other choice: keep only K pools resident in
GPU expert slots (slot_store.py), build each batch from the waiting
requests whose pool is resident, and read a missing pool from storage
(or copy it from pinned host memory with --host-tier) when the oldest
waiting request needs it. K equal to the number of pools is the union
server and never reads. K=1 is a scheduler that groups batches by pool.

The scheduler is the same for every K:

  1. The oldest waiting request is always in the next batch its pool
     can run in. If its pool is not resident, the pool is read into
     free slots. While the read runs, batches of waiting requests of
     resident pools run. Then the pool becomes resident and the
     resident pool with the fewest waiting requests (ties: the least
     recently used) is dropped when more than K would be held.
  2. A batch is the oldest waiting requests of resident pools, up to
     --batch. The server does not wait to fill a batch.
  3. While a batch runs, the pool of the oldest waiting request that
     has no resident pool is read ahead into free slots.

Requests arrive as a Poisson process. A load is a multiple of the
request rate of the union server at batch size 1, measured in the same
run on a saturated pass, so the arrival times are the same for every
K. Each pass records, per request, the wait before its batch starts
and the time to its first token. The passes with fewer resident pools
are compared with the union pass at the same load.

--match-length R adds union servers that also match prompt lengths.
A left-padded batch computes every row at the length of its longest
prompt, so a batch of mixed lengths spends work on padding. With the
option, a batch takes the oldest waiting request and then, in arrival
order, each waiting request that keeps the longest prompt of the batch
within R times the shortest. The oldest request still never waits for
a later one. These servers show how much of the union server's wait
is padding, with no pool read involved.

Passes, per K:

  ref-b1 (K = all)   saturated, one request at a time, masked: the
                     capacity that defines the loads, and the tokens
                     every other pass is compared with
  ref-b1 (K = 1)     saturated, one request at a time, one pool, no
                     mask: the pool server's computation, a guard for
                     the masked passes
  sat                saturated, batches of --batch
  load-X             Poisson arrivals at X times the ref-b1 rate

Each request's pool is the selector's stored pick for its question
(the logistic regression on the mean input embedding), or the domain's
own pool with --assign oracle. The pick itself is not timed here.

Example:
  batched_arrivals.py MODEL_DIR selector-features.pt OUT \\
      --configs tuned-configs.json --single-dir STORE \\
      --pool arc pool-arc.json --pool health pool-health.json ... \\
      --domain arc arc/screen.json --domain health health/test.json ...
"""

import argparse
import collections
import gc
import json
import os
import random
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from batched_union import run_batch  # noqa: E402
from common import (  # noqa: E402
    load_model,
    make_stream,
    runtime_identity,
    write_json,
)
from selector_eval import LogReg  # noqa: E402

clock = time.perf_counter


def quantiles(rows):
    def q(v, f):
        v = sorted(v)
        return v[min(len(v) - 1, int(f * len(v)))] * 1e3 if v else None

    lat = [r["latency_s"] for r in rows]
    return {
        "n": len(rows),
        "latency_ms_mean": statistics.mean(lat) * 1e3 if lat else None,
        "latency_ms_median": q(lat, 0.5),
        "latency_ms_p90": q(lat, 0.9),
        "latency_ms_p99": q(lat, 0.99),
        "queue_ms_median": q([r["queue_s"] for r in rows], 0.5),
        "queue_ms_p99": q([r["queue_s"] for r in rows], 0.99),
        "ttft_ms_median": q([r["ttft_s"] for r in rows], 0.5),
        "done_ms_median": q([r["done_s"] for r in rows], 0.5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("features")
    ap.add_argument("out_dir")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--single-dir", required=True)
    ap.add_argument("--host-tier", action="store_true")
    ap.add_argument("--pool", nargs=2, action="append", required=True)
    ap.add_argument("--domain", nargs=2, action="append", required=True)
    ap.add_argument(
        "--resident",
        type=int,
        nargs="*",
        default=[1, 2],
        help="numbers of resident pools to test, besides all of them",
    )
    ap.add_argument(
        "--match-length",
        type=float,
        nargs="*",
        default=[],
        help="also run the union with batches whose longest prompt is "
        "at most this many times the shortest",
    )
    ap.add_argument("--loads", type=float, nargs="+", default=[0.6, 1.2, 1.5])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument(
        "--run-length",
        type=int,
        default=1,
        help="mean run of one domain in the arrival order",
    )
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--arrival-seed", type=int, default=20261202)
    ap.add_argument("--assign", choices=["selector", "oracle"], default="selector")
    ap.add_argument("--n-train", type=int, default=32)
    ap.add_argument("--limit", type=int, help="first N requests (smoke)")
    ap.add_argument(
        "--lams", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    )
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "batched-arrivals.json")

    from fused_moe import ConfigTable, install_fused
    from slot_store import SlotLoader, SlotStore, clear_slots, set_slot_layer

    pjs = {}
    for name, path in args.pool:
        with open(path) as f:
            pjs[name] = json.load(f)
    classes = list(pjs)
    items = {}
    for name, path in args.domain:
        with open(path) as f:
            items[name] = json.load(f)["items"]
    domains = list(items)
    feats = torch.load(args.features, weights_only=False)

    if args.assign == "selector":
        Xs, ys = [], []
        for ci, c in enumerate(classes):
            x = feats["domains"][c]["train"]["emb"][: args.n_train].double()
            assert len(x) == args.n_train, (c, len(x))
            Xs.append(x)
            ys += [ci] * len(x)
        lr = LogReg(torch.cat(Xs), torch.tensor(ys), classes, args.lams)
        pick = {}
        for d in domains:
            fd = feats["domains"][d]["test"]
            assert fd["ids"] == [it["id"] for it in items[d]], d
            pick[d] = [classes[lr.predict(e)] for e in fd["emb"]]
        sel_info = {"name": "emb-logreg", "lam": lr.lam, "cv": lr.cv}
    else:
        for d in domains:
            assert d in classes, f"--assign oracle: no pool named {d}"
        pick = {d: [d] * len(items[d]) for d in domains}
        sel_info = {"name": "oracle"}

    n_items = {d: len(items[d]) for d in domains}
    stream = make_stream(domains, n_items, args.run_length, args.seed + args.run_length)
    warm = make_stream(domains, n_items, 1, args.seed - 1)[: 2 * args.batch]
    if args.limit:
        stream = stream[: args.limit]
    assign = [pick[d][k] for d, k in stream]
    n = len(stream)
    everything = list(range(n))

    res = {
        "runtime": runtime_identity(),
        "args": vars(args),
        "selector": sel_info,
        "classes": classes,
        "domains": domains,
        "requests": n,
        "pool_share": {c: assign.count(c) / n for c in classes},
    }

    model, tok = load_model(args.model_dir)
    eos, pad = tok.eos_token_id, tok.pad_token_id
    layers = model.model.layers
    nl = len(layers)
    res["fused_configs"] = install_fused(model, ConfigTable(args.configs)).source
    n_shared = layers[0].mlp.num_shared
    n_full = layers[0].mlp.num_routed
    shape13 = tuple(layers[0].mlp.w13.shape[1:])
    shape2 = tuple(layers[0].mlp.w2.shape[1:])
    # The router rows of the full model stay on the GPU (they are small);
    # the routed expert weights leave it. Every pass runs on the slots.
    full_gate = [x.mlp.gate.weight.data.clone() for x in layers]
    shared_rows = list(range(n_full, n_full + n_shared))
    per_pool = len(pjs[classes[0]]["layers"]["0"]["routed"])
    for c in classes:
        for li in range(nl):
            assert pjs[c]["layers"][str(li)]["shared"] == shared_rows, (c, li)

    def detach():
        for layer in layers:
            m = layer.mlp
            m.w13.data = torch.empty(0)
            m.w2.data = torch.empty(0)
            m.row_mask, m.config_experts = None, None
        clear_slots(model)
        gc.collect()
        torch.cuda.empty_cache()

    detach()
    res["allocated_without_routed_experts"] = torch.cuda.memory_allocated()

    reqs = {
        d: [
            tok(it["context"], add_special_tokens=False)["input_ids"] for it in items[d]
        ]
        for d in domains
    }
    ids_of = [reqs[d][k] for d, k in stream]
    warm_ids = [reqs[d][k] for d, k in warm]
    warm_pool = [pick[d][k] for d, k in warm]
    res["prompt_tokens"] = sum(len(x) for x in ids_of)

    class Server:
        """K resident pools in one slot store, and the load in flight."""

        def __init__(self, K):
            self.K = K
            self.store = SlotStore(
                args.single_dir,
                pjs,
                shape13,
                shape2,
                resident=K,
                host_tier=args.host_tier,
            )
            self.resident = []  # least recently used first
            self.inflight = None
            self.loads = []
            self.masks = {}
            self.t0 = clock()
            for c in classes[:K]:
                self.start(c, "start-up")
                self.commit({})
            self.loads = []

        def start(self, pool, why):
            ld = SlotLoader(self.store, pool)
            ld.start()
            self.inflight = (pool, ld)
            self.loads.append(
                {
                    "pool": pool,
                    "why": why,
                    "t": clock() - self.t0,
                    "entering": sum(ld.entering),
                }
            )

        def loading(self):
            return self.inflight is not None and self.inflight[1].thread.is_alive()

        def commit(self, queued):
            """Make the pool in flight resident; drop one pool if over K."""
            pool, ld = self.inflight
            t = clock()
            ld.join()
            self.loads[-1]["join_wait_s"] = clock() - t
            keep = list(self.resident)
            if len(keep) >= self.K:
                victim = min(keep, key=lambda c: (queued.get(c, 0), keep.index(c)))
                keep.remove(victim)
                self.loads[-1]["dropped_pool"] = victim
            self.store.commit(pool, ld.plan, keep=keep)
            self.resident = keep + [pool]
            self.inflight = None
            self.apply()
            self.loads[-1]["resident_s"] = clock() - self.t0

        def drop(self):
            self.inflight[1].join()
            self.loads[-1]["unused"] = True
            self.inflight = None

        def apply(self):
            """Point every layer at the resident experts; build the masks."""
            self.masks = {c: [] for c in self.resident}
            for li, L in enumerate(self.store.layers):
                u = sorted(L["slot_of"])
                gate = full_gate[li][u + shared_rows].contiguous()
                smap = torch.tensor(
                    [L["slot_of"][e] for e in u], dtype=torch.int64, device="cuda"
                )
                set_slot_layer(model, self.store, li, gate, smap)
                for c in self.resident:
                    own = L["pool_slots"][c]
                    self.masks[c].append(
                        torch.tensor([e in own for e in u], device="cuda")
                    )

        def set_batch(self, pools):
            """Masks for a batch whose requests use ``pools``, in order."""
            one = len(self.resident) == 1
            for li, layer in enumerate(layers):
                m = layer.mlp
                m.config_experts = per_pool
                if one:
                    # One resident pool: the router rows are that pool's.
                    m.row_mask = None
                else:
                    m.row_mask = torch.stack([self.masks[c][li] for c in pools])

        def touch(self, pools):
            used = [c for c in self.resident if c in pools]
            self.resident = [c for c in self.resident if c not in used] + used

        def close(self):
            if self.inflight is not None:
                self.inflight[1].join()
            detach()
            self.store.close()

    def serve(
        srv, tag, batch, order, ids, pools, arrivals=None, quiet=False, ratio=None
    ):
        """One pass. ``order``: request indices in arrival order.

        ``arrivals``: seconds from the start of the pass, in the order of
        ``order``; None when every request waits at the start.
        ``ratio``: bound on longest over shortest prompt in a batch.
        """

        def pick(queue):
            ok = [i for i in queue if pools[i] in srv.resident]
            if ratio is None or not ok:
                return ok[:batch]
            lo = hi = len(ids[ok[0]])
            out = [ok[0]]
            for i in ok[1:]:
                if len(out) == batch:
                    break
                L = len(ids[i])
                if max(hi, L) <= ratio * min(lo, L):
                    out.append(i)
                    lo, hi = min(lo, L), max(hi, L)
            return out

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        total = len(order)
        at = {i: (arrivals[p] if arrivals else 0.0) for p, i in enumerate(order)}
        toks, first, recs, sizes, distinct = {}, {}, [], [], []
        queue, seen, busy, max_queue, padded = [], 0, 0.0, 0, 0
        srv.loads = []
        srv.t0 = t0 = clock()
        while len(recs) < total:
            t = clock() - t0
            while seen < total and at[order[seen]] <= t:
                queue.append(order[seen])
                seen += 1
            if not queue:
                time.sleep(max(0.0, at[order[seen]] - (clock() - t0)))
                continue
            max_queue = max(max_queue, len(queue))
            queued = collections.Counter(pools[i] for i in queue)
            head = pools[queue[0]]
            if head not in srv.resident:
                if srv.inflight is not None and srv.inflight[0] != head:
                    srv.drop()
                if srv.inflight is None:
                    srv.start(head, "oldest")
                ready = pick(queue)
                if not ready or not srv.loading():
                    srv.commit(queued)
                    continue
            else:
                if (
                    srv.inflight is not None
                    and not srv.loading()
                    and any(queued.get(c, 0) == 0 for c in srv.resident)
                ):
                    # The pool read ahead is in; a resident pool has no
                    # waiting request. Swap them now.
                    srv.commit(queued)
                ready = pick(queue)
                if srv.inflight is None:
                    ahead = next(
                        (pools[i] for i in queue if pools[i] not in srv.resident),
                        None,
                    )
                    if ahead is not None:
                        srv.start(ahead, "ahead")
            bp = [pools[i] for i in ready]
            srv.set_batch(bp)
            r = run_batch(model, [ids[i] for i in ready], args.decode, eos, pad)
            end = clock() - t0
            t_first = end - (r["total_s"] - r["ttft_s"])
            busy += r["total_s"]
            for j, i in enumerate(ready):
                toks[i], first[i] = r["tokens"][j], r["first"][j]
                recs.append(
                    {
                        "i": i,
                        "pool": pools[i],
                        "arrival_s": at[i],
                        "queue_s": end - r["total_s"] - at[i],
                        "ttft_s": r["ttft_s"],
                        "latency_s": t_first - at[i],
                        "done_s": end - at[i],
                        "batch": len(sizes),
                    }
                )
            sizes.append(len(ready))
            padded += len(ready) * max(len(ids[i]) for i in ready)
            distinct.append(len(set(bp)))
            took = set(ready)
            queue = [i for i in queue if i not in took]
            srv.touch(set(bp))
        wall = clock() - t0
        if srv.inflight is not None:
            srv.drop()
        peak = torch.cuda.max_memory_allocated()
        made = [x for x in srv.loads if "resident_s" in x]
        info = {
            "resident_pools": srv.K,
            "batch_limit": batch,
            "requests": total,
            "wall_s": wall,
            "busy_s": busy,
            "requests_per_s": total / wall,
            "generated_tokens": sum(len(t) for t in toks.values()),
            "batches": len(sizes),
            "mean_batch": statistics.mean(sizes),
            "mean_distinct_pools_per_batch": statistics.mean(distinct),
            "padded_prompt_tokens": padded,
            "length_ratio": ratio,
            "max_queue": max_queue,
            "pool_changes": len(made),
            "loads_started": len(srv.loads),
            "loads_unused": sum(1 for x in srv.loads if x.get("unused")),
            "experts_read": sum(x["entering"] for x in made),
            "join_wait_s": sum(x["join_wait_s"] for x in made),
            "slot_bytes": srv.store.bytes,
            "peak_allocated": peak,
            "peak_with_slots": peak + srv.store.bytes,
            "summary": quantiles(recs),
        }
        if not quiet:
            s = info["summary"]
            print(
                f"{name(srv.K, ratio)} {tag}: {info['requests_per_s']:.2f} req/s, "
                f"first token median {s['latency_ms_median']:.0f} ms p99 "
                f"{s['latency_ms_p99']:.0f} ms, mean batch {info['mean_batch']:.2f}, "
                f"pool changes {len(made)}, slots plus peak "
                f"{info['peak_with_slots'] / 1e9:.2f} GB",
                flush=True,
            )
        info["rows"] = sorted(recs, key=lambda r: r["i"])
        info["loads"] = srv.loads
        return toks, first, info

    def name(K, ratio):
        return f"K={K}" if ratio is None else f"K={K}-length-{ratio:g}"

    def agree(ref, got):
        same = first_same = 0
        for i in everything:
            same += ref[i] == got[i]
            first_same += ref[i][0] == got[i][0]
        return {"requests": n, "same_tokens": same, "same_first_token": first_same}

    def arrivals_at(rho, rate):
        rng = random.Random(args.arrival_seed + int(rho * 1000))
        out, t = [], 0.0
        for _ in everything:
            out.append(t)
            t += rng.expovariate(rho * rate)
        return out

    all_k = len(classes)
    # One server per entry: resident pools, and the length bound or None.
    ks = [(all_k, None)] + [(all_k, r) for r in args.match_length]
    ks += [(k, None) for k in args.resident if k < all_k]
    servers, ref_toks, rate1, arr, guard = {}, None, None, {}, None
    for K, ratio in ks:
        key = name(K, ratio)[2:]
        srv = Server(K)
        st = srv.store
        entry = {
            "resident_pools": K,
            "length_ratio": ratio,
            "slots": st.slots(),
            "slot_bytes": st.bytes,
            "host_tier_bytes": st.host_bytes,
            "host_tier_fill_s": st.host_fill_s,
            "host_tier_read": st.host_modes,
            "passes": {},
            "agreement": {},
        }
        servers[key] = entry
        print(
            f"K={key}: slot store {st.bytes / 1e9:.2f} GB, host tier "
            f"{st.host_bytes / 1e9:.2f} GB",
            flush=True,
        )
        w = list(range(len(warm_ids)))
        for b in (1, args.batch):
            serve(srv, "warm", b, w, warm_ids, warm_pool, quiet=True)
        if K == all_k and ratio is None:
            ref_toks, _, info = serve(srv, "ref-b1", 1, everything, ids_of, assign)
            entry["passes"]["ref-b1"] = info
            rate1 = info["requests_per_s"]
            arr = {rho: arrivals_at(rho, rate1) for rho in args.loads}
            res["load_unit_requests_per_s"] = rate1
        if K == 1:
            # The pool server's computation: one pool, no mask, grouped
            # by pool so the pass changes pool once per pool.
            order = [i for c in classes for i in everything if assign[i] == c]
            t, _, info = serve(srv, "ref-b1", 1, order, ids_of, assign)
            entry["passes"]["ref-b1"] = info
            guard = agree(t, ref_toks)
            res["masked_union_vs_one_pool"] = guard
            print(
                f"masked union against one pool, batch 1: same tokens "
                f"{guard['same_tokens']}/{n}, same first token "
                f"{guard['same_first_token']}/{n}",
                flush=True,
            )
        t, _, info = serve(
            srv, "sat", args.batch, everything, ids_of, assign, ratio=ratio
        )
        entry["passes"]["sat"] = info
        entry["agreement"]["sat"] = agree(ref_toks, t)
        for rho in args.loads:
            tag = f"load-{rho:g}"
            t, _, info = serve(
                srv, tag, args.batch, everything, ids_of, assign, arr[rho], ratio=ratio
            )
            info["arrival_rate_per_s"] = rho * rate1
            entry["passes"][tag] = info
            entry["agreement"][tag] = agree(ref_toks, t)
            write_json(out_path, dict(res, servers=servers))
        srv.close()
        del srv, st
        gc.collect()
        torch.cuda.empty_cache()

    base = servers[str(all_k)]
    sat = base["passes"]["sat"]["requests_per_s"]
    res["union_saturated_batch_requests_per_s"] = sat
    table = []
    for K, ratio in ks:
        key = name(K, ratio)[2:]
        e = servers[key]
        for rho in args.loads:
            tag = f"load-{rho:g}"
            p, b = e["passes"][tag], base["passes"][tag]
            s, bs = p["summary"], b["summary"]
            row = {
                "resident_pools": K,
                "length_ratio": ratio,
                "load": rho,
                "arrival_rate_per_s": rho * rate1,
                "share_of_union_saturated_rate": rho * rate1 / sat,
                "slot_bytes": e["slot_bytes"],
                "peak_with_slots": p["peak_with_slots"],
                "latency_ms_median": s["latency_ms_median"],
                "latency_ms_p99": s["latency_ms_p99"],
                "median_ratio": s["latency_ms_median"] / bs["latency_ms_median"],
                "p99_ratio": s["latency_ms_p99"] / bs["latency_ms_p99"],
                "mean_batch": p["mean_batch"],
                "pool_changes": p["pool_changes"],
                "padded_prompt_tokens": p["padded_prompt_tokens"],
                "same_first_token": e["agreement"][tag]["same_first_token"],
            }
            table.append(row)
            print(
                f"K={key} load {rho:g}: slots {row['slot_bytes'] / 1e9:.2f} GB, "
                f"median {row['latency_ms_median']:.0f} ms "
                f"({row['median_ratio']:.2f}x), p99 "
                f"{row['latency_ms_p99']:.0f} ms ({row['p99_ratio']:.2f}x), "
                f"batch {row['mean_batch']:.2f}, pool changes "
                f"{row['pool_changes']}",
                flush=True,
            )
    res.update(servers=servers, comparison=table)
    write_json(out_path, res)
    print(f"wrote {out_path}")
    if guard is not None:
        # The masked passes must reproduce the one-pool server closely;
        # near ties may flip, a wrong mask would not agree at all.
        assert guard["same_first_token"] >= n - max(2, 0.03 * n), guard


if __name__ == "__main__":
    main()
