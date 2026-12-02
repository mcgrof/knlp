#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Batched serving with the union of the expert pools resident.

The pool server (mixed_stream.py) runs one request at a time, so one
expert pool is enough on the GPU. A server that batches requests from a
mixed stream puts several pools in one batch. This script measures the
simplest answer to that: keep the union of the pools resident, and give
each request in the batch a mask over the union, so its router chooses
only among the experts of its own pool.

With five pools of 32 routed experts per layer the union is 1,160 of
the 2,032 routed experts of the model. The script loads the full model
once, copies its expert weights to pinned host memory, and then builds
on the GPU what each pass needs:

  full-b1, full-b8     the full model, one request and a batch at a time
  pool-b1              one pool resident, one request at a time: the
                       reference, the pool server's computation
  union-b1             the union resident, masked, one request at a time
  union-b8             the union resident, masked, mixed batches
  union-score          the multiple-choice answer check, masked, batched

Every pass decodes greedily for --decode tokens. Batches are padded on
the left and each request keeps its own positions, so a request's
position embeddings do not depend on the batch. The masked passes are
compared with pool-b1 request by request: the generated tokens, the
first token, and the first-token logits. Bitwise equality is not
expected: the masked router computes its softmax over the same experts
but the matrix kernels see other shapes. The answer check scores every
item as score_screen.py does and compares it with the stored quality
matrix under the same pool assignment.

Each request's pool is the selector's pick from its question (the
logistic regression on the mean input embedding, no debounce: with the
union resident a pool change costs nothing), or the domain's own pool
with --assign oracle.

Example:
  batched_union.py MODEL_DIR selector-features.pt pool-matrix.json OUT \\
      --configs tuned-configs.json \\
      --pool arc pool-arc.json --pool health pool-health.json ... \\
      --domain arc arc/screen.json --domain health health/test.json ...
"""

import argparse
import gc
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    load_model,
    make_stream,
    mem_snapshot,
    runtime_identity,
    write_json,
)
from selector_eval import LogReg  # noqa: E402

KEY = "correct_per_char"


@torch.no_grad()
def run_batch(model, rows, decode, eos, pad):
    """Greedy decode of a left-padded batch of token lists."""
    B, L = len(rows), max(len(r) for r in rows)
    ids = torch.full((B, L), pad, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    pos = torch.zeros((B, L), dtype=torch.long)
    for i, r in enumerate(rows):
        n = len(r)
        ids[i, L - n :] = torch.tensor(r)
        att[i, L - n :] = 1
        pos[i, L - n :] = torch.arange(n)
    ids, att, pos = ids.cuda(), att.cuda(), pos.cuda()
    lens = torch.tensor([len(r) for r in rows], device="cuda")
    one = torch.ones((B, 1), dtype=torch.long, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(
        input_ids=ids,
        attention_mask=att,
        position_ids=pos,
        use_cache=True,
        logits_to_keep=1,
    )
    first = out.logits[:, -1].float()
    assert bool(torch.isfinite(first).all()), "non-finite logits in a padded batch"
    nxt = first.argmax(-1)
    torch.cuda.synchronize()
    t_first = time.perf_counter()
    toks = [nxt]
    done = nxt == eos
    past = out.past_key_values
    for s in range(1, decode):
        if bool(done.all()):
            break
        att = torch.cat([att, one], 1)
        o = model(
            input_ids=nxt[:, None],
            attention_mask=att,
            position_ids=(lens + s - 1)[:, None],
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        past = o.past_key_values
        nxt = o.logits[:, -1].argmax(-1)
        toks.append(nxt)
        done |= nxt == eos
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    cols = torch.stack(toks, 1).tolist()
    seqs = []
    for row in cols:
        if eos in row:
            row = row[: row.index(eos) + 1]
        seqs.append(row)
    return {
        "tokens": seqs,
        "first": first.cpu(),
        "ttft_s": t_first - t0,
        "total_s": t_end - t0,
        "padded_tokens": B * L,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("features")
    ap.add_argument("matrix")
    ap.add_argument("out_dir")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--pool", nargs=2, action="append", required=True)
    ap.add_argument("--domain", nargs=2, action="append", required=True)
    ap.add_argument("--n-train", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument(
        "--run-length",
        type=int,
        default=1,
        help="mean run of one domain in the stream; 1 mixes every batch",
    )
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--assign", choices=["selector", "oracle"], default="selector")
    ap.add_argument("--limit", type=int, help="first N requests (smoke)")
    ap.add_argument("--score-items", type=int, default=8)
    ap.add_argument(
        "--score-tokens",
        type=int,
        default=20000,
        help="padded tokens per scoring batch at most",
    )
    ap.add_argument(
        "--lams", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    )
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "batched-union.json")

    from fused_moe import ConfigTable, install_fused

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
    with open(args.matrix) as f:
        M = json.load(f)["models"]
    rows_of = {
        m: {d: {r["id"]: r for r in M[m][d]["rows"]} for d in domains} for m in M
    }

    # The pool of each request.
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

    res = {
        "runtime": runtime_identity(),
        "args": vars(args),
        "selector": sel_info,
        "classes": classes,
        "domains": domains,
        "requests": n,
    }

    model, tok = load_model(args.model_dir)
    eos, pad = tok.eos_token_id, tok.pad_token_id
    layers = model.model.layers
    nl = len(layers)
    res["fused_configs"] = install_fused(model, ConfigTable(args.configs)).source
    n_shared = layers[0].mlp.num_shared
    n_full = layers[0].mlp.num_routed
    # The full expert weights and router rows wait in pinned host memory;
    # every pass builds its resident set from them.
    full_gate = [x.mlp.gate.weight.data.clone() for x in layers]
    host13 = [x.mlp.w13.data.cpu().pin_memory() for x in layers]
    host2 = [x.mlp.w2.data.cpu().pin_memory() for x in layers]
    shared_rows = list(range(n_full, n_full + n_shared))
    for c in classes:
        for li in range(nl):
            assert pjs[c]["layers"][str(li)]["shared"] == shared_rows, (c, li)

    def resident(sel):
        """Make routed experts sel[li] (original indices) resident."""
        for li, layer in enumerate(layers):
            m = layer.mlp
            m.row_mask, m.config_experts = None, None
            if sel is None:
                idx = list(range(n_full))
            else:
                idx = sel[li]
            m.w13.data = torch.empty(0)
            m.w2.data = torch.empty(0)
            if sel is None:
                m.w13.data = host13[li].cuda()
                m.w2.data = host2[li].cuda()
            else:
                m.w13.data = host13[li][idx].cuda()
                m.w2.data = host2[li][idx].cuda()
            m.gate.weight.data = full_gate[li][idx + shared_rows].contiguous()
        gc.collect()
        torch.cuda.empty_cache()
        return sum(x.mlp.w13.nbytes + x.mlp.w2.nbytes for x in layers)

    def set_masks(masks, config_experts):
        for li, layer in enumerate(layers):
            layer.mlp.row_mask = masks[li] if masks else None
            layer.mlp.config_experts = config_experts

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

    def decode_pass(tag, batch, weight_bytes, order, mask_for):
        """One timed pass over the requests in ``order`` (stream indices).

        ``mask_for(pools)`` sets the per-request masks for a batch whose
        requests use ``pools``; None for an unmasked pass.
        """
        for a in range(0, len(warm_ids), batch):
            if mask_for:
                mask_for(warm_pool[a : a + batch])
            run_batch(model, warm_ids[a : a + batch], args.decode, eos, pad)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = mem_snapshot()
        toks, first = [None] * n, [None] * n
        wall = ttft = 0.0
        padded = 0
        distinct = []
        for a in range(0, len(order), batch):
            idx = order[a : a + batch]
            pools = [assign[i] for i in idx]
            if mask_for:
                mask_for(pools)
            r = run_batch(model, [ids_of[i] for i in idx], args.decode, eos, pad)
            wall += r["total_s"]
            ttft += r["ttft_s"]
            padded += r["padded_tokens"]
            distinct.append(len(set(pools)))
            for j, i in enumerate(idx):
                toks[i], first[i] = r["tokens"][j], r["first"][j]
        m = mem_snapshot()
        done = order
        gen = sum(len(toks[i]) for i in done)
        info = {
            "batch": batch,
            "requests": len(done),
            "batches": len(distinct),
            "wall_s": wall,
            "prefill_s": ttft,
            "requests_per_s": len(done) / wall,
            "generated_tokens": gen,
            "generated_tokens_per_s": gen / wall,
            "prompt_tokens": sum(len(ids_of[i]) for i in done),
            "padded_prompt_tokens": padded,
            "mean_distinct_pools_per_batch": statistics.mean(distinct),
            "weight_bytes": weight_bytes,
            "allocated_start": start["allocated"],
            "peak_allocated": m["max_allocated"],
            "peak_reserved": m["max_reserved"],
        }
        print(
            f"{tag}: {info['requests_per_s']:.2f} req/s, "
            f"{info['generated_tokens_per_s']:.1f} tok/s, weights "
            f"{weight_bytes / 1e9:.2f} GB, peak allocated "
            f"{info['peak_allocated'] / 1e9:.2f} GB",
            flush=True,
        )
        return toks, first, info

    def compare(tag, ref, got):
        """Agreement of pass ``got`` with pass ``ref`` per request."""
        rt, rf = ref
        gt, gf = got
        same = first_same = 0
        dmax, flips = [], []
        for i in range(n):
            if rt[i] is None or gt[i] is None:
                continue
            same += rt[i] == gt[i]
            first_same += rt[i][0] == gt[i][0]
            dmax.append(float((rf[i] - gf[i]).abs().max()))
            if rt[i][0] != gt[i][0]:
                top = torch.topk(rf[i], 2).values
                flips.append({"i": i, "ref_margin": float(top[0] - top[1])})
        out = {
            "requests": len(dmax),
            "same_tokens": same,
            "same_first_token": first_same,
            "max_abs_first_logit_diff": max(dmax),
            "median_abs_first_logit_diff": statistics.median(dmax),
            "first_token_flips": flips,
        }
        print(
            f"{tag}: same tokens {same}/{len(dmax)}, same first token "
            f"{first_same}/{len(dmax)}, first-logit difference median "
            f"{out['median_abs_first_logit_diff']:.4f} max "
            f"{out['max_abs_first_logit_diff']:.4f}",
            flush=True,
        )
        return out

    passes, outs = {}, {}
    everything = list(range(n))

    # The full model.
    wb = sum(x.mlp.w13.nbytes + x.mlp.w2.nbytes for x in layers)
    res["full_weight_bytes"] = wb
    for b in (1, args.batch):
        t, f, passes[f"full-b{b}"] = decode_pass(f"full-b{b}", b, wb, everything, None)
        outs[f"full-b{b}"] = (t, f)
    write_json(out_path, dict(res, passes=passes))

    # One pool resident, one request at a time: the reference.
    toks, first = [None] * n, [None] * n
    info = {"parts": {}}
    for c in classes:
        order = [i for i in everything if assign[i] == c]
        if not order:
            continue
        wb = resident([pjs[c]["layers"][str(li)]["routed"] for li in range(nl)])
        t, f, part = decode_pass(f"pool-b1 {c}", 1, wb, order, None)
        for i in order:
            toks[i], first[i] = t[i], f[i]
        info["parts"][c] = part
    parts = info["parts"].values()
    info["requests"] = sum(p["requests"] for p in parts)
    info["wall_s"] = sum(p["wall_s"] for p in parts)
    info["requests_per_s"] = info["requests"] / info["wall_s"]
    info["generated_tokens"] = sum(p["generated_tokens"] for p in parts)
    info["generated_tokens_per_s"] = info["generated_tokens"] / info["wall_s"]
    info["weight_bytes"] = max(p["weight_bytes"] for p in parts)
    info["peak_allocated"] = max(p["peak_allocated"] for p in parts)
    passes["pool-b1"] = info
    outs["pool-b1"] = (toks, first)
    assert all(t is not None for t in toks)
    write_json(out_path, dict(res, passes=passes))

    # The union of the pools resident, each request masked to its pool.
    union = [
        sorted(set().union(*[pjs[c]["layers"][str(li)]["routed"] for c in classes]))
        for li in range(nl)
    ]
    pool_mask = {}
    for c in classes:
        pool_mask[c] = []
        for li in range(nl):
            own = set(pjs[c]["layers"][str(li)]["routed"])
            pool_mask[c].append(
                torch.tensor([e in own for e in union[li]], device="cuda")
            )
    per_pool = len(pjs[classes[0]]["layers"]["0"]["routed"])
    res["union_routed_per_layer"] = [len(u) for u in union]
    res["union_routed"] = sum(len(u) for u in union)
    res["model_routed"] = n_full * nl
    wb = resident(union)
    res["union_weight_bytes"] = wb

    def mask_for(pools):
        set_masks(
            [torch.stack([pool_mask[c][li] for c in pools]) for li in range(nl)],
            per_pool,
        )

    for b in (1, args.batch):
        t, f, passes[f"union-b{b}"] = decode_pass(
            f"union-b{b}", b, wb, everything, mask_for
        )
        outs[f"union-b{b}"] = (t, f)
    write_json(out_path, dict(res, passes=passes))

    agree = {
        "full-b8 vs full-b1": compare(
            "full batch vs full single", outs["full-b1"], outs[f"full-b{args.batch}"]
        ),
        "union-b1 vs pool-b1": compare(
            "union single vs pool single", outs["pool-b1"], outs["union-b1"]
        ),
        "union-b8 vs pool-b1": compare(
            "union batch vs pool single", outs["pool-b1"], outs[f"union-b{args.batch}"]
        ),
        "union-b8 vs union-b1": compare(
            "union batch vs union single",
            outs["union-b1"],
            outs[f"union-b{args.batch}"],
        ),
    }

    # The answer check, with the union resident and masked batches.
    @torch.no_grad()
    def score_group(group):
        seqs, masks, meta = [], [], []
        for i in group:
            d, k = stream[i]
            it = items[d][k]
            ctx = ids_of[i]
            for ch in it["choices"]:
                c = tok(ch, add_special_tokens=False)["input_ids"]
                meta.append((i, len(ctx), c, len(ch)))
                seqs.append(ctx + c)
                masks.append(assign[i])
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, : len(s)] = torch.tensor(s)
            att[r, : len(s)] = 1
        mask_for(masks)
        hid = model.model(
            input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False
        )[0]
        got = {}
        for r, (i, nctx, c, nchar) in enumerate(meta):
            h = hid[r, nctx - 1 : nctx - 1 + len(c)]
            logp = F.log_softmax(model.lm_head(h).float(), dim=-1)
            lp = logp[torch.arange(len(c)), torch.tensor(c, device="cuda")]
            got.setdefault(i, []).append((float(lp.sum()), nchar))
        return got

    groups, cur, rows, longest = [], [], 0, 0
    for i in everything:
        d, k = stream[i]
        nch = len(items[d][k]["choices"])
        ln = len(ids_of[i]) + max(
            len(tok(c, add_special_tokens=False)["input_ids"])
            for c in items[d][k]["choices"]
        )
        big = (rows + nch) * max(longest, ln) > args.score_tokens
        if cur and (len(cur) >= args.score_items or big):
            groups.append(cur)
            cur, rows, longest = [], 0, 0
        cur.append(i)
        rows += nch
        longest = max(longest, ln)
    if cur:
        groups.append(cur)
    scored = {}
    t0 = time.perf_counter()
    for g in groups:
        scored.update(score_group(g))
    torch.cuda.synchronize()
    score_s = time.perf_counter() - t0
    quality = {}
    worst = 0.0
    for d in domains:
        q = {"n": 0, "union_correct": 0, "matrix_correct": 0, "full_correct": 0}
        q["answer_differs"] = q["choice_differs"] = 0
        for i in everything:
            if stream[i][0] != d:
                continue
            it = items[d][stream[i][1]]
            ref = rows_of[assign[i]][d][it["id"]]
            sc = scored[i]
            pred = max(range(len(sc)), key=lambda j: sc[j][0] / sc[j][1])
            for j, ch in enumerate(ref["choices"]):
                worst = max(worst, abs(ch["sum_logprob"] - sc[j][0]))
            q["n"] += 1
            q["union_correct"] += pred == it["gold"]
            q["matrix_correct"] += bool(ref[KEY])
            q["full_correct"] += bool(rows_of["full"][d][it["id"]][KEY])
            q["answer_differs"] += (pred == it["gold"]) != bool(ref[KEY])
            q["choice_differs"] += pred != ref["pred_per_char"]
        quality[d] = q
    total = {
        k: sum(q[k] for q in quality.values()) for k in next(iter(quality.values()))
    }
    total["max_abs_sum_logprob_diff"] = worst
    total["batches"] = len(groups)
    total["wall_s"] = score_s
    print(
        f"answers: union masked {total['union_correct']}/{total['n']}, matrix "
        f"{total['matrix_correct']}, full model {total['full_correct']}, "
        f"answers that differ {total['answer_differs']}, largest log "
        f"probability difference {worst:.4f}",
        flush=True,
    )

    rows = []
    for i, (d, k) in enumerate(stream):
        row = {"i": i, "domain": d, "id": items[d][k]["id"], "pool": assign[i]}
        row["prompt_tokens"] = len(ids_of[i])
        for tag, (t, _) in outs.items():
            row[tag] = t[i]
        rows.append(row)
    res.update(
        passes=passes,
        agreement=agree,
        quality={"domains": quality, "total": total},
        rows=rows,
        pool_share={c: assign.count(c) / n for c in classes},
    )
    write_json(out_path, res)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
