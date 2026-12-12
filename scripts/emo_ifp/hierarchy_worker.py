#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay one side of a plan on a single GPU. No cross-host clocks or RPC.

Load on CPU and trim before GPU transfer. Mirror holds both groups but
uses exactly the same requests and candidate universe as split. The
one-pass prompt arm ranks only group-local IDs during full prefill.
See HIERARCHY.md for semantics and limits.
"""

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

from hierarchy import (
    EXPERT_BYTES,
    LAYERS,
    ROUTED,
    SHARED,
    WIDTH,
    digest,
    read_plan,
    require,
    union,
)


def prompt_mask(gate, hidden, lengths, eligible, anchors, width=WIDTH):
    """Pick prompt experts from left-padded rows, ordered by original ID on ties."""
    import torch

    b, length, _ = hidden.shape
    require(
        b == len(lengths) and length == max(lengths) and min(lengths) > 0,
        "expected a single complete prefill",
    )
    # Exclude the shared gate row. The always-active expert runs separately.
    logits = gate(hidden.reshape(b * length, -1))[:, :-1].float()
    local = eligible.nonzero(as_tuple=True)[0]
    p = logits.index_select(-1, local).softmax(dim=-1).view(b, length, -1)
    valid = torch.arange(length, device=p.device)[None, :] >= (
        length - torch.tensor(lengths, device=p.device)[:, None]
    )
    score = p.masked_fill(~valid[:, :, None], 0).sum(dim=1)
    score = score.masked_fill(anchors[:, local], -torch.inf)
    # Sorting avoids platform-dependent top-k choices on ties.
    k = width - 24
    picks = score.argsort(dim=1, descending=True, stable=True)[:, :k]
    return anchors.clone().scatter_(1, local[picks], True)


@contextmanager
def masks_for(layers, physical, logical, pools, names, lengths, mode):
    """Install one batch, including its prefill, then clear all hooks and masks."""
    import torch

    require(mode in ("fixed", "prompt") and len(names) == len(lengths) > 0, "bad batch")
    handles = []
    installed = []

    def prepare(layer, li):
        block = layer.mlp
        require(block.row_mask is None and block.config_experts is None, "busy worker")
        require(
            physical[li] == sorted(set(physical[li]))
            and set(logical[li]) <= set(physical[li])
            and len(logical[li]) >= WIDTH,
            "invalid resident set",
        )
        index = {e: i for i, e in enumerate(physical[li])}
        allowed = set(logical[li])
        ids = [pools[n][li] for n in names]
        require(
            all(
                len(set(row)) == len(row) == WIDTH and set(row) <= allowed
                for row in ids
            ),
            "request does not fit the worker",
        )
        device = block.gate.weight.device
        require(block.gate.weight.shape[0] == len(index) + 1, "gate layout mismatch")
        eligible = torch.tensor([e in allowed for e in physical[li]], device=device)
        count = WIDTH if mode == "fixed" else 24
        cols = torch.tensor(
            [[index[e] for e in row[:count]] for row in ids], device=device
        )
        base = torch.zeros((len(ids), len(index)), device=device, dtype=torch.bool)
        base.scatter_(1, cols, True)
        installed.append(block)
        block.config_experts = WIDTH
        if mode == "fixed":
            block.row_mask = base
        else:

            def select_once(module, args):
                if module.row_mask is None:
                    module.row_mask = prompt_mask(
                        module.gate, args[0], lengths, eligible, base
                    )

            handles.append(block.register_forward_pre_hook(select_once))

    try:
        for li, layer in enumerate(layers):
            prepare(layer, li)
        yield
    finally:
        for h in handles:
            h.remove()
        for block in installed:
            block.row_mask = block.config_experts = None


def original_masks(layers, physical):
    """Export selected logical IDs, independent of local slot numbering."""
    result = []
    for li, layer in enumerate(layers):
        rows = layer.mlp.row_mask.tolist()
        for j, row in enumerate(rows):
            chosen = [e for e, enabled in zip(physical[li], row) if enabled]
            require(len(chosen) == WIDTH, "wrong candidate count")
            if li == 0:
                result.append([])
            result[j].append(chosen)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan")
    ap.add_argument("model_dir")
    ap.add_argument("out", type=Path)
    ap.add_argument("--configs", required=True)
    ap.add_argument(
        "--model-revision",
        required=True,
        help="pinned checkpoint and tokenizer identity",
    )
    ap.add_argument(
        "--domain", nargs=2, action="append", required=True, metavar=("NAME", "FILE")
    )
    ap.add_argument("--worker", choices=["a", "b"], required=True)
    ap.add_argument("--layout", choices=["split", "mirror"], required=True)
    ap.add_argument("--mode", choices=["fixed", "prompt"], default="fixed")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    require(
        not args.out.exists()
        and args.batch > 0
        and args.decode > 0
        and (args.limit is None or args.limit > 0),
        "use positive sizes and a new output",
    )
    plan, plan_hash = read_plan(args.plan)
    pools = plan["pools"]
    group = plan["chosen"]["workers"][args.worker]["pools"]
    logical = union(pools, group)
    physical = logical if args.layout == "split" else union(pools, pools)
    selected = [r for r in plan["rows"] if r["worker"] == args.worker][: args.limit]
    require(selected, "worker has no requests")
    texts = {}
    for name, path in args.domain:
        for item in json.loads(Path(path).read_text())["items"]:
            key = (name, item["id"])
            require(key not in texts, "duplicate item")
            texts[key] = item["context"]
    for r in selected:
        require(
            r["pool"] in group and (r["domain"], r["id"]) in texts,
            "missing prompt or misplaced request",
        )

    import torch
    from batched_union import run_batch
    from common import load_model, prune_layer_inplace, runtime_identity, file_sha256
    from fused_moe import install_fused, ConfigTable

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model, tok = load_model(args.model_dir, device="cpu")
    layers = model.model.layers
    require(len(layers) == LAYERS, "unexpected layer count")
    for li, layer in enumerate(layers):
        m = layer.mlp
        require(
            (m.num_experts, m.num_shared_experts, m.top_k) == (ROUTED + 1, 1, 8),
            "unexpected routing geometry",
        )
        prune_layer_inplace(m, physical[li] + [SHARED], 1)
    install_fused(model, ConfigTable(args.configs))
    model.eval().cuda()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    actual = sum(l.mlp.w13.nbytes + l.mlp.w2.nbytes for l in layers)
    require(actual == sum(map(len, physical)) * EXPERT_BYTES, "resident byte mismatch")
    startup_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    report = dict(
        plan=plan_hash,
        worker=args.worker,
        layout=args.layout,
        mode=args.mode,
        model_revision=args.model_revision,
        configs_sha256=file_sha256(args.configs),
        batch=args.batch,
        decode=args.decode,
        runtime=runtime_identity(),
        load_s=load_s,
        routed_bytes=actual,
        startup_peak_bytes=startup_peak,
        batches=[],
        rows=[],
    )
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with torch.no_grad():
        for offset in range(0, len(selected), args.batch):
            group_rows = selected[offset : offset + args.batch]
            ids = [
                tok(texts[r["domain"], r["id"]], add_special_tokens=False)["input_ids"]
                for r in group_rows
            ]
            lengths = list(map(len, ids))
            require(
                lengths == [r["prompt_tokens"] for r in group_rows],
                "token count mismatch",
            )
            start = time.perf_counter()
            with masks_for(
                layers,
                physical,
                logical,
                pools,
                [r["pool"] for r in group_rows],
                lengths,
                args.mode,
            ):
                result = run_batch(model, ids, args.decode, tok.eos_token_id, pad)
                elapsed = time.perf_counter() - start
                masks = original_masks(layers, physical)
            report["batches"].append(
                dict(
                    first_i=group_rows[0]["i"],
                    wall_s=elapsed,
                    **{k: result[k] for k in ("ttft_s", "total_s", "padded_tokens")}
                )
            )
            for j, row in enumerate(group_rows):
                report["rows"].append(
                    dict(
                        i=row["i"],
                        prompt=digest(ids[j]),
                        mask=digest(masks[j]),
                        tokens=result["tokens"][j],
                    )
                )
    report.update(
        peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
