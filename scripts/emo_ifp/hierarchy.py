#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plan two-worker EMO placement from R32 pools and a batched_union trace.

The only allocation objective is the larger of the two packed routed
weight sets. Traffic is descriptive. A label match is not an answer score.
Use hierarchy_worker.py for a local, ordered replay of either assignment.
"""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

LAYERS, ROUTED, SHARED, WIDTH = 16, 127, 127, 32
EXPERT_BYTES = 3 * 2048 * 1024 * 2
FORMAT = "emo-r32-placement-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def ranked_pool(obj):
    """Original routed IDs in training calibration order, never numeric ID order."""
    layers = obj["layers"]
    require(set(layers) == {str(i) for i in range(LAYERS)}, "expected 16 layers")
    out = []
    for i in range(LAYERS):
        row = layers[str(i)]
        ids = row["routed"]
        probs = row["avg_probs"]
        require(
            row["shared"] == [SHARED]
            and len(ids) == len(set(ids)) == WIDTH
            and all(type(x) is int and 0 <= x < ROUTED for x in ids),
            f"invalid R32 or shared ID at layer {i}",
        )
        require(
            len(probs) in (ROUTED, ROUTED + 1)
            and all(math.isfinite(p) and p >= 0 for p in probs),
            f"bad calibration at layer {i}",
        )
        out.append(sorted(ids, key=lambda e: (-probs[e], e)))
    return out


def union(pools, names):
    require(names and set(names) <= pools.keys(), "empty or unknown pool group")
    return [
        sorted(set().union(*(pools[name][i] for name in names))) for i in range(LAYERS)
    ]


def partition(pools, rows, left):
    left = set(left)
    require(left and left < pools.keys(), "need two nonempty groups of known pools")
    allocation = {}
    for side, group in [("a", left), ("b", pools.keys() - left)]:
        layers = union(pools, group)
        routed = sum(map(len, layers))
        assigned = [r for r in rows if r["pool"] in group]
        allocation[side] = dict(
            pools=sorted(group),
            routed=routed,
            weight_bytes=routed * EXPERT_BYTES,
            max_per_layer=max(map(len, layers)),
            requests=len(assigned),
            prompt_tokens=sum(r["prompt_tokens"] for r in assigned),
        )
    return dict(
        workers=allocation,
        max_routed=max(w["routed"] for w in allocation.values()),
        total_routed=sum(w["routed"] for w in allocation.values()),
        worker_matches=sum((r["domain"] in left) == (r["pool"] in left) for r in rows),
    )


def plan(pools, trace, group_a=None, assignment="selector"):
    require(2 <= len(pools) <= 12, "enumerate 2 to 12 pools")
    require(assignment in ("oracle", "selector"), "unknown assignment")
    require(trace["args"]["assign"] == "selector", "expected original selector trace")
    sizes = list(map(len, union(pools, pools)))
    require(
        sizes == trace["union_routed_per_layer"]
        and sum(sizes) == trace["union_routed"]
        and sum(sizes) * EXPERT_BYTES == trace["union_weight_bytes"]
        and trace["full_weight_bytes"] == LAYERS * ROUTED * EXPERT_BYTES,
        "pool union or BF16 geometry disagrees with trace",
    )
    rows, keys = [], set()
    for i, r in enumerate(trace["rows"]):
        key = (r["domain"], r["id"])
        require(
            r["i"] == i
            and key not in keys
            and r["domain"] in pools
            and r["pool"] in pools
            and type(r["prompt_tokens"]) is int
            and r["prompt_tokens"] > 0,
            f"bad trace row {i}",
        )
        keys.add(key)
        row = {k: r[k] for k in ("i", "domain", "id", "pool", "prompt_tokens")}
        if assignment == "oracle":
            row["pool"] = r["domain"]
        rows.append(row)
    require(
        rows
        and len(rows) == trace["requests"]
        and sum(r["prompt_tokens"] for r in rows) == trace["prompt_tokens"],
        "incomplete trace",
    )
    names = sorted(pools)
    # Anchor one pool to remove the mirrored partition.
    splits = [
        partition(pools, rows, [names[0], *other])
        for n in range(len(names) - 1)
        for other in itertools.combinations(names[1:], n)
    ]
    splits.sort(
        key=lambda s: (s["max_routed"], s["total_routed"], s["workers"]["a"]["pools"])
    )
    chosen = partition(pools, rows, group_a) if group_a is not None else splits[0]
    for r in rows:
        r["worker"] = "a" if r["pool"] in chosen["workers"]["a"]["pools"] else "b"
    return dict(
        format=FORMAT,
        assignment=assignment,
        pools=pools,
        chosen=chosen,
        splits=splits,
        union_bytes=trace["union_weight_bytes"],
        pool_matches=sum(r["pool"] == r["domain"] for r in rows),
        rows=rows,
    )


def read_plan(path):
    result = json.loads(Path(path).read_text())
    expected = result.pop("digest")
    require(
        result["format"] == FORMAT and expected == digest(result), "invalid plan digest"
    )
    return result, expected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--pool", nargs=2, action="append", required=True, metavar=("NAME", "FILE")
    )
    ap.add_argument("--group-a", nargs="+", help="override the automatic split")
    ap.add_argument("--assignment", choices=["selector", "oracle"], default="selector")
    args = ap.parse_args()
    pools, sources = {}, {}
    for name, path in args.pool:
        require(name not in pools, f"duplicate pool {name}")
        buf = Path(path).read_bytes()
        sources[name] = hashlib.sha256(buf).hexdigest()
        pools[name] = ranked_pool(json.loads(buf))
    buf = args.trace.read_bytes()
    result = plan(pools, json.loads(buf), args.group_a, args.assignment)
    result.update(trace_sha256=hashlib.sha256(buf).hexdigest(), pool_sha256=sources)
    result["digest"] = digest(result)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        json.dumps(
            dict(
                splits=len(result["splits"]),
                chosen=result["chosen"],
                requests=len(result["rows"]),
                pool_matches=result["pool_matches"],
                union_bytes=result["union_bytes"],
                digest=result["digest"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
