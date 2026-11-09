# SPDX-License-Identifier: MIT
"""How far a trained arm's weights moved from where they started.

For every parameter group (a parameter name without its reader-layer
index) this reports the size of the starting weights, the size of the
checkpoint's weights, and the size of their difference, with the
difference over the starting size where the start is not zero. The
starting state is the ``<arm>_u0.pt`` file written by
``train.py train --init-only`` with the run's own seed.

With ``--stats`` it also checks that starting state against the run's
first recorded update: a group's size after the first update cannot
differ from its starting size by more than that update's recorded
change. This is a consistency check, not proof that the two states are
the same.

usage: python -m research.kv_compactor.weights --init compactor_u0.pt
           --checkpoint u500=compactor_u500.pt [--checkpoint ...]
           [--stats train_stats_compactor.jsonl.gz] --out weights.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import torch

from .train import group_of


def group_norms(state, other=None):
    """Per-group norm of ``state`` (minus ``other`` when given)."""
    sq = {}
    for name, p in state.items():
        if not p.is_floating_point():
            continue
        x = p.double() if other is None else p.double() - other[name].double()
        g = group_of(name)
        sq[g] = sq.get(g, 0.0) + float(x.pow(2).sum())
    return {g: math.sqrt(v) for g, v in sq.items()}


def movement(init, state):
    start, end, diff = group_norms(init), group_norms(state), group_norms(state, init)
    out = {}
    for g in sorted(start):
        out[g] = {
            "start": start[g],
            "checkpoint": end[g],
            "difference": diff[g],
            "difference_over_start": diff[g] / start[g] if start[g] > 0 else None,
        }
    return out


def first_update_check(init, stats_path):
    """Whether the starting sizes agree with the first recorded update."""
    opener = gzip.open if str(stats_path).endswith(".gz") else open
    with opener(stats_path, "rt") as f:
        first = json.loads(f.readline())
    if first["update"] != 0:
        raise ValueError("the statistics file does not start at update 0")
    start = group_norms(init)
    out = {}
    for g, after in first["param"].items():
        gap, change = abs(after - start[g]), first["change"][g]
        out[g] = {
            "start": start[g],
            "after_first_update": after,
            "recorded_change": change,
            "gap": gap,
            "consistent": gap <= change + 1e-6 * max(1.0, after),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--checkpoint", action="append", default=[], help="name=path")
    ap.add_argument("--stats", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    init = torch.load(args.init, map_location="cpu")
    result = {"arm": init["arm"], "init_version": init.get("init_version")}
    if args.stats:
        check = first_update_check(init["state"], args.stats)
        result["first_update_check"] = check
        result["first_update_consistent"] = all(c["consistent"] for c in check.values())
    result["checkpoints"] = {}
    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        state = torch.load(path, map_location="cpu")
        if state["arm"] != init["arm"]:
            raise ValueError(f"{name}: a different arm than the starting state")
        result["checkpoints"][name] = {
            "update": state.get("update"),
            "groups": movement(init["state"], state["state"]),
        }
    Path(args.out).write_text(json.dumps(result, indent=1))
    for name, c in result["checkpoints"].items():
        for g, m in c["groups"].items():
            ratio = m["difference_over_start"]
            shown = "start is zero" if ratio is None else f"{ratio:.4g} of start"
            print(f"{name} {g}: moved {m['difference']:.4g} ({shown})")


if __name__ == "__main__":
    main()
