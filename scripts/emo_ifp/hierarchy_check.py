#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check split vs mirrored reports. Compare each worker on the same device."""

import argparse
import json
from pathlib import Path

from hierarchy import read_plan, require


def check(plan, fingerprint, reports, limit=None):
    seen = set()
    by_layout = {"split": {}, "mirror": {}}
    identity = {}
    per_worker = {}
    for report in reports:
        layout, side = report["layout"], report["worker"]
        require(
            layout in by_layout and side in ("a", "b") and (layout, side) not in seen,
            "duplicate or unknown report",
        )
        seen.add((layout, side))
        require(report["plan"] == fingerprint, "plan changed")
        for key in ("model_revision", "mode", "batch", "decode"):
            require(
                identity.setdefault(key, report[key]) == report[key],
                f"mismatched {key}",
            )
        runtime = report["runtime"]
        environment = (
            report["configs_sha256"],
            runtime["device_name"],
            runtime["torch"],
            runtime["code_rev"],
            runtime["hip"],
            runtime["cuda"],
        )
        require(
            per_worker.setdefault(side, environment) == environment,
            "worker environment changed",
        )
        target = (
            plan["union_bytes"]
            if layout == "mirror"
            else plan["chosen"]["workers"][side]["weight_bytes"]
        )
        require(report["routed_bytes"] == target, "unexpected resident weight size")
        indices = [r["i"] for r in plan["rows"] if r["worker"] == side][:limit]
        require(
            indices and [r["i"] for r in report["rows"]] == indices,
            "missing, duplicated, reordered or misplaced request",
        )
        for row in report["rows"]:
            require(
                0 < len(row["tokens"]) <= report["decode"], "invalid response length"
            )
            by_layout[layout][row["i"]] = row
    require(len(seen) == 4, "need split and mirror for both workers")
    differences = {key: [] for key in ("prompt", "mask", "tokens")}
    for i, row in by_layout["split"].items():
        for key in differences:
            if row[key] != by_layout["mirror"][i][key]:
                differences[key].append(i)
    return dict(verified_rows=len(by_layout["split"]), mismatches=differences)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan")
    ap.add_argument("reports", nargs=4, type=Path)
    ap.add_argument(
        "--limit", type=int, help="same per-worker smoke limit used by replay"
    )
    args = ap.parse_args()
    require(args.limit is None or args.limit > 0, "limit must be positive")
    plan, fingerprint = read_plan(args.plan)
    result = check(
        plan, fingerprint, [json.loads(p.read_text()) for p in args.reports], args.limit
    )
    print(json.dumps(result, indent=2))
    if any(result["mismatches"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
