# SPDX-License-Identifier: MIT
"""Reduce matched RT-J prediction rows to errors and paired intervals."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("windows", type=Path)
    parser.add_argument("--seed", type=int, default=82026)
    args = parser.parse_args()
    report = json.loads((args.run / "results.json").read_text())
    if not report["complete"]:
        raise RuntimeError("the experiment must finish before reduction")
    windows = json.loads(args.windows.read_text())
    calibration = windows.get("calibration_nodes", windows["windows"][0]["train_nodes"])
    median = float(
        np.median([windows["node_records"][str(i)]["label"] for i in calibration])
    )
    predictions = defaultdict(dict)
    rows = args.run / "predictions.jsonl"
    for row in map(json.loads, rows.read_text().splitlines()):
        key = (row["window"], row["arm"], row["phase"], row["holdout"])
        node = row["node"]
        if node in predictions[key]:
            raise RuntimeError(f"duplicate prediction for {key} node {node}")
        predictions[key][node] = row
    comparisons = []
    rng = np.random.default_rng(args.seed)

    def measure(window, holdout, treatment, baseline):
        actual = predictions[(window, *treatment, holdout)]
        ref = (
            predictions[(window, *baseline, holdout)]
            if baseline[0] != "constant"
            else {
                node: {"prediction": median, "label": row["label"]}
                for node, row in actual.items()
            }
        )
        if not actual or actual.keys() != ref.keys():
            raise RuntimeError(
                f"unmatched predictions for {window} {holdout}: {treatment} {baseline}"
            )
        nodes = sorted(actual)
        labels = np.array([actual[node]["label"] for node in nodes])
        if not np.array_equal(labels, [ref[node]["label"] for node in nodes]):
            raise RuntimeError(f"labels disagree for {window} {holdout}")
        pred = np.array([actual[node]["prediction"] for node in nodes])
        ref_pred = np.array([ref[node]["prediction"] for node in nodes])
        error = np.abs(pred - labels)
        ref_error = np.abs(ref_pred - labels)
        paired = error - ref_error
        indices = rng.integers(0, len(nodes), size=(4_000, len(nodes)))
        interval = np.quantile(paired[indices].mean(axis=1), [0.025, 0.975])
        comparisons.append(
            {
                "window": window,
                "holdout": holdout,
                "treatment": "/".join(treatment),
                "baseline": "/".join(baseline),
                "rows": len(nodes),
                "mae": float(error.mean()),
                "baseline_mae": float(ref_error.mean()),
                "mae_delta": float(paired.mean()),
                "paired_95_interval": interval.tolist(),
            }
        )

    for window in (w["id"] for w in windows["windows"]):
        for arm in ("new-only", "bounded-replay"):
            for holdout in ("later", "retained"):
                measure(window, holdout, (arm, "after"), (arm, "before"))
                frozen = "frozen-rolling" if holdout == "later" else "frozen-static"
                measure(window, holdout, (arm, "after"), (frozen, "frozen"))
                measure(
                    window, holdout, (arm, "after"), ("constant", "train-prefix-median")
                )
        measure(
            window, "later", ("frozen-rolling", "frozen"), ("frozen-static", "frozen")
        )
        measure(
            window,
            "later",
            ("frozen-rolling", "frozen"),
            ("constant", "train-prefix-median"),
        )
        for holdout in ("later", "retained"):
            measure(window, holdout, ("bounded-replay", "after"), ("new-only", "after"))

    print(
        json.dumps(
            {
                "prefix_median": median,
                "interval": "Paired row bootstrap, 4000 resamples independently per comparison",
                "bootstrap_seed": args.seed,
                "comparisons": comparisons,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
