# SPDX-License-Identifier: MIT
"""Family-clustered bootstrap intervals for evaluation results.

Reads the rows written by ``train.py evaluate`` and reports, for each
condition, answer accuracy, paired accuracy (both versions of a
question right) and the same by question kind, each with a percentile
interval from resampling whole families with replacement. A comparison
of two conditions reports the differences on the same resampled
families and how many pairs each condition alone gets right.

A statistic on a resample is the resampled count of right items over
the resampled count of items. One table of resampled family indices
serves every statistic, so differences are paired.

usage: python -m research.kv_compactor.boot --eval new=eval.json
           [--eval old=controls.json] --compare new:a,new:b
           --out intervals.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RESAMPLES, SEED = 10000, 61031


def family_counts(rows):
    """Per family: right answers and right pairs, with their totals,
    overall and by question kind. Returns {family: {stat: (right, n)}}."""
    fams = {}
    for r in rows:
        f = fams.setdefault(r["family"], {"answers": [], "pairs": {}})
        f["answers"].append((r["kind"], bool(r["correct"])))
        f["pairs"].setdefault((r["kind"], r["probe"]), []).append(bool(r["correct"]))
    out = {}
    for fid, f in fams.items():
        bad = [k for k, v in f["pairs"].items() if len(v) != 2]
        if bad:
            raise ValueError(f"{fid}: {len(bad)} questions lack two versions")
        c = {
            "answers": (sum(ok for _, ok in f["answers"]), len(f["answers"])),
            "pairs": (sum(all(v) for v in f["pairs"].values()), len(f["pairs"])),
        }
        for kind in sorted({k for k, _ in f["answers"]}):
            oks = [ok for k, ok in f["answers"] if k == kind]
            prs = [all(v) for (k, _), v in f["pairs"].items() if k == kind]
            c[f"answers_{kind}"] = (sum(oks), len(oks))
            c[f"pairs_{kind}"] = (sum(prs), len(prs))
        out[fid] = c
    return out


def pair_table(rows):
    """{(family, probe): both versions right}."""
    pairs = {}
    for r in rows:
        pairs.setdefault((r["family"], r["probe"]), []).append(bool(r["correct"]))
    return {k: all(v) for k, v in pairs.items()}


def resample_index(families: int, resamples: int = RESAMPLES, seed: int = SEED):
    return np.random.default_rng(seed).integers(0, families, (resamples, families))


def _ratio(counts, fams, stat, index):
    right = np.array([counts[f][stat][0] for f in fams], dtype=np.float64)
    total = np.array([counts[f][stat][1] for f in fams], dtype=np.float64)
    return right.sum() / total.sum(), right[index].sum(1) / total[index].sum(1)


def _interval(point, draws):
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"value": float(point), "low": float(low), "high": float(high)}


def condition_report(counts, fams, index):
    out = {}
    for stat in sorted(counts[fams[0]]):
        point, draws = _ratio(counts, fams, stat, index)
        out[stat] = _interval(point, draws) | {
            "right": int(sum(counts[f][stat][0] for f in fams)),
            "of": int(sum(counts[f][stat][1] for f in fams)),
        }
    return out


def compare_report(counts_a, counts_b, pairs_a, pairs_b, fams, index):
    """a minus b on the same resampled families."""
    out = {}
    for stat in sorted(counts_a[fams[0]]):
        if stat not in counts_b[fams[0]]:
            continue
        pa, da = _ratio(counts_a, fams, stat, index)
        pb, db = _ratio(counts_b, fams, stat, index)
        out[stat] = _interval(pa - pb, da - db) | {
            "resamples_above_zero": float(((da - db) > 0).mean())
        }
    if set(pairs_a) != set(pairs_b):
        raise ValueError("the two conditions do not hold the same pairs")
    out["pair_changes"] = {
        "both_right": sum(pairs_a[k] and pairs_b[k] for k in pairs_a),
        "first_only": sum(pairs_a[k] and not pairs_b[k] for k in pairs_a),
        "second_only": sum(pairs_b[k] and not pairs_a[k] for k in pairs_a),
        "neither": sum(not pairs_a[k] and not pairs_b[k] for k in pairs_a),
    }
    return out


def load(specs):
    """{"name:condition": rows} from name=path evaluation files."""
    out = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        for r in json.loads(Path(path).read_text())["rows"]:
            out.setdefault(f"{name}:{r['condition']}", []).append(r)
    return out


def report(conditions, comparisons, resamples=RESAMPLES, seed=SEED):
    counts = {c: family_counts(rows) for c, rows in conditions.items()}
    fams = sorted(next(iter(counts.values())))
    for c, v in counts.items():
        if sorted(v) != fams:
            raise ValueError(f"{c} does not hold the same families")
    index = resample_index(len(fams), resamples, seed)
    out = {
        "families": len(fams),
        "resamples": resamples,
        "seed": seed,
        "interval": "percentile, 2.5 to 97.5, families resampled whole",
        "conditions": {c: condition_report(counts[c], fams, index) for c in counts},
        "comparisons": {},
    }
    for a, b in comparisons:
        out["comparisons"][f"{a} minus {b}"] = compare_report(
            counts[a],
            counts[b],
            pair_table(conditions[a]),
            pair_table(conditions[b]),
            fams,
            index,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="append", required=True, help="name=path")
    ap.add_argument(
        "--compare",
        action="append",
        default=[],
        help="first,second as name:condition (first minus second)",
    )
    ap.add_argument("--families", default="", help="keep only these families")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    conditions = load(args.eval)
    if args.families:
        keep = set(args.families.split(","))
        conditions = {
            c: [r for r in rows if r["family"] in keep]
            for c, rows in conditions.items()
        }
    result = report(conditions, [tuple(c.split(",")) for c in args.compare])
    Path(args.out).write_text(json.dumps(result, indent=1))
    for c, v in result["conditions"].items():
        p = v["pairs"]
        print(f"{c}: pairs {p['right']}/{p['of']} [{p['low']:.4f}, {p['high']:.4f}]")
    for c, v in result["comparisons"].items():
        p = v["pairs"]
        print(f"{c}: pairs {p['value']:+.4f} [{p['low']:+.4f}, {p['high']:+.4f}]")


if __name__ == "__main__":
    main()
