#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Paired statistics for two arms scored on the same questions (CPU).

prompt_experts.py scores every request under several expert sets and
saves, for each arm, the per-character log-probability of every answer
choice. This module compares two arms item by item.

The measure is the answer margin: the score of the correct choice minus
the best score among the wrong choices. A margin above zero is a correct
answer. The margin moves on every item, so a paired test on it has more
power than a test on right and wrong answers. It also has heavy tails,
and a few items with very short choices can carry the mean. The module
therefore reports a rank test and a clipped mean beside the mean margin,
and a comparison is only called positive when the margin, the answers
and the rank test agree.

For a pair A=B the report holds:

    answers          correct answers of A and B, and the exact two-sided
                     sign test on the items where only one is correct
    margin           mean of margin(A) - margin(B), its standard
                     deviation, a two-sided sign-flip permutation test and
                     bias-corrected accelerated bootstrap intervals
    wilcoxon         signed-rank test on the margin difference
    clipped          mean difference of margins clipped at +-0.05
    cluster          the standard error and a sign-flip test with one
                     flip per few-shot prefix group, because items that
                     share a prefix are not independent
    domains          the difference per domain, and the pooled mean with
                     each domain left out in turn
    concentration    share of the summed difference that comes from the
                     10 largest items, and from items whose answer did
                     not change

verdict() applies a three-outcome rule (positive, negative, unresolved)
with the thresholds given on the command line.

Usage:
    paired_stats.py RESULT.json --pair A=B [--pair C=D ...] \\
        [--alpha 0.05] [--answer-floor 5] [--negative-bound 0.005] \\
        [--equivalence 0.01] [--half-gain X=CANDIDATE=FIXED] [--out OUT.json]
"""

import argparse
import json
import math
import statistics

import numpy as np

SEED = 20261202
DRAWS = 20000
RESAMPLES = 10000
CLIP = 0.05


def margins(scores, gold):
    """Score of the gold choice minus the best wrong choice, per item."""
    out = np.empty(len(scores))
    for i, (s, g) in enumerate(zip(scores, gold)):
        out[i] = s[g] - max(v for j, v in enumerate(s) if j != g)
    return out


def correct(scores, gold):
    """Right answers under the first-maximum rule the scorers use."""
    return np.array(
        [max(range(len(s)), key=s.__getitem__) == g for s, g in zip(scores, gold)]
    )


def sign_test(a, b):
    """Exact two-sided sign test on paired right and wrong answers."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    up, down = int((a & ~b).sum()), int((~a & b).sum())
    n, k = up + down, min(up, down)
    p = 1.0
    if n:
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"a_only": up, "b_only": down, "p": p}


def group_index(groups):
    return np.unique(np.asarray(groups), return_inverse=True)[1]


def perm_test(d, groups=None, draws=DRAWS, seed=SEED):
    """Two-sided sign-flip test that the mean of d is zero.

    With groups, every item of a group gets the same flip.
    """
    d = np.asarray(d, float)
    if groups is not None:
        d = np.bincount(group_index(groups), weights=d)
    rng = np.random.default_rng(seed)
    obs = abs(d.sum())
    hit = 0
    for lo in range(0, draws, 2000):
        m = min(2000, draws - lo)
        flips = rng.integers(0, 2, size=(m, d.size)).astype(np.float64) * 2 - 1
        hit += int((np.abs(flips @ d) >= obs - 1e-12).sum())
    return (hit + 1) / (draws + 1)


def bca(d, level=0.95, resamples=RESAMPLES, seed=SEED):
    """Bias-corrected accelerated bootstrap interval of the mean of d."""
    d = np.asarray(d, float)
    n = d.size
    est = d.mean()
    rng = np.random.default_rng(seed)
    boots = np.empty(resamples)
    for lo in range(0, resamples, 1000):
        m = min(1000, resamples - lo)
        boots[lo : lo + m] = d[rng.integers(0, n, size=(m, n))].mean(1)
    nd = statistics.NormalDist()
    prop = ((boots < est).sum() + 0.5 * (boots == est).sum()) / resamples
    prop = min(max(prop, 1.0 / (resamples + 1)), 1 - 1.0 / (resamples + 1))
    z0 = nd.inv_cdf(prop)
    jack = (d.sum() - d) / (n - 1)
    dj = jack.mean() - jack
    den = float((dj**2).sum()) ** 1.5
    acc = float((dj**3).sum()) / (6 * den) if den > 0 else 0.0
    out = []
    for q in ((1 - level) / 2, 1 - (1 - level) / 2):
        z = nd.inv_cdf(q)
        out.append(
            float(np.quantile(boots, nd.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))))
        )
    return out


def wilcoxon(d):
    """Signed-rank test: average ranks, tie correction, normal approximation."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = d.size
    if n == 0:
        return {"n": 0, "z": 0.0, "p": 1.0}
    _, inv, cnt = np.unique(np.abs(d), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    wp = float(ranks[d > 0].sum())
    mean = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - float((cnt**3 - cnt).sum()) / 48
    if var <= 0:
        return {"n": n, "z": 0.0, "p": 1.0}
    # Continuity correction toward the mean.
    z = (wp - mean - 0.5 * np.sign(wp - mean)) / math.sqrt(var)
    p = 2 * (1 - statistics.NormalDist().cdf(abs(z)))
    return {"n": n, "z": float(z), "p": float(p)}


def cluster_se(d, groups):
    """Standard error of the mean of d with items clustered by group."""
    d = np.asarray(d, float)
    inv = group_index(groups)
    g = int(inv.max()) + 1
    if g < 2:
        return float("nan")
    s = np.bincount(inv, weights=d - d.mean())
    return float(math.sqrt(g / (g - 1) * float((s**2).sum())) / d.size)


def compare(scores_a, scores_b, gold, domains, groups, draws=DRAWS, seed=SEED):
    """All paired statistics of arm A against arm B."""
    ma, mb = margins(scores_a, gold), margins(scores_b, gold)
    ca, cb = correct(scores_a, gold), correct(scores_b, gold)
    d = ma - mb
    n = d.size
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    dc = np.clip(ma, -CLIP, CLIP) - np.clip(mb, -CLIP, CLIP)
    dom = np.asarray(domains)
    per, loo = {}, {}
    for name in sorted(set(domains)):
        m = dom == name
        per[name] = {
            "n": int(m.sum()),
            "answers_a": int(ca[m].sum()),
            "answers_b": int(cb[m].sum()),
            "mean_margin_diff": float(d[m].mean()),
            "interval95": bca(d[m], 0.95, seed=seed) if m.sum() > 1 else None,
        }
        if (~m).any():
            loo[name] = float(d[~m].mean())
    total = float(d.sum())
    order = np.argsort(-np.abs(d))
    cse = cluster_se(d, groups)
    return {
        "n": n,
        "answers_a": int(ca.sum()),
        "answers_b": int(cb.sum()),
        "answer_diff": int(ca.sum()) - int(cb.sum()),
        "sign_test": sign_test(ca, cb),
        "mean_margin_a": float(ma.mean()),
        "mean_margin_b": float(mb.mean()),
        "mean_margin_diff": float(d.mean()),
        "sd": sd,
        "se": se,
        "t": float(d.mean() / se) if se > 0 else 0.0,
        "perm_p": perm_test(d, draws=draws, seed=seed),
        "interval95": bca(d, 0.95, seed=seed),
        "interval90": bca(d, 0.90, seed=seed),
        "detectable_80pct_power": 2.8 * se,
        "wilcoxon": wilcoxon(d),
        "clipped_mean_diff": float(dc.mean()),
        "clipped_perm_p": perm_test(dc, draws=draws, seed=seed),
        "cluster_groups": int(len(set(groups))),
        "cluster_se": cse,
        "cluster_se_ratio": cse / se if se > 0 else float("nan"),
        "cluster_perm_p": perm_test(d, groups, draws=draws, seed=seed),
        "domains": per,
        "domains_positive": sum(v["mean_margin_diff"] > 0 for v in per.values()),
        "mean_without_domain": loo,
        "share_top10_items": float(d[order[:10]].sum() / total) if total else 0.0,
        "share_same_answer_items": float(d[ca == cb].sum() / total) if total else 0.0,
    }


def verdict(c, alpha=0.05, answer_floor=5, negative_bound=None, min_domains=4):
    """Three-outcome rule for "A is better than B".

    positive    the margin test is significant in favour of A (the
                per-group test when the clustered standard error is more
                than 1.3 times the item-level one), A has at least
                answer_floor more correct answers, the signed-rank test
                agrees at 0.05, at least min_domains domains have a
                positive difference, and the pooled mean stays positive
                with any one domain removed
    negative    the upper end of the 95% interval is below negative_bound
                and A has no more correct answers than B
    unresolved  anything else
    """
    clustered = c["cluster_se_ratio"] > 1.3
    p = c["cluster_perm_p"] if clustered else c["perm_p"]
    checks = {
        "margin_test": bool(p < alpha and c["mean_margin_diff"] > 0),
        "answers": bool(c["answer_diff"] >= answer_floor),
        "rank_test": bool(c["wilcoxon"]["p"] < 0.05 and c["wilcoxon"]["z"] > 0),
        "domains": bool(c["domains_positive"] >= min(min_domains, len(c["domains"]))),
        "leave_one_domain_out": all(v > 0 for v in c["mean_without_domain"].values()),
    }
    out = {"p_used": p, "clustered_test_used": bool(clustered), "checks": checks}
    if all(checks.values()):
        out["outcome"] = "positive"
    elif (
        negative_bound is not None
        and c["interval95"][1] < negative_bound
        and c["answer_diff"] <= 0
    ):
        out["outcome"] = "negative"
    else:
        out["outcome"] = "unresolved"
    return out


def equivalence(c, bound):
    """Equivalent when the 90% interval of the difference lies in +-bound."""
    lo, hi = c["interval90"]
    return bool(-bound < lo and hi < bound)


def half_gain(scores_x, scores_c, scores_f, gold, seed=SEED):
    """Does arm X keep at least half of the candidate's gain over fixed?

    Per item d = (X - F) - 0.5 (C - F) on the margins. X is accepted when
    the lower end of the 95% interval of the mean of d is above zero and
    rejected when the upper end is below zero.
    """
    mx, mc, mf = (margins(s, gold) for s in (scores_x, scores_c, scores_f))
    d = (mx - mf) - 0.5 * (mc - mf)
    lo, hi = bca(d, 0.95, seed=seed)
    outcome = "accepted" if lo > 0 else "rejected" if hi < 0 else "unresolved"
    return {"mean": float(d.mean()), "interval95": [lo, hi], "outcome": outcome}


def from_result(res, a, b, **kw):
    rows = res["rows"]
    return compare(
        res["arms"][a]["scores"],
        res["arms"][b]["scores"],
        [r["gold"] for r in rows],
        [r["domain"] for r in rows],
        [r["group"] for r in rows],
        **kw,
    )


def line(a, b, c, v=None):
    w = c["wilcoxon"]
    s = (
        f"{a} {c['answers_a']} against {b} {c['answers_b']}: "
        f"answers {c['sign_test']['a_only']} to {c['sign_test']['b_only']} "
        f"(p {c['sign_test']['p']:.4f}), margin {c['mean_margin_diff']:+.4f} "
        f"[{c['interval95'][0]:+.4f}, {c['interval95'][1]:+.4f}] sd {c['sd']:.4f} "
        f"p {c['perm_p']:.5f}, rank z {w['z']:+.2f} p {w['p']:.4f}, "
        f"clipped {c['clipped_mean_diff']:+.4f}, "
        f"cluster ratio {c['cluster_se_ratio']:.2f} p {c['cluster_perm_p']:.4f}, "
        f"domains positive {c['domains_positive']}/{len(c['domains'])}"
    )
    if v:
        s += f" -> {v['outcome']}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--pair", action="append", default=[], help="A=B")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--answer-floor", type=int, default=5)
    ap.add_argument("--negative-bound", type=float)
    ap.add_argument("--equivalence", type=float, help="bound of the 90%% interval")
    ap.add_argument("--half-gain", action="append", default=[], help="X=C=F")
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out")
    args = ap.parse_args()
    with open(args.result) as f:
        res = json.load(f)
    out = {"result": args.result, "pairs": [], "half_gain": []}
    for spec in args.pair:
        a, b = spec.split("=")
        c = from_result(res, a, b, draws=args.draws, seed=args.seed)
        v = verdict(c, args.alpha, args.answer_floor, args.negative_bound)
        if args.equivalence is not None:
            v["equivalent"] = equivalence(c, args.equivalence)
        print(line(a, b, c, v))
        for name, x in c["domains"].items():
            print(
                f"    {name}: {x['answers_a']} against {x['answers_b']}, "
                f"margin {x['mean_margin_diff']:+.4f}, without it "
                f"{c['mean_without_domain'].get(name, float('nan')):+.4f}"
            )
        out["pairs"].append({"a": a, "b": b, "stats": c, "verdict": v})
    gold = [r["gold"] for r in res["rows"]]
    for spec in args.half_gain:
        x, c, f = spec.split("=")
        h = half_gain(*(res["arms"][k]["scores"] for k in (x, c, f)), gold)
        print(f"{x} keeps half of ({c} - {f}): mean {h['mean']:+.4f} {h['outcome']}")
        out["half_gain"].append(dict(h, x=x, candidate=c, fixed=f))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
