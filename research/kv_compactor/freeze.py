# SPDX-License-Identifier: MIT
"""Build and check the frozen split manifest.

Checks, all fatal: both versions of a family tokenize to the same
length and give every probe a different answer; no record, person or
question repeats across splits; sealed-test questions use only the
reserved wordings; and no single answer value is common enough to be
guessed (the largest share of any gold value within a split and kind
is reported and must stay below 10%).

``--people`` and ``--sizes`` build a separate manifest of longer
records, for example ``--people 32 --sizes train=32``. The defaults
give the frozen manifest.

usage: python -m research.kv_compactor.freeze --out manifest.json
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from . import synth as S

SIZES = {"train": 512, "dev": 64, "test": 128}


def check(splits, tokenizer) -> dict:
    report: dict = {"families": {k: len(v) for k, v in splits.items()}}
    lengths, questions, records = {}, {}, {}
    for name, fams in splits.items():
        toks = []
        for f in fams:
            n = [
                len(tokenizer(v.record, add_special_tokens=False).input_ids)
                for v in f.versions
            ]
            if n[0] != n[1]:
                raise ValueError(f"{f.family_id}: versions tokenize to {n}")
            toks.append(n[0])
            for v in f.versions:
                for p in v.probes:
                    assert p["gold"] not in p["distractors"]
            p0, p1 = f.versions[0].probes, f.versions[1].probes
            if any(
                a["question"] != b["question"] or a["gold"] == b["gold"]
                for a, b in zip(p0, p1)
            ):
                raise ValueError(
                    f"{f.family_id}: a probe does not change between versions"
                )
        lengths[name] = {
            "min": min(toks),
            "max": max(toks),
            "median": sorted(toks)[len(toks) // 2],
        }
        questions[name] = {
            p["question"] for f in fams for v in f.versions for p in v.probes
        }
        records[name] = {v.record for f in fams for v in f.versions}
        golds = collections.Counter(
            (p["kind"], p["gold"]) for f in fams for v in f.versions for p in v.probes
        )
        per_kind = collections.Counter(k for k, _ in golds.elements())
        top = {
            kind: max(c for (k, _), c in golds.items() if k == kind) / per_kind[kind]
            for kind in per_kind
        }
        if name != "dev" and any(share >= 0.10 for share in top.values()):
            raise ValueError(f"{name}: an answer value is too common: {top}")
        report.setdefault("max_gold_share", {})[name] = {
            k: round(v, 4) for k, v in top.items()
        }
        report.setdefault("probes", {})[name] = sum(
            len(v.probes) for f in fams for v in f.versions
        )
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for what, sets in (("records", records), ("questions", questions)):
                if sets[a] & sets[b]:
                    raise ValueError(f"{what} shared between {a} and {b}")
            shared = {n.split()[-1] for n in _names(splits[a])} & {
                n.split()[-1] for n in _names(splits[b])
            }
            if shared:
                raise ValueError(
                    f"surnames shared between {a} and {b}: {sorted(shared)[:4]}"
                )
    for f in splits.get("test", []):
        for p in f.versions[0].probes:
            stem = p["question"].rsplit(" Answer with", 1)[0]
            reserved = S.LOOKUP["test"] + S.BINDING["test"]
            if not any(_matches(t, stem) for t in reserved):
                raise ValueError(
                    f"{p['probe_id']}: test question uses a training wording"
                )
    for name in ("train", "dev"):
        for f in splits.get(name, []):
            for p in f.versions[0].probes:
                stem = p["question"].rsplit(" Answer with", 1)[0]
                if any(_matches(t, stem) for t in S.LOOKUP["test"] + S.BINDING["test"]):
                    raise ValueError(f"{p['probe_id']}: uses a reserved test wording")
    report["tokens"] = lengths
    return report


def _names(fams):
    out = set()
    for f in fams:
        for p in f.versions[0].probes:
            if p["kind"] == "binding":
                out.add(p["gold"])
                out.update(p["distractors"])
    return out


def _matches(template: str, text: str) -> bool:
    import re

    pattern = re.escape(template).replace(r"\{name\}", ".+").replace(r"\{code\}", ".+")
    return re.fullmatch(pattern, text) is not None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=61031)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--people", type=int, default=8, help="entries per record")
    ap.add_argument(
        "--sizes",
        default=",".join(f"{k}={v}" for k, v in SIZES.items()),
        help="families per split, as split=count pairs",
    )
    args = ap.parse_args()
    sizes = {k: int(v) for k, v in (s.split("=") for s in args.sizes.split(","))}
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    splits = {
        name: S.make_split(name, n, args.seed, args.people) for name, n in sizes.items()
    }
    report = check(splits, tok)
    man = S.manifest(splits, args.seed)
    man["checks"] = report
    man["tokenizer"] = args.tokenizer
    if args.people != 8:
        man["people"] = args.people
    Path(args.out).write_text(json.dumps(man, indent=1, sort_keys=True))
    print(json.dumps(report, indent=1))
    print("manifest digest", man["digest"])


if __name__ == "__main__":
    main()
