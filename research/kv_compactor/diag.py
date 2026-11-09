# SPDX-License-Identifier: MIT
"""Source interventions and answer margins for compact prefixes.

For each family version and probe the question stays fixed while the
source changes:

- correct: the version's own record; scored against that version;
- swapped: the other version of the same family; scored against the
  other version's gold, since the source now holds those facts;
- wrong: another family's record (same version); a dependence control,
  reported as how often the answer still names the question version's
  gold or its swapped value;
- constant: one fixed text with no staff facts; the same control.

``--sources`` limits the run to some of these. The constant text is
shorter than a 64-row prefix, so an arm that copies exact rows cannot
take it: leave it out for those arms.

Margins: at the first token where the two versions' gold answers
diverge, after their common prefix, the log-probability of the source's
gold token minus that of the other version's gold token, under the
correct and swapped sources. A source-blind reader cannot be positive
under both. ``full_text`` is the uncompressed reference arm.

Each margin row also carries ``oriented``: the same log odds with a
fixed sign, log p(version 0 token) - log p(version 1 token). When the
two versions ask the same question, ``pair_odds`` reads one pair as the
oriented odds under the version 0 source (A) and the version 1 source
(B); a prefix that carries the source has A > 0 > B.

usage: python -m research.kv_compactor.diag --manifest m.json
           --arm old=a.pt --arm new=b.pt --split train
           --families train-0000,train-0001 --out diag.json
       add --builtin recent,uniform,untrained_v2,untrained_v2_nonorm
       for the arms that need no checkpoint
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from . import kvpath as K
from . import synth as S
from .qualify import chat, system_block
from .train import MAX_NEW, build_arm, load_reader

CONSTANT = "No staff records are available."
SOURCES = ("correct", "swapped", "wrong", "constant")


def source_record(which, fams, fi, vi):
    fam = fams[fi]
    if which == "correct":
        return fam["versions"][vi]["record"]
    if which == "swapped":
        return fam["versions"][1 - vi]["record"]
    if which == "wrong":
        return fams[(fi + 1) % len(fams)]["versions"][vi]["record"]
    return CONSTANT


def divergence(tok, own, other):
    """Common token prefix and the two diverging tokens of two answers."""
    a = tok(own, add_special_tokens=False).input_ids
    b = tok(other, add_special_tokens=False).input_ids
    j = 0
    while j < min(len(a), len(b)) and a[j] == b[j]:
        j += 1
    if j == min(len(a), len(b)):
        return None
    return a[:j], a[j], b[j]


class Reader:
    def __init__(self, model, tok, eos, arm):
        self.model, self.tok, self.eos, self.arm = model, tok, eos, arm

    def source(self, record):
        """The compact prefix of ``record`` (None for the full-text arm)
        and the length of the record's system block."""
        block = system_block(self.tok, record)
        if self.arm is None:
            return None, 0
        return self.arm(K.full_prefix(self.model, block)), len(block)

    def answer(self, prefix, ids):
        reply = K.greedy(self.model, prefix, ids, MAX_NEW, self.eos)
        return self.tok.decode(reply, skip_special_tokens=True)

    def margin(self, prefix, ids, div):
        common, own, other = div
        logits, _ = K.forward(self.model, prefix, ids + common)
        logp = torch.log_softmax(logits[-1].float(), -1)
        return float(logp[own] - logp[other])


@torch.no_grad()
def run_arm(reader, fams, sources=SOURCES):
    rows = []
    for fi, fam in enumerate(fams):
        for vi, version in enumerate(fam["versions"]):
            other = fam["versions"][1 - vi]
            others = {p["probe_id"]: p for p in other["probes"]}
            for which in sources:
                record = source_record(which, fams, fi, vi)
                prefix, skip = reader.source(record)
                for probe in version["probes"]:
                    swap = others[probe["probe_id"]]
                    ids = chat(reader.tok, record, probe["question"])[skip:]
                    text = reader.answer(prefix, ids)
                    row = {
                        "family": fam["family_id"],
                        "version": vi,
                        "probe": probe["probe_id"],
                        "kind": probe["kind"],
                        "source": which,
                        "answer": text,
                        "names_question_gold": S.score(text, probe),
                        "names_swapped_gold": S.score(text, swap),
                    }
                    if which in ("correct", "swapped"):
                        target = probe if which == "correct" else swap
                        row["correct"] = S.score(text, target)
                        div = divergence(
                            reader.tok,
                            target["gold"],
                            (swap if which == "correct" else probe)["gold"],
                        )
                        if div is not None:
                            row["margin"] = reader.margin(prefix, ids, div)
                            holds = vi if which == "correct" else 1 - vi
                            row["oriented"] = (
                                row["margin"] if holds == 0 else -row["margin"]
                            )
                    rows.append(row)
    return rows


def summarize(rows, sources=SOURCES):
    out = {}
    for which in sources:
        rs = [r for r in rows if r["source"] == which]
        s = {
            "answers": len(rs),
            "names_question_gold": sum(r["names_question_gold"] for r in rs),
            "names_swapped_gold": sum(r["names_swapped_gold"] for r in rs),
        }
        if which in ("correct", "swapped"):
            pairs = {}
            for r in rs:
                pairs.setdefault(r["probe"], {})[r["version"]] = r["correct"]
            if any(sorted(v) != [0, 1] for v in pairs.values()):
                raise RuntimeError(f"{which}: incomplete pairs")
            m = [r["margin"] for r in rs if "margin" in r]
            s |= {
                "correct": sum(r["correct"] for r in rs),
                "pairs": len(pairs),
                "pairs_correct": sum(all(v.values()) for v in pairs.values()),
                "margins": len(m),
                "margin_mean": sum(m) / len(m) if m else None,
                "margin_positive": sum(x > 0 for x in m),
            }
        out[which] = s
    # a source-reading arm answers the source; a question-only arm
    # keeps the question version's answer when the source is swapped
    both = {}
    for r in rows:
        if r["source"] in ("correct", "swapped") and "margin" in r:
            both.setdefault((r["probe"], r["version"]), {})[r["source"]] = r["margin"]
    out["margin_positive_under_both_sources"] = sum(
        len(v) == 2 and v["correct"] > 0 and v["swapped"] > 0 for v in both.values()
    )
    out["margin_items"] = len(both)
    return out


def pair_odds(rows, same_question=None):
    """Fixed-orientation log odds of every pair under both sources.

    Uses only the version 0 rows: its correct source is version 0 (A)
    and its swapped source is version 1 (B). ``same_question`` is the
    set of probes whose two versions ask the same text; other probes
    are left out, since their version 1 rows are a different prompt."""
    a, b = {}, {}
    for r in rows:
        if r["version"] != 0 or "margin" not in r:
            continue
        if same_question is not None and r["probe"] not in same_question:
            continue
        if r["source"] == "correct":
            a[r["probe"]] = r["margin"]
        elif r["source"] == "swapped":
            b[r["probe"]] = -r["margin"]
    items = [
        {"probe": p, "a": a[p], "b": b[p], "difference": a[p] - b[p]}
        for p in sorted(set(a) & set(b))
    ]
    d = sorted(i["difference"] for i in items)
    n = len(d)
    return {
        "pairs": n,
        "difference_positive": sum(x > 0 for x in d),
        "both_signs_right": sum(i["a"] > 0 > i["b"] for i in items),
        "difference_mean": sum(d) / n if n else None,
        "difference_median": ((d[(n - 1) // 2] + d[n // 2]) / 2 if n else None),
        "items": items,
    }


def same_questions(fams):
    """Probes whose two versions ask the same question text."""
    out = set()
    for fam in fams:
        v0, v1 = fam["versions"]
        other = {p["probe_id"]: p["question"] for p in v1["probes"]}
        out |= {
            p["probe_id"]
            for p in v0["probes"]
            if other.get(p["probe_id"]) == p["question"]
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--split", default="train")
    ap.add_argument("--families", default="")
    ap.add_argument("--arm", action="append", default=[], help="name=checkpoint")
    ap.add_argument(
        "--builtin", default="", help="comma list of " + ", ".join(K.BUILTIN)
    )
    ap.add_argument("--full-text", action="store_true")
    ap.add_argument(
        "--sources", default=",".join(SOURCES), help="comma list of the sources"
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sources = tuple(args.sources.split(","))
    unknown = set(sources) - set(SOURCES)
    assert not unknown, f"unknown sources: {sorted(unknown)}"
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    fams = manifest["splits"][args.split]
    if args.families:
        keep = args.families.split(",")
        fams = [f for f in fams if f["family_id"] in set(keep)]
        assert [f["family_id"] for f in fams] == keep, "families not in split order"
    arms = [("full_text", None)] if args.full_text else []
    for spec in args.arm:
        name, path = spec.split("=", 1)
        state = torch.load(path, map_location="cpu")
        arm = build_arm(
            state["arm"],
            model,
            tok,
            manifest,
            args.slots,
            args.device,
            state.get("init_version", "v1"),
        )
        arm.load_state_dict(state["state"])
        arm.eval()
        arms.append((name, arm))
    if args.builtin:
        built = K.builtin_arms(
            model.config, args.slots, args.device, args.builtin.split(",")
        )
        arms += list(built.items())
    same = same_questions(fams)
    result = {"manifest_digest": manifest["digest"], "split": args.split}
    result["families"] = [f["family_id"] for f in fams]
    result["same_question_probes"] = len(same)
    result["sources"] = list(sources)
    result["arms"] = {}
    for name, arm in arms:
        t0 = time.time()
        rows = run_arm(Reader(model, tok, eos, arm), fams, sources)
        odds = pair_odds(rows, same)
        result["arms"][name] = {
            "summary": summarize(rows, sources),
            "pair_odds": odds,
            "seconds": time.time() - t0,
            "rows": rows,
        }
        print(name, json.dumps(result["arms"][name]["summary"]))
        print(
            name,
            "pair_odds",
            json.dumps({k: v for k, v in odds.items() if k != "items"}),
        )
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
