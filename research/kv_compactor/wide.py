# SPDX-License-Identifier: MIT
"""Questions about every person and every field of a staff-directory
record, asked of saved prefixes.

The paired probes of the task ask for the city of two people and the
holder of two lockers per record. This tool asks about all eight
people and all six fields, and asks for the person where a field value
names exactly one, so a prefix that holds only what the paired probes
need is told apart from one that holds the record. The grader parses
the record text to write the questions and the answers; the reader
gets the saved rows and the question only. With ``--reference`` the
same questions are also asked of the exact cache of the whole record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch

from . import kvpath as K
from . import replay as R
from . import synth as S
from .recon import template_rows
from .train import MAX_NEW, load_reader

CODE = r"(?P<code>[A-Z]-\d{4})"
ROLE = r"an? (?P<role>\w+)"
ENTRY = (
    rf"(?P<name>.+?) lives in (?P<city>\w+), works as {ROLE}, "
    rf"joined in (?P<year>\d{{4}}), and uses locker {CODE}\.",
    rf"(?P<name>.+?), {ROLE} since (?P<year>\d{{4}}), lives in "
    rf"(?P<city>\w+) and is assigned locker {CODE}\.",
    rf"Locker {CODE} is used by (?P<name>.+?), {ROLE} who lives in "
    rf"(?P<city>\w+) and joined in (?P<year>\d{{4}})\.",
    rf"Based in (?P<city>\w+), (?P<name>.+?) has worked as {ROLE} "
    rf"since (?P<year>\d{{4}}) and holds locker {CODE}\.",
)
DETAIL = (
    r" Their desk extension is (?P<ext>\d+), and they report to the "
    r"(?P<unit>\w+) unit\.",
    r" They answer on extension (?P<ext>\d+) and sit with the " r"(?P<unit>\w+) unit\.",
)
FIELDS = ("city", "role", "year", "code", "ext", "unit")
FORWARD = {
    "city": ("Which city does {name} live in?", "the city"),
    "role": ("What is the job of {name}?", "the job title"),
    "year": ("In which year did {name} join?", "the year"),
    "code": ("Which locker does {name} use?", "the locker code"),
    "ext": ("What is the desk extension of {name}?", "the extension number"),
    "unit": ("Which unit does {name} belong to?", "the unit name"),
}
REVERSE = {
    "city": "Who lives in {value}?",
    "role": "Who works as {value}?",
    "year": "Who joined in {value}?",
    "code": "Who uses locker {value}?",
    "ext": "Who answers on extension {value}?",
    "unit": "Who is in the {value} unit?",
}
# The relations the paired probes of the task ask about.
PAIRED = ("city", "who_code")


def people(record: str):
    """The fields of every entry of a record, in the order written."""
    out = []
    for line in record.split("\n")[1:]:
        for e in ENTRY:
            for d in DETAIL:
                m = re.fullmatch(e + d, line)
                if m:
                    out.append(m.groupdict())
    assert len(out) == len(record.split("\n")) - 1, "an entry did not parse"
    return out


def questions(record: str):
    """One question per person and field, and one per field value that
    names exactly one person."""
    ppl, out = people(record), []
    for i, p in enumerate(ppl):
        for f in FIELDS:
            text, what = FORWARD[f]
            out.append(
                {
                    "probe": f"{f}:{i}",
                    "kind": f,
                    "question": text.format(name=p["name"])
                    + f" Answer with {what} only.",
                    "gold": p[f],
                    "distractors": sorted({q[f] for q in ppl} - {p[f]}),
                }
            )
            if sum(q[f] == p[f] for q in ppl) == 1:
                out.append(
                    {
                        "probe": f"who_{f}:{i}",
                        "kind": f"who_{f}",
                        "question": REVERSE[f].format(value=p[f])
                        + " Answer with the full name only.",
                        "gold": p["name"],
                        "distractors": sorted({q["name"] for q in ppl} - {p["name"]}),
                    }
                )
    return out


@torch.no_grad()
def ask(model, tok, eos, prefix, qs):
    rows = []
    for q in qs:
        ids = R._question_ids(tok, q["question"])
        text = tok.decode(
            K.greedy(model, prefix, ids, MAX_NEW, eos), skip_special_tokens=True
        )
        rows.append(
            {
                "probe": q["probe"],
                "kind": q["kind"],
                "answer": text,
                "correct": S.score(text, q),
            }
        )
    return rows


def totals(rows):
    out = {"answers": len(rows), "correct": sum(r["correct"] for r in rows)}
    for part, keep in (
        ("paired_relations", lambda k: k in PAIRED),
        ("other_relations", lambda k: k not in PAIRED),
    ):
        got = [r for r in rows if keep(r["kind"])]
        out[part] = {"answers": len(got), "correct": sum(r["correct"] for r in got)}
    out["by_kind"] = {
        k: {
            "answers": sum(r["kind"] == k for r in rows),
            "correct": sum(r["correct"] for r in rows if r["kind"] == k),
        }
        for k in sorted({r["kind"] for r in rows})
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="train")
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first artifacts only")
    ap.add_argument("--match", default="", help="regex on the artifact name")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    records = {
        hashlib.sha256(v["record"].encode()).hexdigest(): v["record"]
        for fam in manifest["splits"][args.split]
        for v in fam["versions"]
    }
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    ident = R.identity(model, tok, args.revision)
    found = R.artifact_dirs(Path(args.artifacts))
    if args.match:
        found = [f for f in found if re.search(args.match, f[0])]
    if args.limit:
        found = found[: args.limit]
    rows, asked = [], set()
    for name, d in found:
        meta = json.loads((d / "manifest.json").read_text())
        if meta["identity"] != ident:
            raise RuntimeError(f"{name}: reader identity mismatch")
        if R._digest(d / "payload.safetensors") != meta["payload_sha256"]:
            raise RuntimeError(f"{name}: payload digest mismatch")
        record = records[meta["source_sha256"]]
        qs = questions(record)
        prefix = R.read_prefix(d, meta, ident["layers"], args.device)
        arm = meta.get("arm", name.split("/")[0])
        got = ask(model, tok, eos, prefix, qs)
        for r in got:
            r.update(artifact=name, condition=arm)
        rows += got
        line = f"{name} {sum(r['correct'] for r in got)}/{len(got)}"
        if args.reference and meta["source_sha256"] not in asked:
            asked.add(meta["source_sha256"])
            block, _, _, _ = template_rows(tok, record)
            ref = ask(model, tok, eos, K.full_prefix(model, block), qs)
            for r in ref:
                r.update(artifact=name, condition="full_cache")
            rows += ref
            line += f" full cache {sum(r['correct'] for r in ref)}/{len(ref)}"
        print(line, flush=True)
    out = {
        "manifest_digest": manifest["digest"],
        "identity": ident,
        "args": vars(args),
        "summary": {
            c: totals([r for r in rows if r["condition"] == c])
            for c in sorted({r["condition"] for r in rows})
        },
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            {
                c: {k: v for k, v in s.items() if k != "by_kind"}
                for c, s in out["summary"].items()
            }
        )
    )


if __name__ == "__main__":
    main()
