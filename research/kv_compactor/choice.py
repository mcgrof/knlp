#!/usr/bin/env python3
"""Real documents with multiple-choice questions.

The paired-record task is synthetic. This module puts a set of real
documents, each with its own multiple-choice questions, in front of
the same tools. ``manifest`` writes the documents in the manifest
format of the synthetic task, one family per document, so that
``selfstudy.py --blind --save DIR`` can fit a prefix to each document
from its text alone. ``score`` then asks the questions with no
context, with the full document, and with each saved prefix. It can
also put a shorter text of ``textnote.py`` in the place of the
document (``--texts FILE``). ``--text-band A-B`` adds a second reading
of every text, named ``NAME@A-B``, in which the rows of the text stay
in layers A to B-1 only; the rows of the chat frame around the text
stay in every layer. A row that a layer does not read needs no storage
in that layer. ``--only`` limits the texts that are read.
``--text-view`` adds a reading named ``NAME+view``: the system block
holds the document, a separator and the text, and only the rows of
the text and of the chat frame are kept, at their own positions. Each
kept row was computed with the document in view, but the document
rows are not stored.

The input is a JSON file that maps a document name to

    {"texts": {"text_0": "...", "text_1": "...", ...},
     "questions": [{"No": 1, "question": "...", "answer_a": "...",
                    ..., "answer_e": "...", "correct": "..."}, ...]}

where ``correct`` repeats the text of the right option. The texts of
one document are joined in number order under a ``Note i of n`` line.

The fit practises on the lines of a record, so ``manifest`` first
undoes the hard wrapping of the texts: the lines of a paragraph are
joined, a list item starts a new line, and a long paragraph is split
at sentence ends. A paragraph that holds a table keeps its lines.
Only white space changes; the check in ``reflow`` enforces this.

``score`` does not let the reader think. The choice is the option
letter with the highest logit at the first reply position. Every
question is asked once per ``--shifts`` entry, with the options
rotated by that many places, so that a taste for one letter does not
pass as knowledge.
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import torch

from . import kvpath as K
from . import recon as C
from . import replay as R
from . import textnote as T
from .qualify import chat, system_block
from .train import load_reader

LETTERS = "ABCDE"
ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
RULE = re.compile(r"[-=+|: ]{3,}")
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _table(lines) -> bool:
    """True if most lines hold columns or are rule lines."""

    def columns(line):
        body = ITEM.sub("", line).strip()
        return bool(re.search(r"\S {3,}\S", body) or RULE.fullmatch(body))

    return 2 * sum(columns(l) for l in lines) > len(lines)


def _split(line: str, width: int):
    """``line`` in pieces of at most ``width`` characters, cut at
    sentence ends. One sentence longer than that stays whole."""
    if len(line) <= width:
        return [line]
    out = []
    for part in SENTENCE.split(line):
        if out and len(out[-1]) + 1 + len(part) <= width:
            out[-1] += " " + part
        else:
            out.append(part)
    return out


def reflow(text: str, width: int = 320) -> str:
    """``text`` with the hard wrapping of its paragraphs removed."""
    blocks = []
    for para in re.split(r"\n\s*\n", text.strip()):
        lines = [l.rstrip() for l in para.split("\n") if l.strip()]
        if not lines:
            continue
        if _table(lines):
            blocks.append("\n".join(lines))
            continue
        joined = []
        for line in lines:
            body = " ".join(line.split())
            if joined and not ITEM.match(line):
                joined[-1] += " " + body
            else:
                joined.append(body)
        blocks.append("\n".join(p for l in joined for p in _split(l, width)))
    out = "\n\n".join(blocks)
    assert re.sub(r"\s+", "", out) == re.sub(r"\s+", "", text), "text changed"
    return out


def record_text(doc: dict, width: int) -> str:
    texts = doc["texts"]
    keys = sorted(texts, key=lambda k: int(k.split("_")[1]))
    return "\n\n".join(
        f"Note {i + 1} of {len(keys)}\n\n{reflow(texts[k], width)}"
        for i, k in enumerate(keys)
    )


def options(q: dict):
    """The options of a question in their stored order: five for
    LongHealth, four for a question that has no ``answer_e``."""
    return [q["answer_" + c] for c in "abcde" if "answer_" + c in q]


def ask(q: dict, shift: int):
    """The question text with its options rotated by ``shift``, and
    the place of the right option."""
    opts = options(q)
    assert len(opts) in (4, 5), len(opts)
    gold = opts.index(q["correct"])
    opts = opts[shift:] + opts[:shift]
    gold = (gold - shift) % len(opts)
    lines = [q["question"]] + [f"{LETTERS[i]}. {o}" for i, o in enumerate(opts)]
    lines.append("Answer with the letter of the correct option only.")
    return "\n".join(lines), gold


def cmd_manifest(args):
    data = json.loads(Path(args.data).read_text())
    names = sorted(data)
    if args.documents:
        names = args.documents.split(",")
    body = {
        "docs": [
            {
                "family_id": name,
                "versions": [
                    {
                        "record": record_text(data[name], args.width),
                        "choices": data[name]["questions"],
                    }
                ],
            }
            for name in names
        ]
    }
    raw = json.dumps(body, sort_keys=True).encode()
    out = {"seed": 0, "digest": hashlib.sha256(raw).hexdigest(), "splits": body}
    Path(args.out).write_text(json.dumps(out, indent=1))
    for fam in body["docs"]:
        record = fam["versions"][0]["record"]
        lines = [l for l in record.split("\n") if l.strip()]
        print(
            fam["family_id"],
            "characters",
            len(record),
            "lines",
            len(lines),
            "longest",
            max(len(l) for l in lines),
            "questions",
            len(fam["versions"][0]["choices"]),
        )
    print("digest", out["digest"])


@torch.no_grad()
def text_band(spec, layers, head, note, trail):
    """[layers, rows] bool for the prefix of a text: the frame rows
    stay in every layer, the note rows in the layers of ``spec``."""
    keep = torch.zeros(layers, head + note + trail, dtype=torch.bool)
    keep[:, :head] = True
    keep[:, head + note :] = True
    for a, b, rows in C.band_spec(spec, layers):
        assert rows is None, f"{spec}: a text band has no row count"
        keep[a:b, head : head + note] = True
    return keep


def view_prefix(model, head, record, sep, note, trail):
    """The rows of ``note`` computed with ``record`` in view. The system
    block holds the record, ``sep`` and the note. Only the rows of the
    frame and of the note are kept, at their own positions."""
    ids = head + record + sep + note + trail
    at = len(head) + len(record) + len(sep)
    rows = torch.cat([torch.arange(len(head)), torch.arange(at, len(ids))])
    return K.select(K.full_prefix(model, ids), rows)


def cmd_score(args):
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, _ = load_reader(args.model, args.revision, args.device)
    layers = model.config.num_hidden_layers
    letters = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(x) == 1 for x in letters), letters
    letters = [x[0] for x in letters]
    shifts = [int(s) for s in args.shifts.split(",")]
    saved = dict(p.split("=", 1) for p in args.prefix)
    assert not {"none", "full"} & set(saved), "reserved condition name"
    texts = {}
    for f in args.texts:
        made = json.loads(Path(f).read_text())
        assert made["manifest_digest"] == manifest["digest"], f
        for doc, entries in made["texts"].items():
            for cond, e in entries.items():
                assert cond not in texts.setdefault(cond, {}).get(doc, {}), cond
                texts[cond][doc] = e
    assert not ({"none", "full"} | set(saved)) & set(texts), "name used twice"
    if args.only:
        only = args.only.split(",")
        assert set(only) <= set(texts), sorted(set(only) - set(texts))
        texts = {c: texts[c] for c in only}
    for spec in args.text_band:
        assert spec != "template" and C.band_spec(spec, layers), spec
    view = [f"{c}+view" for c in sorted(texts)] if args.text_view else []
    banded = [f"{c}@{b}" for c in sorted(texts) + view for b in args.text_band]
    for c in list(saved) + list(texts):
        assert "@" not in c and not c.endswith("+view"), f"{c}: reserved name"
    conditions = ["none", "full"] + sorted(saved) + sorted(texts) + view + banded
    sep = tok.encode(args.view_sep, add_special_tokens=False)
    head, trail = T.frame(tok)
    stub = len(system_block(tok, "x"))
    rows, t0 = [], time.time()
    out = {
        "manifest_digest": manifest["digest"],
        "identity": R.identity(model, tok, args.revision),
        "args": vars(args),
    }

    def choose(prefix, ids, n):
        logit = K.forward(model, prefix, ids)[0][-1].float()[letters[:n]]
        return int(logit.argmax()), [round(float(x), 3) for x in logit]

    for fam in C._families(manifest, args.split, args.documents):
        name = fam["family_id"]
        version = fam["versions"][0]
        record = version["record"]
        digest = hashlib.sha256(record.encode()).hexdigest()
        block = system_block(tok, record)
        prefixes = {"none": None, "full": K.full_prefix(model, block)}
        inner = T.content(tok, record, head, trail)
        for cond, root in saved.items():
            d = Path(root) / f"{name}_v0"
            meta = json.loads((d / "manifest.json").read_text())
            assert meta["source_sha256"] == digest, f"{d}: another record"
            prefixes[cond] = R.read_prefix(d, meta, layers, args.device)
            assert prefixes[cond].start == len(block), f"{d}: wrong position"
        for cond, per in texts.items():
            e = per[name]
            assert e["source_sha256"] == digest, f"{cond}: another record"
            assert tok.decode(e["ids"]) == e["text"], f"{cond}: other tokens"
            made = {cond: K.full_prefix(model, head + e["ids"] + trail)}
            if args.text_view:
                made[f"{cond}+view"] = view_prefix(
                    model, head, inner, sep, e["ids"], trail
                )
            for c, p in made.items():
                prefixes[c] = p
                assert p.rows == len(head) + len(e["ids"]) + len(trail), c
                for spec in args.text_band:
                    keep = text_band(spec, layers, len(head), len(e["ids"]), len(trail))
                    prefixes[f"{c}@{spec}"] = K.Prefix(
                        p.layers, p.positions, p.start, band=keep
                    )
        right, checked = dict.fromkeys(conditions, 0), False
        for q in version["choices"]:
            for shift in shifts:
                text, gold = ask(q, shift)
                ids = chat(tok, "x", text)[stub:]
                if not checked:
                    assert ids == chat(tok, record, text)[len(block) :]
                    checked = True
                n = len(options(q))
                for cond in conditions:
                    if cond == "none":
                        pick, logit = choose(None, chat(tok, "", text), n)
                    else:
                        pick, logit = choose(prefixes[cond], ids, n)
                    right[cond] += pick == gold
                    rows.append(
                        {
                            "document": name,
                            "question": q["No"],
                            "shift": shift,
                            "condition": cond,
                            "gold": gold,
                            "pick": pick,
                            "correct": pick == gold,
                            "logits": logit,
                        }
                    )
        del prefixes
        if model.device.type == "cuda":
            torch.cuda.empty_cache()
        asked = len(version["choices"]) * len(shifts)
        print(
            name,
            "tokens",
            len(block),
            "asked",
            asked,
            " ".join(f"{c} {right[c]}" for c in conditions),
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        out["summary"] = {
            c: {
                "right": sum(r["correct"] for r in rows if r["condition"] == c),
                "asked": sum(r["condition"] == c for r in rows),
            }
            for c in conditions
        }
        out["rows"] = rows
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--data", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--documents", default="")
    m.add_argument("--width", type=int, default=320)
    m.set_defaults(func=cmd_manifest)
    s = sub.add_parser("score")
    s.add_argument("--manifest", required=True)
    s.add_argument("--split", default="docs")
    s.add_argument("--documents", default="")
    s.add_argument("--model", required=True)
    s.add_argument("--revision", required=True)
    s.add_argument("--device", default="cuda")
    s.add_argument("--prefix", action="append", default=[], metavar="NAME=DIR")
    s.add_argument("--texts", action="append", default=[], metavar="FILE")
    s.add_argument("--text-band", action="append", default=[], metavar="A-B")
    s.add_argument("--only", default="", help="text names, comma separated")
    s.add_argument("--text-view", action="store_true")
    s.add_argument("--view-sep", default="\n\nNotes on the record above:\n")
    s.add_argument("--shifts", default="0,2")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_score)
    args = ap.parse_args()
    func = args.func
    del args.func
    func(args)


if __name__ == "__main__":
    main()
