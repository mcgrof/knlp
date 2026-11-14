"""Multiple-choice score when layers keep different rows of a record.

A stored prefix can hold another number of rows in every layer. This
command measures what such a prefix would score without building one:
the reader gets the exact rows of the whole record in every layer,
and a mask hides rows from chosen layers. Hiding a row from a layer
equals leaving it out of that layer's store, because a later token
reads a stored row only through the attention of that layer.

A condition names the document rows that each layer keeps. The
template rows stay in every layer.

  full          every row in every layer (no mask)
  none          no record at all
  template      the template rows only
  A-B           layers A to B-1 keep every document row; the other
                layers keep none
  A-B:R         layers A to B-1 keep R rows: the template rows and
                the document rows with the largest mean attention of
                that layer while the reader repeats the record
  X+Y           the rows of X and the rows of Y
  A-B:R@RULEn   as A-B:R, but only n key-value heads of a layer keep
                a document row. RULE is top, low, rnd, own or deal
                (see ``recon.head_mask``); ``0-16:2048@own4`` keeps
                each of the 2048 rows in the 4 heads that give that
                row the most attention
  A-B:R@CELLn   the storage of A-B:R@ownn, R rows times n heads in
                every layer, given to the cells (one row in one head
                of one layer) by another rule. CELL is each, cell,
                grid, cap, spot or peak (see ``recon.head_mask``)
  ~COND, ^COND  as COND, with the score in a form that gives every
                head of a layer the same weight before the rows are
                chosen: ``~`` divides by the mean of the head, ``^``
                takes the place of the row in its head (see
                ``recon.head_form``)

``0-28:2048`` on a 28-layer reader keeps the rows of the ``layer``
way of ``rowpick``. ``--lead FILE=NAME`` puts a short text of the
record, text NAME of a ``textnote`` file, before every question in
the user turn, so that a condition reads the text and its rows
together; ``none`` then reads the text alone. ``--repeat-scores
DIR`` reads the repeat score of each record from ``DIR/<record>.pt``
and writes it there first if the file is not there (see
``recon.kept_scores``), so that two runs keep the same rows.
``--check N`` compares the masked reader with stored rows on the
first N questions of every record. The two agree to rounding:
about 1e-4 of a logit with ``--float32``, and up to about one logit
at the 16-bit precision of the normal reader.

  python -m research.kv_compactor.layermask --manifest M.json \
      --model NAME --revision REV --conds 0-4,12-16,0-28:2048 \
      --out score.json
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from . import kvpath as K
from . import recon as C
from . import replay as R
from .choice import LETTERS, ask, options
from .qualify import chat, system_block
from .train import load_reader


def check(model, mask, source, scores, protected, ids, letters, rows):
    """Largest difference of the option logits between the masked
    reader and the same rows stored: no mask, the template rows,
    ``rows`` rows per layer, and ``rows`` rows that differ by head.
    ``same`` compares a mask by head that keeps equal rows in every
    head with the mask by layer."""
    per = scores.mean(1)
    layers, n = per.shape
    heads = source.layers[0][0].shape[1]
    assert heads == scores.shape[1], (heads, scores.shape)

    def read(prefix, keep):
        mask.keep = keep
        logit = K.forward(model, prefix, ids)[0][-1].float()[letters]
        mask.keep = None
        return logit

    index = C.scored_index(per[:, None].float(), protected, rows)
    by_head = C.scored_index(scores.float(), protected, rows)
    keep_head = torch.zeros(layers, heads, n, dtype=torch.bool)
    keep_head.scatter_(2, by_head, True)
    by_layer = C.band_mask(f"0-{layers}:{rows}", per, protected)
    pairs = {
        "full": (
            read(source, None),
            read(source, torch.ones(layers, n, dtype=torch.bool)),
        ),
        "template": (
            read(K.select(source, torch.tensor(protected)), None),
            read(source, C.band_mask("template", per, protected)),
        ),
        "rows": (
            read(K.select_heads(source, index.expand(-1, heads, -1).clone()), None),
            read(source, by_layer),
        ),
        "heads": (
            read(K.select_heads(source, by_head), None),
            read(source, keep_head),
        ),
        "same": (
            read(source, by_layer),
            read(source, by_layer[:, None].expand(-1, heads, -1).clone()),
        ),
    }
    return {k: float((a - b).abs().max()) for k, (a, b) in pairs.items()}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="docs")
    ap.add_argument("--documents", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--conds", required=True, help="conditions, comma separated")
    ap.add_argument("--shifts", default="0,1,2,3,4")
    ap.add_argument("--score-chunk", type=int, default=512)
    ap.add_argument("--check", type=int, default=0, metavar="N")
    ap.add_argument("--check-rows", type=int, default=2048)
    ap.add_argument("--check-tol", type=float, default=0.0, metavar="LOGIT")
    ap.add_argument("--float32", action="store_true")
    ap.add_argument("--lead", default="", metavar="FILE=NAME")
    ap.add_argument("--repeat-scores", default="", metavar="DIR")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, _ = load_reader(args.model, args.revision, args.device)
    if args.float32:
        model.float()
    tol = args.check_tol or (1e-3 if args.float32 else 2.0)
    layers = model.config.num_hidden_layers
    letters = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(x) == 1 for x in letters), letters
    letters = [x[0] for x in letters]
    shifts = [int(s) for s in args.shifts.split(",")]
    conditions = args.conds.split(",")
    assert len(set(conditions)) == len(conditions), "a condition twice"
    for cond in conditions:
        if cond not in ("full", "none"):
            C.head_spec(cond[cond[:1] in C.SCORE_FORMS :], layers)
    stub = len(system_block(tok, "x"))
    lead = {}
    if args.lead:
        path, _, key = args.lead.rpartition("=")
        made = json.loads(Path(path).read_text())
        assert made["manifest_digest"] == manifest["digest"], "another manifest"
        lead = {d: e[key]["text"] for d, e in made["texts"].items()}
    mask = K.LayerMask(model)
    rows, t0 = [], time.time()
    out = {
        "manifest_digest": manifest["digest"],
        "identity": R.identity(model, tok, args.revision),
        "args": vars(args),
        "cells": {},
        "check": {},
        "lead": {},
    }

    def choose(prefix, ids, n, keep=None):
        mask.keep = keep
        logit = K.forward(model, prefix, ids)[0][-1].float()[letters[:n]]
        mask.keep = None
        return int(logit.argmax()), [round(float(x), 3) for x in logit]

    for fam in C._families(manifest, args.split, args.documents):
        name = fam["family_id"]
        version = fam["versions"][0]
        record = version["record"]
        block, protected, _, _ = C.template_rows(tok, record)
        assert block == system_block(tok, record)
        source = K.full_prefix(model, block)
        request, document = C.recon_ids(tok, record, block, protected)
        kept = Path(args.repeat_scores, f"{name}.pt") if args.repeat_scores else None
        repeat, repeat_sha = C.kept_scores(
            model, source, request + document, args.score_chunk, record, kept
        )
        heads = repeat.shape[1]
        keeps = {
            c: C.cond_mask(c, repeat, protected)
            for c in conditions
            if c not in ("full", "none")
        }
        document = torch.ones(source.rows, dtype=torch.bool)
        document[torch.tensor(protected)] = False
        out["cells"][name] = {
            "rows": source.rows,
            "template_rows": len(protected),
            "record_sha256": hashlib.sha256(record.encode()).hexdigest(),
            "repeat_sha256": repeat_sha,
            "kept": {c: int(k.sum()) for c, k in keeps.items() if k.dim() == 2},
            "head_cells": {
                c: int(k.sum()) * (heads if k.dim() == 2 else 1)
                for c, k in keeps.items()
            },
            "head_load": {
                c: k[:, :, document].sum(2).tolist()
                for c, k in keeps.items()
                if k.dim() == 3
            },
            "rows_held": {
                c: k[:, :, document].any(1).sum(1).tolist()
                for c, k in keeps.items()
                if k.dim() == 3
            },
            "head_score": [
                [round(float(x), 5) for x in layer]
                for layer in repeat[:, :, document].float().mean(2)
            ],
        }
        keeps = {c: k.to(model.device) for c, k in keeps.items()}
        before = ""
        if lead:
            before = lead[name] + "\n\n"
            out["lead"][name] = {
                "tokens": len(tok.encode(before, add_special_tokens=False)),
                "sha256": hashlib.sha256(before.encode()).hexdigest(),
            }
        right, worst = dict.fromkeys(conditions, 0), {}
        for qi, q in enumerate(version["choices"]):
            for shift in shifts:
                text, gold = ask(q, shift)
                text = before + text
                ids = chat(tok, "x", text)[stub:]
                if qi == 0 and shift == shifts[0]:
                    assert ids == chat(tok, record, text)[len(block) :]
                if qi < args.check and shift == shifts[0]:
                    got = check(
                        model,
                        mask,
                        source,
                        repeat,
                        protected,
                        ids,
                        letters,
                        min(args.check_rows, source.rows),
                    )
                    worst = {k: max(v, worst.get(k, 0.0)) for k, v in got.items()}
                n = len(options(q))
                for cond in conditions:
                    if cond == "none":
                        pick, logit = choose(None, chat(tok, "", text), n)
                    else:
                        pick, logit = choose(source, ids, n, keeps.get(cond))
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
        del source, keeps, repeat
        if model.device.type == "cuda":
            torch.cuda.empty_cache()
        if args.check:
            out["check"][name] = worst
            print(name, "check", json.dumps(worst), flush=True)
            assert worst["full"] == 0.0, "the open mask changed the reader"
            assert max(worst.values()) <= tol, worst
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
    mask.remove()
    print("LAYERMASK", json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
