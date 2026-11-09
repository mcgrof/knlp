# SPDX-License-Identifier: MIT
"""Directly optimized compact prefixes: a tiny capacity control.

For each version of each requested training family, one 64-row prefix
is optimized on its own: it starts from the untrained compactor's
output for that record, keeps the first (sink) row frozen, and trains
every other key and value directly on that record's verified replies
with the screen's objective (token-mean forward KL from the full-record
reader, full vocabulary, every reply token and end-of-turn). AdamW,
betas 0.9/0.95, no weight decay, clip 1.0, 5% warmup then cosine, one
update per pass over the record's replies. This is a fitting control,
not a cartridge recipe: if the prefixes answer both versions of a
family correctly, 64 rows can hold this tiny problem for this reader.

``--save DIR`` writes each fitted prefix for a fresh-process replay
(``replay.py consume`` and ``compare``): the tensors the reader
consumed, the float32 parameters, reference logits, and a manifest
with the reader identity, layout, positions, the first-row digest and
the expected answers. No normalization is applied at save or load.

usage: python -m research.kv_compactor.direct --manifest m.json
           --replies replies.jsonl --families train-0000,train-0001
           --updates 240 --lr 0.02 --out direct.json [--save DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch

from . import kvpath as K
from . import replay as R
from . import synth as S
from .qualify import chat, system_block
from .train import MAX_NEW, kl_loss, load_reader, lr_at


def first_row(prefix, start, source):
    """Whether the first (sink) row survived the fit, for keys and
    values: the float32 parameters against the starting prefix, and the
    tensors the reader consumes against the source's own first row."""
    built = prefix(source)

    def same(a, b, which):
        return all(
            torch.equal(x[which][:, :, 0], y[which][:, :, 0])
            for x, y in zip(a.layers, b.layers)
        )

    return {
        "parameter_keys_equal_start": all(
            torch.equal(p.detach()[:, :, 0], k[:, :, 0].float())
            for p, (k, _) in zip(prefix.keys, start.layers)
        ),
        "parameter_values_equal_start": all(
            torch.equal(p.detach()[:, :, 0], v[:, :, 0].float())
            for p, (_, v) in zip(prefix.values, start.layers)
        ),
        "keys_equal_source": same(built, source, 0),
        "values_equal_source": same(built, source, 1),
    }


def fit_one(model, tok, record, examples, updates, lr, device):
    source = K.full_prefix(model, system_block(tok, record))
    with torch.no_grad():
        start = K.Compactor(model.config, 64, "v2").to(device, torch.float32)(source)
    prefix = K.FixedPrefix(start).to(device)
    params = list(prefix.parameters())
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    losses = []
    for update in range(updates):
        for g in opt.param_groups:
            g["lr"] = lr_at(update, updates, lr)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for question, reply_ids in examples:
            loss, _, _ = kl_loss(model, prefix, tok, record, question, reply_ids)
            (loss / len(examples)).backward()
            total += float(loss.detach()) / len(examples)
        for p in params:
            p.grad[:, :, 0] = 0  # the sink row stays exact
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not (math.isfinite(total) and bool(torch.isfinite(norm))):
            raise RuntimeError(f"update {update}: non-finite loss or gradient")
        opt.step()
        losses.append(total)
    return prefix, source, losses, first_row(prefix, start, source)


@torch.no_grad()
def score(model, tok, eos, prefix, source, record, probes, others):
    rows = []
    built = prefix(source)
    skip = len(system_block(tok, record))
    for probe in probes:
        ids = chat(tok, record, probe["question"])[skip:]
        reply = K.greedy(model, built, ids, MAX_NEW, eos)
        text = tok.decode(reply, skip_special_tokens=True)
        row = {"probe": probe["probe_id"], "answer": text, "reply_ids": reply}
        row["correct"] = S.score(text, probe)
        margin = R.log_odds(
            model, tok, built, ids, probe["gold"], others[probe["probe_id"]]["gold"]
        )
        if margin is not None:
            row["margin"] = margin
        rows.append(row)
    return rows


@torch.no_grad()
def save(d, model, tok, ident, prefix, source, version, others, rows, fit):
    """One fitted prefix as a replay artifact; returns its manifest."""
    from safetensors.torch import save_file

    d.mkdir(parents=True, exist_ok=True)
    built = prefix(source)
    record = version["record"]
    skip = len(system_block(tok, record))
    payload = R.write_prefix(d, built)
    fitted = {f"key.{i}": p.detach()[0].cpu() for i, p in enumerate(prefix.keys)}
    fitted.update(
        {f"value.{i}": p.detach()[0].cpu() for i, p in enumerate(prefix.values)}
    )
    save_file(fitted, str(d / "fitted_float32.safetensors"))
    by_probe = {r["probe"]: r for r in rows}
    logits, questions = {}, []
    for j, probe in enumerate(version["probes"]):
        ids = chat(tok, record, probe["question"])[skip:]
        if ids != R._question_ids(tok, probe["question"]):
            raise RuntimeError("the question tokens depend on the record")
        reply = by_probe[probe["probe_id"]]["reply_ids"]
        logits[f"logits.{j}"] = R.reference_logits(model, built, ids, reply).cpu()
        questions.append(
            {
                "probe": probe["probe_id"],
                "question": probe["question"],
                "kind": probe["kind"],
                "gold": probe["gold"],
                "distractors": probe["distractors"],
                "other_gold": others[probe["probe_id"]]["gold"],
                "reference_reply_ids": reply,
            }
        )
    save_file(logits, str(d / "logits.safetensors"))
    meta = {
        "kind": "directly fitted prefix",
        "identity": ident,
        "tokenizer": {"name": ident["model"], "revision": ident["revision"]},
        "layout": {
            "tensors": "key.<layer> and value.<layer>",
            "shape": [ident["kv_heads"], built.rows, ident["head_dim"]],
            "keys": "rotary position applied at the logical positions",
            "row_0": "the source's first row, copied exactly",
            "other_rows": "optimized directly, not copied from the source",
            "normalization": "none at save or load",
        },
        "positions": built.positions.tolist(),
        "start": built.start,
        "rows": built.rows,
        "source_sha256": hashlib.sha256(record.encode()).hexdigest(),
        "source_tokens": skip,
        "fit": fit,
        "sink_sha256": R.sink_digest(source.layers),
        "payload_sha256": payload,
        "fitted_float32_sha256": R._digest(d / "fitted_float32.safetensors"),
        "logits_sha256": R._digest(d / "logits.safetensors"),
        "logits_dtype": str(next(iter(logits.values())).dtype),
        "questions": questions,
        "producer_correct": sum(r["correct"] for r in rows),
    }
    (d / "manifest.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--replies", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--families", required=True)
    ap.add_argument("--updates", type=int, default=240)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=61031)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default="", help="directory for replay artifacts")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    ident = R.identity(model, tok, args.revision)
    live, same_text = [], True
    replies = [json.loads(l) for l in Path(args.replies).read_text().splitlines()]
    fams = {f["family_id"]: f for f in manifest["splits"]["train"]}
    result = {"manifest_digest": manifest["digest"], "args": vars(args), "sources": []}
    for fid in args.families.split(","):
        fam = fams[fid]
        for vi, version in enumerate(fam["versions"]):
            questions = {p["probe_id"]: p["question"] for p in version["probes"]}
            examples = [
                (questions[r["probe"]], r["reply_ids"])
                for r in replies
                if r["family"] == fid and r["version"] == vi
            ]
            t0 = time.time()
            prefix, source, losses, sink = fit_one(
                model,
                tok,
                version["record"],
                examples,
                args.updates,
                args.lr,
                args.device,
            )
            others = {p["probe_id"]: p for p in fam["versions"][1 - vi]["probes"]}
            rows = score(
                model,
                tok,
                eos,
                prefix,
                source,
                version["record"],
                version["probes"],
                others,
            )
            result["sources"].append(
                {
                    "family": fid,
                    "version": vi,
                    "examples": len(examples),
                    "loss_first": losses[0],
                    "loss_last10": sum(losses[-10:]) / 10,
                    "sink_kept": all(sink.values()),
                    "first_row": sink,
                    "seconds": time.time() - t0,
                    "rows": rows,
                }
            )
            same_text &= all(
                others[p["probe_id"]]["question"] == p["question"]
                for p in version["probes"]
            )
            if args.save:
                name = f"{fid}_v{vi}"
                fit = {
                    "seed": args.seed,
                    "lr": args.lr,
                    "updates": args.updates,
                    "examples": len(examples),
                    "loss_first": losses[0],
                    "loss_last10": sum(losses[-10:]) / 10,
                    "first_row": sink,
                }
                save(
                    Path(args.save) / name,
                    model,
                    tok,
                    ident,
                    prefix,
                    source,
                    version,
                    others,
                    rows,
                    fit,
                )
                live += [
                    {
                        "artifact": name,
                        "probe": r["probe"],
                        "reply_ids": r["reply_ids"],
                        "correct": r["correct"],
                        "margin": r.get("margin"),
                    }
                    for r in rows
                ]
            print(
                fid,
                vi,
                f"loss {losses[0]:.3f} -> {losses[-1]:.3f}",
                sum(r["correct"] for r in rows),
                "of",
                len(rows),
                flush=True,
            )
    pairs = {}
    for s in result["sources"]:
        for r in s["rows"]:
            pairs.setdefault(r["probe"], []).append(r["correct"])
    if any(len(v) != 2 for v in pairs.values()):
        raise RuntimeError("incomplete pairs")
    result["answers"] = sum(sum(v) for v in pairs.values())
    result["pairs_correct"] = sum(all(v) for v in pairs.values())
    result["pairs"] = len(pairs)
    result["questions_same_in_both_versions"] = same_text
    Path(args.out).write_text(json.dumps(result, indent=1))
    if args.save:
        index = {
            "process_id": os.getpid(),
            "expected": [[r["artifact"], r["probe"]] for r in live],
            "identity": ident,
            "answers": result["answers"],
            "pairs_correct": result["pairs_correct"],
            "pairs": result["pairs"],
            "questions_same_in_both_versions": same_text,
        }
        root = Path(args.save)
        (root / "index.json").write_text(json.dumps(index, indent=1))
        (root / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in live))
    print(
        "answers", result["answers"], "pairs", result["pairs_correct"], "of", len(pairs)
    )


if __name__ == "__main__":
    main()
