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

usage: python -m research.kv_compactor.direct --manifest m.json
           --replies replies.jsonl --families train-0000,train-0001
           --updates 240 --lr 0.02 --out direct.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from . import kvpath as K
from . import synth as S
from .diag import divergence
from .qualify import chat, system_block
from .train import MAX_NEW, kl_loss, load_reader, lr_at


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
            total += float(loss) / len(examples)
        for p in params:
            p.grad[:, :, 0] = 0  # the sink row stays exact
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not (math.isfinite(total) and bool(torch.isfinite(norm))):
            raise RuntimeError(f"update {update}: non-finite loss or gradient")
        opt.step()
        losses.append(total)
    sink_kept = all(
        torch.equal(p.detach()[:, :, 0], q[:, :, 0].float())
        for p, q in zip(prefix.keys, (k for k, _ in start.layers))
    )
    return prefix, source, losses, sink_kept


@torch.no_grad()
def score(model, tok, eos, prefix, source, record, probes, others):
    rows = []
    built = prefix(source)
    skip = len(system_block(tok, record))
    for probe in probes:
        ids = chat(tok, record, probe["question"])[skip:]
        reply = K.greedy(model, built, ids, MAX_NEW, eos)
        text = tok.decode(reply, skip_special_tokens=True)
        row = {"probe": probe["probe_id"], "answer": text}
        row["correct"] = S.score(text, probe)
        div = divergence(tok, probe["gold"], others[probe["probe_id"]]["gold"])
        if div is not None:
            common, own, other = div
            logits, _ = K.forward(model, built, ids + common)
            logp = torch.log_softmax(logits[-1].float(), -1)
            row["margin"] = float(logp[own] - logp[other])
        rows.append(row)
    return rows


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
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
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
            prefix, source, losses, sink_kept = fit_one(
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
                    "sink_kept": sink_kept,
                    "seconds": time.time() - t0,
                    "rows": rows,
                }
            )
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
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(
        "answers", result["answers"], "pairs", result["pairs_correct"], "of", len(pairs)
    )


if __name__ == "__main__":
    main()
