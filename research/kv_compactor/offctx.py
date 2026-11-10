# SPDX-License-Identifier: MIT
"""Off-context check for compact prefixes.

``select``: answer a frozen question panel with no context and keep the
fact and instruction items the reader gets right; that subset is frozen
before any compactor is trained. ``score``: answer the subset with no
context and after each requested prefix built from a few development
records; report accuracy per condition. With ``--artifacts`` the
prefixes are saved artifacts read from disk, the first ``--per-arm`` of
each arm, next to the exact full cache of the same records, and the
output lists every reply so that a reader can score a part of the
panel. Greedy, no thinking, 64 new tokens; the panel's own frozen
scorer decides correctness.

usage:
  python -m research.kv_compactor.offctx select --panel p.json \
      --scorer score_panel.py --out subset.json
  python -m research.kv_compactor.offctx score --panel subset.json \
      --scorer score_panel.py --manifest m.json --records 4 \
      [--arm name=checkpoint ...] --out out.json
  python -m research.kv_compactor.offctx score --panel subset.json \
      --scorer score_panel.py --manifest m.json --split dev \
      --artifacts DIR [--match REGEX] [--per-arm 16] --out out.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import torch

from . import kvpath as K
from . import replay as R
from .qualify import chat, system_block
from .train import build_arm, load_reader


def scorer(path):
    spec = importlib.util.spec_from_file_location("score_panel", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def answer(model, tok, eos, prefix, question):
    ids = chat(tok, None, question)
    if prefix is not None:
        # the question continues the record's system block; the chat
        # template's own opening is already in the prefix
        block = system_block(tok, "x")
        ids = chat(tok, "x", question)[len(block) :]
    reply = K.greedy(model, prefix, ids, 64, eos)
    return tok.decode(reply, skip_special_tokens=True)


def built(args, S, tok, model, eos, panel, manifest, out):
    """Prefixes built here from compactor checkpoints."""
    records = [
        f["versions"][0]["record"] for f in manifest["splits"]["dev"][: args.records]
    ]
    arms = {}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        state = torch.load(path, map_location="cpu")
        arm = build_arm(state["arm"], model, tok, manifest, args.slots, args.device)
        arm.load_state_dict(state["state"])
        arms[name] = arm.eval()
    out |= {"full_kv": []} | {n: [] for n in arms}
    for record in records:
        source = K.full_prefix(model, system_block(tok, record))
        prefixes = {"full_kv": source} | {n: a(source) for n, a in arms.items()}
        for name, prefix in prefixes.items():
            for row in panel:
                out[name].append(
                    S.correct(row, answer(model, tok, eos, prefix, row["question"]))
                )


def saved(args, S, tok, model, eos, panel, manifest, out, answers):
    """Prefixes read from saved artifacts, and the exact full cache of
    each record they were made from. Every reply is added to
    ``answers`` with its artifact, condition and question."""
    records = {
        hashlib.sha256(v["record"].encode()).hexdigest(): v["record"]
        for fam in manifest["splits"][args.split]
        for v in fam["versions"]
    }
    ident = R.identity(model, tok, args.revision)
    found = R.artifact_dirs(Path(args.artifacts))
    if args.match:
        found = [f for f in found if re.search(args.match, f[0])]
    taken, asked = {}, set()
    for name, d in found:
        meta = json.loads((d / "manifest.json").read_text())
        arm = meta.get("arm", name.split("/")[0])
        if taken.get(arm, 0) >= args.per_arm:
            continue
        taken[arm] = taken.get(arm, 0) + 1
        if meta["identity"] != ident:
            raise RuntimeError(f"{name}: reader identity mismatch")
        if R._digest(d / "payload.safetensors") != meta["payload_sha256"]:
            raise RuntimeError(f"{name}: payload digest mismatch")
        prefixes = {arm: R.read_prefix(d, meta, ident["layers"], args.device)}
        if meta["source_sha256"] not in asked:
            asked.add(meta["source_sha256"])
            record = records[meta["source_sha256"]]
            prefixes["full_kv"] = K.full_prefix(model, system_block(tok, record))
        for cond, prefix in prefixes.items():
            got = []
            for row in panel:
                text = answer(model, tok, eos, prefix, row["question"])
                got.append(bool(S.correct(row, text)))
                answers.append(
                    {
                        "artifact": name,
                        "source_sha256": meta["source_sha256"],
                        "condition": cond,
                        "id": row["id"],
                        "correct": got[-1],
                        "answer": text,
                    }
                )
            out.setdefault(cond, []).extend(got)
            print(name, cond, f"{sum(got)}/{len(got)}", flush=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "score"])
    ap.add_argument("--panel", required=True)
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--records", type=int, default=4)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--artifacts", help="saved artifacts to score")
    ap.add_argument("--match", default="", help="regex on the artifact name")
    ap.add_argument("--per-arm", type=int, default=16)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    S = scorer(args.scorer)
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    panel = json.loads(Path(args.panel).read_text())
    if args.mode == "select":
        rows = []
        for row in panel:
            if row["kind"] == "absent":
                continue
            text = answer(model, tok, eos, None, row["question"])
            rows.append({"row": row, "answer": text, "correct": S.correct(row, text)})
        subset = [r["row"] for r in rows if r["correct"]]
        Path(args.out).write_text(json.dumps(subset, indent=1, sort_keys=True))
        Path(args.out + ".answers.json").write_text(json.dumps(rows, indent=1))
        print(len(subset), "of", len(rows), "kept")
        return
    manifest = json.loads(Path(args.manifest).read_text())
    out = {"empty": []}
    answers = []
    for row in panel:
        text = answer(model, tok, eos, None, row["question"])
        out["empty"].append(bool(S.correct(row, text)))
        answers.append(
            {
                "artifact": None,
                "source_sha256": None,
                "condition": "empty",
                "id": row["id"],
                "correct": out["empty"][-1],
                "answer": text,
            }
        )
    if args.artifacts:
        saved(args, S, tok, model, eos, panel, manifest, out, answers)
    else:
        built(args, S, tok, model, eos, panel, manifest, out)
    summary = {
        k: {"correct": sum(v), "total": len(v), "accuracy": sum(v) / len(v)}
        for k, v in out.items()
    }
    Path(args.out).write_text(
        json.dumps(
            {
                "args": vars(args),
                "records": args.records,
                "summary": summary,
                "answers": answers,
            },
            indent=1,
        )
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
