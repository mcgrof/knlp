# SPDX-License-Identifier: MIT
"""Fresh-process replay of compact prefixes.

export: build the compact prefix of every requested family version,
save it (safetensors payload plus a manifest with the reader identity,
logical positions, continuation start, source and checkpoint digests)
and answer every probe from the in-memory prefix.

consume: a new process loads only the saved artifacts and the question
text, never the record, and answers every probe of every artifact.

compare: every consumer must answer every exported probe once, with
token-identical replies, from distinct processes other than the
exporter's; empty or partial consumers fail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from . import kvpath as K
from .qualify import chat, system_block
from .train import MAX_NEW, build_arm, load_reader


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _question_ids(tok, question):
    block = system_block(tok, "x")
    return chat(tok, "x", question)[len(block) :]


def identity(model, tok, revision):
    cfg = model.config
    return {
        "model": cfg._name_or_path,
        "revision": revision,
        "layers": cfg.num_hidden_layers,
        "kv_heads": cfg.num_key_value_heads,
        "head_dim": getattr(cfg, "head_dim", None),
        "rope_theta": K.rope_theta(cfg),
        "dtype": "bfloat16",
        "chat_template_sha256": hashlib.sha256(
            (tok.chat_template or "").encode()
        ).hexdigest(),
    }


@torch.no_grad()
def cmd_export(args):
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    state = torch.load(args.checkpoint, map_location="cpu")
    arm = build_arm(state["arm"], model, tok, manifest, args.slots, args.device)
    arm.load_state_dict(state["state"])
    arm.eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ident = identity(model, tok, args.revision)
    keys, answers = [], []
    fams = manifest["splits"][args.split][: args.families]
    for fam in fams:
        for vi, version in enumerate(fam["versions"]):
            name = f"{fam['family_id']}_v{vi}"
            block = system_block(tok, version["record"])
            prefix = arm(K.full_prefix(model, block))
            tensors = {}
            for i, (k, v) in enumerate(prefix.layers):
                tensors[f"key.{i}"] = k[0].contiguous().cpu()
                tensors[f"value.{i}"] = v[0].contiguous().cpu()
            d = out / name
            d.mkdir(exist_ok=True)
            save_file(tensors, str(d / "payload.safetensors"))
            meta = {
                "identity": ident,
                "positions": prefix.positions.tolist(),
                "start": prefix.start,
                "rows": prefix.rows,
                "source_sha256": hashlib.sha256(version["record"].encode()).hexdigest(),
                "source_tokens": len(block),
                "checkpoint_sha256": _digest(Path(args.checkpoint)),
                "arm": state["arm"],
                "update": state.get("update"),
                "payload_sha256": _digest(d / "payload.safetensors"),
                "questions": [
                    {"probe": p["probe_id"], "question": p["question"]}
                    for p in version["probes"]
                ],
            }
            (d / "manifest.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
            for q in meta["questions"]:
                reply = K.greedy(
                    model, prefix, _question_ids(tok, q["question"]), MAX_NEW, eos
                )
                keys.append([name, q["probe"]])
                answers.append(
                    {"artifact": name, "probe": q["probe"], "reply_ids": reply}
                )
    index = {"process_id": os.getpid(), "expected": keys, "identity": ident}
    (out / "index.json").write_text(json.dumps(index, indent=1))
    (out / "live.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
    print(len(keys), "answers from", len(fams) * 2, "artifacts")


@torch.no_grad()
def cmd_consume(args):
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    ident = identity(model, tok, args.revision)
    root = Path(args.artifacts)
    rows = []
    for d in sorted(p for p in root.iterdir() if (p / "manifest.json").exists()):
        meta = json.loads((d / "manifest.json").read_text())
        if meta["identity"] != ident:
            raise RuntimeError(f"{d.name}: reader identity mismatch")
        if _digest(d / "payload.safetensors") != meta["payload_sha256"]:
            raise RuntimeError(f"{d.name}: payload digest mismatch")
        t = load_file(str(d / "payload.safetensors"), device=args.device)
        layers = [
            (t[f"key.{i}"][None], t[f"value.{i}"][None]) for i in range(ident["layers"])
        ]
        prefix = K.Prefix(layers, torch.tensor(meta["positions"]), meta["start"])
        if prefix.rows != meta["rows"] or len(meta["positions"]) != prefix.rows:
            raise RuntimeError(f"{d.name}: row count mismatch")
        for q in meta["questions"]:
            reply = K.greedy(
                model, prefix, _question_ids(tok, q["question"]), MAX_NEW, eos
            )
            rows.append(
                {
                    "artifact": d.name,
                    "probe": q["probe"],
                    "reply_ids": reply,
                    "source_tokens_processed": 0,
                    "cache_rows": prefix.rows,
                    "continuation_start": prefix.start,
                }
            )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "consumer.json").write_text(
        json.dumps({"process_id": os.getpid(), "answers": len(rows)}, indent=1)
    )
    print(len(rows), "answers")


def cmd_compare(args):
    root = Path(args.producer)
    index = json.loads((root / "index.json").read_text())
    expected = {tuple(k) for k in index["expected"]}
    live = {
        (r["artifact"], r["probe"]): r["reply_ids"]
        for r in map(json.loads, (root / "live.jsonl").read_text().splitlines())
    }
    problems, consumers, pids = [], [], []
    if not expected or set(live) != expected:
        problems.append("the producer's expected set is empty or incomplete")
    for c in args.consumers:
        c = Path(c)
        rec = json.loads((c / "consumer.json").read_text())
        pids.append(rec["process_id"])
        rows = [json.loads(l) for l in (c / "answers.jsonl").read_text().splitlines()]
        keys = [(r["artifact"], r["probe"]) for r in rows]
        if not rows:
            problems.append(f"{c.name} answered nothing")
        if len(set(keys)) != len(keys):
            problems.append(f"{c.name} answered a probe twice")
        if set(keys) != expected:
            problems.append(
                f"{c.name} answered {len(set(keys) & expected)} of {len(expected)}"
            )
        same = sum(
            r["reply_ids"] == live.get((r["artifact"], r["probe"])) for r in rows
        )
        dirty = sum(r["source_tokens_processed"] != 0 for r in rows)
        if dirty:
            problems.append(f"{c.name} processed source tokens")
        consumers.append({"dir": str(c), "answers": len(rows), "token_identical": same})
    if len(set(pids)) != len(pids) or index["process_id"] in pids or len(pids) < 2:
        problems.append("consumers are not two distinct fresh processes")
    ok = not problems and all(c["token_identical"] == len(expected) for c in consumers)
    verdict = {
        "expected": len(expected),
        "consumers": consumers,
        "problems": problems,
        "pass": ok,
    }
    Path(args.out).write_text(json.dumps(verdict, indent=1))
    print(json.dumps(verdict, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="Qwen/Qwen3-1.7B")
    common.add_argument(
        "--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    )
    common.add_argument("--device", default="cuda")
    common.add_argument("--slots", type=int, default=64)
    p = sub.add_parser("export", parents=[common])
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--families", type=int, default=8)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export)
    p = sub.add_parser("consume", parents=[common])
    p.add_argument("--artifacts", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_consume)
    p = sub.add_parser("compare")
    p.add_argument("--producer", required=True)
    p.add_argument("--consumers", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
