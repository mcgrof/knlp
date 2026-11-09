# SPDX-License-Identifier: MIT
"""Reader qualification on the paired-record task.

Answers every development probe greedily, without thinking, at most 32
new tokens, under four conditions:

- full_text: record as the system message and the question, one pass;
- full_kv: the record's system block prefilled alone, its KV cache kept,
  then the question continued at the next logical position;
- empty: the question alone;
- shuffled: another family's record (same split and version).

Admission (plan thresholds, engineering criteria): full_text and full_kv
each reach at least 95% answer accuracy, at least 90% paired-version
correctness and at least 90% accuracy on each probe kind; empty and
shuffled stay at or below 25% answer accuracy.

usage: python -m research.kv_compactor.qualify --manifest m.json
           --model Qwen/Qwen3-0.6B --out out.json [--split dev]
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import torch

from . import synth as S

CONDITIONS = ("full_text", "full_kv", "empty", "shuffled")


def chat(tok, record, question):
    msgs = ([{"role": "system", "content": record}] if record else []) + [
        {"role": "user", "content": question}
    ]
    ids = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    return list(ids["input_ids"] if hasattr(ids, "input_ids") else ids)


def system_block(tok, record):
    ids = tok.apply_chat_template(
        [{"role": "system", "content": record}],
        tokenize=True,
        add_generation_prompt=False,
    )
    return list(ids["input_ids"] if hasattr(ids, "input_ids") else ids)


@torch.no_grad()
def greedy(model, ids, max_new, eos, past=None, start=0):
    """Greedy decoding from ``ids`` continuing a cache at logical ``start``."""
    from transformers import DynamicCache

    cache = past if past is not None else DynamicCache()
    x = torch.tensor([ids], device=model.device)
    out = []
    pos = start
    for _ in range(max_new):
        n = x.shape[1]
        logits = model(
            input_ids=x,
            past_key_values=cache,
            position_ids=torch.arange(pos, pos + n, device=model.device)[None],
            use_cache=True,
        ).logits[0, -1]
        pos += n
        t = int(logits.argmax())
        if t in eos:
            break
        out.append(t)
        x = torch.tensor([[t]], device=model.device)
    return out


@torch.no_grad()
def prefix_cache(model, ids):
    from transformers import DynamicCache

    cache = DynamicCache()
    x = torch.tensor([ids], device=model.device)
    model(
        input_ids=x,
        past_key_values=cache,
        position_ids=torch.arange(len(ids), device=model.device)[None],
        use_cache=True,
    )
    return cache


def run(manifest, split, model_name, revision, device, max_new=32):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, dtype=torch.bfloat16
    ).to(device)
    model.eval()
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    fams = manifest["splits"][split]
    rows = []
    t0 = time.time()
    for fi, fam in enumerate(fams):
        other = fams[(fi + 1) % len(fams)]
        for vi, version in enumerate(fam["versions"]):
            record = version["record"]
            block = system_block(tok, record)
            for probe in version["probes"]:
                q = probe["question"]
                answers = {}
                full = chat(tok, record, q)
                assert full[: len(block)] == block, "system block is not a prefix"
                answers["full_text"] = greedy(model, full, max_new, eos)
                cache = prefix_cache(model, block)
                answers["full_kv"] = greedy(
                    model,
                    full[len(block) :],
                    max_new,
                    eos,
                    past=cache,
                    start=len(block),
                )
                answers["empty"] = greedy(model, chat(tok, None, q), max_new, eos)
                answers["shuffled"] = greedy(
                    model, chat(tok, other["versions"][vi]["record"], q), max_new, eos
                )
                for cond, ids in answers.items():
                    text = tok.decode(ids, skip_special_tokens=True)
                    rows.append(
                        {
                            "family": fam["family_id"],
                            "version": vi,
                            "probe": probe["probe_id"],
                            "kind": probe["kind"],
                            "condition": cond,
                            "answer": text,
                            "gold": probe["gold"],
                            "correct": S.score(text, probe),
                        }
                    )
    seconds = time.time() - t0
    return (
        rows,
        seconds,
        {
            "model": model_name,
            "revision": revision,
            "torch": torch.__version__,
            "peak_mib": (
                torch.cuda.max_memory_allocated() // 2**20
                if torch.cuda.is_available()
                else None
            ),
        },
    )


def summarize(rows):
    out = {}
    for cond in CONDITIONS:
        rs = [r for r in rows if r["condition"] == cond]
        by_kind = collections.defaultdict(list)
        for r in rs:
            by_kind[r["kind"]].append(r["correct"])
        pairs = collections.defaultdict(list)
        for r in rs:
            pairs[r["probe"]].append(r["correct"])
        out[cond] = {
            "answers": len(rs),
            "accuracy": sum(r["correct"] for r in rs) / len(rs),
            "by_kind": {k: sum(v) / len(v) for k, v in by_kind.items()},
            "paired": sum(all(v) for v in pairs.values()) / len(pairs),
            "pairs": len(pairs),
        }
    gate = {
        "full_text_and_kv": all(
            out[c]["accuracy"] >= 0.95
            and out[c]["paired"] >= 0.90
            and min(out[c]["by_kind"].values()) >= 0.90
            for c in ("full_text", "full_kv")
        ),
        "controls_at_or_below_25pct": all(
            out[c]["accuracy"] <= 0.25 for c in ("empty", "shuffled")
        ),
    }
    gate["qualified"] = all(gate.values())
    return out, gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    rows, seconds, env = run(
        manifest, args.split, args.model, args.revision, args.device
    )
    summary, gate = summarize(rows)
    result = {
        "manifest_digest": manifest["digest"],
        "split": args.split,
        "environment": env,
        "seconds": seconds,
        "summary": summary,
        "gate": gate,
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({"summary": summary, "gate": gate, "seconds": seconds}, indent=1))


if __name__ == "__main__":
    main()
