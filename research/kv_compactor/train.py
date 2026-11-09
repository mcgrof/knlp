# SPDX-License-Identifier: MIT
"""Train and evaluate a source-conditioned KV compactor and its
source-independent control on the paired-record task.

Subcommands:

- prepare: the frozen reader answers every training probe from the full
  record (greedy, no thinking); replies that the scorer rejects are
  logged and dropped. Both learned arms train on the same replies.
- train: one arm, ``compactor`` (a Still layer per reader layer reading
  the record's KV cache) or ``fixed`` (one learned prefix shared by all
  records). Each update averages ``accum`` question-answer examples
  drawn uniformly; the loss is the token-mean forward KL from the
  full-record reader to the reader on the compact prefix, over the full
  vocabulary, on every reply token and the end-of-turn token. The rate
  for update n is set before update n: linear warmup over the first 5%
  from rate/warmup, then cosine decay to zero. Checkpoints at the
  requested updates; ``--profile`` times warmup and timed updates only.
- evaluate: greedy answers on a split's probes under the requested
  conditions; per-probe rows plus accuracy and paired correctness.

Every training receipt records presentations, unique examples and
scored tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import kvpath as K
from . import synth as S
from .qualify import chat, system_block

MAX_NEW = 32


def load_reader(name, revision, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    return tok, model, eos


def probes_of(manifest, split):
    for fam in manifest["splits"][split]:
        for vi, version in enumerate(fam["versions"]):
            for probe in version["probes"]:
                yield fam, vi, version["record"], probe


# ---------------------------------------------------------------- prepare


def cmd_prepare(args):
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    kept, rejected = [], []
    t0 = time.time()
    for fam, vi, record, probe in probes_of(manifest, "train"):
        ids = chat(tok, record, probe["question"])
        reply = K.greedy(model, None, ids, MAX_NEW, eos)
        text = tok.decode(reply, skip_special_tokens=True)
        row = {
            "family": fam["family_id"],
            "version": vi,
            "probe": probe["probe_id"],
            "kind": probe["kind"],
            "reply": text,
        }
        if S.score(text, probe) and len(reply) < MAX_NEW:
            kept.append(row | {"reply_ids": reply + [end]})
        else:
            rejected.append(row | {"gold": probe["gold"]})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    (out / "rejected.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejected))
    receipt = {
        "manifest_digest": manifest["digest"],
        "model": args.model,
        "revision": args.revision,
        "kept": len(kept),
        "rejected": len(rejected),
        "reply_tokens": sum(len(r["reply_ids"]) for r in kept),
        "seconds": time.time() - t0,
    }
    (out / "prepare.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt, indent=1))


# ------------------------------------------------------------------ train


def lr_at(update, updates, peak, warmup_frac=0.05):
    """Rate used by update ``update`` (0-based)."""
    warmup = max(1, round(warmup_frac * updates))
    if update < warmup:
        return peak * (update + 1) / warmup
    progress = (update - warmup) / max(1, updates - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def build_arm(arm, model, tok, manifest, slots, device):
    if arm == "compactor":
        return K.Compactor(model.config, slots).to(device, torch.float32)
    # the shared prefix starts as the untrained compactor's output on the
    # first training record, so both arms start from the same kind of rows
    record = manifest["splits"]["train"][0]["versions"][0]["record"]
    source = K.full_prefix(model, system_block(tok, record))
    init = K.Compactor(model.config, slots).to(device, torch.float32)
    with torch.no_grad():
        start = init(source)
    return K.FixedPrefix(start).to(device)


def example_ids(tok, record, question, reply_ids):
    block = system_block(tok, record)
    full = chat(tok, record, question)
    assert full[: len(block)] == block
    return block, full[len(block) :], list(reply_ids)


def kl_loss(model, arm, tok, record, question, reply_ids):
    block, prompt, reply = example_ids(tok, record, question, reply_ids)
    with torch.no_grad():
        teacher, _ = K.forward(model, None, block + prompt + reply)
        t_logits = teacher[len(block) + len(prompt) - 1 : -1].float()
        source = K.full_prefix(model, block)
    prefix = arm(source)
    student, _ = K.forward(model, prefix, prompt + reply)
    s_logits = student[len(prompt) - 1 : -1].float()
    assert s_logits.shape == t_logits.shape
    t_logp = F.log_softmax(t_logits, -1)
    s_logp = F.log_softmax(s_logits, -1)
    kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1)
    return kl.mean(), len(reply)


def cmd_train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    replies = [
        json.loads(l) for l in Path(args.replies).read_text().splitlines() if l.strip()
    ]
    by_probe = {
        (f["family_id"], vi, p["probe_id"]): (v["record"], p["question"])
        for f in manifest["splits"]["train"]
        for vi, v in enumerate(f["versions"])
        for p in v["probes"]
    }
    arm = build_arm(args.arm, model, tok, manifest, args.slots, args.device)
    params = [p for p in arm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    updates = args.profile_warmup + args.profile_timed if args.profile else args.updates
    log = open(out / "train_log.jsonl", "a")
    presented, tokens, seen = 0, 0, set()
    times = []
    torch.cuda.reset_peak_memory_stats()
    for update in range(updates):
        t0 = time.time()
        rate = lr_at(update, args.updates, args.lr)
        for g in opt.param_groups:
            g["lr"] = rate
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.accum):
            r = replies[rng.randrange(len(replies))]
            record, question = by_probe[(r["family"], r["version"], r["probe"])]
            loss, n = kl_loss(model, arm, tok, record, question, r["reply_ids"])
            (loss / args.accum).backward()
            total += float(loss) / args.accum
            presented += 1
            tokens += n
            seen.add((r["family"], r["version"], r["probe"]))
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        finite = bool(torch.isfinite(norm)) and math.isfinite(total)
        if not finite:
            raise RuntimeError(f"update {update}: non-finite loss or gradient")
        opt.step()
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        log.write(
            json.dumps(
                {
                    "update": update,
                    "lr": rate,
                    "loss": total,
                    "grad_norm": float(norm),
                    "seconds": times[-1],
                }
            )
            + "\n"
        )
        log.flush()
        if not args.profile and (update + 1) in args.save_at:
            torch.save(
                {"arm": args.arm, "state": arm.state_dict(), "update": update + 1},
                out / f"{args.arm}_u{update + 1}.pt",
            )
    receipt = {
        "arm": args.arm,
        "seed": args.seed,
        "model": args.model,
        "revision": args.revision,
        "manifest_digest": manifest["digest"],
        "updates": updates,
        "accum": args.accum,
        "lr": args.lr,
        "slots": args.slots,
        "trainable_parameters": sum(p.numel() for p in params),
        "exposure": {
            "presentations": presented,
            "unique_examples": len(seen),
            "available_examples": len(replies),
            "scored_tokens": tokens,
        },
        "peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
    }
    if args.profile:
        timed = sorted(times[args.profile_warmup :])
        receipt["profile"] = {
            "warmup": args.profile_warmup,
            "timed": len(timed),
            "p50": timed[len(timed) // 2],
            "p95": timed[min(len(timed) - 1, int(0.95 * len(timed)))],
        }
    (out / f"receipt_{args.arm}{'_profile' if args.profile else ''}.json").write_text(
        json.dumps(receipt, indent=1)
    )
    print(json.dumps(receipt, indent=1))


# --------------------------------------------------------------- evaluate


def retrieved_text(record, question, budget, tok):
    """Record sentences ranked by word overlap with the question, kept in
    record order, up to ``budget`` tokens."""
    q = set(re.findall(r"[\w-]+", question.lower()))
    sents = [s for s in re.split(r"(?<=[.])\s+", record) if s.strip()]
    ranked = sorted(
        range(len(sents)),
        key=lambda i: -len(q & set(re.findall(r"[\w-]+", sents[i].lower()))),
    )
    chosen, used = [], 0
    for i in ranked:
        n = len(tok(sents[i], add_special_tokens=False).input_ids)
        if used + n > budget:
            continue
        chosen.append(i)
        used += n
    return " ".join(sents[i] for i in sorted(chosen))


def condition_prefix(cond, model, tok, arms, record, other_record):
    """The prefix (or None) and the record text placed in the prompt."""
    block = system_block(tok, record)
    if cond == "full_text":
        return None, record
    if cond == "empty":
        return None, None
    if cond == "full_kv":
        return K.full_prefix(model, block), record
    if cond == "sink_recent":
        source = K.full_prefix(model, block)
        rows = torch.cat(
            [
                torch.zeros(1, dtype=torch.long),
                torch.arange(source.rows - (arms["slots"] - 1), source.rows),
            ]
        )
        return K.select(source, rows), record
    name, _, which = cond.partition("@")
    arm = arms[name]
    src_record = other_record if which == "wrong" else record
    source = K.full_prefix(model, system_block(tok, src_record))
    with torch.no_grad():
        return arm(source), src_record


@torch.no_grad()
def cmd_evaluate(args):
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    arms = {"slots": args.slots}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        if path == "untrained":
            arm = K.Compactor(model.config, args.slots).to(args.device, torch.float32)
        else:
            state = torch.load(path, map_location="cpu")
            arm = build_arm(state["arm"], model, tok, manifest, args.slots, args.device)
            arm.load_state_dict(state["state"])
        arm.eval()
        arms[name] = arm
    fams = manifest["splits"][args.split]
    if args.families:
        fams = [f for f in fams if f["family_id"] in set(args.families.split(","))]
    rows = []
    t0 = time.time()
    for fi, fam in enumerate(fams):
        other = fams[(fi + 1) % len(fams)]
        for vi, version in enumerate(fam["versions"]):
            record = version["record"]
            for cond in args.conditions.split(","):
                if cond == "retrieved":
                    prefix = None
                else:
                    prefix, _ = condition_prefix(
                        cond, model, tok, arms, record, other["versions"][vi]["record"]
                    )
                for probe in version["probes"]:
                    q = probe["question"]
                    if cond == "full_text":
                        ids = chat(tok, record, q)
                    elif cond == "empty":
                        ids = chat(tok, None, q)
                    elif cond == "retrieved":
                        text = retrieved_text(record, q, args.slots, tok)
                        ids = chat(tok, text, q)
                    else:
                        block = system_block(tok, record)
                        ids = chat(tok, record, q)[len(block) :]
                    reply = K.greedy(model, prefix, ids, MAX_NEW, eos)
                    text = tok.decode(reply, skip_special_tokens=True)
                    rows.append(
                        {
                            "family": fam["family_id"],
                            "version": vi,
                            "probe": probe["probe_id"],
                            "kind": probe["kind"],
                            "condition": cond,
                            "answer": text,
                            "reply_ids": reply,
                            "correct": S.score(text, probe),
                        }
                    )
    summary = {}
    for cond in args.conditions.split(","):
        rs = [r for r in rows if r["condition"] == cond]
        pairs = {}
        for r in rs:
            pairs.setdefault(r["probe"], []).append(r["correct"])
        kinds = {}
        for r in rs:
            kinds.setdefault(r["kind"], []).append(r["correct"])
        summary[cond] = {
            "answers": len(rs),
            "accuracy": sum(r["correct"] for r in rs) / max(1, len(rs)),
            "paired": sum(all(v) for v in pairs.values()) / max(1, len(pairs)),
            "by_kind": {k: sum(v) / len(v) for k, v in kinds.items()},
        }
    result = {
        "manifest_digest": manifest["digest"],
        "split": args.split,
        "arms": args.arm,
        "seconds": time.time() - t0,
        "summary": summary,
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", required=True)
    common.add_argument("--model", default="Qwen/Qwen3-1.7B")
    common.add_argument(
        "--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    )
    common.add_argument("--device", default="cuda")
    common.add_argument("--slots", type=int, default=64)

    p = sub.add_parser("prepare", parents=[common])
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", parents=[common])
    p.add_argument("--arm", choices=["compactor", "fixed"], required=True)
    p.add_argument("--replies", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=61031)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument(
        "--save-at",
        type=lambda s: {int(x) for x in s.split(",")},
        default={500, 1000, 2000},
    )
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-warmup", type=int, default=10)
    p.add_argument("--profile-timed", type=int, default=40)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", parents=[common])
    p.add_argument("--split", default="dev")
    p.add_argument("--families", default="")
    p.add_argument(
        "--arm", action="append", default=[], help="name=checkpoint or name=untrained"
    )
    p.add_argument("--conditions", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_evaluate)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
