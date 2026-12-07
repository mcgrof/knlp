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
  ``--init-version`` names the Still initializer (see kvpath.Compactor).
  Every update also writes, without touching any random-number stream,
  per-parameter-group gradient norms before clipping, the clipping
  multiplier, the actual parameter change and parameter norms, nonfinite
  gradient counts, the number of reader layers whose second-block
  cross-attention projections receive a gradient, and the KL split into
  the first answer-bearing token, the other reply tokens and the
  end-of-turn token (train_stats.jsonl). The objective is unchanged.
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

import os

import torch
import torch.nn.functional as F

from . import kvpath as K
from . import synth as S
from .qualify import chat, system_block

MAX_NEW = 32


def attn_implementation(name, revision):
    """The attention kernel the reader runs under. ``KV_ATTN_IMPL`` sets
    it; otherwise gpt-oss gets eager attention, the one kernel of its
    release that takes the per-layer float masks the store builds and
    carries the sink logits, and other readers keep their default."""
    from transformers import AutoConfig

    forced = os.environ.get("KV_ATTN_IMPL")
    if forced:
        return forced
    kind = AutoConfig.from_pretrained(name, revision=revision).model_type
    return "eager" if kind == "gpt_oss" else None


def load_reader(name, revision, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    impl = attn_implementation(name, revision)
    kwargs = {"attn_implementation": impl} if impl else {}
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16, **kwargs
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    eos = {tok.eos_token_id}
    shipped = getattr(model.generation_config, "eos_token_id", None)
    eos |= set(shipped) if isinstance(shipped, (list, tuple)) else {shipped}
    end = tok.convert_tokens_to_ids("<|im_end|>")
    if end is not None and end != tok.unk_token_id:
        eos.add(end)
    eos.discard(None)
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


def build_arm(arm, model, tok, manifest, slots, device, init_version="v1"):
    if arm == "compactor":
        return K.Compactor(model.config, slots, init_version).to(device, torch.float32)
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
    return kl.mean(), len(reply), kl.detach()


def fact_index(tok, reply_ids, gold):
    """Index of the reply token where the gold answer starts (0 if the
    gold text is not found)."""
    text = tok.decode(reply_ids, skip_special_tokens=True)
    at = text.find(gold)
    if at <= 0:
        return 0
    for i in range(len(reply_ids)):
        if len(tok.decode(reply_ids[: i + 1], skip_special_tokens=True)) > at:
            return i
    return 0


def group_of(name):
    """Parameter group: the parameter name without its reader-layer index."""
    name = re.sub(r"^layers\.\d+\.", "", name)
    return re.sub(r"^(keys|values)\.\d+$", r"\1", name)


class UpdateStats:
    """Per-group optimizer statistics; reads tensors only, no RNG."""

    LIVE = ("blocks.1.W_v.weight", "blocks.1.W_o.weight")

    def __init__(self, arm):
        self.named = [(n, p) for n, p in arm.named_parameters() if p.requires_grad]
        self.groups = sorted({group_of(n) for n, _ in self.named})

    @torch.no_grad()
    def before_clip(self):
        sq, bad, live = {}, {}, {}
        for n, p in self.named:
            g = group_of(n)
            grad = p.grad
            if grad is None:
                sq[g] = sq.get(g, 0.0)
                continue
            sq[g] = sq.get(g, 0.0) + float(grad.float().pow(2).sum())
            bad[g] = bad.get(g, 0) + int((~torch.isfinite(grad)).sum())
            if g in self.LIVE:
                live[g] = live.get(g, 0) + int(bool(grad.abs().max() > 0))
        self.snapshot = [p.detach().clone() for _, p in self.named]
        return {
            "grad": {g: math.sqrt(v) for g, v in sq.items()},
            "nonfinite": bad,
            "live_layers": live,
        }

    @torch.no_grad()
    def after_step(self):
        delta, norm = {}, {}
        for (n, p), old in zip(self.named, self.snapshot):
            g = group_of(n)
            delta[g] = delta.get(g, 0.0) + float((p - old).float().pow(2).sum())
            norm[g] = norm.get(g, 0.0) + float(p.float().pow(2).sum())
        self.snapshot = None
        return {
            "change": {g: math.sqrt(v) for g, v in delta.items()},
            "param": {g: math.sqrt(v) for g, v in norm.items()},
        }


def cmd_train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    replies = [
        json.loads(l) for l in Path(args.replies).read_text().splitlines() if l.strip()
    ]
    by_probe = {
        (f["family_id"], vi, p["probe_id"]): (v["record"], p["question"], p["gold"])
        for f in manifest["splits"]["train"]
        for vi, v in enumerate(f["versions"])
        for p in v["probes"]
    }
    arm = build_arm(
        args.arm, model, tok, manifest, args.slots, args.device, args.init_version
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.init_only:
        # the state every later checkpoint of this seed started from
        torch.save(
            {
                "arm": args.arm,
                "init_version": args.init_version,
                "state": arm.state_dict(),
                "update": 0,
            },
            out / f"{args.arm}_u0.pt",
        )
        return
    params = [p for p in arm.parameters() if p.requires_grad]
    stats = UpdateStats(arm)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    updates = args.profile_warmup + args.profile_timed if args.profile else args.updates
    log = open(out / "train_log.jsonl", "a")
    stats_log = open(out / f"train_stats_{args.arm}.jsonl", "a")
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
        split = {"first": [], "rest": [], "end": []}
        for _ in range(args.accum):
            r = replies[rng.randrange(len(replies))]
            record, question, gold = by_probe[(r["family"], r["version"], r["probe"])]
            loss, n, kl = kl_loss(model, arm, tok, record, question, r["reply_ids"])
            (loss / args.accum).backward()
            at = fact_index(tok, r["reply_ids"][:-1], gold)
            split["first"].append(float(kl[at]))
            split["rest"] += [float(x) for i, x in enumerate(kl[:-1]) if i != at]
            split["end"].append(float(kl[-1]))
            total += float(loss) / args.accum
            presented += 1
            tokens += n
            seen.add((r["family"], r["version"], r["probe"]))
        pre = stats.before_clip()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        finite = bool(torch.isfinite(norm)) and math.isfinite(total)
        if not finite:
            raise RuntimeError(f"update {update}: non-finite loss or gradient")
        opt.step()
        post = stats.after_step()
        torch.cuda.synchronize()
        stats_log.write(
            json.dumps(
                {
                    "update": update,
                    "clip_multiplier": min(1.0, 1.0 / (float(norm) + 1e-6)),
                    "kl": {k: sum(v) / len(v) if v else None for k, v in split.items()},
                    **pre,
                    **post,
                }
            )
            + "\n"
        )
        stats_log.flush()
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
                {
                    "arm": args.arm,
                    "init_version": args.init_version,
                    "state": arm.state_dict(),
                    "update": update + 1,
                },
                out / f"{args.arm}_u{update + 1}.pt",
            )
    receipt = {
        "arm": args.arm,
        "init_version": args.init_version,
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
    if cond in ("sink_recent", "sink_uniform"):
        rule = K.recent_rows if cond == "sink_recent" else K.uniform_rows
        source = K.full_prefix(model, block)
        return K.select(source, rule(source.rows, arms["slots"])), record
    # name@flag+flag: "wrong" reads another family's record, "nonorm"
    # skips the compactor's last normalization
    name, _, flags = cond.partition("@")
    flags = set(flags.split("+")) - {""}
    if flags - {"wrong", "nonorm"}:
        raise ValueError(f"unknown condition flags in {cond!r}")
    arm = arms[name]
    src_record = other_record if "wrong" in flags else record
    source = K.full_prefix(model, system_block(tok, src_record))
    with torch.no_grad():
        if "nonorm" in flags:
            return arm(source, final_norm=False), src_record
        return arm(source), src_record


def check_pairs(rows, expected):
    """Every expected probe has exactly one row for version 0 and one
    for version 1, and no other probe appears."""
    seen = {}
    for r in rows:
        seen.setdefault(r["probe"], []).append(r["version"])
    if set(seen) != set(expected):
        raise RuntimeError(
            f"pair rows cover {len(set(seen) & set(expected))} of "
            f"{len(expected)} expected probes, {len(set(seen) - set(expected))} extra"
        )
    bad = [p for p, v in seen.items() if sorted(v) != [0, 1]]
    if bad:
        raise RuntimeError(f"{len(bad)} probes lack exactly one row per version")


@torch.no_grad()
def cmd_evaluate(args):
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    arms = {"slots": args.slots}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        if path in ("untrained", "untrained-v2"):
            version = "v2" if path == "untrained-v2" else "v1"
            arm = K.Compactor(model.config, args.slots, version).to(
                args.device, torch.float32
            )
        else:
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
    expected = {p["probe_id"] for f in fams for v in f["versions"] for p in v["probes"]}
    summary = {}
    for cond in args.conditions.split(","):
        rs = [r for r in rows if r["condition"] == cond]
        check_pairs(rs, expected)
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
            "pairs": len(pairs),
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
        "--init-version",
        choices=["v1", "v2"],
        default="v2",
        help="Still initializer; v1 reproduces the November 2026 screen",
    )
    p.add_argument(
        "--save-at",
        type=lambda s: {int(x) for x in s.split(",")},
        default={500, 1000, 2000},
    )
    p.add_argument(
        "--init-only",
        action="store_true",
        help="save the seeded initial state as <arm>_u0.pt and stop",
    )
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-warmup", type=int, default=10)
    p.add_argument("--profile-timed", type=int, default=40)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", parents=[common])
    p.add_argument("--split", default="dev")
    p.add_argument("--families", default="")
    p.add_argument(
        "--arm",
        action="append",
        default=[],
        help="name=checkpoint, name=untrained (first initializer) or "
        "name=untrained-v2",
    )
    p.add_argument("--conditions", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_evaluate)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
