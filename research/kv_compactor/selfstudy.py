# SPDX-License-Identifier: MIT
"""A compact prefix fitted to one record from the record alone.

The reader first holds the whole record and produces practice material
about it. A small set of key-value rows is then trained so that the
reader, holding only those rows, gives the same next-token
distributions on that material. Nothing about an evaluation question,
its answer or the other version of a record enters the fit: ``study``
and ``fit`` take the record text and the reader only. The evaluation
questions are read after the fit, to score it.

practice material (``--tasks``):
  repeat  the request to repeat the context; the forced reply is the
          record's own tokens
  quote   a short run of words found in exactly one line of the
          record; the forced reply is that whole line
  ask     the reader writes a question about the record (sampled) and
          then answers it greedily, both with the whole record
  target  a run of one to three words found in exactly one line of
          the record is given as a wanted answer; the reader writes a
          question for it and then answers that question, both
          greedily and with the whole record. An example is kept only
          when the answer contains the wanted words.
  pair    two short runs of rare words from one line of the record:
          the reader writes a question that mentions the first and
          has the second as its answer, then answers it, both with
          the whole record. A word is rare when it occurs in at most
          a quarter of the lines. An example is kept only when the
          question has the first run and not the second, and the
          answer has the second. A greedy question that fails is
          retried with sampled ones (``--pair-tries``).

``--holdout N`` sets aside every Nth quote, ask, target and pair
example of a record. The fit never reads them; their KL after the fit measures
how well the prefix carries over to practice it did not see, with no
evaluation question involved. ``--marks`` records that KL and the
answers at the listed update counts. ``--anchor`` adds a pull toward
the starting rows.

The objective is the token-mean forward KL from the full-record reader
over every reply token and the end of turn, averaged over the examples
of an update. AdamW, betas 0.9/0.95, no weight decay, clip 1.0, 5%
warmup then cosine. Row 0 stays the source's own first row.

start (``--init``):
  scored  template rows and the best rows of the reconstruction score
  recent  template rows and the last document rows
  random  template rows and document rows drawn at random

``--save DIR`` writes each fitted prefix in the layout of
``recon.py export`` (``DIR/<name>/<family>_v<i>``), so ``replay.py
consume`` and ``recon.py table`` read it without the record text.

usage: python -m research.kv_compactor.selfstudy --manifest m.json
           --split train --families train-0000,train-0001
           --tasks repeat,quote,ask --out fit.json [--save DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import kvpath as K
from . import recon as C
from . import replay as R
from . import synth as S
from .qualify import chat
from .train import MAX_NEW, load_reader, lr_at

TASKS = ("repeat", "quote", "ask", "target", "pair")
ASK = (
    "Write one short question that the context above answers. Write the question only."
)
QUOTE = 'Quote the full line of the context that contains "{}".'
TARGET = (
    "Write one short question about the context above whose answer is "
    '"{}". Write the question only.'
)


class Rows(torch.nn.Module):
    """Trainable key-value rows that start as a given prefix."""

    def __init__(self, init: K.Prefix):
        super().__init__()
        self.keys = torch.nn.ParameterList(
            torch.nn.Parameter(k.detach().float().clone()) for k, _ in init.layers
        )
        self.values = torch.nn.ParameterList(
            torch.nn.Parameter(v.detach().float().clone()) for _, v in init.layers
        )
        self.start, self.dtype = init.start, init.layers[0][0].dtype

    def forward(self) -> K.Prefix:
        rows = self.keys[0].shape[2]
        return K.Prefix(
            [
                (k.to(self.dtype), v.to(self.dtype))
                for k, v in zip(self.keys, self.values)
            ],
            torch.arange(rows),
            self.start,
        )


def quote_cues(record: str, count: int, rng: random.Random):
    """``count`` (cue, line) pairs: a run of two to four words that
    occurs in exactly one line of the record. Lines take turns."""
    lines = [l for l in record.split("\n") if l.strip()]
    out, order = [], []
    for _ in range(40 * count):
        if len(out) == count:
            break
        if not order:
            order = rng.sample(range(len(lines)), len(lines))
        line = lines[order.pop()]
        words = line.split()
        n = rng.randint(2, 4)
        if len(words) < n:
            continue
        at = rng.randrange(len(words) - n + 1)
        cue = " ".join(words[at : at + n]).strip(".,;:")
        if cue and sum(cue in l for l in lines) == 1 and (cue, line) not in out:
            out.append((cue, line))
    return out


PAIR = (
    'Write one short question about the context above that mentions "{}" '
    'and whose answer is "{}". Write the question only.'
)


def content_spans(record: str):
    """Per line of the record, its runs of rare words. A word is rare
    when it occurs in at most a quarter of the lines. A run ends at
    punctuation, has at most three words and is kept only when it
    occurs in exactly one line."""
    lines = [l for l in record.split("\n") if l.strip()]
    edge = ".,;:!?()\"'"
    words = [l.split() for l in lines]
    seen = {}
    for ws in words:
        for w in {x.strip(edge) for x in ws}:
            seen[w] = seen.get(w, 0) + 1
    limit = max(1, len(lines) // 4)
    out = []
    for ws in words:
        spans, run = [], []

        def flush():
            span = " ".join(run)
            if run and len(run) <= 3 and sum(span in l for l in lines) == 1:
                if span not in spans:
                    spans.append(span)
            run.clear()

        for w in ws:
            c = w.strip(edge)
            if c and seen[c] <= limit:
                if w[:1] in edge:
                    flush()
                run.append(c)
                if w[-1:] in edge:
                    flush()
            else:
                flush()
        flush()
        out.append(spans)
    return out


def span_pairs(record: str, count: int, rng: random.Random):
    """``count`` ordered pairs of content spans of the same line; the
    lines take turns."""
    per = []
    for spans in content_spans(record):
        pairs = [(a, b) for a in spans for b in spans if a != b]
        rng.shuffle(pairs)
        if pairs:
            per.append(pairs)
    out = []
    while per and len(out) < count:
        rng.shuffle(per)
        for pairs in per:
            if len(out) < count:
                out.append(pairs.pop())
        per = [p for p in per if p]
    return out


def target_spans(record: str, count: int, rng: random.Random):
    """``count`` wanted answers: a run of one to three words that
    occurs in exactly one line of the record. Lines take turns, and in
    a line the run that covers the most words not yet used wins."""
    lines = [l for l in record.split("\n") if l.strip()]
    words = [l.split() for l in lines]
    used = [set() for _ in lines]
    out, seen, order = [], set(), []
    for _ in range(40 * count):
        if len(out) == count:
            break
        if not order:
            order = rng.sample(range(len(lines)), len(lines))
        i = order.pop()
        n = rng.choice((1, 1, 2, 2, 3))
        starts = list(range(len(words[i]) - n + 1))
        rng.shuffle(starts)
        best, pick = 0, None
        for at in starts:
            span = " ".join(words[i][at : at + n]).strip(".,;:")
            if not span or span in seen or sum(span in l for l in lines) != 1:
                continue
            new = len(set(range(at, at + n)) - used[i])
            if new > best:
                best, pick = new, (at, span)
        if pick is None:
            continue
        used[i] |= set(range(pick[0], pick[0] + n))
        seen.add(pick[1])
        out.append(pick[1])
    return out


@torch.no_grad()
def sample(model, prefix, ids, max_new, eos, gen, top_p=0.95):
    """Nucleus sampling at temperature 1 continuing ``prefix``; the
    draw is made on the CPU from ``gen``."""
    from transformers import DynamicCache

    cache, phys, pos = K.to_cache(prefix), prefix.rows, prefix.start
    assert isinstance(cache, DynamicCache)
    x = torch.tensor([ids], device=model.device)
    out = []
    for _ in range(max_new):
        n = x.shape[1]
        logits = model(
            input_ids=x,
            past_key_values=cache,
            position_ids=torch.arange(pos, pos + n, device=model.device)[None],
            cache_position=torch.arange(phys, phys + n, device=model.device),
            use_cache=True,
        ).logits[0, -1]
        pos += n
        phys += n
        p, order = torch.softmax(logits.float(), -1).cpu().sort(descending=True)
        keep = (p.cumsum(0) - p) < top_p
        t = int(order[torch.multinomial(p * keep, 1, generator=gen)])
        if t in eos:
            break
        out.append(t)
        x = torch.tensor([[t]], device=model.device)
    return out


@torch.no_grad()
def study(
    model,
    tok,
    eos,
    record,
    block,
    source,
    tasks,
    quotes,
    asks,
    seed,
    targets=0,
    holdout=0,
    pairs=0,
    pair_tries=2,
):
    """The practice examples of one record, each with the full-record
    reader's logits at every reply position. Every ``holdout``-th
    quote, ask, target and pair example is marked ``held``."""
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    digest = hashlib.sha256(record.encode()).hexdigest()
    rng = random.Random(f"{seed}:{digest}")
    gen = torch.Generator().manual_seed(rng.getrandbits(63))
    skip = len(block)
    todo = []
    if "repeat" in tasks:
        _, protected, _, _ = C.template_rows(tok, record)
        request, document = C.recon_ids(tok, record, block, protected)
        todo.append(("repeat", C.REQUEST, request, document + [stop]))
    if "quote" in tasks:
        for cue, line in quote_cues(record, quotes, rng):
            q = QUOTE.format(cue)
            reply = tok.encode(line, add_special_tokens=False) + [stop]
            todo.append(("quote", q, chat(tok, record, q)[skip:], reply))
    if "ask" in tasks:
        seen, ids = set(), chat(tok, record, ASK)[skip:]
        for _ in range(3 * asks):
            if len(seen) == asks:
                break
            q = tok.decode(
                sample(model, source, ids, MAX_NEW, eos, gen), skip_special_tokens=True
            ).strip()
            if not q or q in seen:
                continue
            seen.add(q)
            prompt = chat(tok, record, q)[skip:]
            reply = K.greedy(model, source, prompt, MAX_NEW, eos)
            if len(reply) < MAX_NEW:
                reply = reply + [stop]
            todo.append(("ask", q, prompt, reply))
    dropped = 0
    if "target" in tasks:
        seen = set()
        for span in target_spans(record, targets, rng):
            ids = chat(tok, record, TARGET.format(span))[skip:]
            q = tok.decode(
                K.greedy(model, source, ids, MAX_NEW, eos), skip_special_tokens=True
            ).strip()
            if not q or q in seen:
                dropped += 1
                continue
            prompt = chat(tok, record, q)[skip:]
            reply = K.greedy(model, source, prompt, MAX_NEW, eos)
            said = tok.decode(reply, skip_special_tokens=True)
            if S.normalize(span) not in S.normalize(said):
                dropped += 1
                continue
            seen.add(q)
            if len(reply) < MAX_NEW:
                reply = reply + [stop]
            todo.append(("target", q, prompt, reply))
    if "pair" in tasks:
        seen = set()
        for a, b in span_pairs(record, pairs, rng):
            ids = chat(tok, record, PAIR.format(a, b))[skip:]
            na, nb = S.normalize(a), S.normalize(b)
            kept = False
            for attempt in range(1 + pair_tries):
                if attempt == 0:
                    out = K.greedy(model, source, ids, MAX_NEW, eos)
                else:
                    out = sample(model, source, ids, MAX_NEW, eos, gen)
                q = tok.decode(out, skip_special_tokens=True).strip()
                nq = S.normalize(q)
                if not q or q in seen or na not in nq or nb in nq:
                    continue
                prompt = chat(tok, record, q)[skip:]
                reply = K.greedy(model, source, prompt, MAX_NEW, eos)
                said = tok.decode(reply, skip_special_tokens=True)
                if nb not in S.normalize(said):
                    continue
                seen.add(q)
                if len(reply) < MAX_NEW:
                    reply = reply + [stop]
                todo.append(("pair", q, prompt, reply))
                kept = True
                break
            dropped += not kept
    examples, count = [], {}
    for task, text, prompt, reply in todo:
        logits, _ = K.forward(model, source, prompt + reply)
        n = count[task] = count.get(task, 0) + 1
        examples.append(
            {
                "task": task,
                "text": text,
                "prompt": prompt,
                "reply": reply,
                "teacher": logits[len(prompt) - 1 : -1].clone(),
                "held": bool(holdout) and task != "repeat" and n % holdout == 0,
            }
        )
    return examples, dropped


def kl(model, prefix, ex):
    student, _ = K.forward(model, prefix, ex["prompt"] + ex["reply"])
    s_logp = F.log_softmax(student[len(ex["prompt"]) - 1 : -1].float(), -1)
    t_logp = F.log_softmax(ex["teacher"].float(), -1)
    return (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean()


@torch.no_grad()
def mean_kl(model, prefix, examples):
    by = {}
    for ex in examples:
        name = ex["task"] + (":held" if ex["held"] else "")
        by.setdefault(name, []).append(float(kl(model, prefix, ex)))
    return {t: sum(v) / len(v) for t, v in by.items()}


def start_rows(model, tok, record, block, source, init, rows, seed):
    """The starting prefix: exact source rows, one set per layer and
    key-value head, the template rows always among them."""
    _, protected, _, _ = C.template_rows(tok, record)
    layers, heads = len(source.layers), source.layers[0][0].shape[1]
    if init == "scored":
        request, document = C.recon_ids(tok, record, block, protected)
        scores = C.recon_scores(model, source, request + document)
        index = C.scored_index(scores, protected, rows)
    elif init == "recent":
        index = C.recent_index(source.rows, protected, rows, layers, heads)
    else:
        g = torch.Generator().manual_seed(seed)
        scores = torch.rand(layers, heads, source.rows, generator=g)
        index = C.scored_index(scores, protected, rows)
    return K.select_heads(source, index)


def fit(
    model,
    start,
    examples,
    updates,
    per_update,
    lr,
    seed,
    anchor=0.0,
    marks=(),
    on_mark=None,
):
    """Train the rows on the examples that are not held out.
    ``anchor`` weights the mean squared distance to the starting rows,
    in units of each tensor's mean square."""
    examples = [e for e in examples if not e["held"]]
    arm = Rows(start).to(model.device)
    params = list(arm.parameters())
    first = [p.detach().clone() for p in params]
    scale = [float(p.pow(2).mean()) for p in first]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng, order, losses = random.Random(seed), [], []
    for update in range(updates):
        for g in opt.param_groups:
            g["lr"] = lr_at(update, updates, lr)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(per_update):
            if not order:
                order = rng.sample(range(len(examples)), len(examples))
            loss = kl(model, arm(), examples[order.pop()]) / per_update
            loss.backward()
            total += float(loss.detach())
        if anchor:
            pull = sum(
                (p - q).pow(2).mean() / s for p, q, s in zip(params, first, scale)
            )
            (anchor * pull / len(params)).backward()
        for p in params:
            p.grad[:, :, 0] = 0  # the first row stays exact
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not (math.isfinite(total) and bool(torch.isfinite(norm))):
            raise RuntimeError(f"update {update}: non-finite loss or gradient")
        opt.step()
        losses.append(total)
        if on_mark and update + 1 in marks:
            with torch.no_grad():
                on_mark(update + 1, arm())
    return arm, losses


@torch.no_grad()
def answer(model, tok, eos, prefix, questions):
    rows = []
    for q in questions:
        ids = R._question_ids(tok, q["question"])
        reply = K.greedy(model, prefix, ids, MAX_NEW, eos)
        text = tok.decode(reply, skip_special_tokens=True)
        rows.append(
            {
                "probe": q["probe"],
                "kind": q["kind"],
                "reply_ids": reply,
                "answer": text,
                "correct": S.score(text, q),
                "margin": R.log_odds(
                    model, tok, prefix, ids, q["gold"], q["other_gold"]
                ),
            }
        )
    return rows


@torch.no_grad()
def save(
    d, model, tok, ident, name, prefix, record, block, questions, rows, fit_meta, logits
):
    from safetensors.torch import save_file

    d.mkdir(parents=True, exist_ok=True)
    payload = R.write_prefix(d, prefix)
    meta = {
        "identity": ident,
        "arm": name,
        "kind": "prefix fitted to the record alone",
        "positions": list(range(prefix.rows)),
        "row_layout": "fitted rows; the listed positions are labels only",
        "start": prefix.start,
        "rows": prefix.rows,
        "source_sha256": hashlib.sha256(record.encode()).hexdigest(),
        "source_tokens": len(block),
        "fit": fit_meta,
        "sink_sha256": R.sink_digest(prefix.layers),
        "payload_sha256": payload,
        "payload_bytes": (d / "payload.safetensors").stat().st_size,
        "questions": [dict(q) for q in questions],
    }
    by = {r["probe"]: r for r in rows}
    saved = {}
    for j, q in enumerate(meta["questions"]):
        q["reference_reply_ids"] = by[q["probe"]]["reply_ids"]
        if logits:
            ids = R._question_ids(tok, q["question"])
            ref = R.reference_logits(model, prefix, ids, q["reference_reply_ids"])
            saved[f"logits.{j}"] = ref.contiguous().cpu()
    if logits:
        save_file(saved, str(d / "logits.safetensors"))
        meta["logits_sha256"] = R._digest(d / "logits.safetensors")
    (d / "manifest.json").write_text(json.dumps(meta, indent=1, sort_keys=True))


def totals(rows):
    pairs = {}
    for r in rows:
        pairs.setdefault((r["kind"], r["probe"]), []).append(r["correct"])
    out = {
        "answers": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "pairs": len(pairs),
        "pairs_correct": sum(len(v) == 2 and all(v) for v in pairs.values()),
    }
    for kind in sorted({k for k, _ in pairs}):
        vs = [v for (k, _), v in pairs.items() if k == kind]
        out[f"correct_{kind}"] = sum(sum(v) for v in vs)
        out[f"answers_{kind}"] = sum(len(v) for v in vs)
        out[f"pairs_correct_{kind}"] = sum(len(v) == 2 and all(v) for v in vs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="train")
    ap.add_argument("--families", default="", help="comma list; empty: all")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--init", choices=("scored", "recent", "random"), default="scored")
    ap.add_argument("--tasks", default="repeat,quote,ask")
    ap.add_argument("--quotes", type=int, default=24)
    ap.add_argument("--asks", type=int, default=24)
    ap.add_argument("--targets", type=int, default=64)
    ap.add_argument("--pairs", type=int, default=128)
    ap.add_argument("--pair-tries", type=int, default=2)
    ap.add_argument("--holdout", type=int, default=0)
    ap.add_argument("--anchor", type=float, default=0.0)
    ap.add_argument("--marks", default="", help="comma list of update counts")
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--per-update", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=61031)
    ap.add_argument("--name", default="fitted")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default="", help="directory for saved prefixes")
    ap.add_argument("--logits-families", default="")
    ap.add_argument(
        "--save-start", action="store_true", help="also save the starting rows"
    )
    args = ap.parse_args()
    tasks = args.tasks.split(",")
    assert all(t in TASKS for t in tasks), tasks
    marks = [int(m) for m in args.marks.split(",") if m]
    torch.manual_seed(args.seed)
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    ident = R.identity(model, tok, args.revision)
    fams = C._families(manifest, args.split, args.families)
    keep_logits = set(filter(None, args.logits_families.split(",")))
    out = {
        "manifest_digest": manifest["digest"],
        "identity": ident,
        "args": vars(args),
        "records": [],
    }
    fitted, started, live = [], [], []
    for fam in fams:
        for vi, version in enumerate(fam["versions"]):
            record, name = version["record"], f"{fam['family_id']}_v{vi}"
            questions = C._questions(version, fam["versions"][1 - vi])
            t0 = time.perf_counter()
            block, _, _, _ = C.template_rows(tok, record)
            source = K.full_prefix(model, block)
            examples, dropped = study(
                model,
                tok,
                eos,
                record,
                block,
                source,
                tasks,
                args.quotes,
                args.asks,
                args.seed,
                args.targets,
                args.holdout,
                args.pairs,
                args.pair_tries,
            )
            trace = []

            def mark(update, prefix):
                got = answer(model, tok, eos, prefix, questions)
                held = [e for e in examples if e["held"]]
                trace.append(
                    {
                        "update": update,
                        "kl": mean_kl(model, prefix, held),
                        "correct": sum(r["correct"] for r in got),
                        "margin": sum(r["margin"] or 0.0 for r in got) / len(got),
                    }
                )

            start = start_rows(
                model, tok, record, block, source, args.init, args.rows, args.seed
            )
            t1 = time.perf_counter()
            first = mean_kl(model, start, examples)
            before = answer(model, tok, eos, start, questions)
            arm, losses = fit(
                model,
                start,
                examples,
                args.updates,
                args.per_update,
                args.lr,
                args.seed,
                args.anchor,
                marks,
                mark,
            )
            t2 = time.perf_counter()
            with torch.no_grad():
                prefix = arm()
            last = mean_kl(model, prefix, examples)
            rows = answer(model, tok, eos, prefix, questions)
            same_first = all(
                torch.equal(a[0][:, :, 0], b[0][:, :, 0])
                and torch.equal(a[1][:, :, 0], b[1][:, :, 0])
                for a, b in zip(prefix.layers, source.layers)
            )
            fit_meta = {
                "tasks": tasks,
                "init": args.init,
                "examples": {t: sum(e["task"] == t for e in examples) for t in tasks},
                "held": sum(e["held"] for e in examples),
                "targets_dropped": dropped,
                "anchor": args.anchor,
                "updates": args.updates,
                "per_update": args.per_update,
                "lr": args.lr,
                "seed": args.seed,
                "kl_start": first,
                "kl_end": last,
                "first_row_is_source": same_first,
            }
            for r in rows:
                r.update(family=fam["family_id"], version=vi, condition=args.name)
            for r in before:
                r.update(family=fam["family_id"], version=vi, condition="start")
            fitted += rows
            started += before
            out["records"].append(
                {
                    "family": fam["family_id"],
                    "version": vi,
                    "fit": fit_meta,
                    "loss_first": losses[0],
                    "loss_last10": sum(losses[-10:]) / 10,
                    "seconds": {"study": t1 - t0, "fit": t2 - t1},
                    "practice": [
                        {
                            "task": e["task"],
                            "text": e["text"],
                            "reply": tok.decode(e["reply"], skip_special_tokens=True),
                            "held": e["held"],
                        }
                        for e in examples
                        if e["task"] != "repeat"
                    ],
                    "trace": trace,
                    "start_correct": sum(r["correct"] for r in before),
                    "correct": sum(r["correct"] for r in rows),
                }
            )
            if args.save:
                keep = fam["family_id"] in keep_logits
                saved = [(args.name, prefix, rows, fit_meta)]
                if args.save_start:
                    saved.append(("start", start, before, {"init": args.init}))
                for arm_name, rows_kv, got, meta in saved:
                    save(
                        Path(args.save) / arm_name / name,
                        model,
                        tok,
                        ident,
                        arm_name,
                        rows_kv,
                        record,
                        block,
                        questions,
                        got,
                        meta,
                        keep,
                    )
                    live += [
                        {
                            "artifact": f"{arm_name}/{name}",
                            "probe": r["probe"],
                            "kind": r["kind"],
                            "reply_ids": r["reply_ids"],
                            "answer": r["answer"],
                            "correct": r["correct"],
                            "margin": r["margin"],
                            "has_logits": keep,
                        }
                        for r in got
                    ]
            print(
                name,
                "kl",
                {t: f"{first[t]:.3f}->{last[t]:.3f}" for t in first},
                "answers",
                f"{sum(r['correct'] for r in before)}->{sum(r['correct'] for r in rows)}",
                f"of {len(rows)}",
                f"{t1 - t0:.0f}s+{t2 - t1:.0f}s",
                [(m["update"], m["correct"]) for m in trace],
                flush=True,
            )
            del examples, arm, source
    out["summary"] = {"start": totals(started), args.name: totals(fitted)}
    out["rows"] = started + fitted
    Path(args.out).write_text(json.dumps(out, indent=1))
    if args.save:
        root = Path(args.save)
        scored = R._scored(live, {})
        index = {
            "process_id": os.getpid(),
            "expected": [[r["artifact"], r["probe"]] for r in live],
            "identity": ident,
            "manifest_digest": manifest["digest"],
            "split": args.split,
            "answers": len(live),
            "correct": scored["correct"],
            "pairs_correct": scored["pairs_correct"],
            "pairs": scored["pairs"],
        }
        (root / "index.json").write_text(json.dumps(index, indent=1))
        (root / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in live))
    print(json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
