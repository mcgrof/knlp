# SPDX-License-Identifier: MIT
"""A compact prefix fitted to one record from the record alone.

The reader first holds the whole record and produces practice material
about it. A small set of key-value rows is then trained so that the
reader, holding only those rows, gives the same next-token
distributions on that material. Nothing about an evaluation question,
its answer or the other version of a record enters the fit: ``study``
and ``fit`` take the record text and the reader only. The evaluation
questions only score the rows, before and after the fit.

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
          when the answer contains the wanted words. With
          ``--target-samples N`` the reader also writes N sampled
          questions for the same wanted answer, so one fact is asked
          for in more than one way. With ``--target-strict`` a
          question that already contains the wanted words is not
          kept, so the kept question asks for them.
  pair    two short runs of rare words from one line of the record:
          the reader writes a question that mentions the first and
          has the second as its answer, then answers it, both with
          the whole record. A word is rare when it occurs in at most
          a quarter of the lines. An example is kept only when the
          question has the first run and not the second, and the
          answer has the second. A greedy question that fails is
          retried with sampled ones (``--pair-tries``). With
          ``--pair-single`` a question that names no other marked
          run of that line, so that it has one cue, is preferred; a
          question with more cues is used only when no attempt gives
          a one-cue question. A ``--pairs`` count above the number of
          ordered pairs uses every pair.
          ``--pair-rounds`` above one adds passes over the same
          pairs after the off task; a later pass samples every
          question and keeps at most one new wording per pair.
  off     the reader, with the whole record, writes ``--offs`` short
          questions or instructions that have nothing to do with the
          record and then answers each one greedily, also with the
          whole record. The prompts come from sampled lists of
          sixteen, so that the reader sees its earlier lines and
          writes different ones. A prompt that names a marked run of
          the record is not kept. This practice teaches the rows what
          the full-record reader does when the record is not asked
          about, so the rows do not change answers that the record
          itself leaves alone.

``--one-line`` drops a target or pair question that names a marked
run (a capital or a digit) of another line of the record, so a
practice question never joins two entries. A line with fewer than
two marked runs, such as a title, does not count. ``--reply-suffix``
adds a fixed text, such as a request for a short answer, to every
target and pair question when the reader answers it; the practice
prompt carries the same text. ``--reply-cap`` sets the most tokens of
such an answer. ``--any-reply`` keeps a target or pair question when
the answer does not contain the wanted span; the span then only
points the question at a place in the record. ``--batch N`` writes the
target and pair questions and their answers N at a time; 0 writes
them one at a time.

``--holdout N`` sets aside every Nth quote, ask, target, pair and
off example of a record. The fit never reads them; their KL after the
fit measures how well the prefix carries over to practice it did not
see, with no evaluation question involved. ``--marks`` records that KL
and, without ``--blind``, the answers at the listed update counts.
``--save-marks`` also saves the rows at every mark as ``NAME_u<N>``,
so one fit gives a prefix for each stopping point. ``--stop N`` ends
the fit after N updates of the ``--updates`` schedule; the rows are
those of the mark at N without the cost of the later updates.
``--anchor`` adds a pull toward the starting rows. ``--fit-seed``
changes only the order in which the fit reads its practice, so
fits that share one kept practice can differ in that order alone.

The objective is the token-mean forward KL from the full-record reader
over every reply token and the end of turn, averaged over the examples
of an update. AdamW, betas 0.9/0.95, no weight decay, clip 1.0, 5%
warmup then cosine. Row 0 stays the source's own first row.

start (``--init``):
  scored  template rows and the best rows of the reconstruction score
          (``--score-chunk N`` runs the scoring pass of a record with
          more than N tokens N tokens at a time; a record of many
          thousand tokens does not fit in memory in one pass)
  layer   as scored, but one row set per layer from the mean score
          of the layer's heads
  given   template rows and the best rows of a score read from
          ``--given DIR`` (``DIR/<record>.pt`` holds a dict of scores,
          ``--given-key`` names one; a [source rows] score gives one
          set for all layers and heads, a [layers, source rows] score
          one set per layer)
  recent  template rows and the last document rows
  random  template rows and document rows drawn at random

``--band SPEC`` gives every layer its own number of rows, in the
grammar of ``layermask.py``: ``0-16:3584`` keeps the 3584 best rows
in layers 0 to 15 and only the template rows in layers 16 and up;
``0-8:2048+8-16:5120`` joins two bands. It needs ``--init layer`` or
``given`` and replaces ``--rows``. The saved prefix carries the band,
and every reader in this package applies it.

``--blind`` builds without the evaluation questions: they are never
loaded and nothing is scored. ``replay.py attach`` then writes the
questions next to the saved rows without a model, and fresh readers
score them (``replay.py consume``, ``replay.py agree``). On a device
with repeatable arithmetic the saved rows of a blind build and a
scored build of the same record are the same bytes.

``--practice DIR`` keeps the practice of each record, with the
teacher's logits, in ``DIR/<family>_v<i>.pt``. A later run with the
same practice arguments reads it back and writes nothing new, so
fits that differ only in the rows, the holdout or the schedule share
one practice set. The file is large: the logits of every reply token.

``--chooses N`` adds five-option practice in the form that
``choice.py score`` asks. Up to N kept target and pair questions of
a record are used. For each one the reader, with the whole record,
writes four wrong answers next to its own answer; the five options
go in a drawn order, and the reader, again with the whole record,
answers with a letter. The example is that letter and the end of
turn, so the rows learn the letter distribution of the full-record
reader. An answer that has one bold span is cut to that span, and
every option starts with a capital and has no closing period, so the
right option differs less in form from the wrong ones. A question
whose own answer ran into the token cap or is yes or no, that has
fewer than four distinct wrong answers, or whose five-option answer
does not start with a letter, is left out. No
evaluation question is read; the only outside knowledge is that
questions will come with five lettered options. With ``--practice``
these examples are kept in ``DIR/<family>_v<i>_choose<N>.pt``.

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
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import choice as H
from . import kvpath as K
from . import recon as C
from . import replay as R
from . import synth as S
from .qualify import chat
from .train import MAX_NEW, load_reader, lr_at

TASKS = ("repeat", "quote", "ask", "target", "pair", "off")
ASK = (
    "Write one short question that the context above answers. Write the question only."
)
QUOTE = 'Quote the full line of the context that contains "{}".'
TARGET = (
    "Write one short question about the context above whose answer is "
    '"{}". Write the question only.'
)
OFF_LIST = 16
OFF = (
    f"Write {OFF_LIST} different short questions or instructions that have "
    "nothing to do with the context above, one per line. Use a different "
    "everyday subject for each line, such as arithmetic, spelling, words, "
    "science, geography or logic. One word or one number must be enough to "
    "answer each line. Write the lines only."
)


def list_lines(text: str):
    """The lines of a written list without their numbers or bullets."""
    out = []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", line).strip()
        if 8 <= len(line) <= 160:
            out.append(line)
    return out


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
        self.band = init.band

    def forward(self) -> K.Prefix:
        rows = self.keys[0].shape[2]
        return K.Prefix(
            [
                (k.to(self.dtype), v.to(self.dtype))
                for k, v in zip(self.keys, self.values)
            ],
            torch.arange(rows),
            self.start,
            band=self.band,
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


# A list here collects why each pair question was refused (diagnosis).
TRACE = None

PAIR = (
    'Write one short question about the context above that mentions "{}" '
    'and whose answer is "{}". Write the question only.'
)


def marked(word: str, after: str = "", first: bool = False) -> bool:
    """True for a word with a digit or a capital. The first word of a
    sentence has a capital in any case, so there it counts only when
    the word ``after`` it is marked too."""
    if any(ch.isdigit() for ch in word):
        return True
    if not word[:1].isupper():
        return False
    return not first or marked(after)


def content_spans(record: str, with_marks: bool = False):
    """Per line of the record, its runs of rare words. A word is rare
    when it occurs, in any case, in at most a quarter of the lines. A
    run ends at punctuation and where a marked word (``marked``) meets
    one that is not. It has at most three words and is kept only when
    it occurs in exactly one line. ``with_marks`` returns
    ``(span, is_marked)`` pairs."""
    lines = [l for l in record.split("\n") if l.strip()]
    edge = ".,;:!?()\"'"
    words = [l.split() for l in lines]
    seen = {}
    for ws in words:
        for w in {x.strip(edge).lower() for x in ws}:
            seen[w] = seen.get(w, 0) + 1
    limit = max(1, len(lines) // 4)
    out = []
    for ws in words:
        spans, run = [], []

        def flush():
            span = " ".join(w for w, _ in run)
            if run and len(run) <= 3 and sum(span in l for l in lines) == 1:
                if span not in [x for x, _ in spans]:
                    spans.append((span, run[0][1]))
            run.clear()

        for i, w in enumerate(ws):
            c = w.strip(edge)
            if c and seen[c.lower()] <= limit:
                first = i == 0 or ws[i - 1][-1:] in ".!?"
                after = ws[i + 1].strip(edge) if i + 1 < len(ws) else ""
                if w[-1:] in edge:
                    after = ""
                m = marked(c, after, first)
                if w[:1] in edge or (run and run[-1][1] != m):
                    flush()
                run.append((c, m))
                if w[-1:] in edge:
                    flush()
            else:
                flush()
        flush()
        out.append(spans if with_marks else [x for x, _ in spans])
    return out


def other_lines(record: str):
    """The test "does a question name an entry other than line ``i``":
    returns ``(line_of, mixes)``. ``line_of(text)`` is the index of the
    one record line that holds ``text`` (None when there is no such
    single line). ``mixes(question, i)`` is true when the question
    holds, as whole words, a marked run of another line. A line with
    fewer than two marked runs is a title, not an entry, and does not
    count."""
    lines = [l for l in record.split("\n") if l.strip()]
    per = [
        [S.normalize(x) for x, m in spans if m]
        for spans in content_spans(record, with_marks=True)
    ]
    per = [spans if len(spans) > 1 else [] for spans in per]

    def line_of(text):
        hits = [i for i, l in enumerate(lines) if text in l]
        return hits[0] if len(hits) == 1 else None

    def mixes(question, i):
        q = f" {S.normalize(question)} "
        return any(
            f" {x} " in q for j, spans in enumerate(per) if j != i for x in spans
        )

    return line_of, mixes


def withheld_lines(record: str, count: int, seed: int):
    """``count`` entry lines of the record whose practice is left out
    (a control). An entry is a line with two or more marked runs. The
    draw is its own, so the other draws of the study do not change."""
    if not count:
        return []
    entries = [
        i
        for i, spans in enumerate(content_spans(record, with_marks=True))
        if sum(m for _, m in spans) > 1
    ]
    digest = hashlib.sha256(record.encode()).hexdigest()
    rng = random.Random(f"withhold:{seed}:{digest}")
    return sorted(rng.sample(entries, min(count, len(entries))))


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
def generate(model, prefix, prompts, max_new, eos, gen=None, top_p=0.95, batch=32):
    """Continuations of several prompts after one prefix, ``batch`` at
    a time: greedy when ``gen`` is None, else nucleus sampling at
    temperature 1 with the draw made on the CPU from ``gen``. Prompts
    of one batch are padded on the left. A padded place is masked and
    every real token keeps its own position, so a prompt reads the
    same context as when it runs alone."""
    assert prefix is None or prefix.band is None, "no band here"
    from transformers import DynamicCache

    dev = model.device
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for at in range(0, len(order), batch):
        index = order[at : at + batch]
        chunk = [prompts[i] for i in index]
        b, width = len(chunk), max(len(p) for p in chunk)
        cache = DynamicCache()
        for i, (k, v) in enumerate(prefix.layers):
            cache.update(
                k.expand(b, -1, -1, -1).contiguous(),
                v.expand(b, -1, -1, -1).contiguous(),
                i,
            )
        rows, start = prefix.rows, prefix.start
        x = torch.zeros(b, width, dtype=torch.long, device=dev)
        pos = torch.zeros(b, width, dtype=torch.long, device=dev)
        mask = torch.ones(b, rows + width, dtype=torch.long, device=dev)
        for j, p in enumerate(chunk):
            pad = width - len(p)
            x[j, pad:] = torch.tensor(p, device=dev)
            pos[j, pad:] = torch.arange(start, start + len(p), device=dev)
            mask[j, rows : rows + pad] = 0
        nxt = torch.tensor([start + len(p) for p in chunk], device=dev)
        phys, done, got = rows, [False] * b, [[] for _ in chunk]
        for _ in range(max_new):
            n = x.shape[1]
            logits = model(
                input_ids=x,
                attention_mask=mask,
                past_key_values=cache,
                position_ids=pos,
                cache_position=torch.arange(phys, phys + n, device=dev),
                use_cache=True,
            ).logits[:, -1]
            phys += n
            if gen is None:
                picks = logits.argmax(-1).tolist()
            else:
                p, ordered = torch.softmax(logits.float(), -1).sort(descending=True)
                keep = (p.cumsum(-1) - p) < top_p
                most = int(keep.sum(-1).max())
                p = (p * keep)[:, :most].cpu()
                ordered = ordered[:, :most].cpu()
                picks = [
                    int(ordered[j, torch.multinomial(p[j], 1, generator=gen)])
                    for j in range(b)
                ]
            for j, t in enumerate(picks):
                if done[j]:
                    continue
                if t in eos:
                    done[j] = True
                else:
                    got[j].append(t)
            if all(done):
                break
            x = torch.tensor(picks, device=dev)[:, None]
            pos = nxt[:, None].clone()
            nxt = nxt + 1
            mask = torch.cat([mask, mask.new_ones(b, 1)], 1)
        for i, g in zip(index, got):
            out[i] = g
    return out


@torch.no_grad()
def sample(model, prefix, ids, max_new, eos, gen, top_p=0.95):
    """Nucleus sampling at temperature 1 continuing ``prefix``; the
    draw is made on the CPU from ``gen``."""
    assert prefix is None or prefix.band is None, "no band here"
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
    target_samples=0,
    target_strict=False,
    pair_single=False,
    one_line=False,
    batch=0,
    offs=0,
    withhold=0,
    withhold_tasks=(),
    pair_rounds=1,
    reply_cap=0,
    reply_suffix="",
    any_reply=False,
):
    """The practice examples of one record, each with the full-record
    reader's logits at every reply position. Every ``holdout``-th
    quote, ask, target, pair and off example is marked ``held``.
    With ``withhold``, the examples of ``withhold_tasks`` that come
    from the withheld lines are written as usual and then left out, so
    the examples of the other lines stay the same."""
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    digest = hashlib.sha256(record.encode()).hexdigest()
    rng = random.Random(f"{seed}:{digest}")
    gen = torch.Generator().manual_seed(rng.getrandbits(63))
    skip = len(block)
    todo = []
    line_of, mixes = other_lines(record)
    hidden = set(withheld_lines(record, withhold, seed))

    def hide(task, text):
        return task in withhold_tasks and line_of(text) in hidden

    if "repeat" in tasks:
        _, protected, _, _ = C.template_rows(tok, record)
        request, document = C.recon_ids(tok, record, block, protected)
        todo.append(("repeat", C.REQUEST, request, document + [stop]))
    if "quote" in tasks:
        for cue, line in quote_cues(record, quotes, rng):
            if hide("quote", line):
                continue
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

    def write(prompts, sampled, cap=MAX_NEW):
        """Continuations with the whole record, as text."""
        if batch:
            outs = generate(
                model,
                source,
                prompts,
                cap,
                eos,
                gen if sampled else None,
                batch=batch,
            )
        elif sampled:
            outs = [sample(model, source, p, cap, eos, gen) for p in prompts]
        else:
            outs = [K.greedy(model, source, p, cap, eos) for p in prompts]
        return outs, [tok.decode(o, skip_special_tokens=True) for o in outs]

    def closed(reply, cap=MAX_NEW):
        return reply + [stop] if len(reply) < cap else reply

    # the answers to target and pair questions
    cap = reply_cap or MAX_NEW

    def answer(q):
        return chat(tok, record, q + reply_suffix)[skip:]

    if "target" in tasks:
        seen = set()
        spans = target_spans(record, targets, rng)
        asks_for = [chat(tok, record, TARGET.format(x))[skip:] for x in spans]
        kept = [False] * len(spans)
        for attempt in range(1 + target_samples):
            _, texts = write(asks_for, attempt > 0)
            cand = []
            for i, (span, q) in enumerate(zip(spans, texts)):
                q = q.strip()
                if not q or q in seen or q in [c[1] for c in cand]:
                    continue
                if target_strict and S.normalize(span) in S.normalize(q):
                    continue
                if one_line and mixes(q, line_of(span)):
                    continue
                cand.append((i, q, answer(q)))
            replies, said = write([c[2] for c in cand], False, cap)
            for (i, q, prompt), reply, text in zip(cand, replies, said):
                if not any_reply and S.normalize(spans[i]) not in S.normalize(text):
                    continue
                seen.add(q)
                kept[i] = True
                if not hide("target", spans[i]):
                    todo.append(
                        ("target", q + reply_suffix, prompt, closed(reply, cap))
                    )
        dropped += kept.count(False)
    more_pairs = None
    if "pair" in tasks:
        pair_seen, rest = set(), {}
        if pair_single:
            for spans in content_spans(record, with_marks=True):
                for span, _ in spans:
                    rest[span] = [
                        f" {S.normalize(o)} " for o, m in spans if m and o != span
                    ]
        wanted = span_pairs(record, pairs, rng)
        asks_for = [chat(tok, record, PAIR.format(a, b))[skip:] for a, b in wanted]

        def more_pairs(again):
            """One pass over the wanted pairs: at most one new kept
            question per pair. Returns the number of pairs with none."""
            kept, spare = [None] * len(wanted), [None] * len(wanted)
            for attempt in range(1 + pair_tries):
                open_ = [i for i, k in enumerate(kept) if k is None]
                if not open_:
                    break
                _, texts = write([asks_for[i] for i in open_], again or attempt > 0)
                cand = []
                for i, q in zip(open_, texts):
                    a, b = wanted[i]
                    q = q.strip()
                    nq = S.normalize(q)
                    why = None
                    if not q or q in pair_seen or q in [c[1] for c in cand]:
                        why = "empty or repeated"
                    elif S.normalize(a) not in nq:
                        why = "first span missing"
                    elif S.normalize(b) in nq:
                        why = "answer in question"
                    elif one_line and mixes(q, line_of(a)):
                        why = "names another line"
                    if TRACE is not None:
                        TRACE.append((a, b, attempt, q, why or "asked"))
                    if why:
                        continue
                    single = not any(o in f" {nq} " for o in rest.get(a, ()))
                    if single or spare[i] is None:
                        cand.append((i, q, answer(q), single))
                replies, said = write([c[2] for c in cand], False, cap)
                for (i, q, prompt, single), reply, text in zip(cand, replies, said):
                    if not any_reply and S.normalize(wanted[i][1]) not in S.normalize(
                        text
                    ):
                        if TRACE is not None:
                            TRACE.append((*wanted[i], attempt, q, "reply: " + text))
                        continue
                    item = ("pair", q + reply_suffix, prompt, closed(reply, cap), q)
                    if single:
                        pair_seen.add(q)
                        kept[i] = item
                    else:
                        spare[i] = item
            none = 0
            for i, item in enumerate(kept):
                item = item or spare[i]
                if item is None or (kept[i] is None and item[4] in pair_seen):
                    none += 1
                    continue
                pair_seen.add(item[4])
                item = item[:4]
                if not hide("pair", wanted[i][0]):
                    todo.append(item)
            return none

        dropped += more_pairs(False)
    if "off" in tasks:
        # after every other task, so their sampled text does not change
        seen, request = set(), chat(tok, record, OFF)[skip:]
        for _ in range(3):
            if len(seen) >= offs:
                break
            lists = generate(
                model,
                source,
                [request] * (1 + -(-(offs - len(seen)) // OFF_LIST)),
                24 * OFF_LIST,
                eos,
                gen,
                batch=batch or 1,
            )
            cand = []
            for q in sum((list_lines(tok.decode(l)) for l in lists), []):
                if len(seen) + len(cand) == offs:
                    break
                if q in seen or q in [c[0] for c in cand] or mixes(q, None):
                    continue
                cand.append((q, chat(tok, record, q)[skip:]))
            replies, _ = write([c[1] for c in cand], False)
            for (q, prompt), reply in zip(cand, replies):
                seen.add(q)
                todo.append(("off", q, prompt, closed(reply)))
    # after the off task, so that its sampled text does not change
    for _ in range(pair_rounds - 1 if more_pairs else 0):
        more_pairs(True)
    examples = []
    for task, text, prompt, reply in todo:
        logits, _ = K.forward(model, source, prompt + reply)
        examples.append(
            {
                "task": task,
                "text": text,
                "prompt": prompt,
                "reply": reply,
                "teacher": logits[len(prompt) - 1 : -1].clone(),
                "held": False,
            }
        )
    hold_out(examples, holdout)
    return examples, dropped, sorted(hidden)


def hold_out(examples, holdout):
    """Mark every ``holdout``-th example of each task but repeat."""
    count = {}
    for ex in examples:
        n = count[ex["task"]] = count.get(ex["task"], 0) + 1
        ex["held"] = bool(holdout) and ex["task"] != "repeat" and n % holdout == 0


WRONG = (
    "Question: {}\nRight answer: {}\nWrite four wrong answers to this "
    "question, one per line. Each one must be of the same kind and about "
    "the same length as the right answer and must differ from it. Write "
    "the four lines only."
)


def option_lines(text: str):
    """The lines of a written list of options without their marks."""
    out = []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(?:[-*•]+|\(?(?:\d+|[A-Ea-e])[.):])\s+", "", line)
        line = line.strip()
        if 0 < len(line) <= 160:
            out.append(line)
    return out


def core(text: str) -> str:
    """The answer inside a reply: its one bold span, else the reply,
    with a capital first letter and no closing period."""
    bold = re.findall(r"\*\*(.+?)\*\*", text)
    if len(bold) == 1:
        text = bold[0]
    text = text.replace("**", "").strip().rstrip(".").strip()
    return text[:1].upper() + text[1:]


@torch.no_grad()
def choose(
    model, tok, eos, record, block, source, examples, count, seed, batch, suffix
):
    """Five-option practice from the kept target and pair questions of
    one record; see ``--chooses``. Returns the examples and counts:
    questions asked for options, questions with five options, examples
    kept, and examples where the reader picks its own answer."""
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    letters = [tok.encode(c, add_special_tokens=False) for c in H.LETTERS]
    assert all(len(x) == 1 for x in letters), letters
    letters = [x[0] for x in letters]
    digest = hashlib.sha256(record.encode()).hexdigest()
    rng = random.Random(f"{seed}:{digest}:choose")
    skip = len(block)
    base = []
    for ex in examples:
        if ex["task"] not in ("target", "pair") or ex["reply"][-1] != stop:
            continue
        q = ex["text"]
        if suffix and q.endswith(suffix):
            q = q[: -len(suffix)]
        a = tok.decode(ex["reply"], skip_special_tokens=True).strip()
        if not a or "\n" in a or len(a) > 160:
            continue
        a = core(a)
        if S.normalize(a) not in ("", "yes", "no"):
            base.append((q, a))
    rng.shuffle(base)
    base = base[:count]
    asks = [chat(tok, record, WRONG.format(q, a))[skip:] for q, a in base]
    lists = generate(model, source, asks, 128, eos, None, batch=batch or 1)
    cand = []
    for (q, a), ids in zip(base, lists):
        wrong = []
        for o in option_lines(tok.decode(ids, skip_special_tokens=True)):
            o = core(o)
            if S.normalize(o) not in [""] + [S.normalize(x) for x in [a] + wrong]:
                wrong.append(o)
        if len(wrong) < 4:
            continue
        gold = rng.randrange(5)
        opts = wrong[:4]
        opts.insert(gold, a)
        item = {"question": q, "correct": a}
        item.update(("answer_" + c, o) for c, o in zip("abcde", opts))
        text, at = H.ask(item, 0)
        assert at == gold, (at, gold)
        cand.append((text, chat(tok, record, text)[skip:], gold))
    firsts = generate(
        model, source, [c[1] for c in cand], 1, eos, None, batch=batch or 1
    )
    out, agree = [], 0
    for (text, prompt, gold), first in zip(cand, firsts):
        if len(first) != 1 or first[0] not in letters:
            continue
        agree += first[0] == letters[gold]
        reply = first + [stop]
        logits, _ = K.forward(model, source, prompt + reply)
        out.append(
            {
                "task": "choose",
                "text": text,
                "prompt": prompt,
                "reply": reply,
                "teacher": logits[len(prompt) - 1 : -1].clone(),
                "held": False,
                "gold": gold,
            }
        )
    counts = {
        "asked": len(base),
        "written": len(cand),
        "kept": len(out),
        "agree": int(agree),
    }
    return out, counts


# the arguments that decide the practice of a record, the holdout aside
PRACTICE_ARGS = (
    "model",
    "revision",
    "tasks",
    "quotes",
    "asks",
    "seed",
    "targets",
    "pairs",
    "pair_tries",
    "target_samples",
    "target_strict",
    "pair_single",
    "one_line",
    "batch",
    "offs",
    "withhold",
    "withhold_tasks",
    "pair_rounds",
    "reply_cap",
    "reply_suffix",
    "any_reply",
)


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


def start_rows(
    model,
    tok,
    record,
    block,
    source,
    init,
    rows,
    seed,
    chunk=0,
    exact=0.0,
    given=None,
    band="",
):
    """The starting prefix: exact source rows, one set per layer and
    key-value head, the template rows always among them. ``chunk``
    runs the scoring pass of a long record that many tokens at a
    time. With ``exact`` the second result marks that share of the
    rows, the best scored ones of each layer and head, as rows the
    fit must not change; it is None otherwise.

    ``band`` names the rows that each layer reads, in the grammar of
    ``layermask.py`` (``0-16:3584``: the 3584 best rows in layers 0
    to 15 and only the template rows in the other layers). It sets
    the row count: the largest count of one layer. A layer with
    fewer rows is filled with its next best rows, because the reader
    takes one row count for all layers, and the band of the prefix
    closes them. A closed row gets no attention and no gradient, so
    a store would not keep it."""
    _, protected, _, _ = C.template_rows(tok, record)
    layers, heads = len(source.layers), source.layers[0][0].shape[1]
    if init in ("scored", "layer"):
        request, document = C.recon_ids(tok, record, block, protected)
        scores = C.recon_scores(model, source, request + document, chunk)
        if init == "layer":
            scores = scores.mean(1, keepdim=True).expand(-1, heads, -1)
        index = C.scored_index(scores, protected, rows)
    elif init == "given":
        assert given is not None, "--init given needs --given"
        scores = given.float().cpu()
        assert scores.shape[-1] == source.rows, (tuple(scores.shape), source.rows)
        if scores.dim() == 1:
            scores = scores[None, None].expand(layers, heads, -1)
        else:
            assert scores.shape == (layers, source.rows), tuple(scores.shape)
            scores = scores[:, None].expand(-1, heads, -1)
        index = C.scored_index(scores, protected, rows)
    elif init == "recent":
        index = C.recent_index(source.rows, protected, rows, layers, heads)
    else:
        g = torch.Generator().manual_seed(seed)
        scores = torch.rand(layers, heads, source.rows, generator=g)
        index = C.scored_index(scores, protected, rows)
    keep = None
    if exact:
        assert init != "recent", "an exact share needs scored rows"
        count = max(len(protected) + 1, round(rows * exact))
        best = C.scored_index(scores, protected, count)
        keep = (index.unsqueeze(-1) == best.unsqueeze(-2)).any(-1)
        assert bool((keep.sum(-1) == count).all()), "exact rows are missing"
    lit = None
    if band:
        assert init in ("layer", "given"), "--band needs one row set per layer"
        assert not exact, "--band and --exact are not combined"
        per = scores[:, 0].float()
        full = C.band_mask(band, per, protected)
        rows = int(full.sum(1).max())
        top = per.clone()
        top[full] = float(per.max()) + 1
        index = C.scored_index(top[:, None].expand(-1, heads, -1), protected, rows)
        lit = full.gather(1, index[:, 0])
        assert bool((lit.sum(1) == full.sum(1)).all()), "band rows are missing"
    start = K.select_heads(source, index)
    start.band = lit
    return start, keep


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
    keep=None,
    stop=0,
):
    """Train the rows on the examples that are not held out.
    ``stop`` ends the fit after that many updates; the rate still
    follows the schedule of ``updates``, so the rows equal the mark
    of a full fit at that count.
    ``anchor`` weights the mean squared distance to the starting rows,
    in units of each tensor's mean square. ``keep`` marks, for each
    layer and head, the rows that stay exact."""
    examples = [e for e in examples if not e["held"]]
    arm = Rows(start).to(model.device)
    params = list(arm.parameters())
    first = [p.detach().clone() for p in params]
    scale = [float(p.pow(2).mean()) for p in first]
    still = None
    if keep is not None:
        layer = [m[None, :, :, None].to(model.device) for m in keep]
        still = layer + layer  # the keys of every layer, then the values
        assert len(still) == len(params)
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
        if still:
            for p, m in zip(params, still):
                p.grad.masked_fill_(m, 0.0)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not (math.isfinite(total) and bool(torch.isfinite(norm))):
            raise RuntimeError(f"update {update}: non-finite loss or gradient")
        opt.step()
        losses.append(total)
        if on_mark and update + 1 in marks:
            with torch.no_grad():
                on_mark(update + 1, arm())
        if stop and update + 1 >= stop:
            break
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
    d,
    model,
    tok,
    ident,
    name,
    prefix,
    record,
    block,
    questions,
    rows,
    fit_meta,
    logits,
    kind="prefix fitted to the record alone",
):
    from safetensors.torch import save_file

    d.mkdir(parents=True, exist_ok=True)
    payload = R.write_prefix(d, prefix)
    meta = {
        "identity": ident,
        "arm": name,
        "kind": kind,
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


def _replace(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="train")
    ap.add_argument("--families", default="", help="comma list; empty: all")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument(
        "--init",
        choices=("scored", "layer", "given", "recent", "random"),
        default="scored",
    )
    ap.add_argument("--given", default="", help="directory of given row scores")
    ap.add_argument("--given-key", default="", help="score of --given to use")
    ap.add_argument("--score-chunk", type=int, default=0)
    ap.add_argument("--tasks", default="repeat,quote,ask")
    ap.add_argument("--quotes", type=int, default=24)
    ap.add_argument("--asks", type=int, default=24)
    ap.add_argument("--targets", type=int, default=64)
    ap.add_argument("--target-samples", type=int, default=0)
    ap.add_argument("--target-strict", action="store_true")
    ap.add_argument("--pairs", type=int, default=128)
    ap.add_argument("--pair-tries", type=int, default=2)
    ap.add_argument(
        "--pair-rounds",
        type=int,
        default=1,
        help="passes over the pairs; each later pass samples one more "
        "question per pair",
    )
    ap.add_argument("--pair-single", action="store_true")
    ap.add_argument("--one-line", action="store_true")
    ap.add_argument(
        "--reply-cap",
        type=int,
        default=0,
        help="most tokens of an answer to a target or pair question; "
        "0 keeps the default",
    )
    ap.add_argument(
        "--reply-suffix",
        default="",
        help="text added to a target or pair question when it is answered",
    )
    ap.add_argument(
        "--any-reply",
        action="store_true",
        help="keep a target or pair question whose answer lacks the span",
    )
    ap.add_argument("--offs", type=int, default=48)
    ap.add_argument(
        "--chooses",
        type=int,
        default=0,
        help="five-option practice examples per record, at most",
    )
    ap.add_argument(
        "--withhold",
        type=int,
        default=0,
        help="entry lines per record whose practice is left out",
    )
    ap.add_argument("--withhold-tasks", default="target,pair")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--holdout", type=int, default=0)
    ap.add_argument("--anchor", type=float, default=0.0)
    ap.add_argument(
        "--exact",
        type=float,
        default=0.0,
        help="share of the rows, the best scored of each head, kept exact",
    )
    ap.add_argument("--marks", default="", help="comma list of update counts")
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument(
        "--stop",
        type=int,
        default=0,
        help="end the fit after this many updates of the --updates schedule",
    )
    ap.add_argument(
        "--band",
        default="",
        help="rows that each layer reads, as in layermask.py; sets the row count",
    )
    ap.add_argument("--per-update", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=61031)
    ap.add_argument("--fit-seed", type=int, default=None)
    ap.add_argument("--name", default="fitted")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default="", help="directory for saved prefixes")
    ap.add_argument("--logits-families", default="")
    ap.add_argument(
        "--practice",
        default="",
        help="directory that keeps the written practice of each record; "
        "a later run with the same practice arguments reads it back",
    )
    ap.add_argument(
        "--save-start", action="store_true", help="also save the starting rows"
    )
    ap.add_argument(
        "--save-marks",
        action="store_true",
        help="also save the rows at every mark, as NAME_u<updates>",
    )
    ap.add_argument(
        "--blind",
        action="store_true",
        help="never read an evaluation question; nothing is scored",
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

    def flush():
        """Write the results so far, so that a stopped run keeps every
        finished record. Each file is replaced in one rename."""
        out["summary"] = {"start": totals(started), args.name: totals(fitted)}
        out["rows"] = started + fitted
        _replace(Path(args.out), json.dumps(out, indent=1))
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
            _replace(root / "index.json", json.dumps(index, indent=1))
            _replace(root / "live.jsonl", "".join(json.dumps(r) + "\n" for r in live))

    for fam in fams:
        for vi, version in enumerate(fam["versions"]):
            record, name = version["record"], f"{fam['family_id']}_v{vi}"
            questions = (
                [] if args.blind else C._questions(version, fam["versions"][1 - vi])
            )
            t0 = time.perf_counter()
            block, _, _, _ = C.template_rows(tok, record)
            source = K.full_prefix(model, block)
            key = {k: getattr(args, k) for k in PRACTICE_ARGS}
            key["record"] = hashlib.sha256(record.encode()).hexdigest()
            kept = Path(args.practice) / f"{name}.pt" if args.practice else None
            if kept and kept.exists():
                blob = torch.load(kept, map_location=args.device)
                assert blob["key"] == key, (blob["key"], key)
                examples, dropped, hidden = (
                    blob["examples"],
                    blob["dropped"],
                    blob["hidden"],
                )
                hold_out(examples, args.holdout)
            else:
                examples, dropped, hidden = study(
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
                    args.target_samples,
                    args.target_strict,
                    args.pair_single,
                    args.one_line,
                    args.batch,
                    args.offs,
                    args.withhold,
                    tuple(args.withhold_tasks.split(",")),
                    args.pair_rounds,
                    args.reply_cap,
                    args.reply_suffix,
                    args.any_reply,
                )
                if kept:
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "key": key,
                            "examples": examples,
                            "dropped": dropped,
                            "hidden": hidden,
                        },
                        kept,
                    )
            chosen = None
            if args.chooses:
                ckey = dict(key, chooses=args.chooses)
                kept = (
                    Path(args.practice) / f"{name}_choose{args.chooses}.pt"
                    if args.practice
                    else None
                )
                if kept and kept.exists():
                    blob = torch.load(kept, map_location=args.device)
                    assert blob["key"] == ckey, (blob["key"], ckey)
                    more, chosen = blob["examples"], blob["counts"]
                else:
                    more, chosen = choose(
                        model,
                        tok,
                        eos,
                        record,
                        block,
                        source,
                        examples,
                        args.chooses,
                        args.seed,
                        args.batch,
                        args.reply_suffix,
                    )
                    if kept:
                        kept.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {"key": ckey, "examples": more, "counts": chosen}, kept
                        )
                examples = examples + more
                hold_out(examples, args.holdout)
            trace, snaps = [], []

            def mark(update, prefix):
                held = [e for e in examples if e["held"]]
                row = {"update": update, "kl": mean_kl(model, prefix, held)}
                got = []
                if questions:
                    got = answer(model, tok, eos, prefix, questions)
                    row["correct"] = sum(r["correct"] for r in got)
                    row["margin"] = sum(r["margin"] or 0.0 for r in got) / len(got)
                trace.append(row)
                if args.save and args.save_marks:
                    kept_rows = K.Prefix(
                        [(k.cpu().clone(), v.cpu().clone()) for k, v in prefix.layers],
                        prefix.positions,
                        prefix.start,
                        band=prefix.band,
                    )
                    snaps.append((update, kept_rows, got))

            start, keep = start_rows(
                model,
                tok,
                record,
                block,
                source,
                args.init,
                args.rows,
                args.seed,
                args.score_chunk,
                args.exact,
                (
                    torch.load(Path(args.given) / f"{name}.pt")[args.given_key]
                    if args.init == "given"
                    else None
                ),
                args.band,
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
                args.seed if args.fit_seed is None else args.fit_seed,
                args.anchor,
                marks,
                mark,
                keep,
                args.stop,
            )
            t2 = time.perf_counter()
            with torch.no_grad():
                prefix = arm()
            same_exact = keep is None or all(
                torch.equal(a[i][0][m.to(a[i].device)], b[i][0][m.to(b[i].device)])
                for a, b, m in zip(prefix.layers, start.layers, keep)
                for i in (0, 1)
            )
            assert same_exact, "the fit changed a row that must stay exact"
            same_shut = start.band is None or all(
                torch.equal(
                    a[i][0][:, ~m.to(a[i].device)], b[i][0][:, ~m.to(b[i].device)]
                )
                for a, b, m in zip(prefix.layers, start.layers, start.band)
                for i in (0, 1)
            )
            assert same_shut, "the fit changed a row that its layer does not read"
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
                "exact_share": args.exact,
                "exact_rows": int(keep[0, 0].sum()) if keep is not None else 0,
                "band": args.band,
                "band_rows": (
                    start.band.sum(1).tolist() if start.band is not None else None
                ),
                "updates": args.updates,
                "stop": args.stop,
                "per_update": args.per_update,
                "lr": args.lr,
                "seed": args.seed,
                "fit_seed": args.fit_seed,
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
                    "loss_last10": sum(losses[-10:]) / len(losses[-10:]),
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
                    "withheld_lines": hidden,
                    "choose": chosen,
                    "trace": trace,
                    "start_correct": sum(r["correct"] for r in before),
                    "correct": sum(r["correct"] for r in rows),
                }
            )
            if args.save:
                keep = fam["family_id"] in keep_logits and not args.blind
                saved = [(args.name, prefix, rows, fit_meta)]
                if args.save_start:
                    saved.append(
                        (
                            "start",
                            start,
                            before,
                            {"init": args.init, "band": args.band},
                        )
                    )
                for update, kept_rows, got in snaps:
                    meta = dict(fit_meta, updates_done=update)
                    kept_rows.layers = [
                        (k.to(model.device), v.to(model.device))
                        for k, v in kept_rows.layers
                    ]
                    saved.append((f"{args.name}_u{update}", kept_rows, got, meta))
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
                [(m["update"], m.get("correct")) for m in trace],
                flush=True,
            )
            del examples, arm, source
            flush()
    flush()
    print(json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
