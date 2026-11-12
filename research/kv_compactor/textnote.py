#!/usr/bin/env python3
"""Plain text in the place of a record, at a token budget.

A prefix of stored key-value rows has a rival that needs no new
tool: a shorter text. ``write`` builds short texts from a record
alone and ``take`` reads texts that another writer made.
``choice.py score --texts FILE`` then asks the multiple-choice
questions with each text in the place of the record. The reader
computes the key-value rows of a text in the normal way, so a text
of T tokens costs T rows in every layer.

``write`` names a text ``NAME=MODE:T``:

  head    the first T tokens of the record
  tail    the last T tokens
  pick    the T tokens with the best row score of ``--given``, in
          record order: the tokens that a scored prefix keeps,
          without the rest of the record around them
  whole   notes that the writer makes from the whole record
  bynote  notes that the writer makes from one note of the record
          at a time; a note gets a share of T in proportion to its
          length
  more    notes from the whole record in several turns: a writer
          that stops before T is asked to go on with facts that its
          notes so far do not state
  carry   notes from one note of the record at a time, where the
          writer sees its notes so far and leaves out what they
          state; budget that a note does not use goes to the next

The writer is the model of ``--model``. It does not think, it
decodes greedily, and it stops where its text starts to repeat.
No mode sees a question. A budget counts the tokens between the
frame of the system block, so every text is cut to T of them.
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import torch

from . import recon as C
from .qualify import chat, system_block

NOTE = re.compile(r"^Note \d+ of \d+$", re.M)
WORDS = 0.55  # words per token of budget that the request allows
LOOP = 24  # tokens that may not come twice
PREFILL = 0  # tokens of a prompt read in one pass; 0 reads it whole
ASK = (
    "Write compact notes on the {what} above. Keep every fact that a "
    "later question could ask for: names, dates, ages, diagnoses, "
    "procedures, medications with doses, test and imaging results with "
    "their values, and the order of events. Use short plain lines. "
    "State each fact once. Use at most {words} words."
)
FACTS = (
    "names, dates, ages, diagnoses, procedures, medications with "
    "doses, test and imaging results with their values, and the order "
    "of events"
)
MORE = (
    "Continue the notes. Add only facts of the record that your notes "
    "so far do not state: " + FACTS + ". Use short plain lines. State "
    "each fact once. Use at most {words} words."
)
CARRY = (
    "Notes so far on the earlier parts of this record:\n\n{sofar}\n\n"
    "Write compact notes on the note above. Keep every fact that a "
    "later question could ask for: " + FACTS + ". Leave out every fact "
    "that the notes so far state. Use short plain lines. State each "
    "fact once. Use at most {words} words."
)
MODES = ("head", "tail", "pick", "whole", "bynote", "more", "carry")
TURNS = 8  # turns that a writer in several turns may take
SHORT = 12  # a turn with fewer new tokens ends the notes


def frame(tok):
    """The tokens before and after the content of a system block."""
    x = tok.encode("x", add_special_tokens=False)
    stub = system_block(tok, "x")
    assert len(x) == 1 and stub.count(x[0]) == 1, (x, stub)
    at = stub.index(x[0])
    return stub[:at], stub[at + 1 :]


def content(tok, text, head, trail):
    """The content tokens of the system block of ``text``."""
    block = system_block(tok, text)
    end = len(block) - len(trail)
    assert block[: len(head)] == head and block[end:] == trail, "frame moved"
    return block[len(head) : end]


def notes_of(record: str):
    """The (title, body) pairs of a record joined by ``choice.py``."""
    marks = list(NOTE.finditer(record))
    assert marks and marks[0].start() == 0, "record has no note titles"
    ends = [m.start() for m in marks[1:]] + [len(record)]
    return [(m.group(0), record[m.end() : e].strip()) for m, e in zip(marks, ends)]


def _again(out) -> bool:
    tail = out[-LOOP:]
    return any(out[i : i + LOOP] == tail for i in range(len(out) - 2 * LOOP + 1))


@torch.no_grad()
def compose(model, ids, max_new, eos):
    """Greedy text after ``ids``. It ends at ``max_new`` tokens, at an
    end mark, or where its last ``LOOP`` tokens repeat earlier text;
    the repeat is cut."""
    from transformers import DynamicCache

    cache = DynamicCache()
    out, pos = [], 0
    if PREFILL and len(ids) > PREFILL:
        # A long prompt read in pieces: the attention of one pass over
        # the whole prompt does not fit the memory of a large writer.
        keep = len(ids) - PREFILL
        for a in range(0, keep, PREFILL):
            part = ids[a : min(a + PREFILL, keep)]
            model(
                input_ids=torch.tensor([part], device=model.device),
                past_key_values=cache,
                position_ids=torch.arange(pos, pos + len(part), device=model.device)[
                    None
                ],
                use_cache=True,
            )
            pos += len(part)
        ids = ids[keep:]
    x = torch.tensor([ids], device=model.device)
    while len(out) < max_new:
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
        if len(out) >= 2 * LOOP and len(out) % 4 == 0 and _again(out):
            del out[-LOOP:]
            break
    return out


def _request(what, budget):
    return ASK.format(what=what, words=max(8, int(budget * WORDS)))


def _words(budget):
    return max(8, int(budget * WORDS))


def _count(tok, text):
    return len(tok.encode(text, add_special_tokens=False))


def turns(tok, record, said):
    """The prompt of a talk about ``record``: ``said`` holds the user
    and writer turns in order and ends with a user turn."""
    assert len(said) % 2 == 1, "the talk must end with a user turn"
    msgs = [{"role": "system", "content": record}]
    for i, text in enumerate(said):
        msgs.append({"role": "assistant" if i % 2 else "user", "content": text})
    ids = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    return list(ids["input_ids"] if hasattr(ids, "input_ids") else ids)


def fresh(text, seen):
    """The lines of ``text`` that ``seen`` does not hold; it adds them."""
    out = []
    for line in text.splitlines():
        key = " ".join(line.lower().split())
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        out.append(line.rstrip())
    return "\n".join(out).strip()


def written_more(tok, model, eos, record, budget):
    said, notes, seen = [_request("record", budget)], [], set()
    for _ in range(TURNS):
        used = _count(tok, "\n".join(notes)) if notes else 0
        left = budget - used
        if left < 2 * SHORT:
            break
        raw = tok.decode(compose(model, turns(tok, record, said), left, eos))
        new = fresh(raw.strip(), seen)
        if _count(tok, new) < SHORT:
            break
        notes.append(new)
        said += [new, MORE.format(words=_words(left - _count(tok, new)))]
    return "\n".join(notes)


def written_carry(tok, model, eos, record, budget):
    parts = notes_of(record)
    size = [_count(tok, body) for _, body in parts]
    pieces, seen = [], set()
    for i, (title, body) in enumerate(parts):
        used = _count(tok, "\n\n".join(pieces)) if pieces else 0
        cost = sum(_count(tok, t + "\n\n\n\n") for t, _ in parts[i:])
        room = budget - used - cost
        cap = max(8, room * size[i] // sum(size[i:]))
        if pieces:
            ask = CARRY.format(sofar="\n\n".join(pieces), words=_words(cap))
        else:
            ask = _request("note", cap)
        raw = tok.decode(compose(model, chat(tok, body, ask), cap, eos))
        pieces.append(title + "\n\n" + fresh(raw.strip(), seen))
    return "\n\n".join(pieces)


def written(tok, model, eos, record, mode, budget):
    if mode == "whole":
        ids = chat(tok, record, _request("record", budget))
        return tok.decode(compose(model, ids, budget, eos)).strip()
    if mode == "more":
        return written_more(tok, model, eos, record, budget)
    if mode == "carry":
        return written_carry(tok, model, eos, record, budget)
    parts = notes_of(record)
    size = [len(tok.encode(body, add_special_tokens=False)) for _, body in parts]
    cost = sum(
        len(tok.encode(title + "\n\n\n\n", add_special_tokens=False))
        for title, _ in parts
    )
    room = budget - cost
    assert room >= 8 * len(parts), "budget too small for the note titles"
    pieces = []
    for (title, body), n in zip(parts, size):
        cap = max(8, room * n // sum(size))
        ids = chat(tok, body, _request("note", cap))
        pieces.append(
            title + "\n\n" + tok.decode(compose(model, ids, cap, eos)).strip()
        )
    return "\n\n".join(pieces)


def entry(tok, head, trail, mode, budget, ids, digest, **more):
    ids = [int(i) for i in ids[:budget]]
    return {
        "mode": mode,
        "budget": budget,
        "tokens": len(ids),
        "source_sha256": digest,
        "ids": ids,
        "text": tok.decode(ids),
        **more,
    }


def _digest(record: str) -> str:
    return hashlib.sha256(record.encode()).hexdigest()


def _save(args, manifest, texts, **more):
    out = {"manifest_digest": manifest["digest"], "args": vars(args), **more}
    out["texts"] = texts
    Path(args.out).write_text(json.dumps(out, indent=1))


@torch.no_grad()
def cmd_write(args):
    from .train import load_reader

    global PREFILL
    PREFILL = args.prefill

    manifest = json.loads(Path(args.manifest).read_text())
    specs = []
    for spec in args.text:
        name, what = spec.split("=", 1)
        mode, budget = what.split(":")
        assert mode in MODES, mode
        specs.append((name, mode, int(budget)))
    assert len({s[0] for s in specs}) == len(specs), "a name comes twice"
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    head, trail = frame(tok)
    texts, t0 = {}, time.time()
    for fam in C._families(manifest, args.split, args.documents):
        name = fam["family_id"]
        record = fam["versions"][0]["record"]
        digest = _digest(record)
        source = content(tok, record, head, trail)
        texts[name] = {}
        for cond, mode, budget in specs:
            more = {}
            if mode == "head":
                ids = source[:budget]
            elif mode == "tail":
                ids = source[-budget:]
            elif mode == "pick":
                score = torch.load(Path(args.given) / f"{name}_v0.pt")
                score = score[args.given_key].float().cpu()
                if score.dim() == 2:
                    score = score.mean(0)
                rows = len(head) + len(source) + len(trail)
                assert score.shape == (rows,), (tuple(score.shape), rows)
                score = score[len(head) : len(head) + len(source)]
                keep = score.topk(min(budget, len(source))).indices.sort().values
                ids = [source[int(i)] for i in keep]
            else:
                raw = written(tok, model, eos, record, mode, budget)
                ids = content(tok, raw, head, trail)
                more = {"written": len(ids), "writer": args.model}
            texts[name][cond] = entry(
                tok, head, trail, mode, budget, ids, digest, **more
            )
            print(
                name,
                cond,
                "tokens",
                texts[name][cond]["tokens"],
                "of",
                len(source),
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
            _save(args, manifest, texts)
    print("TEXTNOTE WRITE DONE", flush=True)


def cmd_take(args):
    from transformers import AutoTokenizer

    manifest = json.loads(Path(args.manifest).read_text())
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    head, trail = frame(tok)
    texts = {}
    for fam in C._families(manifest, args.split, args.documents):
        name = fam["family_id"]
        raw = (Path(args.dir) / f"{name}.txt").read_text().strip()
        ids = content(tok, raw, head, trail)
        texts[name] = {
            args.name: entry(
                tok,
                head,
                trail,
                "taken",
                args.budget,
                ids,
                _digest(fam["versions"][0]["record"]),
                written=len(ids),
                writer=args.writer,
            )
        }
        print(
            name, args.name, "tokens", texts[name][args.name]["tokens"], "of", len(ids)
        )
    _save(args, manifest, texts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, func in (("write", cmd_write), ("take", cmd_take)):
        p = sub.add_parser(cmd)
        p.add_argument("--manifest", required=True)
        p.add_argument("--split", default="docs")
        p.add_argument("--documents", default="")
        p.add_argument("--model", required=True)
        p.add_argument("--revision", required=True)
        p.add_argument("--out", required=True)
        p.set_defaults(func=func)
    w, t = (sub.choices[c] for c in ("write", "take"))
    w.add_argument("--device", default="cuda")
    w.add_argument("--text", action="append", default=[], metavar="NAME=MODE:T")
    w.add_argument("--given", default="", help="directory of row scores for pick")
    w.add_argument("--given-key", default="repeat")
    w.add_argument(
        "--prefill",
        type=int,
        default=0,
        help="read a long prompt in passes of this many tokens",
    )
    t.add_argument("--dir", required=True, help="one <document>.txt per document")
    t.add_argument("--name", required=True)
    t.add_argument("--budget", type=int, required=True)
    t.add_argument("--writer", required=True, help="who wrote the texts")
    args = ap.parse_args()
    func = args.func
    del args.func
    func(args)


if __name__ == "__main__":
    main()
