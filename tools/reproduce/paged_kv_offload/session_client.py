#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Drive an OpenAI-compatible server with long sessions whose answer
needs the prefix, first to fill the cache tiers and then to resume
each session.

Each session's prompt starts with a code that appears nowhere else,
followed by deterministic filler, and ends with a question for that
code. A resumed session that answers with another session's code, or
with no code, did not get its own prefix back. The client records
time to first token, the answer and token usage per request as JSON
lines. It records no prompt text.
"""

import argparse
import hashlib
import json
import random
import time

import requests

WORDS = (
    "river stone amber cloud forest harbor signal copper window "
    "garden silver meadow lantern bridge valley marble canyon orchard "
    "thunder velvet compass ember glacier prairie harvest anchor"
).split()


def session_prompt(
    seed: int, session: int, filler_words: int, variant: str = "same"
) -> tuple[str, str]:
    """Build one session's prompt.

    Variant "same" is the stored prompt. Variant "tail" keeps the whole
    stored prefix and asks a different closing question, so only the
    last tokens differ. Variant "half" keeps the first half of the
    filler and replaces the second half, so about half of the stored
    prefix can be reused.
    """
    rng = random.Random(seed * 100003 + session)
    code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(8))
    words = [rng.choice(WORDS) for _ in range(filler_words)]
    if variant == "half":
        other = random.Random(seed * 100003 + session + 7919)
        keep = filler_words // 2
        words = words[:keep] + [other.choice(WORDS) for _ in range(filler_words - keep)]
    body = " ".join(words)
    question = (
        "Question: what is the access code for this record? "
        "Answer with the code only. /no_think"
    )
    if variant == "tail":
        question = (
            "Question: repeat the access code that this record gave at "
            "its start. Reply with that code and nothing else. /no_think"
        )
    text = (
        f"Record {session}. The access code for this record is {code}. "
        f"Keep it for later.\n\n{body}\n\n{question}"
    )
    return text, code


def shared_system(seed: int, shared_words: int, group: int = 0, groups: int = 1) -> str:
    """The system prompt that sessions share, or "" for none.

    With one group it depends on the seed only, so each session's
    prompt starts with the same tokens and the sessions differ after
    it. With several groups each group has its own text, and the texts
    of two groups differ within their first few tokens.
    """
    if not shared_words:
        return ""
    if groups <= 1:
        rng = random.Random(seed * 100003 + 99991)
        head = "Reference notes that every record shares.\n\n"
    else:
        rng = random.Random(seed * 100003 + 99991 + 7919 * (group + 1))
        head = f"Notes {group} of {groups}, which the records of this group share.\n\n"
    body = " ".join(rng.choice(WORDS) for _ in range(shared_words))
    return head + body


def session_messages(a, session: int, variant: str):
    """One session's request body and its code.

    Without a shared system prompt the body is the prompt text, as
    before. With one it is a system message and a user message. A
    session belongs to the group (session modulo the number of groups).
    """
    text, code = session_prompt(a.seed, session, a.filler_words, variant)
    groups = max(1, getattr(a, "shared_groups", 1))
    system = shared_system(a.seed, a.shared_words, session % groups, groups)
    if not system:
        return text, code
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ], code


def ask(base: str, model: str, text, max_tokens: int, logprobs: bool) -> dict:
    t0 = time.monotonic()
    first = None
    out = []
    lps = []
    usage = None
    body = {
        "model": model,
        "messages": (
            text if isinstance(text, list) else [{"role": "user", "content": text}]
        ),
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if logprobs:
        body["logprobs"] = True
    with requests.post(
        f"{base}/v1/chat/completions", json=body, stream=True, timeout=1800
    ) as r:
        if logprobs and 400 <= r.status_code < 500:
            # This server refuses log-probabilities; ask again without.
            r.close()
            return ask(base, model, text, max_tokens, False)
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                for item in (ch.get("logprobs") or {}).get("content") or []:
                    lps.append([item.get("token"), item.get("logprob")])
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if first is None:
                        first = time.monotonic()
                    out.append(piece)
    t1 = time.monotonic()
    return {
        "ttft_s": None if first is None else first - t0,
        "total_s": t1 - t0,
        "answer": "".join(out).strip(),
        "usage": usage,
        "logprobs": lps if logprobs and lps else None,
    }


def grow(a) -> None:
    """Multi-turn sessions that grow, visited round-robin.

    Turn 0 gives each session its code and a block of filler. Every
    later turn appends the previous answer and a new block of filler
    with the same question. Between two turns of one session every
    other session runs, so upper tiers evict it. Each turn is one
    recorded phase.
    """
    words = a.filler_words // a.grow_turns
    hist: dict[int, list] = {}
    codes: dict[int, str] = {}
    question = (
        "Question: what is the access code for this record? "
        "Answer with the code only. /no_think"
    )
    with open(a.out, "a") as f:
        for t in range(a.grow_turns):
            mark(a.phase_file, f"turn{t}_start")
            for s in range(a.sessions):
                rng = random.Random(a.seed * 100003 + s * 131 + t)
                body = " ".join(rng.choice(WORDS) for _ in range(words))
                if t == 0:
                    code = "".join(
                        rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(8)
                    )
                    codes[s] = code
                    hist[s] = []
                    body = (
                        f"Record {s}. The access code for this record is "
                        f"{code}. Keep it for later.\n\n{body}"
                    )
                hist[s].append({"role": "user", "content": f"{body}\n\n{question}"})
                rec = ask(a.base, a.model, hist[s], a.max_tokens, a.logprobs)
                hist[s].append({"role": "assistant", "content": rec["answer"]})
                rec.update(
                    {
                        "pass": t,
                        "session": s,
                        "variant": "grow",
                        "code": codes[s],
                        "correct": codes[s] in rec["answer"],
                        "wall_ns": time.time_ns(),
                        "mono_ns": time.monotonic_ns(),
                    }
                )
                rec["logprobs"] = None
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"turn {t} session {s} ttft {rec['ttft_s']} "
                    f"correct {rec['correct']} usage {rec['usage']}",
                    flush=True,
                )
            mark(a.phase_file, f"turn{t}_end")
            time.sleep(a.grow_pause)


def visit_order(a) -> list[int]:
    """Sessions of one pass, in the order they are sent.

    The default is each session once. --order gives a list in which a
    session may appear more than once, so that some conversations
    return several times while others return once.
    """
    if not a.order:
        return list(range(a.sessions))
    order = [int(x) for x in a.order.split(",")]
    assert all(0 <= s < a.sessions for s in order), "order names a session out of range"
    return order


def mark(path, name: str) -> None:
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"phase": name, "mono_ns": time.monotonic_ns()}) + "\n")


def open_loop(a) -> None:
    """Send one pass at a fixed arrival schedule, not waiting for answers.

    Arrival gaps are exponential with the given mean rate, drawn from
    the seed, so every engine sees the same schedule. Each record keeps
    its scheduled time, so latency counts from the scheduled arrival
    and a slow server cannot hide queueing.
    """
    import threading

    rng = random.Random(a.seed + 17)
    t = 0.0
    plan = []
    for s in visit_order(a):
        plan.append((t, s))
        t += rng.expovariate(a.arrival_rate)
    lock = threading.Lock()
    out = open(a.out, "a")
    t0 = time.monotonic()

    def one(due, s):
        text, code = session_messages(a, s, a.variant)
        start = time.monotonic()
        try:
            rec = ask(a.base, a.model, text, a.max_tokens, a.logprobs)
        except Exception as e:  # recorded, not hidden
            rec = {
                "ttft_s": None,
                "total_s": None,
                "answer": "",
                "usage": None,
                "logprobs": None,
                "error": repr(e)[:200],
            }
        late = start - (t0 + due)
        rec.update(
            {
                "pass": a.first_pass,
                "session": s,
                "variant": a.variant,
                "arrival_rate": a.arrival_rate,
                "scheduled_s": due,
                "start_late_s": late,
                "ttft_from_schedule_s": (
                    None if rec["ttft_s"] is None else rec["ttft_s"] + late
                ),
                "code": code,
                "correct": code in rec["answer"],
                "wall_ns": time.time_ns(),
                "mono_ns": time.monotonic_ns(),
            }
        )
        with lock:
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(
                f"pass {a.first_pass} session {s} ttft {rec['ttft_s']} "
                f"correct {rec['correct']}",
                flush=True,
            )

    threads = []
    for due, s in plan:
        wait = t0 + due - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        th = threading.Thread(target=one, args=(due, s))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    out.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--filler-words", type=int, default=9000)
    ap.add_argument(
        "--shared-words",
        type=int,
        default=0,
        help="words of a system prompt that every session shares",
    )
    ap.add_argument(
        "--shared-groups",
        type=int,
        default=1,
        help="number of groups of sessions, each with its own shared system prompt",
    )
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--first-pass", type=int, default=0)
    ap.add_argument("--variant", choices=("same", "tail", "half"), default="same")
    ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--arrival-rate", type=float, default=0.0)
    ap.add_argument(
        "--order",
        default="",
        help="comma-separated sessions of the pass, in order; a session may repeat",
    )
    ap.add_argument("--grow-turns", type=int, default=0)
    ap.add_argument("--grow-pause", type=float, default=8.0)
    ap.add_argument("--phase-file")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.grow_turns:
        grow(a)
        return

    if a.arrival_rate:
        open_loop(a)
        return
    with open(a.out, "a") as f:
        for p in range(a.first_pass, a.first_pass + a.passes):
            for s in visit_order(a):
                text, code = session_messages(a, s, a.variant)
                rec = ask(a.base, a.model, text, a.max_tokens, a.logprobs)
                flat = text if isinstance(text, str) else json.dumps(text)
                rec.update(
                    {
                        "pass": p,
                        "session": s,
                        "variant": a.variant,
                        "prompt_sha256": hashlib.sha256(flat.encode()).hexdigest(),
                        "prompt_chars": len(flat),
                        "code": code,
                        "correct": code in rec["answer"],
                        "wall_ns": time.time_ns(),
                        "mono_ns": time.monotonic_ns(),
                    }
                )
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"pass {p} session {s} ttft {rec['ttft_s']} "
                    f"correct {rec['correct']} usage {rec['usage']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
