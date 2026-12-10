#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Inference load and KV restore traffic on one clock.

The client holds an inference load on an OpenAI-compatible server and,
beside it, sends conversations whose KV is no longer on the GPU, so the
server must restore each one before its first token. Every token of
every stream gets a timestamp from one monotonic clock. The records
let overlap_tab.py say how many inference tokens per second met fixed
latency targets while a given volume of KV was restored each second.

Inference loads (--load):

  decode   --level streams that decode long answers at the same time;
           a stream starts again when its answer ends. Memory traffic
           dominates this load.
  prefill  new prompts of --prefill-words words at --level requests
           per second, each with a short answer. No prompt repeats in
           a window. --prompt-epoch keeps the prompts of one window
           apart from those of every other window of a run: give each
           window its own number, or an engine with a cache tier
           serves the prompts of an earlier window from that tier and
           does not compute them. Compute dominates this load.

Restore traffic: returning conversations at --restores-per-s, or at
--restore-gib-s of useful KV with --restore-tokens tokens each. A
returning conversation is the next one in a fixed round, so the same
trace reaches every engine. An arrival that finds --max-inflight
returns already open is not sent and is counted as rejected.

Workloads:

  fill   send every conversation once, so the cache tiers hold it
  warm   run each decode prompt once, so its store is done
  run    hold the inference load for --window seconds and send the
         restore traffic during that time

A background token is marked as inside when it arrives between the
send and the first token of any returning conversation: the restore
interval. The client records no prompt text.
"""

import argparse
import bisect
import json
import random
import threading
import time

import requests

from session_client import WORDS, session_prompt

SMALL_BASE = 1000  # session numbers of the small conversations start here
BG_TOPICS = (
    "rivers",
    "bridges",
    "harbors",
    "forests",
    "glaciers",
    "orchards",
    "canyons",
    "lanterns",
    "meadows",
    "valleys",
    "anchors",
    "compasses",
    "gardens",
    "windows",
    "signals",
    "prairies",
)


def background_prompt(slot: int) -> str:
    """A short prompt with a long answer; one fixed prompt per slot."""
    topic = BG_TOPICS[slot % len(BG_TOPICS)]
    return (
        f"Stream {slot}. Write a very long, plain description of {topic}. "
        "Continue without a summary and do not stop. /no_think"
    )


def fresh_prompt(a, number: int) -> str:
    """A prompt that no request of another prompt epoch shares a prefix with."""
    rng = random.Random(a.seed * 7919 + a.prompt_epoch * 104729 + number)
    tag = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(10))
    body = " ".join(rng.choice(WORDS) for _ in range(a.prefill_words))
    return (
        f"Note {tag}. {body}\n\nQuestion: which word comes first in this "
        "note after its name? Answer with that word only. /no_think"
    )


def conversation(a, size: str, index: int):
    """Prompt text, code and session number of one conversation."""
    if size == "large":
        session, words = index % a.large_sessions, a.large_words
    else:
        session, words = SMALL_BASE + index % a.small_sessions, a.small_words
    text, code = session_prompt(a.seed, session, words)
    return text, code, session


def merge_intervals(intervals):
    """Sorted, non-overlapping copy of a list of (start, end) pairs."""
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def mark_inside(stamps, intervals):
    """For each timestamp, 1 when it lies inside one of the intervals.

    The intervals must come from merge_intervals. A stamp equal to an
    interval's end counts as inside: the first token of a returning
    conversation ends its own interval.
    """
    starts = [s for s, _ in intervals]
    marks = []
    for t in stamps:
        i = bisect.bisect_right(starts, t) - 1
        marks.append(1 if i >= 0 and t <= intervals[i][1] else 0)
    return marks


def stream_chat(a, text, max_tokens, stop_event=None, ignore_eos=False):
    """Send one chat request and stamp every streamed piece.

    Returns a record with the send time, one timestamp per piece of
    text, the token count that the server reports for each piece when
    it reports one, the answer and the usage.
    """
    body = {
        "model": a.model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    if ignore_eos:
        body["ignore_eos"] = True
    rec = {
        "t_send": time.monotonic_ns(),
        "t_first": None,
        "stamps": [],
        "counts": [],
        "usage": None,
        "finish_reason": None,
        "stopped": False,
        "error": None,
        "status": None,
    }
    pieces = []
    try:
        with requests.post(
            f"{a.base}/v1/chat/completions", json=body, stream=True, timeout=a.timeout
        ) as r:
            rec["status"] = r.status_code
            r.raise_for_status()
            for line in r.iter_lines():
                if stop_event is not None and stop_event.is_set():
                    rec["stopped"] = True
                    break
                if not line or not line.startswith(b"data: "):
                    continue
                data = line[6:]
                if data == b"[DONE]":
                    break
                now = time.monotonic_ns()
                obj = json.loads(data)
                usage = obj.get("usage")
                if usage:
                    rec["usage"] = usage
                for choice in obj.get("choices") or []:
                    if choice.get("finish_reason"):
                        rec["finish_reason"] = choice["finish_reason"]
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if rec["t_first"] is None:
                            rec["t_first"] = now
                        rec["stamps"].append(now)
                        rec["counts"].append(
                            (usage or {}).get("completion_tokens") if usage else None
                        )
                        pieces.append(piece)
    except Exception as error:  # recorded, never hidden
        rec["error"] = repr(error)[:300]
    rec["t_end"] = time.monotonic_ns()
    rec["answer"] = "".join(pieces).strip()
    return rec


def finish(rec, keep_answer):
    """Turn absolute stamps into offsets and drop what is not kept."""
    base = rec["t_send"]
    rec["stamps_us"] = [(t - base) // 1000 for t in rec.pop("stamps")]
    counts = rec.pop("counts")
    rec["counts"] = counts if any(c is not None for c in counts) else None
    usage = rec.get("usage") or {}
    rec["prompt_tokens"] = usage.get("prompt_tokens")
    rec["completion_tokens"] = usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details") or {}
    rec["cached_tokens"] = details.get("cached_tokens")
    rec["pieces"] = len(rec["stamps_us"])
    if rec["t_first"] is not None:
        rec["ttft_s"] = (rec["t_first"] - base) / 1e9
    else:
        rec["ttft_s"] = None
    if not keep_answer:
        rec.pop("answer", None)
    return rec


class Writer:
    """JSON lines from several threads."""

    def __init__(self, path):
        self.f = open(path, "a")
        self.lock = threading.Lock()

    def write(self, rec):
        with self.lock:
            self.f.write(json.dumps(rec) + "\n")
            self.f.flush()


def clock_record(a, workload):
    """Both clocks at one moment, so other logs can be placed in time."""
    return {
        "kind": "clock",
        "workload": workload,
        "label": a.label,
        "wall_ns": time.time_ns(),
        "mono_ns": time.monotonic_ns(),
        "args": {k: v for k, v in vars(a).items() if k not in ("out", "base", "func")},
    }


def fill(a):
    """Send every conversation once, large ones first."""
    out = Writer(a.out)
    out.write(clock_record(a, "fill"))
    bad = 0
    plan = [("large", i) for i in range(a.large_sessions)]
    plan += [("small", i) for i in range(a.small_sessions)]
    for size, index in plan:
        text, code, session = conversation(a, size, index)
        rec = finish(stream_chat(a, text, a.answer_tokens), True)
        rec.update(kind="fill", size=size, session=session, label=a.label)
        rec["correct"] = code in rec.pop("answer", "")
        bad += not rec["correct"]
        out.write(rec)
        print(
            f"fill {size} {session} ttft {rec['ttft_s']} correct {rec['correct']} "
            f"prompt_tokens {rec['prompt_tokens']}",
            flush=True,
        )
    return 1 if bad else 0


def warm(a):
    """Run each decode prompt once to the end."""
    out = Writer(a.out)
    out.write(clock_record(a, "warm"))
    threads = []

    def one(slot):
        rec = finish(
            stream_chat(a, background_prompt(slot), a.bg_tokens, ignore_eos=True),
            False,
        )
        rec.update(kind="warm", slot=slot, label=a.label)
        out.write(rec)

    for slot in range(int(a.level)):
        th = threading.Thread(target=one, args=(slot,))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    return 0


def run(a):
    """One window: the inference load and the restore traffic."""
    out = Writer(a.out)
    out.write(clock_record(a, "run"))
    stop = threading.Event()
    lock = threading.Lock()
    background = []  # finished inference records, stamps still absolute
    restores = []
    rejected = []
    open_restores = [0]
    threads = []

    def slot_loop(slot):
        generation = 0
        while not stop.is_set():
            rec = stream_chat(
                a, background_prompt(slot), a.bg_tokens, stop, ignore_eos=True
            )
            rec.update(kind="background", load="decode", slot=slot)
            rec["generation"] = generation
            with lock:
                background.append(rec)
            generation += 1
            if rec["error"]:
                time.sleep(0.2)

    def one_prefill(number, due_ns):
        rec = stream_chat(a, fresh_prompt(a, number), a.prefill_out_tokens, stop)
        rec.update(kind="background", load="prefill", slot=number, generation=0)
        rec["scheduled_ns"] = due_ns
        with lock:
            background.append(rec)

    def one_restore(index, due_ns):
        text, code, session = conversation(a, a.size, index)
        rec = stream_chat(a, text, a.answer_tokens)
        rec.update(kind="restore", size=a.size, session=session, index=index)
        rec["scheduled_ns"] = due_ns
        rec["correct"] = code in rec["answer"]
        with lock:
            restores.append(rec)
            open_restores[0] -= 1

    decode_level = int(a.level) if a.load == "decode" else 0
    for slot in range(decode_level):
        th = threading.Thread(target=slot_loop, args=(slot,), daemon=True)
        th.start()
        threads.append(th)
    t_begin = time.monotonic_ns()
    # Give the load time to reach its pace before the measured window.
    time.sleep(a.lead_in if a.level else 0.0)

    restore_rate = a.restores_per_s
    if a.restore_gib_s:
        restore_rate = a.restore_gib_s * 2**30 / (a.restore_tokens * a.kv_bytes)
    rng = random.Random(a.seed + 17 + a.window_index)

    def schedule(rate):
        """Arrival times in the window, in ns from its start.

        Equal gaps start half a gap in, so the count in the window is
        the rate times its length, rounded.
        """
        times = []
        t = 0.0 if a.poisson or rate <= 0 else 0.5 / rate
        while rate > 0 and t < a.window:
            times.append(int(t * 1e9))
            t += rng.expovariate(rate) if a.poisson else 1.0 / rate
        return times

    events = [(t, "restore", k) for k, t in enumerate(schedule(restore_rate))]
    if a.load == "prefill":
        events += [(t, "prefill", k) for k, t in enumerate(schedule(a.level))]
    events.sort()
    t_window = time.monotonic_ns()
    workers = []
    for offset, kind, k in events:
        due = t_window + offset
        wait = (due - time.monotonic_ns()) / 1e9
        if wait > 0:
            time.sleep(wait)
        if kind == "prefill":
            th = threading.Thread(target=one_prefill, args=(k, due), daemon=True)
        else:
            with lock:
                full = open_restores[0] >= a.max_inflight
                if not full:
                    open_restores[0] += 1
            if full:
                rejected.append({"index": a.first_index + k, "scheduled_ns": due})
                continue
            th = threading.Thread(
                target=one_restore, args=(a.first_index + k, due), daemon=True
            )
        th.start()
        workers.append(th)
    wait = (t_window + int(a.window * 1e9) - time.monotonic_ns()) / 1e9
    if wait > 0:
        time.sleep(wait)
    t_window_end = time.monotonic_ns()
    # Returns that are still open get a bounded time to end.
    deadline = time.monotonic() + a.drain
    for th in workers:
        th.join(timeout=max(0.0, deadline - time.monotonic()))
    t_stop = time.monotonic_ns()
    stop.set()
    for th in threads:
        th.join(timeout=5)
    # A request that is still open here is counted, not waited for.
    unfinished = sum(1 for th in workers if th.is_alive())

    with lock:
        done_restores = list(restores)
        done_background = list(background)
    intervals = merge_intervals(
        [(r["t_send"], r["t_first"] or r["t_end"]) for r in done_restores]
    )
    bad = 0
    for rec in done_restores:
        bad += not (rec["correct"] and rec["error"] is None)
        late = (rec["t_send"] - rec["scheduled_ns"]) / 1e9
        rec = finish(rec, False)
        rec["label"] = a.label
        rec["start_late_s"] = late
        rec["ttft_from_schedule_s"] = (
            None if rec["ttft_s"] is None else rec["ttft_s"] + late
        )
        out.write(rec)
    for rec in done_background:
        rec["inside"] = "".join(str(m) for m in mark_inside(rec["stamps"], intervals))
        if rec.get("scheduled_ns") is not None:
            rec["start_late_s"] = (rec["t_send"] - rec["scheduled_ns"]) / 1e9
        rec = finish(rec, False)
        rec["label"] = a.label
        out.write(rec)
    out.write(
        {
            "kind": "window",
            "label": a.label,
            "tags": dict(t.split("=", 1) for t in a.tag),
            "load": a.load,
            "level": a.level,
            "ready": decode_level,
            "size": a.size,
            "restores_per_s": restore_rate,
            "restore_gib_s": a.restore_gib_s,
            "restore_tokens": a.restore_tokens,
            "kv_bytes": a.kv_bytes,
            "restores_scheduled": sum(1 for e in events if e[1] == "restore"),
            "restores_rejected": len(rejected),
            "restores_unfinished": unfinished,
            "prefill_scheduled": sum(1 for e in events if e[1] == "prefill"),
            "window_s": a.window,
            "window_index": a.window_index,
            "prompt_epoch": a.prompt_epoch,
            "ttft_target_s": a.ttft_target,
            "itl_target_s": a.itl_target,
            "t_begin": t_begin,
            "t_window": t_window,
            "t_window_end": t_window_end,
            "t_stop": t_stop,
            "intervals": intervals,
            "bad_restores": bad,
        }
    )
    print(
        f"run {a.label}: restores {len(done_restores)} bad {bad} "
        f"rejected {len(rejected)} unfinished {unfinished} "
        f"inference requests {len(done_background)}",
        flush=True,
    )
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="JSON lines, appended")
    ap.add_argument("--label", default="", help="name of this cell in the records")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--large-sessions", type=int, default=16)
    ap.add_argument("--small-sessions", type=int, default=0)
    ap.add_argument("--large-words", type=int, default=9000)
    ap.add_argument("--small-words", type=int, default=1800)
    ap.add_argument("--answer-tokens", type=int, default=24)
    ap.add_argument("--load", choices=("decode", "prefill"), default="decode")
    ap.add_argument(
        "--level",
        type=float,
        default=0,
        help="decode: streams at the same time; prefill: new prompts per second",
    )
    ap.add_argument(
        "--bg-tokens",
        type=int,
        default=1024,
        help="tokens of one decode answer; a stream starts again when it ends",
    )
    ap.add_argument("--prefill-words", type=int, default=2000)
    ap.add_argument("--prefill-out-tokens", type=int, default=16)
    sub = ap.add_subparsers(dest="workload", required=True)
    sub.add_parser("fill").set_defaults(func=fill)
    sub.add_parser("warm").set_defaults(func=warm)
    p = sub.add_parser("run")
    p.set_defaults(func=run)
    p.add_argument("--size", choices=("large", "small"), default="large")
    p.add_argument("--restores-per-s", type=float, default=0.0)
    p.add_argument(
        "--restore-gib-s",
        type=float,
        default=0.0,
        help="useful KV to restore each second; needs --restore-tokens",
    )
    p.add_argument(
        "--restore-tokens",
        type=float,
        default=0.0,
        help="tokens of one returning conversation that the cache holds",
    )
    p.add_argument(
        "--kv-bytes",
        type=int,
        default=147456,
        help="KV bytes of one token over all layers (Qwen3-4B in BF16)",
    )
    p.add_argument(
        "--first-index",
        type=int,
        default=0,
        help="place in the round of this size where the returns start",
    )
    p.add_argument("--max-inflight", type=int, default=64)
    p.add_argument(
        "--poisson",
        action="store_true",
        help="exponential gaps from the seed in place of equal gaps",
    )
    p.add_argument("--window-index", type=int, default=0)
    p.add_argument(
        "--prompt-epoch",
        type=int,
        default=None,
        help="number that no other window of the run has; the new prompts "
        "of the prefill load are drawn from it (default: --window-index)",
    )
    p.add_argument(
        "--tag",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="kept in the window record: method, tier, traced and so on",
    )
    p.add_argument("--window", type=float, default=20.0, help="measured seconds")
    p.add_argument(
        "--lead-in",
        type=float,
        default=3.0,
        help="seconds of inference load before the measured window",
    )
    p.add_argument(
        "--drain",
        type=float,
        default=3.0,
        help="seconds that open returns get after the window",
    )
    p.add_argument(
        "--ttft-target", type=float, default=1.0, help="recorded for the table"
    )
    p.add_argument(
        "--itl-target", type=float, default=0.1, help="recorded for the table"
    )
    a = ap.parse_args()
    if a.workload == "run" and a.restore_gib_s and not a.restore_tokens:
        ap.error("--restore-gib-s needs --restore-tokens")
    if a.workload == "run" and a.prompt_epoch is None:
        a.prompt_epoch = a.window_index
    raise SystemExit(a.func(a))


if __name__ == "__main__":
    main()
