#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A stand-in for a transport side load, for tests on a CPU.

A transport side load is a command that moves restore traffic at an
offered rate beside a serving engine, on the same GPU, without going
through the engine. run_overlap.sh starts the command named by
PKV_SIDE_LOAD_CMD for each window with these variables set:

  SIDE_RATE_GIB_S     useful KV to move each second
  SIDE_DURATION_S     seconds to keep that pace
  SIDE_RESTORE_BYTES  useful bytes of one restore
  SIDE_DEADLINE_S     time from the scheduled start in which a restore
                      must end to count as on time
  SIDE_OUT            file for the JSON lines
  SIDE_SEED           seed of the run

The command schedules restores at equal gaps from its own start, moves
each one and appends one line per restore to SIDE_OUT:

  {"kind": "restore", "scheduled_ns": .., "start_ns": .., "end_ns": ..,
   "bytes": .., "useful_bytes": .., "ok": true, "route": ".."}

with times on CLOCK_MONOTONIC in nanoseconds, then one last line:

  {"kind": "summary", "route": "..", "offered_gib_s": ..,
   "achieved_gib_s": .., "restores": .., "completed": ..,
   "dropped": .., "unfinished": .., "duration_s": ..}

"dropped" counts restores that it did not start because too many were
open; "unfinished" counts restores still open at the end. It exits 0
when the pacing ran, also in overload, and nonzero when the setup or a
byte check failed. On SIGTERM it stops and still writes the summary.

This stand-in moves no data. A restore takes its bytes divided by
--capacity-gib-s, one at a time, so an offered rate above the capacity
overloads it as a real transport would. Flags replace the variables.
"""

import argparse
import json
import os
import signal
import threading
import time

GIB = 2**30


def main():
    env = os.environ
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--rate-gib-s", type=float, default=float(env.get("SIDE_RATE_GIB_S", 1))
    )
    ap.add_argument(
        "--duration-s", type=float, default=float(env.get("SIDE_DURATION_S", 5))
    )
    ap.add_argument(
        "--restore-bytes",
        type=int,
        default=int(float(env.get("SIDE_RESTORE_BYTES", GIB))),
    )
    ap.add_argument(
        "--deadline-s", type=float, default=float(env.get("SIDE_DEADLINE_S", 1))
    )
    ap.add_argument("--out", default=env.get("SIDE_OUT"))
    ap.add_argument("--route", default="stub")
    ap.add_argument("--capacity-gib-s", type=float, default=8.0)
    ap.add_argument("--max-open", type=int, default=64)
    a = ap.parse_args()
    if not a.out:
        ap.error("set SIDE_OUT or --out")
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    lock = threading.Lock()
    server = threading.Lock()  # one restore moves at a time
    out = open(a.out, "a")
    state = {"open": 0, "done": 0, "dropped": 0, "bytes": 0}

    def write(rec):
        with lock:
            out.write(json.dumps(rec) + "\n")
            out.flush()

    def restore(scheduled):
        with server:
            start = time.monotonic_ns()
            stop.wait(a.restore_bytes / (a.capacity_gib_s * GIB))
            end = time.monotonic_ns()
        ok = not stop.is_set()
        with lock:
            state["open"] -= 1
            if ok:
                state["done"] += 1
                state["bytes"] += a.restore_bytes
        if ok:
            write(
                {
                    "kind": "restore",
                    "scheduled_ns": scheduled,
                    "start_ns": start,
                    "end_ns": end,
                    "bytes": a.restore_bytes,
                    "useful_bytes": a.restore_bytes,
                    "ok": True,
                    "route": a.route,
                }
            )

    gap = a.restore_bytes / (a.rate_gib_s * GIB) if a.rate_gib_s > 0 else None
    t0 = time.monotonic_ns()
    count = 0
    threads = []
    while gap is not None and count * gap < a.duration_s and not stop.is_set():
        due = t0 + int(count * gap * 1e9)
        wait = (due - time.monotonic_ns()) / 1e9
        if wait > 0 and stop.wait(wait):
            break
        count += 1
        with lock:
            full = state["open"] >= a.max_open
            if full:
                state["dropped"] += 1
            else:
                state["open"] += 1
        if not full:
            th = threading.Thread(target=restore, args=(due,), daemon=True)
            th.start()
            threads.append(th)
    left = t0 / 1e9 + a.duration_s - time.monotonic()
    if left > 0:
        stop.wait(left)
    with lock:
        unfinished = state["open"]
        summary = {
            "kind": "summary",
            "route": a.route,
            "offered_gib_s": a.rate_gib_s,
            "achieved_gib_s": state["bytes"] / GIB / a.duration_s,
            "restores": count,
            "completed": state["done"],
            "dropped": state["dropped"],
            "unfinished": unfinished,
            "duration_s": a.duration_s,
        }
    stop.set()
    write(summary)


if __name__ == "__main__":
    main()
