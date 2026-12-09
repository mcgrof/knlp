#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run the d-paged-bench native replay as a transport side load.

The paced mode of tools/d-paged-bench/native.cpp moves restores of one
transfer path at an offered rate, for example from a file straight
into a DMA-BUF in GPU memory. This wrapper gives it the interface that
run_overlap.sh expects of PKV_SIDE_LOAD_CMD (see
overlap_side_load_stub.py): it reads the SIDE_* variables, runs the
binary once, and turns its result into one JSON line per restore and a
summary line in SIDE_OUT.

Variables beside SIDE_*:

  DPB_NATIVE       the native replay binary
  DPB_SOURCE_FILE  the stem of its source file; the restore size in
                   bytes is added to the name. The file is created
                   and filled on the first use and only read after
                   that, so create it with one run before the
                   measured windows
  DPB_ARGS         further options of the binary: the destination, the
                   reads in flight, the path (--pace-path) and the
                   fragment and block sizes
  DPB_ROUTE        the route label of the lines (default native)
  DPB_UNIT_BYTES   the restore size is cut to a multiple of this
                   (default 18874368, one 128-token block of all
                   layers of the model of the serving tests)

A restore is one full pass of --bytes useful bytes. The binary serves
one restore at a time and times each from when it was due, so an
offered rate that it cannot keep shows as lines that end late and as
restores that were never served ("dropped" in the summary). It checks
the bytes of the first and the last restore only.
"""

import json
import os
import shlex
import signal
import subprocess
import sys
import time

GIB = 2**30


def to_lines(doc, route, offered, duration):
    """The lines of one paced result of the native replay."""
    paced = doc["paced"]
    t0 = int(paced["start_monotonic_ns"])
    useful = int(doc["useful_bytes_per_restore"])
    served = int(paced["restores_served"])
    moved = int(paced["read_bytes"] / served) if served else 0
    lines = []
    for due_s, from_due_ms, service_ms in doc["restores"]:
        scheduled = t0 + int(due_s * 1e9)
        end = scheduled + int(from_due_ms * 1e6)
        lines.append(
            {
                "kind": "restore",
                "scheduled_ns": scheduled,
                "start_ns": end - int(service_ms * 1e6),
                "end_ns": end,
                "bytes": moved,
                "useful_bytes": useful,
                "ok": True,
                "route": route,
            }
        )
    due = int(paced["restores_due"])
    lines.append(
        {
            "kind": "summary",
            "route": route,
            "offered_gib_s": offered,
            "achieved_gib_s": served * useful / GIB / duration if duration else 0.0,
            "restores": due,
            "completed": served,
            "dropped": max(0, due - served),
            "unfinished": 0,
            "duration_s": duration,
            "stopped_early": bool(paced.get("stopped_early", False)),
            "path": doc.get("path"),
            "destination": doc.get("destination"),
            "queue_depth": doc.get("queue_depth"),
            # What the transport itself used and how long a restore took.
            "cpu_s": paced.get("cpu_s"),
            "elapsed_s": paced.get("elapsed_s"),
            "reads_submitted": paced.get("reads_submitted"),
            "service_ms": paced.get("service_ms"),
            "upload_ms": paced.get("upload_ms"),
        }
    )
    return lines


def main():
    env = os.environ
    out = env.get("SIDE_OUT")
    native = env.get("DPB_NATIVE")
    source = env.get("DPB_SOURCE_FILE")
    if not out or not native or not source:
        sys.exit("set SIDE_OUT, DPB_NATIVE and DPB_SOURCE_FILE")
    rate = float(env.get("SIDE_RATE_GIB_S", 1))
    duration = float(env.get("SIDE_DURATION_S", 5))
    unit = int(env.get("DPB_UNIT_BYTES", 18874368))
    nbytes = int(float(env.get("SIDE_RESTORE_BYTES", GIB))) // unit * unit
    route = env.get("DPB_ROUTE", "native")
    if nbytes <= 0:
        sys.exit("SIDE_RESTORE_BYTES is smaller than DPB_UNIT_BYTES")
    if rate <= 0:
        # Nothing to move: keep the window and report it.
        time.sleep(duration)
        line = {
            "kind": "summary",
            "route": route,
            "offered_gib_s": 0.0,
            "achieved_gib_s": 0.0,
            "restores": 0,
            "completed": 0,
            "dropped": 0,
            "unfinished": 0,
            "duration_s": duration,
        }
        with open(out, "a") as f:
            f.write(json.dumps(line) + "\n")
        return
    cmd = [
        native,
        "--source-file",
        f"{source}.{nbytes}",
        "--bytes",
        str(nbytes),
        "--active-fraction",
        "1",
        "--seed",
        env.get("SIDE_SEED", "1"),
        "--pace-gib-s",
        repr(rate),
        "--pace-seconds",
        str(max(1, round(duration))),
    ] + shlex.split(env.get("DPB_ARGS", ""))
    child = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: child.send_signal(signal.SIGTERM))
    stdout, _ = child.communicate()
    if child.returncode != 0:
        sys.exit(child.returncode or 1)
    lines = to_lines(json.loads(stdout), route, rate, duration)
    with open(out, "a") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
