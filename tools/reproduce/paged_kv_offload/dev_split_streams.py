#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Split the reads of a restore pass between the engine and a second stream.

The engine's cache files were written in this run, between fill_start
and resume_start. A read of the restore pass whose start block lies in
a range written then belongs to the engine; any other read belongs to
the second stream (a file written before the run started).

Prints, for each run directory: the engine's reads, volume, busy time
and rate while busy; and the second stream's volume and its rate while
the engine is busy and while it is not.

Usage: dev_split_streams.py RUN_DIR...
"""

import bisect
import json
import re
import sys

CMD = re.compile(
    r'"event_type":"nvme_cmd".*?"kseq":(\d+),.*?"op_name":"(\w+)".*?"slba":(\d+),"nlb":(\d+),"bytes":(\d+).*?"ts":(\d+)'
)
CMP = re.compile(r'"event_type":"nvme_cmp".*?"kseq":(\d+),.*?"ts":(\d+)')


def phases(d):
    out = {}
    for line in open(d + "/phases.jsonl"):
        r = json.loads(line)
        out[r["phase"]] = r["mono_ns"]
    return out


def union(iv):
    iv.sort()
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def overlap(merged, starts, s, e):
    """Length of [s, e] that lies inside the merged intervals."""
    i = bisect.bisect_right(starts, s) - 1
    if i < 0:
        i = 0
    tot = 0
    while i < len(merged) and merged[i][0] < e:
        a, b = merged[i]
        lo, hi = max(a, s), min(b, e)
        if hi > lo:
            tot += hi - lo
        i += 1
    return tot


def cell(d):
    ph = phases(d)
    f0, r0, r1 = ph["fill_start"], ph["resume_start"], ph["resume_end"]
    written = []
    reads = {}
    done = []
    with open(d + "/nvme.jsonl") as f:
        for line in f:
            if '"nvme_cmd"' in line:
                m = CMD.search(line)
                if not m:
                    continue
                kseq, op, slba, nlb, nbytes, ts = m.groups()
                ts = int(ts)
                if op == "write" and f0 <= ts < r0:
                    written.append((int(slba), int(slba) + int(nlb)))
                elif op == "read" and r0 <= ts <= r1:
                    reads[kseq] = (ts, int(slba), int(nbytes))
            elif '"nvme_cmp"' in line and reads:
                m = CMP.search(line)
                if not m:
                    continue
                r = reads.pop(m.group(1), None)
                if r is not None:
                    done.append((r[0], int(m.group(2)), r[1], r[2]))
    w = union([[a, b] for a, b in written])
    wstarts = [a for a, _ in w]

    def is_engine(slba):
        i = bisect.bisect_right(wstarts, slba) - 1
        return i >= 0 and slba < w[i][1]

    eng = [(s, e, n) for s, e, lba, n in done if is_engine(lba)]
    bg = [(s, e, n) for s, e, lba, n in done if not is_engine(lba)]
    eng_busy = union([[s, e] for s, e, _ in eng])
    busy_s = sum(b - a for a, b in eng_busy) / 1e9
    eng_bytes = sum(n for _, _, n in eng)
    starts = [a for a, _ in eng_busy]
    # Second stream: bytes moved while the engine is busy, taking each
    # command's bytes in proportion to its time inside engine-busy time.
    bg_bytes = sum(n for _, _, n in bg)
    bg_in = 0.0
    for s, e, n in bg:
        if e > s:
            bg_in += n * overlap(eng_busy, starts, s, e) / (e - s)
    window = (r1 - r0) / 1e9
    idle_s = window - busy_s
    print(
        json.dumps(
            {
                "cell": d,
                "engine_reads": len(eng),
                "engine_gib": round(eng_bytes / 2**30, 2),
                "engine_busy_s": round(busy_s, 3),
                "engine_gib_s_while_busy": (
                    round(eng_bytes / 2**30 / busy_s, 2) if busy_s else None
                ),
                "engine_mean_in_flight_mib": (
                    round(sum((e - s) * n for s, e, n in eng) / 1e9 / busy_s / 2**20, 0)
                    if busy_s
                    else None
                ),
                "second_gib": round(bg_bytes / 2**30, 2),
                "second_gib_s_while_engine_busy": (
                    round(bg_in / 2**30 / busy_s, 2) if busy_s else None
                ),
                "second_gib_s_while_engine_idle": (
                    round((bg_bytes - bg_in) / 2**30 / idle_s, 2)
                    if idle_s > 0
                    else None
                ),
                "both_gib_s_while_engine_busy": (
                    round((eng_bytes + bg_in) / 2**30 / busy_s, 2) if busy_s else None
                ),
                "window_s": round(window, 2),
            }
        )
    )


for d in sys.argv[1:]:
    try:
        cell(d.rstrip("/"))
    except FileNotFoundError as e:
        print(json.dumps({"cell": d, "missing": str(e)[-60:]}))
