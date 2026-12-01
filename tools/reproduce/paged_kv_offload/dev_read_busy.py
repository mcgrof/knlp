#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Drive read busy time of the restore pass, from the device trace.

For each run directory given: take the NVMe read commands issued
between resume_start and resume_end (phases.jsonl), pair each with
its completion, and print the number of reads, the volume, the time
in which at least one read was outstanding (busy time), the rate
while busy and the mean commands in flight while busy. The busy time
for each conversation divides by the sessions= value of the run's
meta.txt (24 when there is none).

Usage: dev_read_busy.py RUN_DIR...
"""

import json
import re
import sys

CMD = re.compile(
    r'"event_type":"nvme_cmd".*?"kseq":(\d+),.*?"op_name":"(\w+)".*?"bytes":(\d+).*?"ts":(\d+)'
)
CMP = re.compile(r'"event_type":"nvme_cmp".*?"kseq":(\d+),.*?"ts":(\d+)')


def phases(d):
    out = {}
    for line in open(d + "/phases.jsonl"):
        r = json.loads(line)
        out[r["phase"]] = r["mono_ns"]
    return out


def sessions(d):
    try:
        m = re.search(r"\bsessions=(\d+)", open(d + "/meta.txt").read())
    except OSError:
        m = None
    return int(m.group(1)) if m else 24


def cell(d):
    ph = phases(d)
    t0, t1 = ph["resume_start"], ph["resume_end"]
    start = {}
    iv = []
    nbytes = 0
    sizes = {}
    with open(d + "/nvme.jsonl") as f:
        for line in f:
            if '"nvme_cmd"' in line:
                if '"op_name":"read"' not in line:
                    continue
                m = CMD.search(line)
                if not m:
                    continue
                ts = int(m.group(4))
                if ts < t0 or ts > t1:
                    continue
                start[m.group(1)] = (ts, int(m.group(3)))
            elif '"nvme_cmp"' in line:
                m = CMP.search(line)
                if not m:
                    continue
                s = start.pop(m.group(1), None)
                if s is None:
                    continue
                iv.append((s[0], int(m.group(2))))
                nbytes += s[1]
                sizes[s[1]] = sizes.get(s[1], 0) + 1
    iv.sort()
    busy = 0
    total = 0
    cur_s = cur_e = None
    for s, e in iv:
        total += e - s
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        busy += cur_e - cur_s
    busy /= 1e9
    total /= 1e9
    top = sorted(sizes.items(), key=lambda kv: -kv[1])[:2]
    print(
        json.dumps(
            {
                "cell": d,
                "reads": len(iv),
                "gib": round(nbytes / 2**30, 2),
                "busy_s": round(busy, 4),
                "busy_per_conv_s": round(busy / sessions(d), 4),
                "gib_s_while_busy": round(nbytes / 2**30 / busy, 2) if busy else None,
                "mean_in_flight_while_busy": round(total / busy, 1) if busy else None,
                "window_s": round((t1 - t0) / 1e9, 2),
                "top_sizes": top,
            }
        )
    )


for d in sys.argv[1:]:
    try:
        cell(d.rstrip("/"))
    except FileNotFoundError as e:
        print(json.dumps({"cell": d, "missing": str(e)[-60:]}))
