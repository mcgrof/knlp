#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Waits of repeated returns, split by how often a conversation returns.

The second pass of a cell can visit a conversation several times
(PKV_RESUME_ORDER). A visit is "cold" when its conversation returns
once in the pass, "hot_first" for the first return of a conversation
that returns several times, and "hot_later" for its other returns.

Prints one JSON line per cell: for each class the number of visits,
the correct answers and the median and worst wait for the first token;
the volume read from the drive in the pass; and that volume as a share
of one full read for every visit and for every distinct conversation.
A conversation's stored size is the volume written in the first pass
divided by the number of conversations.

Usage: ramcache_tab.py CELL_DIR...
"""

import json
import statistics
import sys


def cell(d):
    rows = [json.loads(line) for line in open(d + "/requests.jsonl")]
    first_pass = [r for r in rows if r["pass"] == 0]
    second_pass = [r for r in rows if r["pass"] == 1]
    second_pass.sort(key=lambda r: r.get("scheduled_s", r["mono_ns"]))
    visits = {}
    for r in second_pass:
        visits[r["session"]] = visits.get(r["session"], 0) + 1
    seen = {}
    classes = {"cold": [], "hot_first": [], "hot_later": []}
    for r in second_pass:
        s = r["session"]
        seen[s] = seen.get(s, 0) + 1
        if visits[s] == 1:
            k = "cold"
        elif seen[s] == 1:
            k = "hot_first"
        else:
            k = "hot_later"
        classes[k].append(r)

    def wait(r):
        w = r.get("ttft_from_schedule_s")
        return r["ttft_s"] if w is None else w

    out = {"cell": "/".join(d.rstrip("/").split("/")[-3:]), "visits": len(second_pass)}
    for k, rs in classes.items():
        w = sorted(wait(r) for r in rs if wait(r) is not None)
        out[k] = {
            "n": len(rs),
            "correct": sum(1 for r in rs if r.get("correct")),
            "median_s": round(statistics.median(w), 3) if w else None,
            "worst_s": round(w[-1], 3) if w else None,
        }
    try:
        s = json.load(open(d + "/summary.json"))
        dev = s["device_namespace_total"]
        wr = dev["fill"]["data_bytes"].get("write", 0)
        rd = dev["resume"]["data_bytes"].get("read", 0)
        per = wr / max(1, len(first_pass))
        out["stored_gib_per_conversation"] = round(per / 2**30, 2)
        out["resume_read_gib"] = round(rd / 2**30, 2)
        if per:
            out["read_share_of_all_visits"] = round(rd / (per * len(second_pass)), 2)
            out["read_share_of_distinct"] = round(rd / (per * len(visits)), 2)
        out["resume_window_s"] = round(s["windows_s"]["resume"], 2)
    except (OSError, KeyError) as e:
        out["summary"] = "missing: " + str(e)
    print(json.dumps(out))


for d in sys.argv[1:]:
    try:
        cell(d.rstrip("/"))
    except FileNotFoundError as e:
        print(json.dumps({"cell": d, "missing": str(e)[-60:]}))
