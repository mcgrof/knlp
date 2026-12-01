#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Timeline of the 9 MiB cache-file reads of one run in its resume phase.

9 MiB is the file of vLLM's file tier for a 64-token page of Qwen3-4B.
Prints how long the process spent inside read calls, the gaps between
consecutive reads and the reads issued in each second. Usage:
read_timeline.py RUN_DIR (needs the syscalls.jsonl of that run).
"""

import json, sys, collections

d = sys.argv[1]
ph = {
    json.loads(l)["phase"]: json.loads(l)["mono_ns"] for l in open(d + "/phases.jsonl")
}
lo, hi = ph["resume_start"], ph["resume_end"]
rd = []
for l in open(d + "/syscalls.jsonl"):
    if '"read"' not in l or "9437184" not in l:
        continue
    c = json.loads(l)
    if (
        c.get("name") == "read"
        and c.get("count") == 9437184
        and lo <= c["ts_enter_ns"] <= hi
    ):
        rd.append(c)
rd.sort(key=lambda c: c["ts_enter_ns"])
busy = sum(c["ts_exit_ns"] - c["ts_enter_ns"] for c in rd) / 1e9
tids = collections.Counter(c.get("pid") or c.get("tid") for c in rd)
gaps = [
    (rd[i + 1]["ts_enter_ns"] - rd[i]["ts_exit_ns"]) / 1e6 for i in range(len(rd) - 1)
]
gaps.sort()
dur = sorted((c["ts_exit_ns"] - c["ts_enter_ns"]) / 1e6 for c in rd)
print(
    "reads",
    len(rd),
    "window",
    (hi - lo) / 1e9,
    "time inside read calls",
    round(busy, 2),
    "threads",
    len(tids),
    tids.most_common(4),
)
print("read ms p50/p90/max", dur[len(dur) // 2], dur[int(len(dur) * 0.9)], dur[-1])
print(
    "gap ms p50/p90/p99/max",
    gaps[len(gaps) // 2],
    gaps[int(len(gaps) * 0.9)],
    gaps[int(len(gaps) * 0.99)],
    gaps[-1],
    "sum gaps s",
    round(sum(g for g in gaps if g > 0) / 1e3, 2),
)
# per-second read counts
b = collections.Counter(int((c["ts_enter_ns"] - lo) / 1e9) for c in rd)
print("reads per second", [b[i] for i in range(int((hi - lo) / 1e9) + 1)])
print(sorted(rd[0].keys()))
