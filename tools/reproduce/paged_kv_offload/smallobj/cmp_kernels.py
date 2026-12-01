#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare two sets of dmabuf_sweep.sh results, cell by cell.

Written to compare one kernel build with another. For each buffer kind
and pattern it prints the ratio of new to old throughput over the
cells both have (median, minimum, maximum), the time a cell took
beyond its measured interval, and the registration time. Then, for
the new sweep, it counts the cells that passed and failed by the kind
of the cell that ran before. That shows whether failures follow one
kind of cell, for example one whose buffer the kernel had not released
when the next cell opened the device.

Usage: cmp_kernels.py NEW_DIR OLD_DIR[:KINDS] [OLD_DIR[:KINDS] ...]
  KINDS limits what is taken from that directory. For old results in
  two sweeps: cmp_kernels.py new old-a:host,heap old-b:gpu
"""

import json, os, statistics as st, sys


def load(d, kinds=None):
    o = {}
    for l in open(d + "/cells.jsonl"):
        try:
            c = json.loads(l)
        except Exception:
            continue
        if kinds and c["kind"] not in kinds:
            continue
        k = (c["kind"], c["pattern"], c["bs"], c["qd"])
        p = "%s/%s-%s-%d-qd%d" % (d, *k)
        try:
            wall = os.path.getmtime(p + ".stat1") - os.path.getmtime(p + ".stat0")
        except OSError:
            wall = None
        c["over"] = wall - c["elapsed_s"] if wall else None
        o[k] = c
    return o


new_dir = sys.argv[1]
old = {}
for spec in sys.argv[2:]:
    d, _, kinds = spec.partition(":")
    old.update(load(d, tuple(kinds.split(",")) if kinds else None))
new = load(new_dir)
print(len(old), len(new))
for kind in ("gpu", "heap", "host"):
    for pat in ("read", "write", "rw"):
        r = []
        ov0 = []
        ov1 = []
        reg0 = []
        reg1 = []
        for k in new:
            if k[0] != kind or k[1] != pat or k not in old:
                continue
            a, b = old[k], new[k]
            t0 = a["read_mib_s"] + a["write_mib_s"]
            t1 = b["read_mib_s"] + b["write_mib_s"]
            if t0 > 0:
                r.append((t1 / t0, k[2], k[3]))
            if a["over"] is not None and b["over"] is not None:
                ov0.append(a["over"])
                ov1.append(b["over"])
            reg0.append(a["register_ms"])
            reg1.append(b["register_ms"])
        if r:
            rr = [x[0] for x in r]
            print(
                kind,
                pat,
                "n",
                len(r),
                "ratio med %.3f min %.3f max %.3f" % (st.median(rr), min(rr), max(rr)),
                "overhead_s old %.3f new %.3f" % (st.median(ov0), st.median(ov1)),
                "reg_ms old %.3f new %.3f" % (st.median(reg0), st.median(reg1)),
                "worst",
                min(r),
                "best",
                max(r),
            )
# failing pattern: which predecessor
prev = None
tab = {}
for l in open(new_dir + "/status.txt"):
    if not l.startswith("cell"):
        continue
    _, name, rc = l.split()
    kind = name.split("-")[0]
    pat = name.split("-")[1]
    key = (prev, kind, pat)
    t = tab.setdefault(key, [0, 0])
    t[rc != "rc=0"] += 1
    prev = kind
for k, v in sorted(tab.items(), key=str):
    print("prev,kind,pat", k, "ok/fail", v)
