#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reduce a sweep directory to one CSV.

Works on the output of classic_sweep.sh (one fio JSON per cell) and of
dmabuf_sweep.sh (cells.jsonl). For both, the block-layer counters
saved before and after each cell give the number of device commands
and so the mean command size.

Columns: source, kind, pattern, bs, qd, read_mib_s, write_mib_s,
objects_s, lat_ms_mean, lat_ms_p99, cmds_read, cmds_write,
kib_per_read_cmd, kib_per_write_cmd, errors.
"""

import csv
import glob
import json
import os
import re
import sys

UNIT = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30}


def size(s):
    return int(s[:-1]) * UNIT[s[-1]] if s[-1] in UNIT else int(s)


def stat_delta(prefix):
    try:
        a = [int(x) for x in open(prefix + ".stat0").read().split()]
        b = [int(x) for x in open(prefix + ".stat1").read().split()]
    except OSError:
        return None
    d = [y - x for x, y in zip(a, b)]
    # fields: read ios, merges, sectors, ticks, write ios, merges, sectors, ...
    return {"r": d[0], "rs": d[2], "w": d[4], "ws": d[6]}


def per_cmd(sectors, cmds):
    return round(sectors * 512 / 1024 / cmds, 1) if cmds else ""


def rows(d):
    for path in sorted(glob.glob(os.path.join(d, "rand*.json"))):
        name = os.path.basename(path)[:-5]
        m = re.match(r"(randread|randwrite|randrw)-(\w+)-qd(\d+)$", name)
        if not m:
            continue
        try:
            j = json.load(open(path))["jobs"][0]
        except (ValueError, KeyError, IndexError):
            continue
        st = stat_delta(os.path.join(d, name)) or {}
        r, w = j["read"], j["write"]
        ios = r["total_ios"] + w["total_ios"]
        lat = lambda x: x["clat_ns"]["mean"] if x["total_ios"] else 0
        p99 = lambda x: (
            x["clat_ns"].get("percentile", {}).get("99.000000", 0)
            if x["total_ios"]
            else 0
        )
        el = j["job_runtime"] / 1000 or 1
        yield {
            "source": "fio",
            "kind": "classic",
            "pattern": {"randread": "read", "randwrite": "write", "randrw": "rw"}[
                m.group(1)
            ],
            "bs": size(m.group(2)),
            "qd": int(m.group(3)),
            "read_mib_s": round(r["bw_bytes"] / 2**20, 1),
            "write_mib_s": round(w["bw_bytes"] / 2**20, 1),
            "objects_s": round(ios / el, 1),
            "lat_ms_mean": round(
                (lat(r) * r["total_ios"] + lat(w) * w["total_ios"]) / max(ios, 1) / 1e6,
                3,
            ),
            "lat_ms_p99": round(max(p99(r), p99(w)) / 1e6, 3),
            "cmds_read": st.get("r", ""),
            "cmds_write": st.get("w", ""),
            "kib_per_read_cmd": per_cmd(st.get("rs", 0), st.get("r", 0)),
            "kib_per_write_cmd": per_cmd(st.get("ws", 0), st.get("w", 0)),
            "errors": j.get("error", 0),
        }
    cells = os.path.join(d, "cells.jsonl")
    if os.path.exists(cells):
        for line in open(cells):
            try:
                c = json.loads(line)
            except ValueError:
                continue
            name = f"{c['kind']}-{c['pattern']}-{c['bs']}-qd{c['qd']}"
            st = stat_delta(os.path.join(d, name)) or {}
            yield {
                "source": "dmabuf_qd",
                "kind": c["kind"],
                "pattern": c["pattern"],
                "bs": c["bs"],
                "qd": c["qd"],
                "read_mib_s": c["read_mib_s"],
                "write_mib_s": c["write_mib_s"],
                "objects_s": c["objects_s"],
                "lat_ms_mean": round(c["lat_us_mean"] / 1e3, 3),
                "lat_ms_p99": round(c["lat_us_p99"] / 1e3, 3),
                "cmds_read": st.get("r", ""),
                "cmds_write": st.get("w", ""),
                "kib_per_read_cmd": per_cmd(st.get("rs", 0), st.get("r", 0)),
                "kib_per_write_cmd": per_cmd(st.get("ws", 0), st.get("w", 0)),
                "errors": c["errors"],
            }


def main():
    out = csv.writer(sys.stdout)
    first = True
    for r in rows(sys.argv[1]):
        if first:
            out.writerow(r.keys())
            first = False
        out.writerow(r.values())


if __name__ == "__main__":
    main()
