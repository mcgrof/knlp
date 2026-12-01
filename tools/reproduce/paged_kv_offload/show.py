#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Print one summary.json of analyze_run.py as a few readable lines.

Usage: show.py RUN_DIR/summary.json
"""

import json, sys

r = json.load(open(sys.argv[1]))
print(
    "CONFIG",
    r["config_dir"],
    "windows",
    {k: round(v, 1) for k, v in r["windows_s"].items()},
)
c = r["client"]
for p in ("pass0", "pass1"):
    if p in c:
        print(
            " ",
            p,
            c[p]["requests"],
            "correct",
            c[p]["correct"],
            "median ttft",
            c[p]["ttft_median_s"],
            "min/max",
            min(c[p]["ttft_s"] or [0]),
            max(c[p]["ttft_s"] or [0]),
            "ptok",
            c[p]["prompt_tokens"][:3],
        )
print(
    "  answers equal",
    c.get("answers_equal_across_passes"),
    "cache files",
    r["cache_files_seen"],
    "opens",
    r["cache_file_opens"],
    "loss",
    r["syscall_loss"],
)


def h(x):
    return x if len(x) <= 6 else x[:2] + ["..."] + x[-3:]


for ph, v in r["syscalls_on_cache_files"].items():
    print(
        "  SYS",
        ph,
        {
            k: (
                (x["calls"], x["bytes_done"])
                if not x.get("modes")
                else (x["calls"], x["modes"])
            )
            for k, x in v["calls"].items()
        },
    )
    print(
        "      rd",
        h(v["read_size_hist"]),
        "wr",
        h(v["write_size_hist"]),
        "max in flight",
        v["max_rw_in_flight"],
    )
for ph, v in r["device_namespace_total"].items():
    print(
        "  DEV",
        ph,
        v["commands"],
        {k: round(b / 2**30, 2) for k, b in v["data_bytes"].items() if b},
        "GiB fua",
        v["fua_writes"],
        "dealloc",
        v["deallocate_commands"],
        "maxqd",
        v["max_commands_in_flight"],
        "meanqd",
        v["mean_commands_in_flight"],
    )
    print("      wr", h(v["write_size_hist"]), "rd", h(v["read_size_hist"]))
print("  drops", r["device_drops"])
