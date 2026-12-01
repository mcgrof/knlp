#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Summarize the capture of one engine configuration into a small JSON report.

Inputs in the run directory that run_engine.sh wrote: requests.jsonl
(client), phases.jsonl (harness phase marks), syscalls.jsonl (syscall
tracer, the serving process tree only) and nvme.jsonl (NVMe tracer,
the whole namespace).

Syscall level: only calls on files under the configuration's cache
directory are counted. The file is known from the path recorded at
open and from the device and inode on every later call.

Device level: the namespace can be shared with other work on the
host, so device figures are namespace totals per phase. They are an
upper bound on what the engine caused. They are not attributed to it.

All tracer timestamps and the phase marks are CLOCK_MONOTONIC.
"""

import argparse
import collections
import json
import os
import statistics
import sys

O_DIRECT = 0o40000
RW = {
    "read",
    "pread64",
    "readv",
    "preadv",
    "preadv2",
    "write",
    "pwrite64",
    "writev",
    "pwritev",
    "pwritev2",
}
READS = {"read", "pread64", "readv", "preadv", "preadv2"}


def load(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    out.append({"_bad_line": True})
    return out


def size_hist(sizes):
    c = collections.Counter(sizes)
    return [[s, n] for s, n in sorted(c.items())]


def max_overlap(intervals):
    ev = []
    for a, b in intervals:
        ev.append((a, 1))
        ev.append((b, -1))
    ev.sort(key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def union_s(intervals):
    """Seconds during which at least one interval is open."""
    tot = 0
    end = None
    for a, b in sorted(intervals):
        if end is None or a > end:
            tot += b - a
            end = b
        elif b > end:
            tot += b - end
            end = b
    return tot / 1e9


def mean_depth(intervals, t0, t1):
    if t1 <= t0:
        return None
    tot = 0
    for a, b in intervals:
        tot += max(0, min(b, t1) - max(a, t0))
    return tot / (t1 - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--cache-substr", default="/cache-")
    a = ap.parse_args()
    d = a.run_dir

    phases = {
        p["phase"]: p["mono_ns"] for p in load(f"{d}/phases.jsonl") if "phase" in p
    }
    windows = {}
    for key in phases:
        name = key[: -len("_start")] if key.endswith("_start") else None
        if name and f"{name}_end" in phases:
            windows[name] = (phases[key], phases[f"{name}_end"])

    def phase_of(ts):
        for name, (lo, hi) in windows.items():
            if lo <= ts <= hi:
                return name
        return "other"

    report = {
        "config_dir": os.path.basename(d.rstrip("/")),
        "windows_s": {k: (v[1] - v[0]) / 1e9 for k, v in windows.items()},
    }

    # ---- client ----
    reqs = [r for r in load(f"{d}/requests.jsonl") if "session" in r]
    by_pass = collections.defaultdict(list)
    for r in reqs:
        by_pass[r["pass"]].append(r)
    client = {}
    for p, rs in sorted(by_pass.items()):
        ttft = [r["ttft_s"] for r in rs if r.get("ttft_s") is not None]
        client[f"pass{p}"] = {
            "requests": len(rs),
            "correct": sum(bool(r["correct"]) for r in rs),
            "ttft_s": [round(x, 3) for x in ttft],
            "ttft_median_s": round(statistics.median(ttft), 3) if ttft else None,
            "variant": sorted({r.get("variant", "same") for r in rs}),
            "errors": sum(1 for r in rs if r.get("error")),
            "ttft_from_schedule_s": sorted(
                round(r["ttft_from_schedule_s"], 3)
                for r in rs
                if r.get("ttft_from_schedule_s") is not None
            ),
            "prompt_tokens": sorted(
                {(r.get("usage") or {}).get("prompt_tokens") for r in rs},
                key=lambda x: (x is None, x),
            ),
        }
    if 0 in by_pass and 1 in by_pass:
        a0 = {r["session"]: r["answer"] for r in by_pass[0]}
        a1 = {r["session"]: r["answer"] for r in by_pass[1]}
        client["answers_equal_across_passes"] = sum(a0.get(s) == a1.get(s) for s in a0)
    # Restored against cold: the same prompt must give the same tokens
    # and, within a stated tolerance, the same log-probabilities.
    if 0 in by_pass:
        base = {r["session"]: r for r in by_pass[0]}
        for p, rs in sorted(by_pass.items()):
            if p == 0 or any(r.get("variant", "same") != "same" for r in rs):
                continue
            same_tokens = compared = 0
            worst = 0.0
            for r in rs:
                b = base.get(r["session"])
                if not b or not r.get("logprobs") or not b.get("logprobs"):
                    continue
                compared += 1
                ta = [t for t, _ in b["logprobs"]]
                tb = [t for t, _ in r["logprobs"]]
                same_tokens += ta == tb
                for (_, x), (_, y) in zip(b["logprobs"], r["logprobs"]):
                    if x is not None and y is not None:
                        worst = max(worst, abs(x - y))
            client[f"pass{p}"]["logprob_vs_pass0"] = {
                "sessions_compared": compared,
                "sessions_same_tokens": same_tokens,
                "max_abs_logprob_diff": worst,
            }
    report["client"] = client

    # ---- syscalls on cache files ----
    calls = []
    loss = None
    for r in load(f"{d}/syscalls.jsonl"):
        if r.get("type") == "call":
            calls.append(r)
        elif r.get("type") == "loss":
            loss = r
    cache_files = {}  # (dev, ino) -> path
    open_flags = collections.Counter()
    for c in calls:
        if c.get("kind") == "open" and c.get("ret", -1) >= 0:
            path = c.get("path_resolved") or c.get("path") or ""
            if a.cache_substr in path:
                open_flags[
                    "direct" if (c.get("flags") or 0) & O_DIRECT else "buffered"
                ] += 1
    # A call's own dev and ino identify the file; learn which inodes are
    # cache files from calls whose descriptor resolves to a cache path.
    for c in calls:
        path = c.get("path_resolved") or c.get("path") or ""
        if a.cache_substr in path and c.get("ino") is not None:
            cache_files[(c.get("dev"), c.get("ino"))] = path
    # Files opened by path carry no inode on the open record; take the
    # inode from the first later call on the returned descriptor.
    fd_path = {}
    for c in calls:
        if c.get("kind") == "open" and c.get("ret", -1) >= 0:
            path = c.get("path_resolved") or c.get("path") or ""
            if a.cache_substr in path:
                fd_path[(c.get("tgid"), c["ret"])] = path
        elif c.get("name") in ("close",):
            fd_path.pop((c.get("tgid"), c.get("fd")), None)
        elif c.get("fd") is not None and (c.get("tgid"), c.get("fd")) in fd_path:
            if c.get("ino") is not None:
                cache_files[(c.get("dev"), c.get("ino"))] = fd_path[
                    (c.get("tgid"), c.get("fd"))
                ]

    sysrep = {}
    per_phase = collections.defaultdict(
        lambda: collections.defaultdict(
            lambda: {"calls": 0, "bytes_requested": 0, "bytes_done": 0, "errors": 0}
        )
    )
    sizes = collections.defaultdict(lambda: collections.defaultdict(list))
    intervals = collections.defaultdict(list)
    dir_intervals = collections.defaultdict(lambda: {"read": [], "write": []})
    path_calls = collections.Counter()
    for c in calls:
        name = c.get("name")
        key = (c.get("dev"), c.get("ino"))
        on_cache = key in cache_files
        path = c.get("path_resolved") or c.get("path") or ""
        path2 = c.get("path2") or ""
        if not on_cache and a.cache_substr not in path and a.cache_substr not in path2:
            continue
        ph = phase_of(c.get("ts_enter_ns", 0))
        e = per_phase[ph][name]
        e["calls"] += 1
        if (c.get("errno") or 0) != 0:
            e["errors"] += 1
        if name in RW:
            e["bytes_requested"] += c.get("count") or 0
            e["bytes_done"] += max(c.get("ret") or 0, 0)
            sizes[ph]["read" if name in READS else "write"].append(c.get("count") or 0)
            intervals[ph].append((c["ts_enter_ns"], c["ts_exit_ns"]))
            dir_intervals[ph]["read" if name in READS else "write"].append(
                (c["ts_enter_ns"], c["ts_exit_ns"])
            )
        if name == "fallocate":
            e.setdefault("modes", collections.Counter())[c.get("arg")] += 1
            e["bytes_requested"] += c.get("count") or 0
        if c.get("kind") in ("open", "path", "path2"):
            path_calls[name] += 1
    for ph, names in per_phase.items():
        out = {}
        for n, e in sorted(names.items()):
            if "modes" in e:
                e["modes"] = dict(e["modes"])
            out[n] = e
        sysrep[ph] = {
            "calls": out,
            "read_size_hist": size_hist(sizes[ph]["read"]),
            "write_size_hist": size_hist(sizes[ph]["write"]),
            "max_rw_in_flight": max_overlap(intervals[ph]),
            # Time inside read or write calls on cache files: the sum over
            # calls, and the wall time with at least one call open.
            "read_call_time_s": round(
                sum(b - a for a, b in dir_intervals[ph]["read"]) / 1e9, 4
            ),
            "read_busy_wall_s": round(union_s(dir_intervals[ph]["read"]), 4),
            "write_call_time_s": round(
                sum(b - a for a, b in dir_intervals[ph]["write"]) / 1e9, 4
            ),
            "write_busy_wall_s": round(union_s(dir_intervals[ph]["write"]), 4),
        }
    report["syscalls_on_cache_files"] = sysrep
    report["cache_files_seen"] = len(cache_files)
    report["cache_file_opens"] = dict(open_flags)
    report["syscall_loss"] = (
        None
        if loss is None
        else {
            k: loss.get(k)
            for k in (
                "records",
                "ringbuf_drops",
                "join_miss",
                "stash_fail",
                "iov_truncated",
                "filtered_calls",
            )
        }
    )
    report["syscall_records"] = len(calls)

    # ---- device, whole namespace ----
    cmds = {}
    devrep = collections.defaultdict(
        lambda: {
            "commands": collections.Counter(),
            "bytes": collections.Counter(),
            "fua_writes": 0,
            "deallocate_commands": 0,
            "dsm_ranges": 0,
            "sizes": collections.defaultdict(list),
            "intervals": [],
            "status_errors": 0,
        }
    )
    drops = None
    for r in load(f"{d}/nvme.jsonl"):
        et = r.get("event_type")
        if et == "nvme_cmd":
            cmds[r["kseq"]] = r
        elif et == "nvme_cmp":
            c = cmds.get(r.get("kseq"))
            if c is None:
                continue
            ph = phase_of(c["ts"])
            e = devrep[ph]
            op = c["op_name"]
            e["commands"][op] += 1
            e["bytes"][op] += c.get("data_len") or 0
            if c.get("fua"):
                e["fua_writes"] += 1
            if c.get("deallocate"):
                e["deallocate_commands"] += 1
                e["dsm_ranges"] += c.get("dsm_ranges") or 0
            if op in ("read", "write"):
                e["sizes"][op].append(c["bytes"])
            e["intervals"].append((c["ts"], r["ts"]))
            if r.get("status"):
                e["status_errors"] += 1
        elif et == "drops":
            drops = r
    dev_out = {}
    for ph, e in devrep.items():
        lo, hi = windows.get(ph, (None, None))
        dev_out[ph] = {
            "commands": dict(e["commands"]),
            "data_bytes": dict(e["bytes"]),
            "fua_writes": e["fua_writes"],
            "deallocate_commands": e["deallocate_commands"],
            "dsm_ranges": e["dsm_ranges"],
            "read_size_hist": size_hist(e["sizes"]["read"]),
            "write_size_hist": size_hist(e["sizes"]["write"]),
            "max_commands_in_flight": max_overlap(e["intervals"]),
            "mean_commands_in_flight": (
                None if lo is None else round(mean_depth(e["intervals"], lo, hi), 3)
            ),
            "status_errors": e["status_errors"],
        }
    report["device_namespace_total"] = dev_out
    report["device_drops"] = drops

    json.dump(report, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
