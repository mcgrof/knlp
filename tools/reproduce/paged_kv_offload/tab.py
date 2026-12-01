#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One JSON line for each engine capture under an output directory.

Prints the client wait, the drive read figures from the syscall trace
and each engine's own counters for the copy and storage steps, so the
steps of a restore can be compared. Usage: tab.py OUT_DIR [PHASE]
"""

import glob
import json
import os
import re
import statistics
import sys


def metric(text, name, label=None):
    """Sum of a Prometheus sample over its label sets."""
    tot = None
    for m in re.finditer(
        r"^" + re.escape(name) + r"(\{[^}]*\})? ([0-9.eE+-]+)$", text, re.M
    ):
        if label and (m.group(1) is None or label not in m.group(1)):
            continue
        tot = (tot or 0.0) + float(m.group(2))
    return tot


def by_reason(text, name):
    out = {}
    for m in re.finditer(
        r"^" + re.escape(name) + r"\{[^}]*reason=\"([a-z_]+)\"[^}]*\} ([0-9.eE+-]+)$",
        text,
        re.M,
    ):
        if float(m.group(2)) > 0:
            out[m.group(1)] = out.get(m.group(1), 0) + float(m.group(2))
    return out


def main():
    root = sys.argv[1].rstrip("/")
    phase = sys.argv[2] if len(sys.argv) > 2 else "resume"
    paths = sorted(
        glob.glob(root + "/**/summary.json", recursive=True),
        key=lambda p: (os.path.basename(os.path.dirname(p)), p),
    )
    for p in paths:
        d = os.path.dirname(p)
        try:
            s = json.load(open(p))
        except Exception as e:
            print(d[len(root) + 1 :], "bad summary", e)
            continue
        c = (s.get("client") or {}).get("pass1") or {}
        t = c.get("ttft_from_schedule_s") or sorted(c.get("ttft_s") or [])
        ph = (s.get("syscalls_on_cache_files") or {}).get(phase, {})
        calls = ph.get("calls", {})
        rd = sum(v["bytes_done"] for k, v in calls.items() if "read" in k)
        nrd = sum(v["calls"] for k, v in calls.items() if "read" in k)
        row = {
            "cell": d[len(root) + 1 :],
            "ok": c.get("correct"),
            "n": c.get("requests"),
            "med": round(statistics.median(t), 3) if t else None,
            "max": t[-1] if t else None,
            "win": round((s.get("windows_s") or {}).get(phase, 0), 2),
            "read_gib": round(rd / 2**30, 2),
            "reads": nrd,
            "read_call_s": ph.get("read_call_time_s"),
            "read_wall_s": ph.get("read_busy_wall_s"),
            "inflight": ph.get("max_rw_in_flight"),
            "files": s.get("cache_files_seen"),
            "loss": (s.get("syscall_loss") or {}).get("ringbuf_drops"),
        }
        text = ""
        for f in ("metrics.txt", "lmcache_metrics.txt"):
            try:
                text += open(os.path.join(d, f)).read()
            except OSError:
                pass
        eng = {}
        v = metric(text, "vllm:kv_offload_total_time_total", "CPU_to_GPU")
        if v is not None:
            eng["vllm_h2d_s"] = round(v, 3)
            eng["vllm_d2h_s"] = round(
                metric(text, "vllm:kv_offload_total_time_total", "GPU_to_CPU") or 0, 3
            )
            eng["vllm_tier_read_s"] = round(
                metric(text, "vllm:kv_offload_tiering_read_time_total") or 0, 3
            )
            eng["vllm_refused"] = metric(
                text, "vllm:kv_offload_tiering_promotion_allocation_failures_total"
            )
        v = metric(text, "sglang:load_back_duration_seconds_sum")
        if v is not None:
            eng["sgl_load_s"] = round(v, 3)
            eng["sgl_load_n"] = metric(text, "sglang:load_back_duration_seconds_count")
            eng["sgl_load_tok"] = metric(text, "sglang:load_back_tokens_total")
            eng["sgl_prefetch_tok"] = metric(text, "sglang:prefetched_tokens_total")
            eng["sgl_backup_s"] = round(
                metric(text, "sglang:hicache_backup_duration_seconds_sum") or 0, 3
            )
            eng["sgl_backup_gb"] = round(
                (metric(text, "sglang:hicache_backup_bytes_total") or 0) / 1e9, 2
            )
            eng["sgl_unfulfilled"] = by_reason(
                text, "sglang:storage_prefetch_unfulfilled_tokens_total"
            )
        v = metric(text, "maxserve_cache_disk_bytes_read_bytes_total")
        if v is not None:
            eng["max_disk_read_gb"] = round(v / 1e9, 2)
            eng["max_h2d_gb"] = round(
                (metric(text, "maxserve_cache_h2d_bytes_copied_bytes_total") or 0)
                / 1e9,
                2,
            )
            eng["max_loads_refused"] = metric(
                text, "maxserve_cache_connector_loads_refused_loads_total"
            )
        lm = sorted(
            {
                m.group(1)
                for m in re.finditer(r"^(lmcache[a-zA-Z0-9_:]*)[ {]", text, re.M)
                if re.search(r"second|duration|bytes|hit|miss|evict|fail", m.group(1))
            }
        )
        for name in lm[:60]:
            if name.endswith("_bucket") or name.endswith("_created"):
                continue
            v = metric(text, name)
            if v:
                eng[name] = round(v, 4)
        row.update(eng)
        print(json.dumps(row))


if __name__ == "__main__":
    main()
