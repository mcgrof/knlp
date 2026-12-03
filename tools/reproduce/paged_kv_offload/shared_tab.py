#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stored volume, drive reads and waits of a run with a shared system prompt.

Prints one JSON line per cell. The logical volume is the KV of every
prompt token of the first pass: prompt tokens times the bytes of KV
for one token. "stored_share" is the volume written to the drive in
the first pass as a share of the logical volume, and "read_share" is
the volume read from the drive in the second pass as the same share.
A share of 1.0 means that the engine wrote, or read, the KV of every
token of every conversation once. "stored_share_files" is the size of
the stored files after the first pass as the same share; it leaves
out what the file system and other writers sent to the drive.

Where the engine counts its cache hits (metrics.txt, taken at the end
of the cell, so both passes), "gpu_hit_tokens" are the prompt tokens
it found in GPU memory and "tier_hit_tokens" the tokens it took from
its tiers. SGLang splits the second number into "host_hit_tokens" and
"storage_hit_tokens", and the LMCache server into "l1_hit_tokens"
(host memory) and "l2_hit_tokens" (the drive), counted in whole
chunks. vLLM and MAX count bytes: "to_gpu_gib" is what the host tier
copied to the GPU and "tier_drive_read_gib" what the engine read
from its drive tier; the difference came from host memory.
"fill_read_gib" is the volume the drive read in the first pass.

Usage: shared_tab.py [--kv-bytes-per-token N] CELL_DIR...
"""

import json
import statistics
import sys

KV_BYTES_PER_TOKEN = 147456  # Qwen3-4B, BF16: 36 layers, K and V, 8 heads, 128


def med(v):
    return round(statistics.median(v), 3) if v else None


# Engine counter -> output field. The label text selects one series.
COUNTERS = (
    ("vllm:prefix_cache_hits_total", "", "gpu_hit_tokens"),
    ("vllm:external_prefix_cache_hits_total", "", "tier_hit_tokens"),
    ("sglang:prefill_effective_tokens_total", 'mode="device_hit"', "gpu_hit_tokens"),
    ("sglang:prefill_effective_tokens_total", 'mode="host_hit"', "host_hit_tokens"),
    (
        "sglang:prefill_effective_tokens_total",
        'mode="storage_hit"',
        "storage_hit_tokens",
    ),
    ("maxserve_cache_hits_tokens_total", 'tier="g0"', "gpu_hit_tokens"),
    ("maxserve_cache_hits_tokens_total", 'tier="external"', "tier_hit_tokens"),
    ("maxserve_cache_connector_loads_refused_loads_total", "", "loads_refused"),
    ("lmcache_mp_lookup_hit_l1_tokens_total", "", "l1_hit_tokens"),
    ("lmcache_mp_lookup_hit_l2_tokens_total", "", "l2_hit_tokens"),
    ("lmcache_mp_l2_prefetch_failure_chunks_total", "", "prefetch_failed_chunks"),
    ("lmcache_mp_l1_allocation_failure_chunks_total", "", "l1_alloc_failed_chunks"),
)

# Byte counters, printed in GiB.
BYTE_COUNTERS = (
    ("vllm:kv_offload_total_bytes_total", 'transfer_type="CPU_to_GPU"', "to_gpu_gib"),
    ("vllm:kv_offload_tiering_read_bytes_total", 'tier="1:fs"', "tier_drive_read_gib"),
    ("maxserve_cache_h2d_bytes_copied_bytes_total", "", "to_gpu_gib"),
    ("maxserve_cache_disk_bytes_read_bytes_total", "", "tier_drive_read_gib"),
)


def engine_counters(paths):
    """Cache hit counters of the engine, from its metrics pages."""
    out = {}
    lines = []
    for path in paths:
        try:
            lines += open(path).read().split("\n")
        except OSError:
            pass
    for line in lines:
        if not line or line[0] == "#":
            continue
        name = line.split("{")[0].split(" ")[0]
        try:
            value = float(line.rsplit(" ", 1)[1])
        except (ValueError, IndexError):
            continue
        for metric, label, field in COUNTERS:
            if name == metric and label in line:
                out[field] = int(value)
        for metric, label, field in BYTE_COUNTERS:
            if name == metric and label in line:
                out[field] = round(value / 2**30, 2)
    if "host_hit_tokens" in out or "storage_hit_tokens" in out:
        out["tier_hit_tokens"] = out.get("host_hit_tokens", 0) + out.get(
            "storage_hit_tokens", 0
        )
    return out


def cell(d, per_token):
    rows = [json.loads(line) for line in open(d + "/requests.jsonl")]
    first_pass = [r for r in rows if r["pass"] == 0]
    second_pass = [r for r in rows if r["pass"] == 1]

    def wait(r):
        w = r.get("ttft_from_schedule_s")
        return r["ttft_s"] if w is None else w

    w = sorted(wait(r) for r in second_pass if wait(r) is not None)
    tokens = sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in first_pass)
    out = {
        "cell": "/".join(d.rstrip("/").split("/")[-3:]),
        "returns": len(second_pass),
        "correct": sum(1 for r in second_pass if r.get("correct")),
        "median_s": med(w),
        "worst_s": round(w[-1], 3) if w else None,
        "slow_returns": sum(1 for x in w if x > 0.3),
        "first_cold_s": (
            round(first_pass[0]["ttft_s"], 3)
            if first_pass and first_pass[0].get("ttft_s")
            else None
        ),
        "other_cold_median_s": med(
            [r["ttft_s"] for r in first_pass[1:] if r.get("ttft_s")]
        ),
        "prompt_tokens": tokens,
        "logical_gib": round(tokens * per_token / 2**30, 2),
    }
    try:
        s = json.load(open(d + "/summary.json"))
        dev = s["device_namespace_total"]
        wr = dev["fill"]["data_bytes"].get("write", 0)
        rd = dev["resume"]["data_bytes"].get("read", 0)
        out["fill_write_gib"] = round(wr / 2**30, 2)
        out["resume_read_gib"] = round(rd / 2**30, 2)
        out["fill_read_gib"] = round(
            dev["fill"]["data_bytes"].get("read", 0) / 2**30, 2
        )
        out["resume_write_gib"] = round(
            dev["resume"]["data_bytes"].get("write", 0) / 2**30, 2
        )
        if tokens:
            out["stored_share"] = round(wr / (tokens * per_token), 3)
            out["read_share"] = round(rd / (tokens * per_token), 3)
        out["resume_window_s"] = round(s["windows_s"]["resume"], 2)
        out["tracer_drops"] = (s.get("syscall_loss") or {}).get("ringbuf_drops")
    except (OSError, KeyError, ValueError) as e:
        out["summary"] = "missing: " + str(e)
    try:
        last = open(d + "/cache_dir_after_fill.txt").read().split("\n")
        sizes = [x.split()[0] for x in last if x.split() and x.split()[0].isdigit()]
        out["files_after_fill"] = int(sizes[-2]) if len(sizes) > 1 else None
        out["dir_gib_after_fill"] = round(int(sizes[-1]) / 2**30, 2) if sizes else None
        if sizes and tokens:
            out["stored_share_files"] = round(int(sizes[-1]) / (tokens * per_token), 3)
    except (OSError, ValueError, IndexError):
        pass
    out.update(engine_counters([d + "/metrics.txt", d + "/lmcache_metrics.txt"]))
    print(json.dumps(out))


def main():
    args = sys.argv[1:]
    per_token = KV_BYTES_PER_TOKEN
    if args and args[0] == "--kv-bytes-per-token":
        per_token = int(args[1])
        args = args[2:]
    for d in args:
        try:
            cell(d.rstrip("/"), per_token)
        except FileNotFoundError as e:
            print(json.dumps({"cell": d, "missing": str(e)[-60:]}))


if __name__ == "__main__":
    main()
