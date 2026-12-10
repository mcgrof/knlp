#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Table of the overlap runs: inference that met its targets beside restores.

Usage: overlap_tab.py REQUESTS.jsonl [--spans FILE ...] [--otlp FILE]
           [--samples FILE] [--side-dir DIR] [--json OUT] [--label LABEL ...]

REQUESTS.jsonl is the output of overlap_client.py. One window is one
`run` of the client; its label names the cell. Times inside a window
count from its measured start to its measured end. For each window:

  goodput     inference tokens per second from requests that met both
              targets, and the share of requests that met them
              (attainment). A request meets the first-token target
              when its first token came within TTFT of its send (decode
              stream) or of its scheduled arrival (new prompt). It
              meets the inter-token target when the 95th percentile of
              its gaps in the window is at most ITL; with fewer than 20
              gaps its largest gap is used. The requests that missed
              are counted by cause: first token late, and a gap above
              the target. A request can miss both.
  first-token goodput
              the same tokens per second with the first-token target
              alone. An engine that computes a long prompt in one
              batch holds every answer that it is decoding for the
              length of that batch. When that is longer than ITL, two
              prompts that overlap break the gap target with no
              restore at all. The two goodputs keep that effect apart
              from requests that wait in the queue.
  new prompts under the prefill load, the share of the prompt tokens
              that the engine took from its cache. A new prompt must be
              computed, so the share must be near zero. More than 5%
              gets the mark REUSED PROMPTS: the window repeated prompts
              of an earlier window, and its load was lighter than its
              level says
  restores    useful KV per second that was offered, that completed,
              and that completed within TTFT of its scheduled arrival;
              and the returns that were late, still open at the end,
              not sent because too many were open, or failed
  itl in/out  median gap between two tokens of a decode stream, when
              the second one arrived inside or outside a restore
              interval (send to first token of a return)
  rate ratio  per stream, tokens per second inside against outside
              restore intervals
  stall       the longest gap of a stream across one restore interval
  spans       per kind of engine-side span in the window: count,
              median length, spans with an inference token inside
  use         median GPU utilization and GPU memory utilization, the
              same per process where the driver gives it, CPU cores
              per process tree, and counters of the engines
  host        CPU cores that were busy on the whole host, the part of
              them that the named process trees do not explain, and
              the memory in use. More than 0.5 cores by other
              processes gets the mark OTHER LOAD: a workload that is
              not part of the test ran in that window

A count stands beside every median. A 90th percentile is given only
for 30 samples or more. Failed and wrong restores are counted, never
dropped. With --side-dir the restore columns of a window come from
side-LABEL.jsonl, the output of a transport side load.
"""

import argparse
import bisect
import json
import os
import random
import re
import statistics
import sys

# The same labels as in overlap_sample.py: they only name the instance.
INSTANCE_LABELS = re.compile(
    r"(model_name|engine|engine_type|instance_id|otel_scope_[a-z_]+|job|"
    r'moe_ep_rank|pp_rank|tp_rank|dp_rank|cache_type|pool)="[^"]*",?'
)


def short_name(name):
    """A metric name without the labels that only name the instance."""
    return INSTANCE_LABELS.sub("", name).replace(",}", "}").replace("{}", "")


COUNTERS = (
    "vllm:prefix_cache_hits_total",
    "vllm:external_prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "lmcache_mp_lookup_hit_l1_tokens_total",
    "lmcache_mp_lookup_hit_l2_tokens_total",
    "lmcache_mp_num_submitted_retrieves_total",
    "lmcache_mp_num_finished_retrieves_total",
    "lmcache_mp_l2_prefetch_failure_chunks_total",
    "lmcache_mp_l0_l1_load_throughput_GB_per_second_sum",
    "lmcache_mp_l0_l1_load_throughput_GB_per_second_count",
    'sglang:prefill_effective_tokens_total{mode="device_hit"}',
    'sglang:prefill_effective_tokens_total{mode="host_hit"}',
    'sglang:prefill_effective_tokens_total{mode="storage_hit"}',
    "sglang:load_back_tokens_total",
    "sglang:load_back_bytes_total",
    "sglang:load_back_duration_seconds_sum",
    "sglang:load_back_duration_seconds_count",
    "sglang:hicache_backup_duration_seconds_sum",
    "sglang:storage_prefetch_hit_tokens_total",
    "mock_restores_total",
)
MIN_FOR_P90 = 30
GIB = 2**30
# CPU cores that processes outside the named trees may use in a window
# before the table marks it. The trees are the engine and the harness.
OTHER_CORES_BOUND = 0.5
# Share of the tokens of the new prompts that the engine may take from
# its cache before the table marks the window. Prompts that differ
# share only the few tokens of the chat template.
PROMPT_CACHED_BOUND = 0.05


def read_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut short by a stop
    return out


def median(values):
    return statistics.median(values) if values else None


def quantile(values, q):
    ordered = sorted(values)
    return ordered[max(0, -(-len(ordered) * q // 100) - 1)]


def p90(values):
    return quantile(values, 90) if len(values) >= MIN_FOR_P90 else None


def overlap_len(a0, a1, intervals):
    """Length of [a0, a1] that the merged intervals cover."""
    total = 0
    for s, e in intervals:
        lo, hi = max(a0, s), min(a1, e)
        if hi > lo:
            total += hi - lo
    return total


def inside(t, intervals):
    return any(s <= t <= e for s, e in intervals)


def stream_tokens(rec):
    """Absolute stamp and token count of each piece of one stream."""
    base = rec["t_send"]
    stamps = [base + us * 1000 for us in rec["stamps_us"]]
    counts = rec.get("counts")
    if counts and all(c is not None for c in counts):
        per = [counts[0]] + [max(0, b - a) for a, b in zip(counts, counts[1:])]
    else:
        per = [1] * len(stamps)
    return stamps, per


def bootstrap_median(values, seed=1, rounds=2000):
    """95% interval of the median by resampling; None under 4 values."""
    if len(values) < 4:
        return None
    rng = random.Random(seed)
    meds = sorted(
        statistics.median(rng.choices(values, k=len(values))) for _ in range(rounds)
    )
    return [meds[int(0.025 * rounds)], meds[int(0.975 * rounds) - 1]]


def inference_requests(win, background):
    """Per request: tokens in the window and whether it met the targets."""
    w0, w1 = win["t_window"], win["t_window_end"]
    ttft_target, itl_target = win["ttft_target_s"], win["itl_target_s"]
    out = []
    for rec in background:
        stamps, per = stream_tokens(rec)
        start = rec.get("scheduled_ns") or rec["t_send"]
        first = rec.get("t_first")
        in_window = [i for i, t in enumerate(stamps) if w0 <= t <= w1]
        active = bool(in_window) or (w0 <= start <= w1)
        if not active:
            continue
        tokens = sum(per[i] for i in in_window)
        if rec.get("load") == "prefill" and first is not None and w0 <= first <= w1:
            tokens += rec.get("prompt_tokens") or 0
        gaps = [(stamps[i] - stamps[i - 1]) / 1e9 for i in in_window if i > 0]
        if len(gaps) >= 20:
            itl = quantile(gaps, 95)
        else:
            itl = max(gaps) if gaps else 0.0
        ttft = None if first is None else (first - start) / 1e9
        if first is None and not rec.get("error") and (w1 - start) / 1e9 < ttft_target:
            # The window ended before the first-token target of this
            # request had passed. It shows neither a hit nor a miss.
            continue
        # The first-token target applies when the request started in the window.
        ttft_ok = True
        if w0 <= start <= w1:
            ttft_ok = ttft is not None and ttft <= ttft_target
        itl_ok = itl <= itl_target
        met = ttft_ok and itl_ok and not rec.get("error")
        out.append(
            {
                "tokens": tokens,
                "met": met,
                "ttft_ok": ttft_ok,
                "itl_ok": itl_ok,
                "error": bool(rec.get("error")),
                "ttft": ttft if w0 <= start <= w1 else None,
                "itl95": itl if gaps else None,
                "gaps": len(gaps),
            }
        )
    return out


def side_summary(path, win):
    """Restore columns of a window from a transport side load."""
    recs = read_jsonl(path)
    w0, w1 = win["t_window"], win["t_window_end"]
    # Only the restores that were due inside the measured window count.
    done = [
        r for r in recs if r.get("kind") == "restore" and w0 <= r["scheduled_ns"] <= w1
    ]
    summary = next((r for r in recs if r.get("kind") == "summary"), {})
    target = win["ttft_target_s"]
    lat = [(r["end_ns"] - r["scheduled_ns"]) / 1e9 for r in done if r.get("ok")]
    span = win["window_s"]
    ok_bytes = sum(
        r.get("useful_bytes", r.get("bytes", 0)) for r in done if r.get("ok")
    )
    on_time = sum(
        r.get("useful_bytes", r.get("bytes", 0))
        for r in done
        if r.get("ok") and (r["end_ns"] - r["scheduled_ns"]) / 1e9 <= target
    )
    return {
        "restore_source": "side_load",
        "side_route": summary.get("route"),
        "restore_offered_gib_s": summary.get("offered_gib_s"),
        "restore_achieved_gib_s": ok_bytes / GIB / span,
        "restore_on_time_gib_s": on_time / GIB / span,
        "restores_scheduled": (
            round(summary["restores"] * span / summary["duration_s"])
            if summary.get("duration_s")
            else len(done)
        ),
        "restores": len(done),
        "restores_correct": sum(1 for r in done if r.get("ok")),
        "restores_failed": sum(1 for r in done if not r.get("ok")),
        "restores_late": sum(1 for x in lat if x > target),
        "restores_unfinished": summary.get("unfinished", 0),
        "restores_rejected": summary.get("dropped", 0),
        "restore_latency_median_s": median(lat),
        "restore_latency_n": len(lat),
        "restore_latency_p90_s": p90(lat),
        "side_spans": [
            {"span": "side.restore", "t0": r["start_ns"], "t1": r["end_ns"]}
            for r in done
            if r.get("ok")
        ],
    }


def window_table(win, restores, background, spans, samples, side_path):
    row = {
        "label": win["label"],
        "tags": win.get("tags") or {},
        "load": win["load"],
        "level": win["level"],
        "window_index": win.get("window_index"),
        "prompt_epoch": win.get("prompt_epoch"),
        "window_s": win["window_s"],
        "ttft_target_s": win["ttft_target_s"],
        "itl_target_s": win["itl_target_s"],
    }
    intervals = [tuple(x) for x in win["intervals"]]
    w0, w1 = win["t_window"], win["t_window_end"]
    span_s = (w1 - w0) / 1e9

    # Inference: goodput and attainment.
    reqs = inference_requests(win, background)
    row["inference_requests"] = len(reqs)
    row["inference_met"] = sum(1 for r in reqs if r["met"])
    row["attainment"] = row["inference_met"] / len(reqs) if reqs else None
    row["inference_late_first_token"] = sum(1 for r in reqs if not r["ttft_ok"])
    row["inference_slow_gap"] = sum(1 for r in reqs if not r["itl_ok"])
    row["inference_tok_s"] = sum(r["tokens"] for r in reqs) / span_s
    row["goodput_tok_s"] = sum(r["tokens"] for r in reqs if r["met"]) / span_s
    first_ok = [r for r in reqs if r["ttft_ok"] and not r["error"]]
    row["first_token_met"] = len(first_ok)
    row["first_token_goodput_tok_s"] = sum(r["tokens"] for r in first_ok) / span_s
    ttfts = [r["ttft"] for r in reqs if r["ttft"] is not None]
    itls = [r["itl95"] for r in reqs if r["itl95"] is not None]
    row["inference_ttft_median_s"] = median(ttfts)
    row["inference_ttft_n"] = len(ttfts)
    row["inference_ttft_p90_s"] = p90(ttfts)
    row["inference_itl95_median_s"] = median(itls)
    row["inference_itl95_n"] = len(itls)
    row["inference_errors"] = sum(1 for r in background if r.get("error"))
    # New prompts must be computed. An engine that reports cached
    # tokens for them served prompts of an earlier window again.
    fresh = [r for r in background if r.get("load") == "prefill"]
    fresh_tokens = sum(r.get("prompt_tokens") or 0 for r in fresh)
    fresh_cached = [r.get("cached_tokens") for r in fresh]
    row["prefill_cached_share"] = (
        sum(c for c in fresh_cached if c is not None) / fresh_tokens
        if fresh_tokens and any(c is not None for c in fresh_cached)
        else None
    )

    # Restores through the engine.
    kv = win.get("kv_bytes") or 0
    tokens_each = win.get("restore_tokens") or 0
    target = win["ttft_target_s"]
    ttft = [r["ttft_s"] for r in restores if r["ttft_s"] is not None]
    sched = [
        r["ttft_from_schedule_s"]
        for r in restores
        if r.get("ttft_from_schedule_s") is not None
    ]
    good = [r for r in restores if r.get("correct") and not r.get("error")]

    def useful(r):
        cached = r.get("cached_tokens")
        return (cached if cached is not None else tokens_each) * kv

    prompt = sum(r.get("prompt_tokens") or 0 for r in restores)
    cached = [r.get("cached_tokens") for r in restores]
    row.update(
        {
            "restore_source": "engine",
            "restore_offered_gib_s": win["restores_per_s"] * tokens_each * kv / GIB,
            "restore_achieved_gib_s": sum(useful(r) for r in good) / GIB / span_s,
            "restore_on_time_gib_s": sum(
                useful(r)
                for r in good
                if r.get("ttft_from_schedule_s") is not None
                and r["ttft_from_schedule_s"] <= target
            )
            / GIB
            / span_s,
            "restores_scheduled": win.get("restores_scheduled", len(restores)),
            "restores": len(restores),
            "restores_correct": len(good),
            "restores_failed": len(restores) - len(good),
            "restores_late": sum(1 for x in sched if x > target),
            "restores_unfinished": win.get("restores_unfinished", 0),
            "restores_rejected": win.get("restores_rejected", 0),
            "ttft_median_s": median(ttft),
            "ttft_n": len(ttft),
            "ttft_p90_s": p90(ttft),
            "ttft_max_s": max(ttft) if ttft else None,
            "ttft_from_schedule_median_s": median(sched),
            "cached_share": (
                sum(c for c in cached if c is not None) / prompt
                if prompt and any(c is not None for c in cached)
                else None
            ),
        }
    )
    side_spans = []
    if side_path and os.path.exists(side_path):
        side = side_summary(side_path, win)
        side_spans = side.pop("side_spans")
        row.update(side)

    # Decode streams against restore intervals.
    slots = {}
    gaps_in, gaps_out = [], []
    all_stamps = []
    for rec in background:
        stamps, per = stream_tokens(rec)
        if not stamps:
            continue
        all_stamps.extend(t for t in stamps if w0 <= t <= w1)
        if rec.get("load") != "decode":
            continue
        slots.setdefault(rec["slot"], []).append((stamps, per))
        for i, t in enumerate(stamps):
            if i and w0 <= t <= w1:
                (gaps_in if inside(t, intervals) else gaps_out).append(
                    (t - stamps[i - 1]) / 1e9
                )
    row["ready_asked"] = win.get("ready", 0)
    row["ready_achieved"] = sum(
        1
        for streams in slots.values()
        if any(s[0] <= w0 and s[-1] >= w0 for s, _ in streams)
    )
    for name, gaps in (("in", gaps_in), ("out", gaps_out)):
        row[f"itl_{name}_n"] = len(gaps)
        row[f"itl_{name}_median_s"] = median(gaps)
        row[f"itl_{name}_p90_s"] = p90(gaps)
        row[f"itl_{name}_max_s"] = max(gaps) if gaps else None
    ratios = []
    rate_out_all = []
    for streams in slots.values():
        tok_in = tok_out = 0
        time_in = time_out = 0
        for stamps, per in streams:
            lo, hi = max(stamps[0], w0), min(stamps[-1], w1)
            if hi <= lo:
                continue
            t_in = overlap_len(lo, hi, intervals)
            time_in += t_in
            time_out += (hi - lo) - t_in
            for t, n in zip(stamps[1:], per[1:]):
                if lo < t <= hi:
                    if inside(t, intervals):
                        tok_in += n
                    else:
                        tok_out += n
        if time_out > 0:
            rate_out_all.append(tok_out / (time_out / 1e9))
        if time_in >= 2e8 and time_out >= 2e8 and tok_out:
            ratios.append((tok_in / time_in) / (tok_out / time_out))
    row["rate_ratio_streams"] = len(ratios)
    row["rate_ratio_median"] = median(ratios)
    row["rate_ratio_slower_inside"] = sum(1 for r in ratios if r < 1)
    row["rate_ratio_ci95"] = bootstrap_median(ratios)
    rate_out = median(rate_out_all)

    stalls = []
    none_inside = 0
    for r in restores:
        s, e = r["t_send"], r.get("t_first") or r["t_end"]
        worst = []
        tokens_here = 0
        for streams in slots.values():
            for stamps, per in streams:
                if stamps[0] > s or stamps[-1] < e:
                    continue  # this stream does not span the interval
                gap = 0
                for a, b in zip(stamps, stamps[1:]):
                    if b >= s and a <= e:
                        gap = max(gap, b - a)
                    if s <= b <= e:
                        tokens_here += 1
                worst.append(gap / 1e9)
        if worst:
            stalls.append(statistics.median(worst))
            none_inside += tokens_here == 0
    row["stall_n"] = len(stalls)
    row["stall_median_s"] = median(stalls)
    row["stall_max_s"] = max(stalls) if stalls else None
    row["restores_with_no_inference_token"] = none_inside

    # Engine-side spans in the window.
    all_stamps.sort()
    kinds = {}
    for sp in list(spans) + side_spans:
        if sp["t1"] < w0 or sp["t0"] > w1:
            continue
        kinds.setdefault(sp["span"], []).append(sp)
    row["spans"] = {}
    for kind, items in sorted(kinds.items()):
        lengths = [(sp["t1"] - sp["t0"]) / 1e9 for sp in items]
        counts = [
            bisect.bisect_right(all_stamps, sp["t1"])
            - bisect.bisect_left(all_stamps, sp["t0"])
            for sp in items
        ]
        entry = {
            "n": len(items),
            "median_s": median(lengths),
            "max_s": max(lengths),
            "total_s": sum(lengths),
            "with_token": sum(1 for c in counts if c),
            "tokens_inside": sum(counts),
            "tokens_expected": (
                sum(lengths) * rate_out * row["ready_achieved"]
                if rate_out is not None
                else None
            ),
        }
        gpu = [sp["gpu_ms"] / 1e3 for sp in items if sp.get("gpu_ms") is not None]
        if gpu:
            entry["gpu_median_s"] = median(gpu)
            entry["gpu_total_s"] = sum(gpu)
            narrow = [
                bisect.bisect_right(all_stamps, sp["t0"] + int(sp["gpu_ms"] * 1e6))
                - bisect.bisect_left(all_stamps, sp["t0"])
                for sp in items
                if sp.get("gpu_ms") is not None
            ]
            entry["with_token_in_gpu_time"] = sum(1 for c in narrow if c)
        row["spans"][kind] = entry

    # Resource use and engine counters over the window.
    row["counters"] = {}
    row["use"] = {}
    if samples:
        first, last = {}, {}
        cpu_first, cpu_last = {}, {}
        host_first, host_last, host_mem = None, None, []
        proc = {}
        util, mem_util = [], []
        for s in samples:
            t = s.get("mono_ns", 0)
            src = s.get("src")
            if src == "gpu":
                if w0 <= t <= w1 and "util" in s:
                    util.append(s["util"])
                    mem_util.append(s["mem_util"])
            elif src == "gpu_proc":
                if w0 <= t <= w1:
                    entry = proc.setdefault(s["name"], {"sm": [], "mem": []})
                    entry["sm"].append(s["sm"])
                    entry["mem"].append(s["mem"])
            elif src == "cpu":
                if t <= w0:
                    cpu_first[s["name"]] = s["cpu_s"]
                if t <= w1:
                    cpu_last[s["name"]] = s["cpu_s"]
            elif src == "host" and "busy_s" in s:
                if t <= w0:
                    host_first = s
                if t <= w1:
                    host_last = s
                if w0 <= t <= w1:
                    host_mem.append(s["mem_used_gib"])
            elif "values" in s:
                values = {}
                for name, value in s["values"].items():
                    short = short_name(name)
                    values[short] = values.get(short, 0.0) + value
                for name, value in values.items():
                    if t <= w0:
                        first[name] = value
                    if t <= w1 + 300_000_000:
                        last[name] = value
        for name in COUNTERS:
            if name in last:
                row["counters"][name] = last[name] - first.get(name, 0)
        row["use"] = {
            "gpu_util_median": median(util),
            "gpu_mem_util_median": median(mem_util),
            "gpu_samples": len(util),
            "process_gpu": {
                name: {
                    "sm_median": median(v["sm"]),
                    "mem_median": median(v["mem"]),
                    "n": len(v["sm"]),
                }
                for name, v in proc.items()
            },
            "process_cpu_cores": {
                name: (cpu_last[name] - cpu_first[name]) / span_s
                for name in cpu_last
                if name in cpu_first
            },
        }
        if host_first and host_last and host_last is not host_first:
            # The whole host: cores that were busy, the part of them that
            # the named process trees do not explain, and memory in use.
            busy = (host_last["busy_s"] - host_first["busy_s"]) / span_s
            named = sum(row["use"]["process_cpu_cores"].values())
            row["use"]["host_cpu_cores"] = busy
            row["use"]["host_other_cores"] = busy - named
            row["use"]["host_iowait_cores"] = (
                host_last["iowait_s"] - host_first["iowait_s"]
            ) / span_s
            row["use"]["host_mem_used_gib"] = median(host_mem)
            row["use"]["host_cpus"] = host_last.get("cpus")
        tier = sum(
            row["counters"].get(name, 0)
            for name in (
                "vllm:external_prefix_cache_hits_total",
                'sglang:prefill_effective_tokens_total{mode="host_hit"}',
                'sglang:prefill_effective_tokens_total{mode="storage_hit"}',
            )
        )
        if kv and row["restore_source"] == "engine":
            row["restore_tier_gib_s"] = tier * kv / GIB / span_s
    return row


def load_spans(paths, otlp, clock):
    spans = []
    for path in paths:
        if not os.path.exists(path):
            continue  # a run with no restore writes no span
        for rec in read_jsonl(path):
            if "span" in rec and "t0" in rec and "t1" in rec:
                spans.append(rec)
    if otlp and clock and os.path.exists(otlp):
        shift = clock["mono_ns"] - clock["wall_ns"]
        for rec in read_jsonl(otlp):
            if rec.get("kind") != "span":
                continue
            spans.append(
                {
                    "span": rec["name"],
                    "t0": rec["start_unix_ns"] + shift,
                    "t1": rec["end_unix_ns"] + shift,
                    "service": rec.get("service"),
                    "attrs": rec.get("attrs"),
                }
            )
    return spans


def text_row(row):
    def f(x, nd=3):
        return "n/a" if x is None else f"{x:.{nd}f}"

    line = (
        f"{row['label']:30s} {row['load']} level {row['level']:g}: "
        f"goodput {f(row['goodput_tok_s'], 1)} of {f(row['inference_tok_s'], 1)} tok/s, "
        f"met {row['inference_met']}/{row['inference_requests']} "
        f"(first token late {row['inference_late_first_token']}, "
        f"gap above target {row['inference_slow_gap']}), "
        f"first-token goodput {f(row['first_token_goodput_tok_s'], 1)}; "
        f"restore GiB/s offered {f(row['restore_offered_gib_s'], 2)} "
        f"done {f(row['restore_achieved_gib_s'], 2)} "
        f"on time {f(row['restore_on_time_gib_s'], 2)}; "
        f"returns ok {row['restores_correct']}/{row['restores_scheduled']} "
        f"late {row['restores_late']} open {row['restores_unfinished']} "
        f"rejected {row['restores_rejected']} failed {row['restores_failed']}"
    )
    share = row.get("prefill_cached_share")
    if share is not None:
        line += f"\n    new prompts: {f(share, 2)} of their tokens from the cache"
        if share > PROMPT_CACHED_BOUND:
            line += "; REUSED PROMPTS"
    if row.get("ttft_n"):
        line += (
            f"\n    return first token {f(row['ttft_median_s'])} s (n {row['ttft_n']}) "
            f"cached {f(row['cached_share'], 2)}; "
            f"gap in/out {f(row['itl_in_median_s'], 4)}/{f(row['itl_out_median_s'], 4)} s "
            f"(n {row['itl_in_n']}/{row['itl_out_n']}); "
            f"rate in/out {f(row['rate_ratio_median'], 2)} "
            f"({row['rate_ratio_slower_inside']}/{row['rate_ratio_streams']} slower); "
            f"stall {f(row['stall_median_s'])} s (n {row['stall_n']}), "
            f"{row['restores_with_no_inference_token']} returns with no token"
        )
    for kind, e in row["spans"].items():
        line += (
            f"\n    span {kind}: n {e['n']} median {f(e['median_s'], 4)} s "
            f"with token {e['with_token']}/{e['n']} "
            f"tokens {e['tokens_inside']} expected {f(e['tokens_expected'], 1)}"
        )
        if "gpu_median_s" in e:
            line += (
                f" gpu {f(e['gpu_median_s'], 4)} s "
                f"with token in gpu time {e['with_token_in_gpu_time']}/{e['n']}"
            )
    use = row.get("use") or {}
    if use.get("gpu_samples"):
        line += (
            f"\n    use: gpu {f(use['gpu_util_median'], 0)}% "
            f"memory {f(use['gpu_mem_util_median'], 0)}% (n {use['gpu_samples']})"
        )
        for name, v in use["process_gpu"].items():
            line += f"; {name} sm {f(v['sm_median'], 0)}% mem {f(v['mem_median'], 0)}%"
        for name, cores in use["process_cpu_cores"].items():
            line += f"; {name} {f(cores, 2)} cores"
    if use.get("host_cpu_cores") is not None:
        other = use["host_other_cores"]
        line += (
            f"\n    host: {f(use['host_cpu_cores'], 2)} cores busy, "
            f"{f(other, 2)} by other processes; "
            f"memory in use {f(use['host_mem_used_gib'], 1)} GiB"
        )
        if other > OTHER_CORES_BOUND:
            line += "; OTHER LOAD on the host"
    if row["counters"]:
        line += "\n    counters " + " ".join(
            f"{k.split(':')[-1]}={v:g}" for k, v in row["counters"].items() if v
        )
    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("requests")
    ap.add_argument("--spans", action="append", default=[])
    ap.add_argument("--otlp")
    ap.add_argument("--samples")
    ap.add_argument("--side-dir")
    ap.add_argument("--json")
    ap.add_argument("--label", action="append", default=[])
    a = ap.parse_args()
    recs = read_jsonl(a.requests)
    clock = next((r for r in recs if r.get("kind") == "clock"), None)
    spans = load_spans(a.spans, a.otlp, clock)
    samples = read_jsonl(a.samples) if a.samples else []
    by_label = {}
    for r in recs:
        if r.get("kind") in ("restore", "background"):
            by_label.setdefault((r["kind"], r.get("label")), []).append(r)
    rows = []
    for win in [r for r in recs if r.get("kind") == "window"]:
        label = win["label"]
        if a.label and label not in a.label:
            continue
        side = os.path.join(a.side_dir, f"side-{label}.jsonl") if a.side_dir else None
        rows.append(
            window_table(
                win,
                by_label.get(("restore", label), []),
                by_label.get(("background", label), []),
                spans,
                samples,
                side,
            )
        )
    fills = [r for r in recs if r.get("kind") == "fill"]
    if fills:
        good = sum(1 for r in fills if r.get("correct"))
        print(f"fill: {good}/{len(fills)} correct")
    for row in rows:
        print(text_row(row))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    bad = sum(r["restores_failed"] for r in rows)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
