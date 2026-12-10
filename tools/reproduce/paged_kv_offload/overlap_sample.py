#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Sample engine counters and GPU utilization on one monotonic clock.

Usage: overlap_sample.py --out FILE [--hz 10] [--gpu-hz 50]
                         [--url NAME=URL ...] [--pid NAME=PID ...]
                         [--keep REGEX]

Each --url is a Prometheus text endpoint of an engine. Every 1/HZ
seconds the sampler reads it and writes one JSON line with the time
of the read on CLOCK_MONOTONIC and the value of each metric whose
name matches --keep. Histogram buckets are dropped; sums and counts
stay. GPU utilization and used memory of GPU 0 come from the NVML
library when the Python environment has it, else from nvidia-smi. The
driver refreshes its utilization figure only every 1/6 s to 1 s, so a
faster poll repeats values; a line is written when the value changes
and at least every 0.25 s. Each --pid names a process; twice a second
the sampler writes the CPU time of that process and its children, and,
where the driver gives it, the GPU utilization and GPU memory
utilization of each process on the GPU, under the name of the tree it
belongs to. Twice a second it also writes the CPU time that all
processes of the host have used and the memory in use, so that a
window shows a workload that is not part of the test. The sampler
stops on SIGTERM or SIGINT.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import threading
import time

import requests

KEEP = (
    r"^(vllm:(prefix_cache|external_prefix_cache|num_requests|prompt_tokens|"
    r"generation_tokens|kv_cache_usage|request_queue_time_seconds_(sum|count)|"
    r"time_to_first_token_seconds_(sum|count))|"
    r"lmcache_mp_(lookup_hit|num_(submitted|finished)_(retrieves|stores)|"
    r"active_prefetch_jobs|l1_usage_ratio|l1_evicted|l2_prefetch|"
    r"l0_l1_load_throughput_GB_per_second_(sum|count)|l1_allocation)|"
    r"sglang:(prefill_effective_tokens|load_back|storage_prefetch|hicache|"
    r"num_running_reqs|num_queue_reqs|cached_tokens|gen_throughput|token_usage)|"
    r"mock_)"
)
stop = threading.Event()


# Labels that only name the model, the instance, a rank of a parallel
# layout or the one cache and pool of these runs. overlap_tab.py holds
# the same list, so that it reads samples of an older sampler too.
INSTANCE_LABELS = re.compile(
    r"(model_name|engine|engine_type|instance_id|otel_scope_[a-z_]+|job|"
    r'moe_ep_rank|pp_rank|tp_rank|dp_rank|cache_type|pool)="[^"]*",?'
)


def short_name(name):
    """A metric name without the labels that only name the instance."""
    return INSTANCE_LABELS.sub("", name).replace(",}", "}").replace("{}", "")


def parse(text, keep):
    values = {}
    for line in text.splitlines():
        if not line or line[0] == "#" or "_bucket{" in line:
            continue
        name, _, value = line.rpartition(" ")
        if not keep.search(name):
            continue
        try:
            number = float(value)
        except ValueError:
            continue
        short = short_name(name)
        values[short] = values.get(short, 0.0) + number
    return values


def poll_url(name, url, hz, keep, write):
    session = requests.Session()
    period = 1.0 / hz
    due = time.monotonic()
    while not stop.is_set():
        t0 = time.monotonic_ns()
        try:
            text = session.get(url, timeout=2).text
            write(
                {
                    "mono_ns": t0,
                    "src": name,
                    "read_ms": (time.monotonic_ns() - t0) / 1e6,
                    "values": parse(text, keep),
                }
            )
        except requests.RequestException as error:
            write({"mono_ns": t0, "src": name, "error": repr(error)[:120]})
        due += period
        wait = due - time.monotonic()
        if wait > 0:
            stop.wait(wait)
        else:
            due = time.monotonic()


def process_trees(roots):
    """Map each live process to the name of the root it descends from."""
    parent, cpu = {}, {}
    ticks = os.sysconf("SC_CLK_TCK")
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        parent[int(entry)] = int(fields[1])
        # Its own time and the time of children that ended and that it
        # waited for, so that a short-lived child stays in the total of
        # its tree.
        cpu[int(entry)] = sum(int(x) for x in fields[11:15]) / ticks
    owner = {}
    for pid in parent:
        seen, cur = set(), pid
        while cur in parent and cur not in seen:
            if cur in roots:
                owner[pid] = roots[cur]
                break
            seen.add(cur)
            cur = parent[cur]
    return owner, cpu


def poll_processes(roots, write, state):
    """CPU seconds of each named process tree, twice a second."""
    while not stop.is_set():
        owner, cpu = process_trees(roots)
        state["owner"] = owner
        totals = {}
        for pid, name in owner.items():
            entry = totals.setdefault(name, [0.0, 0])
            entry[0] += cpu.get(pid, 0.0)
            entry[1] += 1
        now = time.monotonic_ns()
        for name, (seconds, count) in totals.items():
            write(
                {
                    "mono_ns": now,
                    "src": "cpu",
                    "name": name,
                    "cpu_s": seconds,
                    "procs": count,
                }
            )
        stop.wait(0.5)


def host_use():
    """CPU seconds of all processes since boot, and memory in use."""
    ticks = os.sysconf("SC_CLK_TCK")
    with open("/proc/stat") as f:
        fields = [int(x) for x in f.readline().split()[1:]]
    # user, nice, system, idle, iowait, irq, softirq, steal
    fields += [0] * (8 - len(fields))
    busy = fields[0] + fields[1] + fields[2] + fields[5] + fields[6] + fields[7]
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            name, _, rest = line.partition(":")
            if name in ("MemTotal", "MemAvailable"):
                mem[name] = int(rest.split()[0])
    used = (mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)) / 1048576
    return busy / ticks, fields[4] / ticks, used


def poll_host(write):
    """CPU time and memory use of the whole host, twice a second."""
    cpus = os.cpu_count() or 0
    while not stop.is_set():
        try:
            busy, iowait, used = host_use()
        except (OSError, ValueError, IndexError) as error:
            write(
                {
                    "mono_ns": time.monotonic_ns(),
                    "src": "host",
                    "error": repr(error)[:120],
                }
            )
            return
        write(
            {
                "mono_ns": time.monotonic_ns(),
                "src": "host",
                "busy_s": busy,
                "iowait_s": iowait,
                "mem_used_gib": round(used, 3),
                "cpus": cpus,
            }
        )
        stop.wait(0.5)


def poll_gpu(hz, write, state):
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        def read():
            u = pynvml.nvmlDeviceGetUtilizationRates(handle)
            m = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return u.gpu, u.memory, m.used

        source = "nvml"
    except Exception:
        read, source = None, "nvidia-smi"
    if read is None:
        import shutil

        if not shutil.which("nvidia-smi"):
            write(
                {"mono_ns": time.monotonic_ns(), "src": "gpu", "error": "no GPU tool"}
            )
            return
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                str(max(20, int(1000 / hz))),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        for line in proc.stdout:
            if stop.is_set():
                break
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 3:
                write(
                    {
                        "mono_ns": time.monotonic_ns(),
                        "src": "gpu",
                        "via": source,
                        "util": float(parts[0]),
                        "mem_util": float(parts[1]),
                        "mem_used_mib": float(parts[2]),
                    }
                )
        proc.terminate()
        return
    last, last_t = None, 0
    proc_t, proc_seen = 0, 0
    while not stop.is_set():
        now = time.monotonic_ns()
        try:
            value = read()
        except Exception as error:
            write({"mono_ns": now, "src": "gpu", "error": repr(error)[:120]})
            return
        if now - proc_t > 500_000_000:
            # Per process, where the driver keeps such samples.
            proc_t = now
            try:
                rows = pynvml.nvmlDeviceGetProcessUtilization(handle, proc_seen)
            except Exception:
                rows = []
            for row in rows:
                proc_seen = max(proc_seen, row.timeStamp)
                write(
                    {
                        "mono_ns": now,
                        "src": "gpu_proc",
                        "pid": row.pid,
                        "name": state.get("owner", {}).get(row.pid, f"pid{row.pid}"),
                        "sm": row.smUtil,
                        "mem": row.memUtil,
                    }
                )
        if value != last or now - last_t > 250_000_000:
            write(
                {
                    "mono_ns": now,
                    "src": "gpu",
                    "via": source,
                    "util": value[0],
                    "mem_util": value[1],
                    "mem_used_mib": value[2] / 1048576,
                }
            )
            last, last_t = value, now
        stop.wait(1.0 / hz)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--gpu-hz", type=float, default=50.0)
    ap.add_argument("--url", action="append", default=[], metavar="NAME=URL")
    ap.add_argument("--pid", action="append", default=[], metavar="NAME=PID")
    ap.add_argument("--keep", default=KEEP)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--no-host", action="store_true")
    a = ap.parse_args()
    keep = re.compile(a.keep)
    lock = threading.Lock()
    out = open(a.out, "a")

    def write(rec):
        with lock:
            out.write(json.dumps(rec) + "\n")
            out.flush()

    write(
        {
            "kind": "clock",
            "wall_ns": time.time_ns(),
            "mono_ns": time.monotonic_ns(),
            "hz": a.hz,
            "gpu_hz": a.gpu_hz,
        }
    )
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    threads = []
    state = {}
    roots = {int(pid): name for name, _, pid in (x.partition("=") for x in a.pid)}
    if roots:
        threads.append(
            threading.Thread(target=poll_processes, args=(roots, write, state))
        )
    for item in a.url:
        name, _, url = item.partition("=")
        threads.append(
            threading.Thread(target=poll_url, args=(name, url, a.hz, keep, write))
        )
    if not a.no_host:
        threads.append(threading.Thread(target=poll_host, args=(write,)))
    if not a.no_gpu:
        threads.append(threading.Thread(target=poll_gpu, args=(a.gpu_hz, write, state)))
    for th in threads:
        th.start()
    while not stop.is_set():
        stop.wait(0.5)
    for th in threads:
        th.join(timeout=5)


if __name__ == "__main__":
    main()
