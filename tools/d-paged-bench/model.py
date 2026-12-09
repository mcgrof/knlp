"""Exact layout accounting and an explicit, GPU-free restore projection.

This is not an inference engine or an NVMe controller simulator. The event loop
schedules three FIFO fluid servers: storage, kernel launch, and copy.
A restore visits them in that order. Different restores can overlap, but reads
and copies within one restore do not overlap. All time constants are inputs.

Driver copies are submitted while earlier ones move, so their submission
time and their transfer time combine by a p-norm, not by a sum. Below a
segment-size floor the batched path uses a kernel, as the engines do.
"""

from __future__ import annotations

import copy
import heapq
import math
import random
from collections import OrderedDict, defaultdict, deque

PARADIGMS = ("batch", "gather", "contiguous")
MAX_EVENTS = 100_000
MAX_PAGES = 2_000_000
MAX_EXPANDED_OBJECTS = 5_000_000


def default_config():
    """Return a new JSON-compatible configuration, with no measured defaults."""
    return {
        "geometry": {
            "layers": 36,
            "kv_heads": 8,
            "head_dim": 128,
            "key_bytes": 2,
            "value_bytes": 2,
            "tensor_parallel": 1,
            "kv_bytes_per_token": None,
            "bounded_state_bytes": 0,
        },
        "layout": {
            "page_tokens": 16,
            "contiguous_block_tokens": 128,
            "storage_object_tokens": 256,
            "storage_mode": "normalized",
            "descriptor_batch": 4096,
            "gather_mode": "direct",
            "batch_min_segment_bytes": 32768,
        },
        "cost": {
            "cpu_descriptor_us": 0.25,
            "cpu_call_us": 0.8,
            "submit_overlap_norm": 3.0,
            "kernel_launch_us": 5.0,
            "kernel_segment_us": 0.0,
            "floor_kernel_segment_us": None,
            "link_gbps": 26.0,
            "kernel_gbps": 26.0,
            "gpu_local_gbps": 1000.0,
            "nvme_max_command_kib": 128,
            "nvme_alignment_bytes": 4096,
            "nvme_latency_us": 20.0,
            "nvme_qd": 16,
            "nvme_gbps": 6.0,
        },
        "workload": {
            "sessions": 16,
            "turns": 4,
            "initial_context_tokens": 10240,
            "output_tokens_per_turn": 128,
            "tool_result_tokens_per_turn": 256,
            "active_fraction": 1.0,
            "selection": "random",
            "arrival_interval_s": 0.25,
            "wait_distribution": "fixed",
            "tool_wait_p50_s": 1.6,
            "tool_wait_p95_s": 5.0,
            "user_wait_p50_s": 0.0,
            "user_wait_p95_s": 0.0,
            "active_time_s": 0.5,
            "seed": 7,
            "mutate_every_turns": 0,
            "compact_every_turns": 0,
            "context_retention_fraction": 1.0,
            "prefetch_notice_s": 0.0,
            "deadline_s": 1.0,
        },
        "cache": {
            "host_cache_bytes": 0,
            "staging_bytes": 8 * 1024**3,
            "max_inflight_restores": 16,
        },
    }


def _number(value, name, lower=0, integer=False, strictly=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or (value <= lower if strictly else value < lower):
        op = ">" if strictly else ">="
        raise ValueError(f"{name} must be finite and {op} {lower}")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")


def resolve_config(config=None):
    """Merge a partial configuration, rejecting typos and invalid geometry."""
    result = default_config()
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError("configuration must be an object")
        for group, values in config.items():
            if group not in result or not isinstance(values, dict):
                raise ValueError(
                    f"unknown configuration group or invalid object: {group}"
                )
            for name, value in values.items():
                if name not in result[group]:
                    raise ValueError(f"unknown configuration key: {group}.{name}")
                result[group][name] = copy.deepcopy(value)
    g, l, c, w, h = (
        result[k] for k in ("geometry", "layout", "cost", "workload", "cache")
    )
    for name in ("layers", "kv_heads", "head_dim", "tensor_parallel"):
        _number(g[name], f"geometry.{name}", integer=True, strictly=True)
    for name in ("key_bytes", "value_bytes"):
        _number(g[name], f"geometry.{name}", strictly=True)
    _number(g["bounded_state_bytes"], "geometry.bounded_state_bytes", integer=True)
    if g["kv_bytes_per_token"] is None:
        if g["kv_heads"] % g["tensor_parallel"]:
            raise ValueError(
                "KV heads must be divisible by tensor_parallel; use a per-rank byte override for other layouts"
            )
        bpt = (
            g["layers"]
            * (g["kv_heads"] // g["tensor_parallel"])
            * g["head_dim"]
            * (g["key_bytes"] + g["value_bytes"])
        )
        if bpt != int(bpt):
            raise ValueError(
                "geometry must give an integer number of KV bytes per token"
            )
    else:
        _number(
            g["kv_bytes_per_token"],
            "geometry.kv_bytes_per_token",
            integer=True,
            strictly=True,
        )
    for name in (
        "page_tokens",
        "contiguous_block_tokens",
        "storage_object_tokens",
        "descriptor_batch",
    ):
        _number(l[name], f"layout.{name}", integer=True, strictly=True)
    if l["contiguous_block_tokens"] % l["page_tokens"]:
        raise ValueError("contiguous_block_tokens must be a multiple of page_tokens")
    if l["storage_mode"] not in ("normalized", "coupled"):
        raise ValueError("storage_mode must be normalized or coupled")
    if l["gather_mode"] not in ("direct", "staged"):
        raise ValueError("gather_mode must be direct or staged")
    _number(
        l["batch_min_segment_bytes"], "layout.batch_min_segment_bytes", integer=True
    )
    _number(c["submit_overlap_norm"], "cost.submit_overlap_norm", lower=1)
    for name in (
        "cpu_descriptor_us",
        "cpu_call_us",
        "kernel_launch_us",
        "kernel_segment_us",
        "nvme_latency_us",
    ):
        _number(c[name], f"cost.{name}")
    if c["floor_kernel_segment_us"] is not None:
        _number(c["floor_kernel_segment_us"], "cost.floor_kernel_segment_us")
    for name in ("link_gbps", "kernel_gbps", "gpu_local_gbps", "nvme_gbps"):
        _number(c[name], f"cost.{name}", strictly=True)
    for name in ("nvme_max_command_kib", "nvme_alignment_bytes", "nvme_qd"):
        _number(c[name], f"cost.{name}", integer=True, strictly=True)
    if (c["nvme_max_command_kib"] * 1024) % c["nvme_alignment_bytes"]:
        raise ValueError("NVMe command limit must be a multiple of alignment")
    for name in ("sessions", "turns", "initial_context_tokens"):
        _number(w[name], f"workload.{name}", integer=True, strictly=True)
    for name in (
        "output_tokens_per_turn",
        "tool_result_tokens_per_turn",
        "seed",
        "mutate_every_turns",
        "compact_every_turns",
    ):
        _number(w[name], f"workload.{name}", integer=True)
    for name in ("active_fraction", "context_retention_fraction"):
        _number(w[name], f"workload.{name}")
        if w[name] > 1 or (name == "context_retention_fraction" and w[name] == 0):
            raise ValueError(
                f"workload.{name} must be {'(0, 1]' if name == 'context_retention_fraction' else '[0, 1]'}"
            )
    for name in (
        "arrival_interval_s",
        "tool_wait_p50_s",
        "tool_wait_p95_s",
        "user_wait_p50_s",
        "user_wait_p95_s",
        "active_time_s",
        "prefetch_notice_s",
        "deadline_s",
    ):
        _number(w[name], f"workload.{name}")
    if w["selection"] not in ("random", "clustered"):
        raise ValueError("selection must be random or clustered")
    if w["wait_distribution"] not in ("fixed", "lognormal"):
        raise ValueError("wait_distribution must be fixed or lognormal")
    for kind in ("tool", "user"):
        median, p95 = w[f"{kind}_wait_p50_s"], w[f"{kind}_wait_p95_s"]
        if w["wait_distribution"] == "lognormal" and (
            p95 < median or (median == 0 and p95 != 0)
        ):
            raise ValueError(
                f"lognormal {kind} waits need 0 < p50 <= p95, or both zero"
            )
    for name in ("host_cache_bytes", "staging_bytes"):
        _number(h[name], f"cache.{name}", integer=True)
    _number(
        h["max_inflight_restores"],
        "cache.max_inflight_restores",
        integer=True,
        strictly=True,
    )
    if w["sessions"] * w["turns"] > MAX_EVENTS:
        raise ValueError(
            f"at most {MAX_EVENTS} events per run; split the sweep into runs"
        )
    return result


def bytes_per_token(config):
    """Return retained token-KV bytes on one modeled GPU/rank."""
    g = resolve_config(config)["geometry"]
    if g["kv_bytes_per_token"] is not None:
        return g["kv_bytes_per_token"]
    return int(
        g["layers"]
        * (g["kv_heads"] // g["tensor_parallel"])
        * g["head_dim"]
        * (g["key_bytes"] + g["value_bytes"])
    )


def _ceildiv(a, b):
    return (a + b - 1) // b


def _roundup(n, alignment):
    return _ceildiv(n, alignment) * alignment


def _merge_intervals(intervals):
    out = []
    for start, end in sorted(intervals):
        if start == end:
            continue
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(end, out[-1][1]))
        else:
            out.append((start, end))
    return out


def _selected_intervals(pages, fraction, selection, seed):
    count = min(pages, math.ceil(pages * fraction))
    if count == 0:
        return []
    if count == pages:
        return [(0, pages)]
    rng = random.Random(seed)
    if selection == "clustered":
        start = rng.randrange(pages - count + 1)
        return [(start, start + count)]
    selected = sorted(rng.sample(range(pages), count))
    return _merge_intervals((p, p + 1) for p in selected)


def plan_transfer(
    config,
    context_tokens,
    active_fraction=None,
    selection=None,
    seed=None,
    paradigm="batch",
):
    """Count exact padded objects for the same logical page selection.

    Every token object is fixed sized, including a padded final object. In
    normalized mode all paradigms use the same storage object size; contiguous
    copies still round the selected pages to all-layer blocks before reading.
    In coupled mode the storage object follows that paradigm's allocation.
    """
    cfg = resolve_config(config)
    _number(context_tokens, "context_tokens", integer=True, strictly=True)
    if paradigm not in PARADIGMS:
        raise ValueError(f"paradigm must be one of {PARADIGMS}")
    g, l, c, w = (cfg[k] for k in ("geometry", "layout", "cost", "workload"))
    fraction = w["active_fraction"] if active_fraction is None else active_fraction
    pattern = w["selection"] if selection is None else selection
    selected_seed = w["seed"] if seed is None else seed
    _number(fraction, "active_fraction")
    if fraction > 1 or pattern not in ("random", "clustered"):
        raise ValueError(
            "active_fraction must be [0,1] and selection random or clustered"
        )
    bpt = bytes_per_token(cfg)
    page = l["page_tokens"]
    pages = _ceildiv(context_tokens, page)
    if pages > MAX_PAGES:
        raise ValueError(
            f"context exceeds {MAX_PAGES} logical pages; increase page_tokens or split the experiment"
        )
    selected = _selected_intervals(pages, fraction, pattern, selected_seed)
    selected_pages = sum(end - start for start, end in selected)
    valid_tokens = sum(
        min(end * page, context_tokens) - start * page for start, end in selected
    )
    unit = l["contiguous_block_tokens"] if paradigm == "contiguous" else page
    units = _merge_intervals(
        (start * page // unit, _ceildiv(end * page, unit)) for start, end in selected
    )
    copied_units = sum(end - start for start, end in units)
    object_tokens = (
        l["storage_object_tokens"] if l["storage_mode"] == "normalized" else unit
    )
    objects = _merge_intervals(
        (start * unit // object_tokens, _ceildiv(end * unit, object_tokens))
        for start, end in units
    )
    object_count = sum(end - start for start, end in objects)
    object_bytes = _roundup(object_tokens * bpt, c["nvme_alignment_bytes"])
    fixed = g["bounded_state_bytes"]
    fixed_read = _roundup(fixed, c["nvme_alignment_bytes"])
    useful = valid_tokens * bpt + fixed
    read = object_count * object_bytes + fixed_read
    link = copied_units * unit * bpt + fixed
    segments = copied_units * (1 if paradigm == "contiguous" else g["layers"]) + bool(
        fixed
    )
    # Bytes of one copy segment: one layer of one page, or one whole block.
    segment_bytes = unit * bpt / (1 if paradigm == "contiguous" else g["layers"])
    # The engines that batch driver copies use a kernel for small segments:
    # below 28 KiB for loads in vLLM 0.34 and below 32 KiB in LMCache 0.5.8.
    mechanism = {
        "batch": "batched_descriptors",
        "gather": "kernel",
        "contiguous": "contiguous_copies",
    }[paradigm]
    if paradigm == "batch" and segment_bytes < l["batch_min_segment_bytes"]:
        mechanism = "kernel"
    kernel = mechanism == "kernel"
    descriptors = 0 if kernel else segments
    driver_calls = (
        (
            _ceildiv(descriptors, l["descriptor_batch"])
            if paradigm == "batch"
            else descriptors
        )
        if not kernel
        else 0
    )
    launches = int(link > 0) if kernel else 0
    command_limit = c["nvme_max_command_kib"] * 1024
    commands = object_count * _ceildiv(object_bytes, command_limit) + _ceildiv(
        fixed_read, command_limit
    )
    allocated = _ceildiv(context_tokens, unit) * unit * bpt + fixed
    plan = {
        "paradigm": paradigm,
        "context_tokens": context_tokens,
        "kv_bytes_per_token": bpt,
        "bounded_state_bytes": fixed,
        "active_fraction": fraction,
        "selection": pattern,
        "selected_pages": selected_pages,
        "selected_page_intervals": selected,
        "storage_object_intervals": objects,
        "storage_object_tokens": object_tokens,
        "storage_object_bytes": object_bytes,
        "bounded_state_read_bytes": fixed_read,
        "useful_bytes": useful,
        "read_bytes": read,
        "uncached_read_bytes": read,
        "link_bytes": link,
        "read_amplification": read / useful if useful else 0.0,
        "link_amplification": link / useful if useful else 0.0,
        "read_object_count": object_count + bool(fixed),
        "segments": segments,
        "segment_bytes": segment_bytes,
        "copy_mechanism": mechanism,
        "descriptors": descriptors,
        "page_table_entries": segments if kernel else 0,
        "driver_calls": driver_calls,
        "kernel_launches": launches,
        "nvme_commands": commands,
        "host_staging_bytes": read,
        "gpu_staging_bytes": (link if kernel and l["gather_mode"] == "staged" else 0),
        "allocated_kv_bytes": allocated,
        "allocation_tail_bytes": allocated - context_tokens * bpt - fixed,
    }
    plan.update(service_demands(cfg, plan))
    return plan


def _overlap(first, second, norm):
    """Two times that overlap: norm 1 adds them, a large norm takes the longer."""
    longer = max(first, second)
    if not longer:
        return 0.0
    return longer * ((first / longer) ** norm + (second / longer) ** norm) ** (1 / norm)


def service_demands(config, plan, read_bytes=None, nvme_commands=None):
    """Return assumed service demand; GB/s is decimal payload bandwidth."""
    c, l = config["cost"], config["layout"]
    read = plan["read_bytes"] if read_bytes is None else read_bytes
    commands = plan["nvme_commands"] if nvme_commands is None else nvme_commands
    storage = max(
        read / (c["nvme_gbps"] * 1e9),
        _ceildiv(commands, c["nvme_qd"]) * c["nvme_latency_us"] * 1e-6,
    )
    submit = (
        plan["descriptors"] * c["cpu_descriptor_us"]
        + (plan["driver_calls"] + plan["kernel_launches"]) * c["cpu_call_us"]
    ) * 1e-6
    link = plan["link_bytes"] / (c["link_gbps"] * 1e9)
    if plan["copy_mechanism"] == "kernel":
        kernel = plan["link_bytes"] / (c["kernel_gbps"] * 1e9)
        local = plan["link_bytes"] / (c["gpu_local_gbps"] * 1e9)
        movement = (
            max(link, kernel)
            if l["gather_mode"] == "direct"
            else link + max(kernel, local)
        )
        # The kernel that the batched path uses below its floor can have
        # its own time per segment; by default it is the same kernel.
        per_segment = c["kernel_segment_us"]
        if plan["paradigm"] == "batch" and c["floor_kernel_segment_us"] is not None:
            per_segment = c["floor_kernel_segment_us"]
        # The launch comes first; the kernel then moves the data. Its work
        # per segment runs while the link moves bytes, so the two times
        # combine like the two times of driver copies.
        cpu = submit
        copy_time = _overlap(
            movement,
            plan["page_table_entries"] * per_segment * 1e-6,
            c["submit_overlap_norm"],
        ) + (plan["kernel_launches"] * c["kernel_launch_us"] * 1e-6)
    else:
        # The driver moves earlier copies while the thread submits later ones.
        cpu = 0.0
        copy_time = _overlap(link, submit, c["submit_overlap_norm"])
    return {
        "submit_cpu_s": submit,
        "cpu_service_s": cpu,
        "storage_service_s": storage,
        "copy_service_s": copy_time,
        "unqueued_restore_s": storage + cpu + copy_time,
    }


def _draw_wait(rng, median, p95, distribution):
    if median == 0:
        return 0.0
    if distribution == "fixed" or p95 == median:
        return median
    sigma = math.log(p95 / median) / 1.6448536269514722
    return rng.lognormvariate(math.log(median), sigma)


def make_trace(config):
    """Generate open-loop returns; request latency never changes later arrivals.

    initial_context_tokens is the first restore size. Output tokens and fresh
    tool-result tokens are appended between restores. Tool and user waits are
    independently drawn, then added. Compaction changes context and epoch.
    """
    cfg = resolve_config(config)
    w = cfg["workload"]
    rng = random.Random(w["seed"])
    trace = []
    for session in range(w["sessions"]):
        now = session * w["arrival_interval_s"]
        context, epoch = w["initial_context_tokens"], 0
        for turn in range(w["turns"]):
            if turn:
                context += (
                    w["output_tokens_per_turn"] + w["tool_result_tokens_per_turn"]
                )
                compact = (
                    w["compact_every_turns"] and turn % w["compact_every_turns"] == 0
                )
                mutate = w["mutate_every_turns"] and turn % w["mutate_every_turns"] == 0
                if compact:
                    context = max(
                        1, math.floor(context * w["context_retention_fraction"])
                    )
                if compact or mutate:
                    epoch += 1
                now += w["active_time_s"]
            tool = _draw_wait(
                rng, w["tool_wait_p50_s"], w["tool_wait_p95_s"], w["wait_distribution"]
            )
            user = _draw_wait(
                rng, w["user_wait_p50_s"], w["user_wait_p95_s"], w["wait_distribution"]
            )
            now += tool + user
            trace.append(
                {
                    "event_id": len(trace),
                    "session_id": str(session),
                    "turn": turn,
                    "epoch": epoch,
                    "arrival_s": now,
                    "context_tokens": context,
                    "tool_wait_s": tool,
                    "user_wait_s": user,
                    "idle_wait_s": tool + user,
                    "output_tokens_generated": w["output_tokens_per_turn"],
                    "new_tool_tokens": w["tool_result_tokens_per_turn"],
                }
            )
    return sorted(trace, key=lambda event: (event["arrival_s"], event["event_id"]))


def _validate_trace(trace):
    if not isinstance(trace, list) or not trace or len(trace) > MAX_EVENTS:
        raise ValueError(
            f"trace must be a nonempty list of at most {MAX_EVENTS} return events"
        )
    out, ids = [], set()
    for i, original in enumerate(trace):
        if not isinstance(original, dict):
            raise ValueError("each trace event must be an object")
        event = dict(original)
        event.setdefault("event_id", i)
        event.setdefault("epoch", 0)
        event.setdefault("turn", 0)
        event.setdefault("tool_wait_s", 0.0)
        event.setdefault("user_wait_s", 0.0)
        event.setdefault("idle_wait_s", event["tool_wait_s"] + event["user_wait_s"])
        if "session_id" not in event:
            raise ValueError("each event needs session_id")
        event["session_id"] = str(event["session_id"])
        _number(event["event_id"], "event_id", integer=True)
        if event["event_id"] in ids:
            raise ValueError("event_id values must be unique")
        ids.add(event["event_id"])
        for name in ("epoch", "turn"):
            _number(event[name], name, integer=True)
        _number(
            event.get("context_tokens"), "context_tokens", integer=True, strictly=True
        )
        for name in ("arrival_s", "tool_wait_s", "user_wait_s", "idle_wait_s"):
            _number(event.get(name), name)
        if event["idle_wait_s"] + 1e-12 < event["tool_wait_s"] + event["user_wait_s"]:
            raise ValueError(
                "idle_wait_s cannot be shorter than tool_wait_s + user_wait_s"
            )
        out.append(event)
    return sorted(out, key=lambda event: (event["arrival_s"], event["event_id"]))


def _quantiles(values):
    if not values:
        return {"p50": None, "p95": None, "p99": None, "max": None}
    vals = sorted(values)

    def q(frac):
        # Nearest rank avoids presenting interpolated unobserved tails.
        return vals[max(0, math.ceil(frac * len(vals)) - 1)]

    return {"p50": q(0.5), "p95": q(0.95), "p99": q(0.99), "max": vals[-1]}


class _LRU:
    """Byte capacity with pinned reads; new objects enter only on completion."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = OrderedDict()
        self.by_session = defaultdict(set)
        self.bytes = 0
        self.peak = 0
        self.denied = 0

    def _remove(self, key):
        self.bytes -= self.entries[key][0]
        del self.entries[key]
        self.by_session[key[0]].discard(key)
        if not self.by_session[key[0]]:
            del self.by_session[key[0]]

    def present(self, key):
        return key in self.entries and not self.entries[key][2]

    def pin(self, key):
        self.entries[key][1] += 1
        self.entries.move_to_end(key)

    def unpin(self, key):
        entry = self.entries[key]
        entry[1] -= 1
        if entry[1] == 0 and entry[2]:
            self._remove(key)

    def invalidate(self, session, epoch, context):
        for key in list(self.by_session.get(session, ())):
            # Token-object final key component is its valid token boundary;
            # a partial object's changed contents cannot reuse an older copy.
            if key[0] != session:
                continue
            obsolete = key[1] < epoch
            if key[1] == epoch and key[2] != "state":
                old_boundary, full_boundary = key[3], key[4]
                obsolete = old_boundary < min(context, full_boundary)
            if obsolete:
                entry = self.entries[key]
                if entry[1]:
                    entry[2] = True
                else:
                    self._remove(key)

    def insert(self, key, size):
        if size > self.capacity or self.capacity == 0:
            self.denied += 1
            return
        if key in self.entries:
            # Valid duplicate reads can complete while the object is pinned.
            if not self.entries[key][2]:
                self.entries.move_to_end(key)
            return
        while self.bytes + size > self.capacity:
            victim = next(
                (k for k, entry in self.entries.items() if entry[1] == 0), None
            )
            if victim is None:
                self.denied += 1
                return
            self._remove(victim)
        self.entries[key] = [size, 0, False]
        self.by_session[key[0]].add(key)
        self.bytes += size
        self.peak = max(self.peak, self.bytes)


def _objects(event, plan):
    session, epoch = event["session_id"], event["epoch"]
    size, tokens = plan["storage_object_bytes"], plan["storage_object_tokens"]
    for start, end in plan["storage_object_intervals"]:
        for index in range(start, end):
            boundary = (index + 1) * tokens
            # A padded partially valid object changes as its prefix grows.
            yield (
                (
                    session,
                    epoch,
                    index,
                    min(event["context_tokens"], boundary),
                    boundary,
                ),
                size,
            )
    if plan["bounded_state_read_bytes"]:
        # Fixed state is mutable every turn, unlike immutable prefix objects.
        yield (
            (session, epoch, "state", event["event_id"], 0),
            plan["bounded_state_read_bytes"],
        )


def _run_paradigm(config, trace, paradigm, include_samples=True):
    """Schedule bounded restore requests on the three declared fluid servers."""
    c, w, h = (config[k] for k in ("cost", "workload", "cache"))
    cache = _LRU(h["host_cache_bytes"])
    event_heap = []
    pending = deque()
    queues = {name: deque() for name in ("storage", "cpu", "copy")}
    busy = {name: False for name in queues}
    totals = {
        name: 0
        for name in (
            "useful_bytes",
            "read_bytes",
            "uncached_read_bytes",
            "link_bytes",
            "read_object_count",
            "segments",
            "descriptors",
            "page_table_entries",
            "driver_calls",
            "kernel_launches",
            "nvme_commands",
            "submit_cpu_s",
            "cpu_service_s",
            "storage_service_s",
            "copy_service_s",
            "host_cache_hit_bytes",
            "host_cache_lookup_bytes",
            "allocation_tail_bytes",
        )
    }
    jobs, samples = {}, []
    inflight = staging_used = staging_peak = gpu_stage_peak = 0
    expanded_objects = 0
    latest_epoch = {}
    latest_context = {}
    serial = 0
    now = 0.0

    def schedule(at, kind, job_id):
        nonlocal serial
        serial += 1
        # Completions precede arrivals at the same instant.
        heapq.heappush(
            event_heap, (at, 1 if kind == "arrival" else 0, serial, kind, job_id)
        )

    for event in trace:
        notice = min(w["prefetch_notice_s"], event["idle_wait_s"], event["arrival_s"])
        job_id = event["event_id"]
        jobs[job_id] = {
            "event": event,
            "release_s": event["arrival_s"] - notice,
            "notice_s": notice,
        }
        schedule(jobs[job_id]["release_s"], "arrival", job_id)

    def enqueue(stage, job_id, at):
        queues[stage].append((job_id, at))
        start(stage, at)

    def start(stage, at):
        if busy[stage] or not queues[stage]:
            return
        job_id, ready = queues[stage].popleft()
        job = jobs[job_id]
        job["queue_s"] += at - ready
        busy[stage] = True
        duration = job["demand"][f"{stage}_service_s"]
        schedule(at + duration, stage, job_id)

    def reject(job, reason, at):
        event = job["event"]
        samples.append(
            {
                "event_id": event["event_id"],
                "session_id": event["session_id"],
                "epoch": event["epoch"],
                "arrival_s": event["arrival_s"],
                "release_s": job["release_s"],
                "context_tokens": event["context_tokens"],
                "status": "rejected",
                "reason": reason,
                "required_staging_bytes": job["plan"]["read_bytes"],
                "rejected_at_s": at,
            }
        )

    def admit(at):
        nonlocal inflight, staging_used, staging_peak, gpu_stage_peak, expanded_objects
        while pending and inflight < h["max_inflight_restores"]:
            job_id = pending[0]
            job = jobs[job_id]
            event = job["event"]
            if "plan" not in job:
                job["plan"] = plan_transfer(
                    config,
                    event["context_tokens"],
                    seed=w["seed"] + job_id,
                    paradigm=paradigm,
                )
                if cache.capacity:
                    expanded_objects += job["plan"]["read_object_count"]
                    if expanded_objects > MAX_EXPANDED_OBJECTS:
                        raise ValueError(
                            f"run expands more than {MAX_EXPANDED_OBJECTS} cached storage objects; shorten trace, increase object size, disable host cache, or split sweep"
                        )
                    job["objects"] = list(_objects(event, job["plan"]))
                else:
                    # Exact no-cache accounting needs intervals/counts only,
                    # even for many million-token sessions.
                    job["objects"] = ()
            plan = job["plan"]
            hits = [(key, size) for key, size in job["objects"] if cache.present(key)]
            misses = [
                (key, size) for key, size in job["objects"] if not cache.present(key)
            ]
            miss_bytes = (
                sum(size for key, size in misses)
                if cache.capacity
                else plan["read_bytes"]
            )
            if miss_bytes > h["staging_bytes"]:
                if inflight:
                    # A pending completion may make the same prefix reusable.
                    break
                pending.popleft()
                reject(
                    job,
                    "restore exceeds staging budget even with current cache hits",
                    at,
                )
                continue
            if staging_used + miss_bytes > h["staging_bytes"]:
                break
            pending.popleft()
            for key, size in hits:
                cache.pin(key)
            commands = (
                sum(
                    _ceildiv(size, c["nvme_max_command_kib"] * 1024)
                    for key, size in misses
                )
                if cache.capacity
                else plan["nvme_commands"]
            )
            job.update(
                {
                    "hits": hits,
                    "misses": misses,
                    "stage_bytes": miss_bytes,
                    "admitted_s": at,
                    "queue_s": at - job["release_s"],
                    "read_bytes": miss_bytes,
                    "nvme_commands": commands,
                    "demand": service_demands(config, plan, miss_bytes, commands),
                }
            )
            inflight += 1
            staging_used += miss_bytes
            staging_peak = max(staging_peak, staging_used)
            # A single copy server means at most one per-restore GPU staging
            # buffer is active. Count its required size, not all queued jobs.
            gpu_stage_peak = max(gpu_stage_peak, plan["gpu_staging_bytes"])
            for name in totals:
                if name in (
                    "submit_cpu_s",
                    "cpu_service_s",
                    "storage_service_s",
                    "copy_service_s",
                ):
                    totals[name] += job["demand"][name]
                elif name == "host_cache_hit_bytes":
                    totals[name] += sum(size for key, size in hits)
                elif name == "host_cache_lookup_bytes":
                    totals[name] += plan["read_bytes"]
                elif name == "read_bytes":
                    totals[name] += miss_bytes
                elif name == "nvme_commands":
                    totals[name] += commands
                elif name == "read_object_count":
                    totals[name] += (
                        len(misses) if cache.capacity else plan["read_object_count"]
                    )
                else:
                    totals[name] += plan[name]
            enqueue("storage", job_id, at)

    while event_heap:
        now, _, _, kind, job_id = heapq.heappop(event_heap)
        job = jobs[job_id]
        event = job["event"]
        if kind == "arrival":
            session = event["session_id"]
            latest_epoch[session] = max(latest_epoch.get(session, -1), event["epoch"])
            if event["epoch"] == latest_epoch[session]:
                context_key = (session, event["epoch"])
                latest_context[context_key] = max(
                    latest_context.get(context_key, 0), event["context_tokens"]
                )
            cache.invalidate(
                session,
                latest_epoch[session],
                latest_context.get((session, latest_epoch[session]), 0),
            )
            pending.append(job_id)
            admit(now)
            continue
        busy[kind] = False
        if kind == "storage":
            enqueue("cpu", job_id, now)
        elif kind == "cpu":
            enqueue("copy", job_id, now)
        else:
            for key, size in job["hits"]:
                cache.unpin(key)
            for key, size in job["misses"]:
                # Do not repopulate an invalidated epoch or changed tail.
                if key[2] == "state" or key[1] != latest_epoch.get(key[0], key[1]):
                    continue
                if key[2] != "state" and key[3] < min(
                    latest_context.get((key[0], key[1]), key[3]), key[4]
                ):
                    continue
                cache.insert(key, size)
            inflight -= 1
            staging_used -= job["stage_bytes"]
            plan = job["plan"]
            scalar_plan = {
                key: value
                for key, value in plan.items()
                if not key.endswith("_intervals")
            }
            sample = {
                **scalar_plan,
                **job["demand"],
                "event_id": event["event_id"],
                "session_id": event["session_id"],
                "epoch": event["epoch"],
                "status": "completed",
                "arrival_s": event["arrival_s"],
                "release_s": job["release_s"],
                "admitted_s": job["admitted_s"],
                "completed_s": now,
                "latency_s": max(0.0, now - event["arrival_s"]),
                "queue_s": job["queue_s"],
                "notice_s": job["notice_s"],
                "read_bytes": job["read_bytes"],
                "nvme_commands": job["nvme_commands"],
                "read_object_count": (
                    len(job["misses"]) if cache.capacity else plan["read_object_count"]
                ),
                "host_cache_hit_bytes": sum(size for key, size in job["hits"]),
                "host_staging_bytes": job["stage_bytes"],
                "tool_wait_s": event["tool_wait_s"],
                "user_wait_s": event["user_wait_s"],
                "idle_wait_s": event["idle_wait_s"],
            }
            sample["uncached_read_amplification"] = plan["read_amplification"]
            sample["read_amplification"] = (
                job["read_bytes"] / plan["useful_bytes"]
                if plan["useful_bytes"]
                else 0.0
            )
            samples.append(
                sample
                if include_samples
                else {
                    key: sample[key]
                    for key in ("status", "latency_s", "queue_s", "allocated_kv_bytes")
                }
            )
            # Drop expanded per-event objects once the restore finishes.
            for key in ("plan", "objects", "hits", "misses"):
                job.pop(key, None)
            admit(now)
        start(kind, now)
    if pending or inflight or staging_used:
        raise RuntimeError("queue failed to drain")
    completed = [s for s in samples if s["status"] == "completed"]
    useful = totals["useful_bytes"]
    deadline_misses = sum(s["latency_s"] > w["deadline_s"] for s in completed)
    rejected = len(samples) - len(completed)
    result = {
        "paradigm": paradigm,
        "events": len(trace),
        "completed": len(completed),
        "rejected": len(samples) - len(completed),
        **totals,
        "latency_s": _quantiles([s["latency_s"] for s in completed]),
        "queue_s": _quantiles([s["queue_s"] for s in completed]),
        "deadline_miss_fraction": (
            deadline_misses / len(completed) if completed else None
        ),
        "completed_deadline_miss_fraction": (
            deadline_misses / len(completed) if completed else None
        ),
        "total_failure_fraction": (deadline_misses + rejected) / len(trace),
        "read_amplification": totals["read_bytes"] / useful if useful else 0.0,
        "uncached_read_amplification": (
            totals["uncached_read_bytes"] / useful if useful else 0.0
        ),
        "link_amplification": totals["link_bytes"] / useful if useful else 0.0,
        "host_cache_hit_fraction": (
            totals["host_cache_hit_bytes"] / totals["host_cache_lookup_bytes"]
            if totals["host_cache_lookup_bytes"]
            else 0.0
        ),
        "host_cache_peak_bytes": cache.peak,
        "host_cache_insertions_denied": cache.denied,
        "staging_peak_bytes": staging_peak,
        "gpu_staging_peak_bytes": gpu_stage_peak,
        "allocated_kv_peak_bytes": max(
            (s["allocated_kv_bytes"] for s in completed), default=0
        ),
        "prefetch_notice_events": sum(j["notice_s"] > 0 for j in jobs.values()),
        "finished_at_s": now,
        "samples": (
            sorted(samples, key=lambda s: s["event_id"]) if include_samples else []
        ),
    }
    return result


ASSUMPTIONS = [
    "Projection, not measured GPU, NVMe or inference-engine performance. Every time constant is an explicit input.",
    "Three FIFO fluid servers: storage, kernel launch, copy. Restores overlap across servers; one restore does not overlap its own reads and copies.",
    "Storage demand = max(read_bytes / NVMe_bandwidth, ceil(command_count / queue_depth) * command_latency). Queue depth is a service-demand bound, not a simulation of individual commands.",
    "A stored object is padded to the configured alignment. Each object splits at the command limit. Adjacent objects are not merged; filesystem and persistence costs are excluded.",
    "Batched copies pay per-descriptor CPU cost plus batched driver-call cost. Contiguous copies pay one call per all-layer block. The driver moves earlier copies while later ones are submitted, so the submission time and the link time of driver copies combine by the p-norm cost.submit_overlap_norm (1 adds them, a large value takes the longer); the default 3 is a fit to one host's copy rates. submit_cpu_s reports the submission time alone.",
    "Below layout.batch_min_segment_bytes per layer and page the batched path uses one kernel in place of driver copies, as vLLM does for loads under 28 KiB and LMCache under 32 KiB. A floor of 0 keeps driver copies at every size. Gather uses one kernel launch; a direct kernel is bounded by both link and configured kernel payload bandwidth. cost.kernel_segment_us is the GPU time per segment of a kernel that slows down on small segments (default 0); it combines with the transfer time by the same p-norm. cost.floor_kernel_segment_us gives the kernel of the batched path its own value; unset, it is the same kernel.",
    "Active fraction selects pages to RESTORE. It does not claim sparse attention frees inactive KV or reduces the full allocated cache footprint.",
    "Host LRU stores per-session prefix objects; complete prefix objects survive append-only growth. Epoch changes invalidate them, partial tails and fixed state change as the context grows. No cross-session shared-prefix deduplication is modeled.",
    "Host cache and staging budgets are separate. Cache hits stay pinned until copy completion. Whole restore misses reserve staging until completion; an oversized restore is rejected. Streaming within a restore is not modeled.",
    "A restore counts as done when its last byte is copied. An engine that starts attention on the first layers while later layers still load can answer earlier than this model says; that overlap with inference is not modeled for any path.",
    "Arrivals are open-loop and do not slow when restores queue. Output and fresh tool-result growth are separate inputs. Tool and user waits are separate independent distributions, not a measured joint trace.",
    "Prefetch notice defaults to zero. Positive notice is an assumed/oracle look-ahead capped by the idle gap. Idle time alone does not provide that notice.",
    "Only restore reads and copies are modeled. Initial offload, writes, writeback, computation/recomputation, attention quality, prefix lookup, page migration, network transfer and persistence are not modeled. No complete offload-hiding claim follows from these results.",
    "A KV-bytes-per-token override changes payload size, not segment count: geometry.layers still sets segments per small page. Configure it for the hypothesized layout; a latent cache is not automatically mapped from its byte count.",
    "Latency and byte/cost totals cover completed restores. Rejections are reported separately; total_failure_fraction includes rejected requests and completed requests that miss the configured deadline.",
    "Reported allocated_kv_peak_bytes is maximum footprint of ONE restored context, including its tail; it is not a GPU admission simulation or the sum over concurrent sessions.",
]


def simulate(config=None, trace=None, include_samples=True):
    """Return all three projections on an identical generated or supplied trace."""
    cfg = resolve_config(config)
    events = make_trace(cfg) if trace is None else _validate_trace(trace)
    trace_summary = {
        "source": "generated_open_loop" if trace is None else "supplied_open_loop",
        "events": len(events),
        "sessions": len({e["session_id"] for e in events}),
        "arrival_s": _quantiles([e["arrival_s"] for e in events]),
        "context_tokens": _quantiles([e["context_tokens"] for e in events]),
        "tool_wait_s": _quantiles([e["tool_wait_s"] for e in events]),
        "user_wait_s": _quantiles([e["user_wait_s"] for e in events]),
        "repeated_prompt_tokens": sum(e["context_tokens"] for e in events),
        "output_tokens_generated": sum(
            e.get("output_tokens_generated", 0) for e in events
        ),
        "new_tool_tokens": sum(e.get("new_tool_tokens", 0) for e in events),
        "token_totals_complete": trace is None
        or all(
            "output_tokens_generated" in e and "new_tool_tokens" in e for e in events
        ),
    }
    return {
        "schema_version": 1,
        "kind": "projection",
        "config": cfg,
        "assumptions": ASSUMPTIONS,
        "trace_summary": trace_summary,
        "results": [
            _run_paradigm(cfg, events, paradigm, include_samples)
            for paradigm in PARADIGMS
        ],
    }
