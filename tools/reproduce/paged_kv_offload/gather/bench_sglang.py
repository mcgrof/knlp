#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Copy step of SGLang HiCache (the Strata design), alone.

Builds SGLang's own device KV pool and host KV pool classes and calls
the two methods the cache controller calls: backup_from_device_all_layer
for GPU to host, and load_to_device_per_layer for every layer for host
to GPU. Token indices are prepared as the controller prepares them.

Four cells, as SGLang names the host layout and the copy backend:

  page_first / kernel         the default: a GPU kernel
  layer_first / kernel        a GPU kernel
  layer_first / direct        one PyTorch copy for each run of tokens
                              and each K or V layer
  page_first_direct / direct  the driver's batched copy, one entry for
                              each page, layer and K or V

The two layer_first cells differ only in the backend. The two
page-first cells differ in the host layout too, so their difference is
not that of the backend alone. The sweep covers the page size (1 token
is the SGLang default, 64 is what its documentation recommends with a
storage backend) and the placement of the sequence's pages in the GPU
pool: contiguous (adjacent), clustered and scattered; gcommon.py
describes them.

Each direction runs on its own GPU stream, as in SGLang's transfer
engine (L2TransferEngine: device_to_host_stream, host_to_device_stream).
The stream matters: the driver's batched copy call rejects the default
stream. GATHER_SGLANG_DEFAULT_STREAM=1 runs on the default stream.

Times of one line, for each trial:

  wall_s      the transfer alone, until the GPU finished; the indices
              were prepared before, as in the earlier form of this test
  enqueue_s   until the calls returned. For the direct cells this is
              the time the calling thread spent to walk the indices,
              build the copy entries and hand them to the driver; the
              engine's code does not expose the two parts
  event_s     between two GPU events on the transfer stream
  prep_s      the controller's preparation of the indices, alone
  e2e_s       preparation and transfer in one timed span

A transfer whose first call took longer than 0.5 s runs fewer trials,
at least 3, and the line says so. GATHER_CELL_BUDGET_S ends a cell
that used more than that time: the seeds that did not run give skipped
lines.

What each line records about the copies comes from two places. The
entry sizes, the entry count, the number of batched calls and the run
lengths follow from the index lists by the rules of SGLang 0.5.23
(kvcacheio transfer.cu and staged_write_back.cuh); SGLang's code does
not report them. Whether the batched driver copy can run follows from
the same gates as in that code: the compiled library holds the call,
the driver and the runtime are CUDA 12.8 or later, the symbol is
present, and the stream is not the default stream. A line names the
fallback and its reason, so a host with the batched copy is not
compared with a host without it unseen.

Checks, outside the timed part. Every GPU token row holds a fill value
of its own. After a store, the host rows of the sequence are compared
with the GPU rows as plain tensor indexing reads them, and every other
host row must still hold its guard value. After a load from host rows
with fill values of their own, the GPU rows are compared with them and
every other GPU row must still hold its fill. A check that fails marks
the line.

One more pass for each cell, not timed, runs a store and a load of the
first GATHER_PROFILE_PAGES pages under torch.profiler. It counts the
CUDA calls that the calling thread made and the driver-copy and kernel
records of the GPU. This tells a driver copy from a kernel launch. It
does not tell which unit of the GPU carried a driver copy out, and one
record is not one transfer on the bus. The same line gives the time
of SGLang's copy functions on the calling thread and the time inside
the CUDA calls. Their difference is the walk over the indices and the
building of the copy entries, as the profiler slows them.

Environment, besides that of gcommon.py:
  GATHER_SGLANG_COMBOS   cells as layout/backend, comma separated
                         (default: the four above)
  GATHER_SEEDS           seeds for the clustered and scattered pages
  GATHER_CELL_BUDGET_S   seconds after which a cell starts no new seed
  GATHER_PROFILE_PAGES   pages of the profiling pass (default 64); 0
                         turns it off
  GATHER_DEVICE          cuda. With cpu the pools are CPU tensors, for
                         a test of this script with stand-in copy
                         functions; SGLang's copy code needs a GPU.
"""

import collections
import contextlib
import ctypes
import os
import re
import resource
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

import gcommon as G

import sglang
import sglang.srt.mem_cache.pool_host.mha as mha_mod
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import get_mha_host_pool_cls

DEVICE = os.environ.get("GATHER_DEVICE", "cuda")
ON_GPU = DEVICE != "cpu"
COMBOS = (
    ("page_first", "kernel"),
    ("layer_first", "kernel"),
    ("layer_first", "direct"),
    ("page_first_direct", "direct"),
)
# The names the host pool calls, as its module binds them.
ENTRY_POINTS = (
    "jit_transfer_hicache_one_layer",
    "jit_transfer_hicache_all_layer",
    "jit_transfer_hicache_all_layer_staged_lf_pf",
    "transfer_kv_per_layer",
    "transfer_kv_per_layer_pf_lf",
    "transfer_kv_all_layer",
    "transfer_kv_all_layer_lf_pf",
    "transfer_kv_direct",
    "transfer_kv_per_layer_direct_pf_lf",
    "transfer_kv_all_layer_direct_lf_pf",
)
ROW = G.HEADS * G.HEAD_DIM  # int16 elements of one K or V token row
ROW_BYTES = ROW * G.ITEM
SCRAMBLE = 0x7B7B
GUARD = 0x3C3C
# SGLang 0.5.23: pages of one staged write-back chunk, and the size of
# the K of one page from which its host copies go into one batched call.
STAGED_CHUNK_PAGES = 64
STAGED_BATCH_BYTES = 128 * 1024
SLOW_S = 0.5


def sync():
    if ON_GPU:
        torch.cuda.synchronize()


def on_stream(stream):
    if stream is None:
        return contextlib.nullcontext()
    return torch.cuda.stream(stream)


def move_indices(host, io_backend, host_idx, dev_idx):
    """Same preparation as HiCacheController.move_indices."""
    if io_backend == "kernel":
        return host_idx.to(DEVICE, non_blocking=True), dev_idx
    if host.layout == "layer_first":
        dev_cpu = dev_idx.cpu()
        h, order = host_idx.sort()
        return h, dev_cpu.index_select(0, order)
    return host_idx, dev_idx.cpu()


def to_int16(values):
    """Low 16 bits of int32 values, as int16."""
    low = values & 0xFFFF
    return (low - ((low & 0x8000) << 1)).to(torch.int16)


def device_fill(layer, plane, rows, elems):
    """Fill values of GPU token rows: each row and layer has its own."""
    rows = rows.to(torch.int32)
    base = rows * 40503 + (rows >> 16) * 12289 + layer * 131 + plane * 7 + 977
    return to_int16(base[:, None] + elems[None, :] * 31)


def host_fill(layer, plane, positions, elems):
    """Fill values of host rows by place in the sequence; no GPU fill."""
    positions = positions.to(torch.int32)
    base = positions * 7919 + layer * 193 + plane * 11 + 4242
    return to_int16(base[:, None] + elems[None, :] * 29)


def device_rows(pool, plane, layer):
    """One K (plane 0) or V (plane 1) layer of the GPU pool: (rows, ROW)."""
    buf = (pool.k_buffer if plane == 0 else pool.v_buffer)[layer]
    return buf.view(torch.int16).view(buf.shape[0], ROW)


def host_index(host, layer, tokens):
    """Index of host token rows of one layer in the host buffer of a plane."""
    if host.layout == "layer_first":
        return (layer, tokens)
    if host.layout == "page_first":
        return (tokens, layer)
    if host.layout == "page_first_direct":
        return (tokens // host.page_size, layer, tokens % host.page_size)
    raise ValueError(f"no host indexing for layout {host.layout}")


def host_rows(host, plane, layer, tokens):
    """Host rows by plain indexing of the host buffer: (tokens, ROW)."""
    plane16 = host.kv_buffer.view(torch.int16)[plane]
    return plane16[host_index(host, layer, tokens)].reshape(len(tokens), ROW)


def host_write(host, plane, layer, tokens, values):
    plane16 = host.kv_buffer.view(torch.int16)[plane]
    plane16[host_index(host, layer, tokens)] = values.view(
        len(tokens), G.HEADS, G.HEAD_DIM
    )


@contextlib.contextmanager
def entry_points():
    """Count the calls of the host pool into SGLang's copy functions."""
    counts = collections.Counter()
    saved = {}

    def counted(name, inner):
        def call(*args, **kwargs):
            counts[name] += 1
            return inner(*args, **kwargs)

        return call

    for name in ENTRY_POINTS:
        if hasattr(mha_mod, name):
            saved[name] = getattr(mha_mod, name)
            setattr(mha_mod, name, counted(name, saved[name]))
    try:
        yield counts
    finally:
        for name, inner in saved.items():
            setattr(mha_mod, name, inner)


def batch_gates(own_stream):
    """The gates of SGLang's batched driver copy, read in this process."""
    gates = dict(stream_is_not_default=bool(own_stream))
    if not ON_GPU:
        return gates
    try:
        loaded = None
        runtime = None
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.split()[-1]
                if "sgl_kernel" in path and "common_ops" in path:
                    loaded = path
                if "libcudart.so" in path:
                    runtime = path
        if loaded:
            with open(loaded, "rb") as f:
                gates["library_holds_batch_call"] = b"cudaMemcpyBatchAsync" in f.read()
            gates["library"] = "/".join(loaded.split("/")[-2:])
        if runtime:
            lib = ctypes.CDLL(runtime)
            value = ctypes.c_int(0)
            if lib.cudaDriverGetVersion(ctypes.byref(value)) == 0:
                gates["driver_version"] = value.value
            if lib.cudaRuntimeGetVersion(ctypes.byref(value)) == 0:
                gates["runtime_version"] = value.value
        gates["symbol_present"] = hasattr(ctypes.CDLL(None), "cudaMemcpyBatchAsync")
    except Exception as e:
        gates["error"] = repr(e)
    return gates


def batch_refusal(gates):
    """The first gate that keeps the batched driver copy from running."""
    if not ON_GPU:
        return "no GPU"
    if gates.get("library_holds_batch_call") is False:
        return "the compiled library has no batched copy call"
    if gates.get("driver_version", 0) < 12080:
        return "the driver is older than CUDA 12.8 or was not read"
    if not gates.get("symbol_present"):
        return "the runtime does not export the batched copy call"
    if gates.get("runtime_version") is None:
        return "the runtime version was not read"
    if not gates.get("stream_is_not_default"):
        return "the batched copy call rejects the default stream"
    return None


def copy_plan(host, io_backend, direction, src, dst, gates):
    """What the copies of one transfer are, by the rules of SGLang 0.5.23.

    src and dst are the token indices that the transfer receives, as
    numpy arrays in the order of the call. Entry sizes are bytes of K
    or of V; SGLang moves the two apart.
    """
    page = host.page_size
    tokens = len(src)
    pages = tokens // page
    sizes = collections.Counter()
    out = dict(
        entry_plane="K and V apart", k_row_bytes=ROW_BYTES, v_row_bytes=ROW_BYTES
    )
    refusal = batch_refusal(gates)
    staged = (
        io_backend == "kernel"
        and host.layout == "page_first"
        and direction == "gpu_to_host"
        and bool(getattr(host, "can_use_write_back_jit", False))
    )
    if io_backend == "kernel" and not staged:
        out.update(
            copy_form="GPU kernel between the pool and host memory",
            copy_entries=0,
            batch_calls=0,
            kernel_calls=1 if direction == "gpu_to_host" else G.LAYERS,
            index_rows=tokens,
        )
        return out
    if staged:
        size = page * G.LAYERS * ROW_BYTES
        chunks = -(-pages // STAGED_CHUNK_PAGES)
        sizes[size] = 2 * pages
        batched = refusal is None and size >= STAGED_BATCH_BYTES
        why = refusal
        if why is None and size < STAGED_BATCH_BYTES:
            why = "the K of one page is under 128 KiB"
        out.update(
            copy_form=(
                "GPU kernel into a GPU staging buffer, then "
                + ("batched driver copies" if batched else "one driver copy per page")
            ),
            kernel_calls=chunks,
            batch_calls=chunks if batched else 0,
            batched_driver_copy=batched,
            fallback=None if batched else "one driver copy for each page of K and of V",
            fallback_reason=None if batched else why,
            entry_covers="one page, all layers",
        )
    elif host.layout == "layer_first":
        # transfer_kv_direct: a run goes on while both indices go up by one.
        cut = (np.diff(src) != 1) | (np.diff(dst) != 1)
        edges = np.concatenate(([0], np.flatnonzero(cut) + 1, [tokens]))
        lengths = collections.Counter(np.diff(edges).tolist())
        for length, n in lengths.items():
            sizes[length * ROW_BYTES] = n * G.LAYERS * 2
        out.update(
            copy_form="one PyTorch copy for each run and K or V layer",
            kernel_calls=0,
            batch_calls=0,
            batched_driver_copy=False,
            fallback=None,
            fallback_reason=None,
            entry_covers="one run of tokens, one layer",
            copy_runs=sum(lengths.values()),
            run_tokens=G.spread(lengths),
        )
    else:
        # page_first_direct: one entry for each page, layer and K or V.
        sizes[page * ROW_BYTES] = pages * G.LAYERS * 2
        batched = refusal is None
        out.update(
            copy_form=(
                "batched driver copy"
                if batched
                else "one PyTorch copy for each page, layer and K or V"
            ),
            kernel_calls=0,
            batch_calls=(
                (1 if direction == "gpu_to_host" else G.LAYERS) if batched else 0
            ),
            batched_driver_copy=batched,
            fallback=None if batched else "one copy for each entry",
            fallback_reason=refusal,
            entry_covers="one page, one layer",
            copy_runs=pages,
            run_tokens=G.spread({page: pages}),
        )
    total = sum(sizes.values())
    out.update(
        copy_entries=total,
        k_entries=total // 2,
        v_entries=total // 2,
        entry_bytes=G.spread(sizes),
        entry_histogram=G.histogram(sizes),
        entry_bytes_total=sum(size * n for size, n in sizes.items()),
    )
    return out


class Cell:
    """One page size, host layout and backend: SGLang's two pools."""

    def __init__(self, page, layout, io_backend):
        self.page = page
        self.layout = layout
        self.io_backend = io_backend
        sync()
        t0 = time.perf_counter()
        self.pool = MHATokenToKVPool(
            size=G.POOL_TOKENS,
            page_size=page,
            dtype=torch.bfloat16,
            head_num=G.HEADS,
            head_dim=G.HEAD_DIM,
            layer_num=G.LAYERS,
            device=DEVICE,
            enable_memory_saver=False,
            start_layer=0,
            end_layer=G.LAYERS - 1,
            enable_alt_stream=False,
        )
        sync()
        t1 = time.perf_counter()
        info = self.pool.get_device_pool_infos()[0].buffer_info
        cls = get_mha_host_pool_cls(info)
        extra = {} if ON_GPU else {"pin_memory": False}
        self.host = cls(
            info,
            2.0,
            0,
            page,
            layout,
            allocator_type="default",
            pool_label="kv",
            device_capacity_tokens=self.pool.size,
            start_layer=0,
            end_layer=G.LAYERS - 1,
            draft_buffer_infos=(),
            write_back_staging=getattr(self.pool, "hicache_write_back_staging", None),
            host_token_capacity=2 * G.SEQ_TOKENS,
            **extra,
        )
        sync()
        t2 = time.perf_counter()
        host, pool = self.host, self.pool
        self.rows = pool.k_buffer[0].shape[0]
        self.elems = torch.arange(ROW, dtype=torch.int32, device=DEVICE)
        self.all_rows = torch.arange(self.rows, device=DEVICE)
        self.positions = torch.arange(G.SEQ_TOKENS, device=DEVICE)
        self.refill()
        own = os.environ.get("GATHER_SGLANG_DEFAULT_STREAM") != "1"
        self.d2h = self.h2d = None
        if ON_GPU:
            self.d2h = torch.cuda.Stream() if own else torch.cuda.current_stream()
            self.h2d = torch.cuda.Stream() if own else torch.cuda.current_stream()
        self.gates = batch_gates(own)
        self.staged = (
            io_backend == "kernel"
            and host.layout == "page_first"
            and bool(getattr(host, "can_use_write_back_jit", False))
        )
        staging = [
            b
            for b in (
                getattr(host, "staging_k_buffer", None),
                getattr(host, "staging_v_buffer", None),
            )
            if b is not None
        ]
        self.notes = dict(
            host_class=cls.__name__,
            can_use_jit=bool(getattr(host, "can_use_jit", False)),
            can_use_write_back_jit=bool(getattr(host, "can_use_write_back_jit", False)),
            stream="own" if own else "default",
            streams="one for each direction" if own else "the default stream",
            device=DEVICE,
            batch_gates=self.gates,
            host_pool_bytes=host.kv_buffer.numel() * host.kv_buffer.element_size(),
            host_pool_pinned=bool(ON_GPU and host.kv_buffer.is_pinned()),
            gpu_staging_bytes=sum(b.numel() * b.element_size() for b in staging),
            # Paid once when the engine starts, not in any transfer.
            setup_device_pool_s=round(t1 - t0, 4),
            setup_host_pool_s=round(t2 - t1, 4),
        )

    def refill(self):
        """Give every GPU token row its fill value."""
        for layer in range(G.LAYERS):
            for plane in (0, 1):
                device_rows(self.pool, plane, layer).copy_(
                    device_fill(layer, plane, self.all_rows, self.elems)
                )

    # -- the two transfers, as the controller issues them ----------------

    def store(self, h, d):
        with on_stream(self.d2h):
            self.host.backup_from_device_all_layer(self.pool, h, d, self.io_backend)

    def load(self, h, d):
        with on_stream(self.h2d):
            for layer in range(G.LAYERS):
                self.host.load_to_device_per_layer(
                    self.pool, h, d, layer, self.io_backend
                )

    def prepare(self, direction, host_idx, dev_idx):
        """Indices for one transfer, as the controller prepares them."""
        if direction == "gpu_to_host" and self.staged:
            # HiCacheController._move_write_operation keeps both as they are.
            return host_idx, dev_idx
        return move_indices(self.host, self.io_backend, host_idx, dev_idx)

    # -- checks -----------------------------------------------------------

    def guard_host(self):
        self.host.kv_buffer.view(torch.int16).fill_(GUARD)

    def snapshot(self, dev_idx):
        """The sequence's GPU rows by plain indexing, as a copy."""
        return [
            [
                device_rows(self.pool, plane, layer)[dev_idx].clone()
                for layer in range(G.LAYERS)
            ]
            for plane in (0, 1)
        ]

    def store_fault(self, host_tok, dev_idx, want):
        """What is wrong after a store; want is snapshot() before it."""
        unused = torch.ones(self.host.size, dtype=torch.bool)
        unused[host_tok] = False
        unused = torch.nonzero(unused).flatten()
        for plane in (0, 1):
            name = "K" if plane == 0 else "V"
            for layer in range(G.LAYERS):
                got = host_rows(self.host, plane, layer, host_tok).to(DEVICE)
                if not torch.equal(got, want[plane][layer]):
                    return (
                        f"{name} of layer {layer}: host rows differ from the GPU rows"
                    )
                other = host_rows(self.host, plane, layer, unused)
                if not bool((other == GUARD).all()):
                    return (
                        f"{name} of layer {layer}: a host row outside the "
                        "sequence changed"
                    )
                now = device_rows(self.pool, plane, layer)[dev_idx]
                if not torch.equal(now, want[plane][layer]):
                    return (
                        f"{name} of layer {layer}: the GPU rows changed during a store"
                    )
        return None

    def fill_host(self, host_tok):
        """Give the sequence's host rows fill values of their own."""
        for plane in (0, 1):
            for layer in range(G.LAYERS):
                values = host_fill(layer, plane, self.positions, self.elems)
                host_write(self.host, plane, layer, host_tok, values.cpu())

    def scramble(self, dev_idx):
        for plane in (0, 1):
            for layer in range(G.LAYERS):
                device_rows(self.pool, plane, layer)[dev_idx] = SCRAMBLE
        sync()

    def load_fault(self, dev_idx):
        """What is wrong after a load of the rows that fill_host wrote."""
        sync()
        unused = torch.ones(self.rows, dtype=torch.bool, device=DEVICE)
        unused[dev_idx] = False
        unused = torch.nonzero(unused).flatten()
        for plane in (0, 1):
            name = "K" if plane == 0 else "V"
            for layer in range(G.LAYERS):
                rows = device_rows(self.pool, plane, layer)
                want = host_fill(layer, plane, self.positions, self.elems)
                if not torch.equal(rows[dev_idx], want):
                    return (
                        f"{name} of layer {layer}: GPU rows differ from the host rows"
                    )
                keep = device_fill(layer, plane, unused, self.elems)
                if not torch.equal(rows[unused], keep):
                    return (
                        f"{name} of layer {layer}: a GPU row outside the "
                        "sequence changed"
                    )
        return None


def timed(fn, stream, trials):
    """Wall, call-return and GPU-event time of fn, after a first call.

    Returns the time of the first call, which is not a sample, and the
    three lists. A slow transfer runs fewer trials.
    """
    sync()
    t0 = time.perf_counter()
    fn()
    sync()
    first = time.perf_counter() - t0
    if first > SLOW_S:
        trials = max(3, min(trials, int(8 / first)))
    wall, enqueue, event = [], [], []
    for _ in range(trials):
        sync()
        start = end = None
        if stream is not None:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        if start is not None:
            start.record(stream)
        fn()
        t1 = time.perf_counter()
        if end is not None:
            end.record(stream)
        sync()
        wall.append(time.perf_counter() - t0)
        enqueue.append(t1 - t0)
        event.append(start.elapsed_time(end) / 1e3 if start is not None else None)
    return first, wall, enqueue, event


def timed_end_to_end(prepare, fn, trials):
    """Preparation of the indices and the transfer, in one timed span."""
    prep, call, total = [], [], []
    for _ in range(trials):
        sync()
        t0 = time.perf_counter()
        idx = prepare()
        t1 = time.perf_counter()
        fn(*idx)
        t2 = time.perf_counter()
        sync()
        total.append(time.perf_counter() - t0)
        prep.append(t1 - t0)
        call.append(t2 - t1)
    return prep, call, total


def peak_gpu(fn):
    """GPU memory that one transfer allocates above what is held."""
    if not ON_GPU:
        fn()
        return None
    sync()
    torch.cuda.reset_peak_memory_stats()
    held = torch.cuda.memory_allocated()
    fn()
    sync()
    return int(torch.cuda.max_memory_allocated() - held)


def rounded(values, digits=6):
    return [None if v is None else round(v, digits) for v in values]


def run_placement(cell, pattern, seed):
    page, host, pool = cell.page, cell.host, cell.pool
    n_pages = G.SEQ_TOKENS // page
    pool_pages = G.POOL_TOKENS // page
    ids = G.page_ids(pattern, n_pages, pool_pages, seed=seed)
    # Page 0 of the device pool is the padding page; use pages from 1.
    dev_idx = (
        torch.as_tensor(ids + 1, device=DEVICE).unsqueeze(1) * page
        + torch.arange(page, device=DEVICE).unsqueeze(0)
    ).reshape(-1)
    host.clear()
    host_idx = host.alloc(G.SEQ_TOKENS)
    assert host_idx is not None and len(host_idx) == G.SEQ_TOKENS
    host_tok = host_idx.cpu()
    page_runs = collections.Counter(G.run_lengths(ids).tolist())
    common = dict(
        engine="sglang",
        version=sglang.__version__,
        mechanism=f"{cell.layout} / {cell.io_backend}",
        page_tokens=page,
        unit_tokens=page,
        pattern=pattern,
        seed=seed,
        runs=G.runs(ids),
        page_runs=G.spread(page_runs),
        pieces=n_pages * G.LAYERS * 2,
        **cell.notes,
    )
    for direction, fn, stream in (
        ("gpu_to_host", cell.store, cell.d2h),
        ("host_to_gpu", cell.load, cell.h2d),
    ):
        h, d = cell.prepare(direction, host_idx, dev_idx)
        src, dst = (d, h) if direction == "gpu_to_host" else (h, d)
        plan = copy_plan(
            host,
            cell.io_backend,
            direction,
            src.cpu().numpy(),
            dst.cpu().numpy(),
            cell.gates,
        )
        # One checked transfer, with the calls into SGLang counted.
        if direction == "gpu_to_host":
            want = cell.snapshot(dev_idx)
            cell.guard_host()
        else:
            cell.fill_host(host_tok)
            cell.scramble(dev_idx)
        sync()
        t0 = time.perf_counter()
        with entry_points() as calls:
            extra_gpu = peak_gpu(lambda: fn(h, d))
        checked = time.perf_counter() - t0
        if direction == "gpu_to_host":
            bad = cell.store_fault(host_tok, dev_idx, want)
        else:
            bad = cell.load_fault(dev_idx)

        first, wall, enqueue, event = timed(lambda: fn(h, d), stream, G.TRIALS)
        prep, call, total = timed_end_to_end(
            lambda: cell.prepare(direction, host_idx, dev_idx), fn, len(wall)
        )
        # Every trial wrote the same bytes; the state must still be right.
        if direction == "gpu_to_host":
            after = cell.store_fault(host_tok, dev_idx, want)
            del want
        else:
            after = cell.load_fault(dev_idx)
        if after:
            after = "after the timed trials: " + after
        index_bytes = sum(
            t.numel() * t.element_size() for t in (h, d) if t.device.type == "cpu"
        )
        G.emit(
            direction=direction,
            wall=wall,
            enqueue_s=enqueue,
            event_s=rounded(event) if event[0] is not None else None,
            # The checked transfer is the first of its kind in the
            # process for the first placement: it holds what a first
            # use costs, such as the load of a compiled kernel.
            checked_transfer_s=round(checked, 6),
            first_call_s=round(first, 6),
            trials=len(wall),
            trials_cut=len(wall) < G.TRIALS,
            wall_p50_s=round(G.pct(wall, 0.5), 6),
            wall_p95_s=round(G.pct(wall, 0.95), 6),
            enqueue_p50_s=round(G.pct(enqueue, 0.5), 6),
            prep_s=rounded(prep),
            prep_p50_s=round(G.pct(prep, 0.5), 6),
            e2e_call_s=rounded(call),
            e2e_s=rounded(total),
            e2e_p50_s=round(G.pct(total, 0.5), 6),
            e2e_median_gb_s=round(G.SEQ_BYTES / G.pct(total, 0.5) / 1e9, 2),
            entry_points=dict(calls),
            gpu_peak_extra_bytes=extra_gpu,
            host_index_bytes=index_bytes,
            host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            verified=bad is None and after is None,
            fault=bad or after,
            **plan,
            **common,
        )
    # Leave the GPU pool as it was for the next placement.
    cell.refill()


def profile_counts(events):
    """CUDA calls of the calling thread and GPU records, from profiler events."""
    from torch.autograd import DeviceType

    api = collections.Counter()
    api_us = collections.Counter()
    copies = collections.Counter()
    kernels = collections.Counter()
    ops_us = 0.0
    for e in events:
        name = e.name
        if getattr(e, "device_type", None) == DeviceType.CUDA:
            low = name.lower()
            if low.startswith("memcpy"):
                copies[name] += 1
            elif not low.startswith("memset"):
                kernels[name[:80]] += 1
        elif re.match(r"cu(da)?[A-Z]", name):
            api[name] += 1
            api_us[name] += e.cpu_time_total
        elif "sgl_kernel" in name or "transfer_kv" in name:
            ops_us += e.cpu_time_total
    batch = sum(n for name, n in api.items() if "MemcpyBatch" in name)
    single = sum(
        n for name, n in api.items() if "Memcpy" in name and "Batch" not in name
    )
    seen = None
    if batch:
        seen = "batched driver copy"
    elif single:
        seen = "driver copies one at a time"
    elif api or kernels:
        seen = "no driver copy call"
    return dict(
        cuda_calls=dict(api),
        cuda_call_us={k: round(v, 1) for k, v in api_us.items()},
        batch_copy_calls_seen=batch,
        single_copy_calls_seen=single,
        copy_submission_seen=seen,
        driver_copy_records=dict(copies),
        driver_copy_record_count=sum(copies.values()),
        kernel_records=dict(kernels.most_common(4)),
        kernel_record_count=sum(kernels.values()),
        sglang_op_cpu_us=round(ops_us, 1),
        profiler_saw_gpu=bool(copies or kernels),
    )


def profile_cell(cell):
    """One store and one load of a few pages under torch.profiler."""
    pages = int(os.environ.get("GATHER_PROFILE_PAGES", 64))
    if pages <= 0 or not ON_GPU:
        return
    from torch.profiler import ProfilerActivity, profile

    page, host = cell.page, cell.host
    pattern = "scattered" if "scattered" in G.PATTERNS else G.PATTERNS[-1]
    n_pages = G.SEQ_TOKENS // page
    pages = min(pages, n_pages)
    tokens = pages * page
    ids = G.page_ids(pattern, n_pages, G.POOL_TOKENS // page, seed=G.SEEDS[0])
    dev_idx = (
        torch.as_tensor(ids[:pages] + 1, device=DEVICE).unsqueeze(1) * page
        + torch.arange(page, device=DEVICE).unsqueeze(0)
    ).reshape(-1)
    host.clear()
    host_idx = host.alloc(G.SEQ_TOKENS)[:tokens]
    for direction, fn in (("gpu_to_host", cell.store), ("host_to_gpu", cell.load)):
        h, d = cell.prepare(direction, host_idx, dev_idx)
        src, dst = (d, h) if direction == "gpu_to_host" else (h, d)
        plan = copy_plan(
            host,
            cell.io_backend,
            direction,
            src.cpu().numpy(),
            dst.cpu().numpy(),
            cell.gates,
        )
        fn(h, d)
        sync()
        with entry_points() as calls:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                fn(h, d)
                sync()
        G.emit(
            nbytes=0,
            row="profile",
            engine="sglang",
            version=sglang.__version__,
            mechanism=f"{cell.layout} / {cell.io_backend}",
            page_tokens=page,
            pattern=pattern,
            seed=G.SEEDS[0],
            profile_direction=direction,
            profile_pages=pages,
            profile_tokens=tokens,
            entry_points=dict(calls),
            planned_copy_entries=plan.get("copy_entries"),
            planned_batch_calls=plan.get("batch_calls"),
            planned_kernel_calls=plan.get("kernel_calls"),
            planned_copy_form=plan.get("copy_form"),
            planned_fallback_reason=plan.get("fallback_reason"),
            stream=cell.notes["stream"],
            **profile_counts(prof.events()),
        )


def one(page, layout, io_backend):
    began = time.perf_counter()
    budget = float(os.environ.get("GATHER_CELL_BUDGET_S", 0))
    cell = Cell(page, layout, io_backend)
    # Adjacent pages once, then each seed with every other placement, so
    # a cell that the time limit ends has run every placement.
    plan = [(p, G.SEEDS[0]) for p in G.PATTERNS if p == "contiguous"]
    plan += [(p, seed) for seed in G.SEEDS for p in G.PATTERNS if p != "contiguous"]
    seen = set()
    for pattern, seed in plan:
        used = time.perf_counter() - began
        if budget and used > budget and pattern in seen:
            G.emit(
                nbytes=0,
                engine="sglang",
                mechanism=f"{layout} / {io_backend}",
                page_tokens=page,
                pattern=pattern,
                seed=seed,
                skipped=True,
                reason=f"the cell used {used:.0f} s, more than its time limit",
            )
            continue
        seen.add(pattern)
        run_placement(cell, pattern, seed)
    try:
        profile_cell(cell)
    except Exception as e:
        traceback.print_exc()
        G.fail(
            engine="sglang",
            row="profile",
            page_tokens=page,
            mechanism=f"{layout} / {io_backend}",
            error=repr(e),
        )
    del cell


def main():
    # One process per cell: a host pool registers its memory with the
    # GPU driver, and a failed cell would leave that registration behind.
    if len(sys.argv) == 5 and sys.argv[1] == "--cell":
        page, layout, io_backend = int(sys.argv[2]), sys.argv[3], sys.argv[4]
        try:
            one(page, layout, io_backend)
        except Exception as e:
            traceback.print_exc()
            G.fail(
                engine="sglang",
                page_tokens=page,
                mechanism=f"{layout} / {io_backend}",
                error=repr(e),
            )
        return
    name = torch.cuda.get_device_name(0) if ON_GPU else "cpu"
    print(
        f"# sglang {sglang.__version__} torch {torch.__version__} {name}",
        file=sys.stderr,
    )
    combos = COMBOS
    text = os.environ.get("GATHER_SGLANG_COMBOS")
    if text:
        combos = tuple(tuple(c.split("/")) for c in text.split(","))
        unknown = [c for c in combos if c not in COMBOS]
        if unknown:
            raise SystemExit(f"bench_sglang.py: unknown cell {unknown}")
    cells = []
    for page in G.cells([64, 1, 16, 128]):
        cells += [(page, layout, io_backend) for layout, io_backend in combos]
    for page, layout, io_backend in cells:
        subprocess.run(
            [sys.executable, __file__, "--cell", str(page), layout, io_backend],
            check=False,
        )


if __name__ == "__main__":
    main()
