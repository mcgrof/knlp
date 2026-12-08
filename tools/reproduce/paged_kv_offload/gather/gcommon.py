#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Shared parts of the paged-KV copy tests.

Each test moves the KV cache of one sequence between a GPU pool whose
pages are scattered and host memory, with one engine's own copy code,
and reports the rate. No model runs and no drive is used, so the result
is the cost of the copy step alone.

Geometry is Qwen3-4B in BF16: 36 layers, 8 KV heads, head dimension 128.
That is 2,048 bytes of K and 2,048 bytes of V per token per layer, and
147,456 bytes per token over all layers.

GATHER_HEADS and GATHER_LAYERS change the geometry. One KV head stands
for one GPU of an 8-way tensor-parallel deployment, where each GPU
holds one of the 8 KV heads and every piece is 8 times smaller.
GATHER_CELLS replaces a test's list of page sizes.

GATHER_SEED sets the seed that chooses the scattered pages. Each output
line carries it. GATHER_SEEDS is a list of seeds for a test that repeats
its scattered cells, and GATHER_PATTERNS names the page patterns of a
run: contiguous, scattered and clustered. The default is the first two.
GATHER_CLUSTER_PAGES sets the run length of the clustered pattern.
"""

import json
import math
import os
import statistics
import time

import numpy as np

LAYERS = int(os.environ.get("GATHER_LAYERS", 36))
HEADS = int(os.environ.get("GATHER_HEADS", 8))
HEAD_DIM = 128
ITEM = 2
K_ROW = HEADS * HEAD_DIM * ITEM
TOKEN_LAYER = 2 * K_ROW
TOKEN_BYTES = LAYERS * TOKEN_LAYER
SEQ_TOKENS = int(os.environ.get("GATHER_SEQ_TOKENS", 10240))
POOL_TOKENS = int(os.environ.get("GATHER_POOL_TOKENS", 4 * SEQ_TOKENS))
TRIALS = int(os.environ.get("GATHER_TRIALS", 5))
PATTERNS = tuple(os.environ.get("GATHER_PATTERNS", "contiguous,scattered").split(","))
SEED = int(os.environ.get("GATHER_SEED", 20261124))
SEEDS = [int(x) for x in os.environ.get("GATHER_SEEDS", str(SEED)).split(",")]
CLUSTER_PAGES = int(os.environ.get("GATHER_CLUSTER_PAGES", 8))
SEQ_BYTES = SEQ_TOKENS * TOKEN_BYTES


def page_ids(pattern, n_pages, pool_pages, seed=None):
    """GPU page numbers of the sequence, in sequence order.

    contiguous: the pages lie next to each other, as on a fresh server.
    scattered: the pages are a random sample of the pool in random
    order, as after other sequences have come and gone. The sample
    follows from the seed, GATHER_SEED when none is given.
    clustered: runs of GATHER_CLUSTER_PAGES adjacent pages. The runs
    lie at random places of the pool, in random order, and never next
    to each other, so no two runs join. The last run can be shorter.
    """
    if seed is None:
        seed = SEED
    if pattern == "contiguous":
        return np.arange(n_pages, dtype=np.int64)
    if pattern == "clustered":
        run = CLUSTER_PAGES
        n_runs = -(-n_pages // run)
        # One free page after each place keeps two runs apart.
        places = pool_pages // (run + 1)
        if run < 1 or places < n_runs:
            raise ValueError("the pool is too small for the clustered pattern")
        rng = np.random.default_rng(seed)
        starts = rng.permutation(places)[:n_runs].astype(np.int64) * (run + 1)
        ids = starts[:, None] + np.arange(run, dtype=np.int64)[None, :]
        return ids.reshape(-1)[:n_pages]
    if pattern == "scattered":
        rng = np.random.default_rng(seed)
        return rng.permutation(pool_pages)[:n_pages].astype(np.int64)
    raise ValueError(pattern)


def runs(ids):
    """Number of maximal runs of adjacent page numbers."""
    ids = np.asarray(ids)
    if len(ids) == 0:
        return 0
    return int(1 + np.count_nonzero(np.diff(ids) != 1))


def run_lengths(ids):
    """Lengths of the maximal runs of adjacent page numbers, in order."""
    ids = np.asarray(ids)
    if len(ids) == 0:
        return np.zeros(0, dtype=np.int64)
    cuts = np.flatnonzero(np.diff(ids) != 1) + 1
    edges = np.concatenate(([0], cuts, [len(ids)]))
    return np.diff(edges)


def spread(counts):
    """Smallest, median, 95th percentile and largest of weighted values.

    counts maps a value to the number of times it occurs. The quantiles
    are nearest-rank values, so each one is a value that occurs.
    """
    total = sum(counts.values())
    if not total:
        return None
    ordered = sorted(counts.items())

    def rank(q):
        need = max(1, math.ceil(q * total))
        seen = 0
        for value, n in ordered:
            seen += n
            if seen >= need:
                return value
        return ordered[-1][0]

    return {
        "min": ordered[0][0],
        "p50": rank(0.5),
        "p95": rank(0.95),
        "max": ordered[-1][0],
    }


def histogram(counts):
    """Counts by size class: the smallest power of two that holds a size."""
    out = {}
    for value, n in counts.items():
        top = 1 << max(0, int(value) - 1).bit_length()
        out[top] = out.get(top, 0) + n
    return {str(k): out[k] for k in sorted(out)}


class Times(list):
    """Wall time of each trial; .enqueue is the time until the call returned."""

    enqueue = None


def timed(fn, sync, trials=TRIALS, warmup=1):
    """Wall time of fn followed by sync, after a warm-up call.

    The result also carries, as .enqueue, the time until fn returned.
    When an engine only queues its copies, that is the time the calling
    CPU thread spent to queue them. The rest is the wait for the GPU.
    """
    for _ in range(warmup):
        fn()
        sync()
    out = Times()
    out.enqueue = []
    for _ in range(trials):
        sync()
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        sync()
        out.append(time.perf_counter() - t0)
        out.enqueue.append(t1 - t0)
    return out


def pct(values, q):
    """Nearest-rank quantile q of the samples; no value is interpolated."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def cells(default, var="GATHER_CELLS"):
    """Page sizes of a test: GATHER_CELLS="64:64,16:16" or "64,1,16"."""
    text = os.environ.get(var)
    if not text:
        return default
    out = []
    for item in text.split(","):
        parts = tuple(int(x) for x in item.split(":"))
        out.append(parts if len(parts) > 1 else parts[0])
    return out


def emit(nbytes=SEQ_BYTES, wall=None, engine_s=None, enqueue_s=None, **kw):
    rec = dict(kw)
    rec["bytes"] = nbytes
    rec["heads"] = HEADS
    rec["layers"] = LAYERS
    rec["seq_tokens"] = SEQ_TOKENS
    rec.setdefault("seed", SEED)
    if wall:
        rec["wall_s"] = [round(x, 5) for x in wall]
        rec["wall_median_gb_s"] = round(nbytes / statistics.median(wall) / 1e9, 2)
        rec["wall_best_gb_s"] = round(nbytes / min(wall) / 1e9, 2)
    if engine_s:
        rec["engine_s"] = [round(x, 5) for x in engine_s]
        rec["engine_median_gb_s"] = round(nbytes / statistics.median(engine_s) / 1e9, 2)
    if enqueue_s is None:
        enqueue_s = getattr(wall, "enqueue", None)
    if enqueue_s:
        rec["enqueue_s"] = [round(x, 6) for x in enqueue_s]
    print(json.dumps(rec), flush=True)


def fail(**kw):
    kw["failed"] = True
    print(json.dumps(kw), flush=True)
