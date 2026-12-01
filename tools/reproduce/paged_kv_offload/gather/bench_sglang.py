#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Copy step of SGLang HiCache (the Strata design), alone.

Builds SGLang's own device KV pool and host KV pool classes and calls
the two methods the cache controller calls: backup_from_device_all_layer
for GPU to host, and load_to_device_per_layer for every layer for host
to GPU. Token indices are prepared as the controller prepares them.

The sweep covers the page size (1 token is the SGLang default, 64 is
what its documentation recommends with a storage backend), the host
layout and the copy backend (the GPU kernel, or driver copies).

Each direction runs on its own GPU stream, as in SGLang's transfer
engine (L2TransferEngine: device_to_host_stream, host_to_device_stream).
The stream matters: the driver's batched copy call rejects the default
stream, and SGLang then falls back to one driver copy per page.
GATHER_SGLANG_DEFAULT_STREAM=1 runs on the default stream instead, to
show that fallback.
"""

import os
import subprocess
import sys
import traceback

import torch

import gcommon as G

import sglang
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import get_mha_host_pool_cls


def sync():
    torch.cuda.synchronize()


def move_indices(host, io_backend, host_idx, dev_idx):
    """Same preparation as HiCacheController.move_indices."""
    if io_backend == "kernel":
        return host_idx.to("cuda"), dev_idx
    if host.layout == "layer_first":
        dev_cpu = dev_idx.cpu()
        h, order = host_idx.sort()
        return h, dev_cpu.index_select(0, order)
    return host_idx, dev_idx.cpu()


def one(page, layout, io_backend):
    pool = MHATokenToKVPool(
        size=G.POOL_TOKENS,
        page_size=page,
        dtype=torch.bfloat16,
        head_num=G.HEADS,
        head_dim=G.HEAD_DIM,
        layer_num=G.LAYERS,
        device="cuda",
        enable_memory_saver=False,
        start_layer=0,
        end_layer=G.LAYERS - 1,
        enable_alt_stream=False,
    )
    info = pool.get_device_pool_infos()[0].buffer_info
    cls = get_mha_host_pool_cls(info)
    host = cls(
        info,
        2.0,
        0,
        page,
        layout,
        allocator_type="default",
        pool_label="kv",
        device_capacity_tokens=pool.size,
        start_layer=0,
        end_layer=G.LAYERS - 1,
        draft_buffer_infos=(),
        write_back_staging=pool.hicache_write_back_staging,
        host_token_capacity=2 * G.SEQ_TOKENS,
    )
    for buf in list(pool.k_buffer) + list(pool.v_buffer):
        buf.view(torch.int16).random_()

    n_pages = G.SEQ_TOKENS // page
    pool_pages = G.POOL_TOKENS // page
    own_stream = os.environ.get("GATHER_SGLANG_DEFAULT_STREAM") != "1"
    d2h = torch.cuda.Stream() if own_stream else torch.cuda.current_stream()
    h2d = torch.cuda.Stream() if own_stream else torch.cuda.current_stream()
    notes = dict(
        host_class=cls.__name__,
        can_use_jit=bool(getattr(host, "can_use_jit", False)),
        can_use_write_back_jit=bool(getattr(host, "can_use_write_back_jit", False)),
        stream="own" if own_stream else "default",
    )
    for pattern in G.PATTERNS:
        ids = G.page_ids(pattern, n_pages, pool_pages)
        # Page 0 of the device pool is the padding page; use pages from 1.
        dev_idx = (
            torch.as_tensor(ids + 1, device="cuda").unsqueeze(1) * page
            + torch.arange(page, device="cuda").unsqueeze(0)
        ).reshape(-1)
        host.clear()
        host_idx = host.alloc(G.SEQ_TOKENS)
        assert host_idx is not None and len(host_idx) == G.SEQ_TOKENS
        # Loads use the controller's move_indices. Writes do too, except
        # the page-first staged write-back, which keeps host indices on
        # the CPU (HiCacheController._move_write_operation).
        h_idx, d_idx = move_indices(host, io_backend, host_idx, dev_idx)
        staged = (
            io_backend == "kernel"
            and host.layout == "page_first"
            and bool(getattr(host, "can_use_write_back_jit", False))
        )
        hw_idx, dw_idx = (host_idx, dev_idx) if staged else (h_idx, d_idx)

        ref_k = [pool.k_buffer[layer][dev_idx].clone() for layer in range(G.LAYERS)]
        ref_v = [pool.v_buffer[layer][dev_idx].clone() for layer in range(G.LAYERS)]

        def store():
            with torch.cuda.stream(d2h):
                host.backup_from_device_all_layer(pool, hw_idx, dw_idx, io_backend)

        def load():
            with torch.cuda.stream(h2d):
                for layer in range(G.LAYERS):
                    host.load_to_device_per_layer(pool, h_idx, d_idx, layer, io_backend)

        common = dict(
            engine="sglang",
            version=sglang.__version__,
            mechanism=f"{layout} / {io_backend}",
            page_tokens=page,
            unit_tokens=page,
            pattern=pattern,
            runs=G.runs(ids),
            pieces=n_pages * G.LAYERS * 2,
            **notes,
        )
        sync()
        wall = G.timed(store, sync)
        G.emit(direction="gpu_to_host", wall=wall, verified=None, **common)

        # Round trip: clear the GPU pages, load them from host memory and
        # compare with the saved contents. This checks both directions.
        for layer in range(G.LAYERS):
            pool.k_buffer[layer][dev_idx] = 0
            pool.v_buffer[layer][dev_idx] = 0
        sync()
        wall = G.timed(load, sync)
        ok = all(
            bool(
                torch.equal(
                    pool.k_buffer[layer][dev_idx].view(torch.int16),
                    ref_k[layer].view(torch.int16),
                )
            )
            and bool(
                torch.equal(
                    pool.v_buffer[layer][dev_idx].view(torch.int16),
                    ref_v[layer].view(torch.int16),
                )
            )
            for layer in range(G.LAYERS)
        )
        G.emit(direction="host_to_gpu", wall=wall, verified=ok, **common)
        del ref_k, ref_v
    del host, pool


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
    print(
        f"# sglang {sglang.__version__} torch {torch.__version__} "
        f"{torch.cuda.get_device_name(0)}",
        file=sys.stderr,
    )
    cells = []
    for page in G.cells([64, 1, 16, 128]):
        cells.append((page, "page_first", "kernel"))
        cells.append((page, "layer_first", "kernel"))
        cells.append((page, "layer_first", "direct"))
        cells.append((page, "page_first_direct", "direct"))
    for page, layout, io_backend in cells:
        subprocess.run(
            [sys.executable, __file__, "--cell", str(page), layout, io_backend],
            check=False,
        )


if __name__ == "__main__":
    main()
