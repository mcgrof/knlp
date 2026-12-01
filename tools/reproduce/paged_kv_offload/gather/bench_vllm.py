#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Copy step of vLLM's native KV offload, alone.

Uses vLLM's own SingleDirectionOffloadingHandler, the class its CPU
offload worker uses for each direction. The GPU side is one tensor per
layer of shape (blocks, page bytes), as the offload worker sees the
engine's KV cache. The host side is one pinned buffer cut into rows of
one offload unit, with a strided view per layer, as in the worker's
shared region. One transfer moves the whole sequence, as a restore
does.

The sweep covers the GPU block size (64 tokens is the default of vLLM
0.34.0, 16 was the default of 0.33.0) and the offload unit.
"""

import sys
import time
import traceback

import numpy as np
import torch

import gcommon as G

import vllm
from vllm import _custom_ops as ops
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, DevicePointers
from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler


class CpuSpec:
    """Host unit numbers of a transfer; the handler reads block_ids."""

    def __init__(self, ids):
        self.block_ids = np.asarray(ids, dtype=np.int32)


def sync():
    torch.cuda.synchronize()


def copy_fn_name(handler):
    fn = handler._swap_blocks_batch
    if fn is ops.swap_blocks_batch:
        return "driver batch copy"
    return "triton kernel"


def one(block_tokens, unit_tokens):
    page = block_tokens * G.TOKEN_LAYER
    bpc = unit_tokens // block_tokens
    pool_blocks = G.POOL_TOKENS // block_tokens
    n_blocks = G.SEQ_TOKENS // block_tokens
    n_units = G.SEQ_TOKENS // unit_tokens
    row = unit_tokens * G.TOKEN_BYTES

    gpu = [
        torch.empty((pool_blocks, page), dtype=torch.int8, device="cuda").random_()
        for _ in range(G.LAYERS)
    ]
    host = torch.zeros(n_units * row, dtype=torch.int8, pin_memory=True)
    storage = host.untyped_storage()
    cpu_tensors = [
        torch.tensor([], dtype=torch.int8).set_(
            storage, layer * bpc * page, (n_units, bpc * page), (row, 1)
        )
        for layer in range(G.LAYERS)
    ]
    refs = [
        [
            CanonicalKVCacheRef(tensor_idx=layer, page_size_bytes=page)
            for layer in range(G.LAYERS)
        ]
    ]

    def handler(gpu_to_cpu):
        return SingleDirectionOffloadingHandler(
            cpu_tensors=list(cpu_tensors),
            blocks_per_chunk=bpc,
            layer_refs_per_group=refs,
            gpu_to_cpu=gpu_to_cpu,
            canonical_layout=False,
            host_memory_is_pinned=True,
        )

    store_h = handler(True)
    load_h = handler(False)
    job = [0]

    for pattern in G.PATTERNS:
        ids = G.page_ids(pattern, n_blocks, pool_blocks)
        ptrs = np.concatenate(
            [
                np.uint64(t.data_ptr()) + ids.astype(np.uint64) * np.uint64(t.stride(0))
                for t in gpu
            ]
        )
        dp = DevicePointers(
            ptrs=ptrs,
            sizes=np.full(ptrs.shape, page, dtype=np.uint64),
            group_block_counts=(n_blocks,),
            group_data_ref_counts=(G.LAYERS,),
            block_indices=(0,),
        )
        spec = CpuSpec(np.arange(n_units))
        idt = torch.as_tensor(ids, device="cuda")

        def run(h):
            """One transfer.

            Returns the wall time, the engine's event time, and the time
            until the engine's call returned. The call only queues the
            copies, so the last value is CPU time of the calling thread.
            """
            sync()
            job[0] += 1
            t0 = time.perf_counter()
            assert h.transfer_async(job[0], dp, spec)
            t1 = time.perf_counter()
            h.wait({job[0]})
            wall = time.perf_counter() - t0
            res = h.get_finished()
            assert res and res[-1].success, res
            return wall, res[-1].transfer_time, t1 - t0

        def series(h):
            run(h)
            rows = [run(h) for _ in range(G.TRIALS)]
            return tuple([r[i] for r in rows] for i in range(3))

        common = dict(
            engine="vllm",
            version=vllm.__version__,
            page_tokens=block_tokens,
            unit_tokens=unit_tokens,
            pattern=pattern,
            runs=G.runs(ids),
            pieces=n_blocks * G.LAYERS,
            piece_bytes=page,
        )

        wall, ev, enq = series(store_h)
        ok = all(
            bool(
                torch.equal(
                    gpu[layer][idt].reshape(n_units, bpc * page).cpu(),
                    cpu_tensors[layer],
                )
            )
            for layer in range(G.LAYERS)
        )
        G.emit(
            mechanism=copy_fn_name(store_h),
            direction="gpu_to_host",
            wall=wall,
            engine_s=ev,
            enqueue_s=enq,
            verified=ok,
            **common,
        )

        for layer in range(G.LAYERS):
            gpu[layer][idt] = 0
        wall, ev, enq = series(load_h)
        ok = all(
            bool(
                torch.equal(
                    gpu[layer][idt].reshape(n_units, bpc * page).cpu(),
                    cpu_tensors[layer],
                )
            )
            for layer in range(G.LAYERS)
        )
        G.emit(
            mechanism=copy_fn_name(load_h),
            direction="host_to_gpu",
            wall=wall,
            engine_s=ev,
            enqueue_s=enq,
            verified=ok,
            **common,
        )

        # The same batch copy with a destination inside GPU memory: the
        # gather a path with no host memory tier would need.
        try:
            staging = torch.zeros(
                (G.LAYERS, n_blocks, page), dtype=torch.int8, device="cuda"
            )
            dst = np.concatenate(
                [
                    np.uint64(staging[layer].data_ptr())
                    + np.arange(n_blocks, dtype=np.uint64) * np.uint64(page)
                    for layer in range(G.LAYERS)
                ]
            )
            src_t = torch.from_numpy(ptrs.astype(np.int64))
            dst_t = torch.from_numpy(dst.astype(np.int64))
            size_t = torch.full((len(ptrs),), page, dtype=torch.int64)
            wall = G.timed(lambda: ops.swap_blocks_batch(src_t, dst_t, size_t), sync)
            ok = all(
                bool(torch.equal(gpu[layer][idt], staging[layer]))
                for layer in range(G.LAYERS)
            )
            G.emit(
                mechanism="driver batch copy",
                direction="gpu_to_gpu_gather",
                wall=wall,
                verified=ok,
                **common,
            )
            del staging
        except Exception as e:
            traceback.print_exc()
            G.fail(direction="gpu_to_gpu_gather", error=repr(e), **common)

    store_h.shutdown()
    load_h.shutdown()
    del gpu, host, cpu_tensors


def main():
    print(
        f"# vllm {vllm.__version__} torch {torch.__version__} "
        f"{torch.cuda.get_device_name(0)}",
        file=sys.stderr,
    )
    cells = G.cells(
        [
            (64, 64),
            (16, 16),
            (16, 64),
            (16, 256),
            (128, 128),
            (256, 256),
            (4, 64),
            (1, 64),
            (1, 1),
        ]
    )
    for bt, ut in cells:
        try:
            one(bt, ut)
        except Exception as e:
            traceback.print_exc()
            G.fail(engine="vllm", page_tokens=bt, unit_tokens=ut, error=repr(e))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
