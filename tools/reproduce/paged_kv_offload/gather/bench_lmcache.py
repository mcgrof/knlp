#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Copy step of LMCache's block transfer kernel, alone.

Calls LMCache's own gather_paged_kv_to_cpu and scatter_cpu_to_paged_kv,
which launch its compiled multi_layer_block_kv_transfer kernel between
the engine's paged KV tensors and pinned host chunks. The KV tensors
have the layout LMCache detected for vLLM 0.33.0 in the serving runs:
one tensor per layer of shape (blocks, block tokens, heads, 2 x head
dimension).

LMCache 0.5.8 has a second path in its server, a batched driver copy
per chunk with no kernel, which it prefers when a per-layer block is
32 KiB or more. That path is not called here; the test only reports
whether this build and driver offer it. vLLM's test measures the same
driver call.
"""

import sys
import traceback

import torch

import gcommon as G

import lmcache
import lmcache.lmcache_native as lmcache_native
from lmcache import device_ops
from lmcache.v1.client.transfer_context.base import (
    gather_paged_kv_to_cpu,
    scatter_cpu_to_paged_kv,
)

# The layout LMCache detected for vLLM 0.33.0 in the serving runs. It is
# named here because a bare 4-D tensor is ambiguous between this layout
# and the one with heads before block tokens.
KV_FORMAT = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS


def sync():
    torch.cuda.synchronize()


def one(block_tokens, chunk_tokens):
    pool_blocks = G.POOL_TOKENS // block_tokens
    n_blocks = G.SEQ_TOKENS // block_tokens
    bpc = chunk_tokens // block_tokens
    n_chunks = G.SEQ_TOKENS // chunk_tokens
    kv = {}
    for layer in range(G.LAYERS):
        t = torch.empty(
            (pool_blocks, block_tokens, G.HEADS, 2 * G.HEAD_DIM),
            dtype=torch.bfloat16,
            device="cuda",
        )
        t.view(torch.int16).random_()
        kv[f"layer.{layer}"] = t
    layers = list(kv.values())

    out = None
    for pattern in G.PATTERNS:
        ids = G.page_ids(pattern, n_blocks, pool_blocks)
        idl = [int(x) for x in ids]
        idt = torch.as_tensor(ids, device="cuda")
        ref = [t[idt].clone() for t in layers]
        holder = {}

        def store():
            holder["chunks"] = gather_paged_kv_to_cpu(
                kv,
                idl,
                bpc,
                engine_kv_format=KV_FORMAT,
                out=holder.get("chunks"),
            )

        def load():
            scatter_cpu_to_paged_kv(
                kv, idl, holder["chunks"], bpc, engine_kv_format=KV_FORMAT
            )

        common = dict(
            engine="lmcache",
            version=lmcache.__version__ if hasattr(lmcache, "__version__") else "0.5.8",
            mechanism="block transfer kernel",
            page_tokens=block_tokens,
            unit_tokens=chunk_tokens,
            pattern=pattern,
            runs=G.runs(ids),
            pieces=n_blocks * G.LAYERS,
            piece_bytes=block_tokens * G.TOKEN_LAYER,
        )
        wall = G.timed(store, sync)
        chunks = holder["chunks"]
        G.emit(
            direction="gpu_to_host",
            wall=wall,
            verified=None,
            chunk_shape=list(chunks[0].shape),
            chunk_pinned=bool(chunks[0].is_pinned()),
            chunks=len(chunks),
            **common,
        )
        for t in layers:
            t[idt] = 0
        sync()
        wall = G.timed(load, sync)
        ok = all(
            bool(torch.equal(t[idt].view(torch.int16), r.view(torch.int16)))
            for t, r in zip(layers, ref)
        )
        G.emit(direction="host_to_gpu", wall=wall, verified=ok, **common)
        del ref, holder
    del kv, layers


def main():
    print(
        f"# lmcache torch {torch.__version__} {torch.cuda.get_device_name(0)}",
        file=sys.stderr,
    )
    has_direct = hasattr(device_ops, "execute_direct_copy_transfer")
    G.emit(
        nbytes=0,
        engine="lmcache",
        mechanism="capabilities",
        direct_copy_entry_point=has_direct,
        batch_memcpy_supported=bool(has_direct and device_ops.batch_memcpy_supported()),
    )
    for bt, ct in G.cells([(16, 256), (64, 256), (4, 256), (1, 256), (16, 64)]):
        try:
            one(bt, ct)
        except Exception as e:
            traceback.print_exc()
            G.fail(engine="lmcache", page_tokens=bt, unit_tokens=ct, error=repr(e))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
