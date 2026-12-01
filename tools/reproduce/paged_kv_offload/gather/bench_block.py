#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reference copies made with plain driver calls through PyTorch.

Three references for the engine tests:

link: one contiguous buffer of the whole sequence copied between pinned
host memory and the GPU. This is what the PCIe link carries.

block: one driver copy per contiguous GPU block that holds all layers,
which is how MAX's tier connector moves a block. This is not MAX's
code; it issues the same kind of driver call from PyTorch.

gpu_gather: scattered pages gathered into one contiguous buffer inside
GPU memory with index_select, and scattered back. This is the cost of a
staging buffer in GPU memory, the step a path with no host memory tier
needs in place of the host copy.
"""

import os
import sys
import traceback

import torch

import gcommon as G


def sync():
    torch.cuda.synchronize()


def link():
    n = G.SEQ_BYTES
    host = torch.empty(n, dtype=torch.int8, pin_memory=True).random_()
    dev = torch.empty(n, dtype=torch.int8, device="cuda")
    wall = G.timed(lambda: dev.copy_(host, non_blocking=True), sync)
    ok = bool(torch.equal(dev.cpu(), host))
    G.emit(
        engine="reference",
        mechanism="link",
        direction="host_to_gpu",
        page_tokens=G.SEQ_TOKENS,
        pattern="contiguous",
        pieces=1,
        wall=wall,
        verified=ok,
    )
    dev.random_()
    wall = G.timed(lambda: host.copy_(dev, non_blocking=True), sync)
    ok = bool(torch.equal(dev.cpu(), host))
    G.emit(
        engine="reference",
        mechanism="link",
        direction="gpu_to_host",
        page_tokens=G.SEQ_TOKENS,
        pattern="contiguous",
        pieces=1,
        wall=wall,
        verified=ok,
    )


def block(block_tokens):
    """One copy per block; a block holds all layers and is contiguous."""
    bb = block_tokens * G.TOKEN_BYTES
    pool_blocks = G.POOL_TOKENS // block_tokens
    n = G.SEQ_TOKENS // block_tokens
    dev = torch.empty((pool_blocks, bb), dtype=torch.int8, device="cuda").random_()
    host = torch.empty((n, bb), dtype=torch.int8, pin_memory=True)
    stream = torch.cuda.Stream()
    for pattern in G.PATTERNS:
        ids = G.page_ids(pattern, n, pool_blocks)
        idl = [int(x) for x in ids]

        def store():
            with torch.cuda.stream(stream):
                for row, bid in enumerate(idl):
                    host[row].copy_(dev[bid], non_blocking=True)

        def load():
            with torch.cuda.stream(stream):
                for row, bid in enumerate(idl):
                    dev[bid].copy_(host[row], non_blocking=True)

        wall = G.timed(store, sync)
        idt = torch.as_tensor(ids, device="cuda")
        ref = dev[idt].cpu()
        ok = bool(torch.equal(ref, host))
        G.emit(
            engine="reference",
            mechanism="block",
            direction="gpu_to_host",
            page_tokens=block_tokens,
            unit_tokens=block_tokens,
            pattern=pattern,
            runs=G.runs(ids),
            pieces=n,
            wall=wall,
            verified=ok,
        )
        dev[idt] = 0
        wall = G.timed(load, sync)
        ok = bool(torch.equal(dev[idt].cpu(), host))
        G.emit(
            engine="reference",
            mechanism="block",
            direction="host_to_gpu",
            page_tokens=block_tokens,
            unit_tokens=block_tokens,
            pattern=pattern,
            runs=G.runs(ids),
            pieces=n,
            wall=wall,
            verified=ok,
        )
    del dev, host


def gpu_gather(page_tokens):
    """Gather scattered per-layer pages into contiguous GPU staging."""
    page = page_tokens * G.TOKEN_LAYER
    pool_pages = G.POOL_TOKENS // page_tokens
    n = G.SEQ_TOKENS // page_tokens
    pool = [
        torch.empty((pool_pages, page), dtype=torch.int8, device="cuda").random_()
        for _ in range(G.LAYERS)
    ]
    staging = torch.empty((G.LAYERS, n, page), dtype=torch.int8, device="cuda")
    for pattern in G.PATTERNS:
        ids = G.page_ids(pattern, n, pool_pages)
        idt = torch.as_tensor(ids, device="cuda")

        def gather():
            for layer in range(G.LAYERS):
                torch.index_select(pool[layer], 0, idt, out=staging[layer])

        def scatter():
            for layer in range(G.LAYERS):
                pool[layer].index_copy_(0, idt, staging[layer])

        wall = G.timed(gather, sync)
        ok = all(
            bool(torch.equal(pool[layer][idt], staging[layer]))
            for layer in (0, G.LAYERS // 2, G.LAYERS - 1)
        )
        G.emit(
            engine="reference",
            mechanism="gpu_gather",
            direction="gpu_to_gpu_gather",
            page_tokens=page_tokens,
            pattern=pattern,
            runs=G.runs(ids),
            pieces=n * G.LAYERS,
            wall=wall,
            verified=ok,
        )
        wall = G.timed(scatter, sync)
        G.emit(
            engine="reference",
            mechanism="gpu_gather",
            direction="gpu_to_gpu_scatter",
            page_tokens=page_tokens,
            pattern=pattern,
            runs=G.runs(ids),
            pieces=n * G.LAYERS,
            wall=wall,
            verified=ok,
        )
    del pool, staging


def main():
    print(
        f"# torch {torch.__version__} {torch.cuda.get_device_name(0)}",
        file=sys.stderr,
    )
    steps = [("link", link, ())]
    blocks = [
        int(x) for x in os.environ.get("GATHER_BLOCKS", "16,64,128,256,1024").split(",")
    ]
    steps += [("block", block, (t,)) for t in blocks]
    steps += [("gpu_gather", gpu_gather, (t,)) for t in G.cells([1, 16, 64, 128])]
    for name, fn, args in steps:
        try:
            fn(*args)
        except Exception as e:
            traceback.print_exc()
            G.fail(engine="reference", mechanism=name, args=list(args), error=repr(e))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
