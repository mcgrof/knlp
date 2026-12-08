# SPDX-License-Identifier: MIT
"""Parity checks for a store that travels as 4 KiB blocks.

A block transport (an SSD pool, a remote NVMe target, a GPU-driven
fetch engine) moves bytes. It cannot change what an unchanged reader
answers from those bytes. So before any serving comparison the only
questions are mechanical, and they are answered here without a GPU:

1. Do the blocks come back as the file that was written? Every block
   is checked by hash, out of order and with repeated reads, and a
   short or wrong block is an error, never a silent pass.
2. Does the restored store decode to the same tensors as the resident
   one? Keys, values, the band, the row positions and the start are
   compared bit for bit.
3. What does the store cost in memory once decoded? The packed file
   is not what sits in GPU memory: the loader expands the cells to
   the reader's dtype and pads every head to the longest head.
4. Does the reader continue the same way from both? Greedy tokens
   must match and the logits must agree within a tolerance that a
   repeated resident run sets first.

``python -m research.kv_compactor.parity STORE`` runs 1 to 3 on a
saved store file and prints a JSON report; ``--model`` adds 4."""

import argparse
import hashlib
import json
import random
import struct
from pathlib import Path

import torch
from safetensors.torch import load as load_bytes

from . import headstore as H
from . import kvpath as K

BLOCK = 4096


def block_table(data: bytes, size: int = BLOCK) -> list[dict]:
    """One row per block: its index, byte offset, length and SHA-256.
    The last block may be short; the table covers the file exactly."""
    rows = []
    for i in range(0, max(len(data), 1), size):
        part = data[i : i + size]
        if not part:
            break
        rows.append(
            {
                "index": i // size,
                "offset": i,
                "length": len(part),
                "sha256": hashlib.sha256(part).hexdigest(),
            }
        )
    return rows


class BlockError(Exception):
    """A block that did not arrive as written: index and reason."""


class BlockFile:
    """A file served as fixed-size blocks, the way a block transport
    sees it. ``read(i)`` returns block ``i``; a wrong length or a
    hash that differs from the table is a ``BlockError``. The counts
    record every completed read, including repeats."""

    def __init__(self, path: Path, size: int = BLOCK):
        self.path = Path(path)
        self.size = size
        self.data = self.path.read_bytes()
        self.table = block_table(self.data, size)
        self.sha256 = hashlib.sha256(self.data).hexdigest()
        self.reads = 0
        self.bytes = 0

    def __len__(self):
        return len(self.table)

    def read(self, i: int) -> bytes:
        if not 0 <= i < len(self.table):
            raise BlockError(f"block {i}: no such block")
        row = self.table[i]
        with self.path.open("rb") as f:
            f.seek(row["offset"])
            part = f.read(row["length"])
        self.reads += 1
        self.bytes += len(part)
        if len(part) != row["length"]:
            raise BlockError(f"block {i}: short read {len(part)} of {row['length']}")
        if hashlib.sha256(part).hexdigest() != row["sha256"]:
            raise BlockError(f"block {i}: hash differs from the table")
        return part


def restore(source: BlockFile, order=None, repeats: int = 0, seed: int = 0) -> bytes:
    """The file reassembled from its blocks, fetched in ``order`` (a
    shuffle by default) with ``repeats`` extra reads of random blocks.
    The whole-file hash must match the hash taken at write time."""
    rng = random.Random(seed)
    if order is None:
        order = list(range(len(source)))
        rng.shuffle(order)
    if sorted(order) != list(range(len(source))):
        raise BlockError("the order does not name every block once")
    got = {}
    for i in order:
        got[i] = source.read(i)
    for _ in range(repeats):
        i = rng.randrange(len(source))
        if source.read(i) != got[i]:
            raise BlockError(f"block {i}: a repeated read differs")
    data = b"".join(got[i] for i in range(len(source)))
    if hashlib.sha256(data).hexdigest() != source.sha256:
        raise BlockError("the reassembled file differs from the written file")
    return data


def header(data: bytes) -> dict:
    """The safetensors header of ``data`` with its metadata."""
    (n,) = struct.unpack("<Q", data[:8])
    return json.loads(data[8 : 8 + n].decode("utf-8"))


def load(data: bytes):
    """Tensors and metadata of a store held as bytes."""
    meta = header(data).get("__metadata__") or {}
    return load_bytes(data), meta


def differences(a: K.Prefix, b: K.Prefix) -> list[str]:
    """What differs between two prefixes, bit for bit; empty when
    they are the same."""
    out = []
    if a.start != b.start:
        out.append(f"start {a.start} != {b.start}")
    if len(a.layers) != len(b.layers):
        out.append(f"layers {len(a.layers)} != {len(b.layers)}")
        return out
    for i, ((ka, va), (kb, vb)) in enumerate(zip(a.layers, b.layers)):
        for name, x, y in (("key", ka, kb), ("value", va, vb)):
            if x.shape != y.shape or x.dtype != y.dtype:
                out.append(f"layer {i} {name}: shape or dtype")
            elif not torch.equal(x.cpu(), y.cpu()):
                out.append(f"layer {i} {name}: values")
    ba, bb = a.band, b.band
    if (ba is None) != (bb is None):
        out.append("band: one side has none")
    elif ba is not None:
        la = list(ba) if isinstance(ba, list) else [ba]
        lb = list(bb) if isinstance(bb, list) else [bb]
        if len(la) != len(lb) or any(
            x.shape != y.shape or not torch.equal(x.cpu(), y.cpu())
            for x, y in zip(la, lb)
        ):
            out.append("band: values")
    ra, rb = a.row_pos, b.row_pos
    if (ra is None) != (rb is None):
        out.append("row positions: one side has none")
    elif ra is not None:
        for i, (x, y) in enumerate(zip(ra, rb)):
            if (x is None) != (y is None) or (
                x is not None and not torch.equal(x.cpu(), y.cpu())
            ):
                out.append(f"layer {i} row positions")
    return out


def accounting(data: bytes, t: dict, prefix: K.Prefix) -> dict:
    """Bytes of the store at rest and once decoded. ``decoded`` counts
    every key and value element the reader holds, padding rows
    included; it is the figure that belongs beside a GPU-memory
    claim. ``packed`` is the file."""
    decoded = sum(
        k.numel() * k.element_size() + v.numel() * v.element_size()
        for k, v in prefix.layers
    )
    rows = sum(k.shape[2] for k, _ in prefix.layers)
    kept = sum(
        int(x.sum())
        for x in (prefix.band if isinstance(prefix.band, list) else [prefix.band])
    )
    return {
        "packed": len(data),
        "cells": H.cell_bytes(t),
        "decoded": decoded,
        "decoded_dtype": str(prefix.layers[0][0].dtype),
        "rows_held": rows,
        "cells_read": kept,
        "expansion": decoded / len(data),
    }


@torch.no_grad()
def continuation(model, resident: K.Prefix, restored: K.Prefix, ids, max_new=8):
    """Greedy continuations and logits from both prefixes. The
    tolerance is the largest logit difference between two resident
    runs; the restored run must stay within it."""
    a, _ = K.forward(model, resident, ids)
    b, _ = K.forward(model, resident, ids)
    null = float((a - b).abs().max())
    c, _ = K.forward(model, restored, ids)
    diff = float((a - c).abs().max())
    said = K.greedy(model, resident, ids, max_new, set())
    back = K.greedy(model, restored, ids, max_new, set())
    return {
        "null_logit_diff": null,
        "logit_diff": diff,
        "within_null": diff <= null,
        "tokens_resident": said,
        "tokens_restored": back,
        "tokens_equal": said == back,
    }


def check(path: Path, coder=None, dtype=torch.bfloat16, repeats=16, seed=0):
    """Blocks, decode and accounting for one store file."""
    source = BlockFile(path)
    data = restore(source, repeats=repeats, seed=seed)
    t, meta = load(data)
    coder = coder or meta.get("coder")
    here, _ = H.load(path)
    resident = H.to_prefix(here, coder, "cpu", dtype, layer_rows=True)
    restored = H.to_prefix(t, coder, "cpu", dtype, layer_rows=True)
    diff = differences(resident, restored)
    return {
        "file": str(path),
        "coder": coder,
        "blocks": len(source),
        "reads": source.reads,
        "bytes_read": source.bytes,
        "sha256": source.sha256,
        "decode_differences": diff,
        "accounting": accounting(data, t, restored),
    }, (resident, restored)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("--coder", help="store coder; default: the file's metadata")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--repeats", type=int, default=16, help="extra block reads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", help="reader for the continuation check")
    ap.add_argument("--ids", help="comma-separated continuation token ids")
    ap.add_argument("--max-new", type=int, default=8)
    args = ap.parse_args(argv)
    dtype = getattr(torch, args.dtype)
    report, (resident, restored) = check(
        args.store, args.coder, dtype, args.repeats, args.seed
    )
    if args.model:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).eval()
        ids = [int(x) for x in (args.ids or "1").split(",")]
        report["continuation"] = continuation(
            model, resident, restored, ids, args.max_new
        )
    print(json.dumps(report, indent=1))
    return 0 if not report["decode_differences"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
