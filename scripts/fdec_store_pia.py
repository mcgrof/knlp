#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prefix integrity screen of a selected KV store, on the positions it keeps.

``fdec_store_cells.py cut`` writes, for each record, a store with a manifest
and a positions file: which positions each layer and head keeps.  This script
gives those positions to the prefix integrity harness
(``routing/prefix_integrity``) and prints its verdict.  It needs no model, no
GPU and no torch.

The harness works on blocks of tokens.  A store keeps different positions in
each head, so one token can be kept in some heads only.  To state that
exactly, the unit here is a cell: one layer and head of one token.  A block of
16 tokens holds 16 x layers x heads cells.  A block is intact when it has all
its cells, missing when it has none, and partial otherwise.  A block cache
that reuses whole blocks can reuse intact blocks only.

Give several builds of one store: builds from the same inputs, and a build
that saw other questions.  The harness reads them in turn for every request,
so builds that differ show up as an artifact that is not deterministic.

    python3 scripts/fdec_store_pia.py --patient patient_05 \\
        --builds stores/a stores/b stores/other-questions --out pia/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

TOKENS = 16  # tokens in one cache block


def load_positions(path, want):
    """[layers, heads, rows] bool mask of a positions file, checked against
    the digest in the manifest.  Reads the safetensors layout directly."""
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8 : 8 + n])
    data = raw[8 + n :]

    def tensor(name, dtype):
        a, b = head[name]["data_offsets"]
        return np.frombuffer(data[a:b], dtype=dtype)

    shape = tuple(int(x) for x in tensor("shape", "<i8"))
    bits = tensor("bits", np.uint8)
    h = hashlib.sha256(str(shape).encode())
    h.update(bits.tobytes())
    assert h.hexdigest() == want["sha256"], f"{path}: positions changed"
    flat = np.unpackbits(bits)[: shape[0] * shape[1] * shape[2]]
    return flat.astype(bool).reshape(shape)


class StoreAdapter:
    """The builds of one store as the artifact of one prefix.  Every call
    returns the next build, so the harness sees every build for every request."""

    name = "fdec_selected_store"
    mode = "selector"
    policy = "prefix_cache"
    # the store is found by its source prefix and its manifest, never by a query
    cache_key_fields = ("prefix_hash", "manifest_sha256")
    # different rows in each head, coded keys and values: its own reader
    has_custom_restore_path = True
    shape_preserved = False
    query_dependent = False
    per_head = True
    granularity = "cell"

    def __init__(self, masks):
        self.masks = masks
        self.calls = 0
        self.made = {}

    def manifest(self, request, num_blocks, budget_k, block_size):
        from routing.prefix_integrity.datatypes import BlockManifest

        k = self.calls % len(self.masks)
        self.calls += 1
        if k not in self.made:
            keep = self.masks[k]
            layers, heads, rows = keep.shape
            assert block_size == TOKENS * layers * heads, block_size
            # cells in token order, so that a block of tokens is one run
            cells = keep.transpose(2, 0, 1).reshape(-1)
            kept = np.flatnonzero(cells).tolist()
            # the last block can end after the record: those cells do not exist
            kept += range(cells.size, num_blocks * block_size)
            self.made[k] = BlockManifest.from_token_mask(num_blocks, block_size, kept)
        return self.made[k]

    def select_blocks(self, request, num_blocks, budget_k):
        return self.manifest(request, num_blocks, budget_k, 1).selected


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--builds", nargs="+", required=True, help="store directories")
    ap.add_argument("--patient", required=True)
    ap.add_argument("--requests", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from routing.prefix_integrity.harness import run_validate

    masks, manifests = [], []
    for d in args.builds:
        index = json.loads(Path(d, "index.json").read_text())
        m = index["fdec"]["manifest"][args.patient]
        f = next(iter(index["stores"][args.patient]["files"].values()))
        path = Path(d, f["file"]).with_name(m["positions"]["file"])
        masks.append(load_positions(path, m["positions"]))
        manifests.append(m)
    first = manifests[0]
    for m in manifests[1:]:
        assert m["source_sha256"] == first["source_sha256"], "builds of other prefixes"
        assert m["reader"] == first["reader"], "builds by other readers"
    layers, heads, rows = masks[0].shape
    out = Path(args.out)
    fixture = out / "prefix"
    fixture.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": first["reader"]["model"],
        "model_revision": first["reader"]["revision"],
        "dtype": first["transform"]["coder"],
        "unit": "cell: one layer and head of one token",
        "budget_tokens": rows * layers * heads,
        "n_layers": layers,
        "n_heads": heads,
        "prefix_token_ids_sha256": first["source_sha256"],
        "block_size": TOKENS * layers * heads,
        "fixture_kind": "positions of a selected store",
    }
    (fixture / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    requests = [{"id": f"q{i}", "query": f"request {i}"} for i in range(args.requests)]
    res = run_validate(
        cartridge=str(fixture),
        adapter_spec="fdec_selected_store",
        queries=requests,
        budget_k=0,
        block_size=meta["block_size"],
        repeats=len(masks),
        adapter=StoreAdapter(masks),
    )
    keep = masks[0]
    template = first["positions"]["template_rows"]
    body = keep[:, :, template:] if template else keep
    whole = keep.all(axis=(0, 1))
    some = keep.any(axis=(0, 1))
    store = {
        "builds": [str(b) for b in args.builds],
        "builds_with_equal_positions": bool(all((m == keep).all() for m in masks)),
        "builds_with_equal_payload": len({m["payload_sha256"] for m in manifests}) == 1,
        "rows": rows,
        "layers": layers,
        "heads": heads,
        "template_rows": template,
        "share_of_cells_kept": float(keep.mean()),
        "share_of_record_cells_kept": float(body.mean()),
        "tokens_kept_in_every_head": int(whole.sum()),
        "tokens_kept_in_some_head": int(some.sum()),
        "reader": first["reader"],
        "transform": first["transform"],
        "query": first["query"],
    }
    res = json.loads(json.dumps(res, default=str))
    # the result of the harness lists the kept cells of every request: tens of
    # megabytes for one record.  The positions files hold them already.
    for key in ("per_query_manifests", "per_query_selected", "block_survival"):
        res.pop(key, None)
    (out / "result.json").write_text(
        json.dumps({"store": store, "harness": res}, indent=1)
    )
    print(f"{args.patient}: {rows} rows, {layers} layers, {heads} heads")
    print(
        f"builds {len(masks)}: equal positions {store['builds_with_equal_positions']}, "
        f"equal payload {store['builds_with_equal_payload']}"
    )
    print(
        f"cells kept {100 * store['share_of_cells_kept']:.1f}% "
        f"({100 * store['share_of_record_cells_kept']:.1f}% of the record's cells); "
        f"tokens kept in every head {store['tokens_kept_in_every_head']}, "
        f"in some head {store['tokens_kept_in_some_head']} of {rows}"
    )
    for key in ("status", "classification", "danger_score"):
        print(f"{key}: {res.get(key)}")
    for key in ("violations", "warnings", "recommendations"):
        for line in res.get(key) or []:
            print(f"  {key[:-1]}: {line}")
    for key, val in sorted((res.get("metrics") or res).items()):
        if isinstance(val, (int, float)) and key not in ("danger_score",):
            print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
