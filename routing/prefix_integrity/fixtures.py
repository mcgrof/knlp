# SPDX-License-Identifier: GPL-2.0
"""Generate a small metadata-only fixture for the CPU contract service."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


def create_synthetic_fixture(
    root: str | Path, fixture_id: str = "smoke", *, replay=False
) -> dict:
    """Create a new fixture; never overwrite an existing fixture or payload.

    There are no model tensors here. Token IDs identify a synthetic prefix;
    they are not inputs captured from an inference run.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", fixture_id):
        raise ValueError(
            "fixture_id must be a simple identifier of at most 64 characters"
        )
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / fixture_id
    target.mkdir()  # Exclusive creation also rejects existing symlinks.
    tokens = list(range(512 if replay else 64))
    token_bytes = json.dumps(tokens, separators=(",", ":")).encode()
    meta = {
        "model": "synthetic-geometry-v1",
        "model_revision": "fixture-v1",
        "dtype": "float32",
        "budget_tokens": len(tokens),
        "n_layers": 20 if replay else 1,
        "n_heads": 1,
        "head_dim": 4,
        "prefix_token_ids_sha256": hashlib.sha256(token_bytes).hexdigest(),
        "fixture_kind": "synthetic_metadata_only",
        "block_size": 16 if replay else 4,
    }
    (target / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (target / "queries.jsonl").write_text(
        "".join(
            json.dumps({"id": f"q{i}", "query": f"synthetic question {i}"}) + "\n"
            for i in range(16)
        )
    )
    return {
        "fixture_id": fixture_id,
        "kind": "synthetic_metadata_only",
        "tokens": 64,
        "block_size": 16 if replay else 4,
        "queries": 16,
        "tensor_payload_present": False,
    }
