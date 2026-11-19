# SPDX-License-Identifier: GPL-2.0
"""Data model for Prefix Integrity Analysis (PIA).

PIA treats a Cartridge (a fixed precomputed KV cache with stable block
boundaries) as a deterministic stand-in for a prefix-cached / offloaded KV
object. A candidate KV-cache compression, pruning, routing, quantization, or
offload algorithm is run against that cartridge, and the harness asks one
question: after the algorithm touches it, is the logical prefix still the same
reloadable, reusable, position-compatible cache object?

That is a cache-contract question, not an accuracy question. These dataclasses
are the vocabulary the rest of the harness speaks in. None of them import torch
so the manifest/metrics/invariant path runs on CPU with no heavy deps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from typing import Optional


class BlockStatus(str, Enum):
    """Integrity of one logical prefix block after the algorithm ran.

    A block is INTACT only if it can be reloaded into its original position
    with its original shape/layout. PARTIAL means some-but-not-all of its
    tokens survived: semantically maybe usable by a custom kernel, but NOT
    reusable by ordinary block-hash prefix caching without new metadata. This
    is the distinction many papers quietly launder into a benchmark win.
    """

    INTACT = "intact"
    PARTIAL = "partial"
    MISSING = "missing"


class Mode(str, Enum):
    """How the candidate algorithm relates to the prefix."""

    SELECTOR = "selector"  # chooses which blocks survive / are loaded
    CODEC = "codec"  # transforms KV tensors, every logical block stays present
    SELECTOR_CODEC = "selector+codec"  # both


class Status(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class Classification(str, Enum):
    """Plain-language verdict on where the algorithm is safe to deploy."""

    SAFE_FOR_PREFIX_OFFLOAD = "SAFE_FOR_PREFIX_OFFLOAD"
    SAFE_ONLY_WITH_EXTENDED_CACHE_KEY = "SAFE_ONLY_WITH_EXTENDED_CACHE_KEY"
    SAFE_ONLY_WITH_CUSTOM_CONNECTOR = "SAFE_ONLY_WITH_CUSTOM_CONNECTOR"
    ROUTING_ONLY_NOT_PREFIX_CACHE_SAFE = "ROUTING_ONLY_NOT_PREFIX_CACHE_SAFE"
    DANGEROUS_FOR_PREFIX_SHARING = "DANGEROUS_FOR_PREFIX_SHARING"


@dataclass
class PrefixIdentity:
    """Everything that defines *which* logical prefix object we are protecting.

    Two requests that agree on these fields must agree on the prefix KV object.
    rope_config_hash matters because re-phasing K vectors silently changes the
    object even when the bytes "look" compatible.
    """

    model_id: str
    cartridge_id: str
    prefix_hash: str
    block_size: int
    num_blocks: int
    dtype: str
    kv_shape: tuple
    model_revision: Optional[str] = None
    tokenizer_id: Optional[str] = None
    rope_config_hash: Optional[str] = None


@dataclass
class BlockManifest:
    """Per-block survival of one logical prefix after the algorithm ran.

    status[b] is the integrity of block b. selected is the ordered list of
    block ids the algorithm chose to keep / load (used for storage geometry:
    contiguous read ranges, bytes moved). For a pure codec every block is
    selected and INTACT or, if the transform is in-place lossy, still INTACT
    (shape preserved) — codec damage shows up in semantic drift, not here.
    """

    num_blocks: int
    status: list  # list[BlockStatus], length == num_blocks
    selected: list  # list[int], block ids kept/loaded (subset of range)
    block_size: int = 1
    # Exact original token positions, when supplied by a token selector. A block
    # status alone cannot distinguish two different cuts of one partial block.
    retained_positions: Optional[list] = None

    def __post_init__(self):
        _dimension(self.num_blocks, "num_blocks", minimum=0)
        _dimension(self.block_size, "block_size", minimum=1)
        if len(self.status) != self.num_blocks:
            raise ValueError(
                f"status length {len(self.status)} != num_blocks {self.num_blocks}"
            )
        self.status = [BlockStatus(st) for st in self.status]
        self.selected = _indices(self.selected, self.num_blocks, "selected blocks")
        if len(set(self.selected)) != len(self.selected):
            raise ValueError("selected blocks must be unique")
        expected = {b for b, st in enumerate(self.status) if st != BlockStatus.MISSING}
        if set(self.selected) != expected:
            raise ValueError("selected blocks do not match non-missing block statuses")
        if self.retained_positions is not None:
            positions = _indices(
                self.retained_positions,
                self.num_blocks * self.block_size,
                "retained token positions",
            )
            if len(set(positions)) != len(positions):
                raise ValueError("retained token positions must be unique")
            self.retained_positions = sorted(positions)
            counts = [0] * self.num_blocks
            for token in positions:
                counts[token // self.block_size] += 1
            expected_status = [
                (
                    BlockStatus.MISSING
                    if count == 0
                    else (
                        BlockStatus.INTACT
                        if count == self.block_size
                        else BlockStatus.PARTIAL
                    )
                )
                for count in counts
            ]
            if self.status != expected_status:
                raise ValueError("retained token positions do not match block statuses")

    def count(self, st: BlockStatus) -> int:
        return sum(1 for s in self.status if s == st)

    @classmethod
    def from_selected(cls, num_blocks: int, selected, block_size: int = 1):
        """Selector that keeps a set of whole blocks: kept=INTACT, rest=MISSING."""
        _dimension(num_blocks, "num_blocks", minimum=0)
        _dimension(block_size, "block_size", minimum=1)
        sel = sorted(set(_indices(selected, num_blocks, "selected blocks")))
        selected_set = set(sel)
        status = [
            BlockStatus.INTACT if b in selected_set else BlockStatus.MISSING
            for b in range(num_blocks)
        ]
        return cls(
            num_blocks=num_blocks, status=status, selected=sel, block_size=block_size
        )

    @classmethod
    def from_token_mask(cls, num_blocks: int, block_size: int, kept_tokens):
        """Collapse a token-level keep mask to block-level integrity.

        block intact  = all tokens in block retained
        block partial = some but not all retained
        block missing = none retained
        """
        _dimension(num_blocks, "num_blocks", minimum=0)
        _dimension(block_size, "block_size", minimum=1)
        kept = set(
            _indices(kept_tokens, num_blocks * block_size, "retained token positions")
        )
        status = []
        selected = []
        for b in range(num_blocks):
            lo, hi = b * block_size, (b + 1) * block_size
            present = sum(1 for t in range(lo, hi) if t in kept)
            if present == block_size:
                status.append(BlockStatus.INTACT)
                selected.append(b)
            elif present == 0:
                status.append(BlockStatus.MISSING)
            else:
                status.append(BlockStatus.PARTIAL)
                selected.append(b)  # partial block still incurs a read
        return cls(
            num_blocks=num_blocks,
            status=status,
            selected=selected,
            block_size=block_size,
            retained_positions=sorted(kept),
        )


def _dimension(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _indices(values, limit, name):
    result = list(values)
    if any(
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 <= value < limit
        for value in result
    ):
        raise ValueError(f"{name} must contain integer indices in [0, {limit})")
    return [int(value) for value in result]


@dataclass
class CandidateArtifact:
    """A concrete thing the algorithm produced for one prefix: a manifest, a
    transformed cartridge, a prior, or some combination. artifact_digest is the
    content hash used for determinism/cache-key checks. cache_key_fields is the
    set of variables the algorithm claims its artifact depends on — the harness
    checks that claim against observed instability.
    """

    algorithm_id: str
    config_hash: str
    mode: str  # one of Mode values
    artifact_digest: str
    prior_path: Optional[str] = None
    cartridge_path: Optional[str] = None
    manifest_path: Optional[str] = None
    cache_key_fields: dict = field(default_factory=dict)


@dataclass
class PrefixIntegrityResult:
    status: str  # Status value
    classification: str  # Classification value
    danger_score: float
    metrics: dict = field(default_factory=dict)
    violations: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    recommendations: list = field(default_factory=list)
