# SPDX-License-Identifier: MIT
"""KV prefixes for a frozen Hugging Face reader.

A prefix is one (key, value) pair per layer, each [1, heads, rows, dim],
plus the logical position at which the reader continues. Keys are
stored rotated at their own logical positions; a compact prefix has
fewer physical rows than its logical length, so continuation tokens use
logical positions for RoPE and physical cache positions for the mask.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import torch

_STILL = (
    Path(__file__).resolve().parents[1]
    / "still_compactor"
    / "scripts"
    / "still_compactor.py"
)


def still_module():
    """The reviewed Still compactor layer and RoPE helpers."""
    spec = importlib.util.spec_from_file_location("still_compactor", _STILL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Prefix:
    layers: list[tuple[torch.Tensor, torch.Tensor]]
    positions: torch.Tensor  # logical position of every physical row
    start: int  # logical position of the first continuation token

    @property
    def rows(self) -> int:
        return int(self.layers[0][0].shape[2])


def rope_theta(config) -> float:
    return still_module().rope_theta(config)


@torch.no_grad()
def full_prefix(model, ids: list[int]) -> Prefix:
    """Exact KV of ``ids`` at positions 0..n-1."""
    from transformers import DynamicCache

    cache = DynamicCache()
    x = torch.tensor([ids], device=model.device)
    model(
        input_ids=x,
        past_key_values=cache,
        position_ids=torch.arange(len(ids), device=model.device)[None],
        use_cache=True,
    )
    layers = [_layer(cache, i) for i in range(model.config.num_hidden_layers)]
    return Prefix(layers, torch.arange(len(ids)), len(ids))


def _layer(cache, i):
    if hasattr(cache, "layers"):
        return cache.layers[i].keys, cache.layers[i].values
    return cache.key_cache[i], cache.value_cache[i]


def select(prefix: Prefix, rows: torch.Tensor) -> Prefix:
    """Exact rows of a prefix (for sink-plus-recent), same continuation."""
    idx = rows.to(prefix.layers[0][0].device)
    return Prefix(
        [(k[:, :, idx], v[:, :, idx]) for k, v in prefix.layers],
        prefix.positions[rows.cpu()],
        prefix.start,
    )


def to_cache(prefix: Prefix):
    from transformers import DynamicCache

    cache = DynamicCache()
    for i, (k, v) in enumerate(prefix.layers):
        cache.update(k, v, i)
    return cache


def forward(model, prefix: Prefix | None, ids: list[int]):
    """Logits for ``ids`` continuing ``prefix`` (None: from position 0)."""
    from transformers import DynamicCache

    x = torch.tensor([ids], device=model.device)
    if prefix is None:
        cache, phys, start = DynamicCache(), 0, 0
    else:
        cache, phys, start = to_cache(prefix), prefix.rows, prefix.start
    n = len(ids)
    out = model(
        input_ids=x,
        past_key_values=cache,
        position_ids=torch.arange(start, start + n, device=model.device)[None],
        cache_position=torch.arange(phys, phys + n, device=model.device),
        use_cache=True,
    )
    return out.logits[0], cache


@torch.no_grad()
def greedy(model, prefix: Prefix | None, ids: list[int], max_new: int, eos: set[int]):
    from transformers import DynamicCache

    if prefix is None:
        cache, phys, pos = DynamicCache(), 0, 0
    else:
        cache, phys, pos = to_cache(prefix), prefix.rows, prefix.start
    x = torch.tensor([ids], device=model.device)
    out = []
    for _ in range(max_new):
        n = x.shape[1]
        logits = model(
            input_ids=x,
            past_key_values=cache,
            position_ids=torch.arange(pos, pos + n, device=model.device)[None],
            cache_position=torch.arange(phys, phys + n, device=model.device),
            use_cache=True,
        ).logits[0, -1]
        pos += n
        phys += n
        t = int(logits.argmax())
        if t in eos:
            break
        out.append(t)
        x = torch.tensor([[t]], device=model.device)
    return out


class Compactor(torch.nn.Module):
    """One Still layer per reader layer. Keeps the first source row (the
    attention sink) exactly and writes ``slots - 1`` learned rows whose
    logical positions spread over the rest of the source.

    ``init_version`` names the Still initializer: "v1" reproduces the
    November 2026 screen, whose second cross-attention branch cannot
    learn; "v2" keeps that branch's value path open."""

    def __init__(self, config, slots: int = 64, init_version: str = "v1"):
        super().__init__()
        still = still_module()
        self._still = still
        self.theta = still.rope_theta(config)
        heads = config.num_key_value_heads
        dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.layers = torch.nn.ModuleList(
            still.STILLCompactorLayer(
                heads,
                dim,
                t=slots - 1,
                base_theta=self.theta,
                init_version=init_version,
            )
            for _ in range(config.num_hidden_layers)
        )
        self.slots = slots
        self.init_version = init_version

    def forward(self, source: Prefix) -> Prefix:
        n = source.rows
        pos = torch.arange(1, n, device=source.layers[0][0].device)
        out = []
        out_pos = None
        for layer, (k, v) in zip(self.layers, source.layers):
            dtype = next(layer.parameters()).dtype
            k_src = self._still.apply_rope(
                k[0, :, 1:].to(dtype), pos, self.theta, inverse=True
            )
            ck, cv, out_pos = layer(k_src, v[0, :, 1:].to(dtype), pos)
            ck = torch.cat([k[0, :, :1].to(dtype), ck], 1).to(k.dtype)[None]
            cv = torch.cat([v[0, :, :1].to(dtype), cv], 1).to(v.dtype)[None]
            out.append((ck, cv))
        positions = torch.cat([torch.zeros(1, dtype=torch.long), out_pos.cpu()])
        return Prefix(out, positions, source.start)


class FixedPrefix(torch.nn.Module):
    """A learned prefix shared by every record (the source-independent
    control). Rows keep the given logical positions; the continuation
    start follows each record's own length."""

    def __init__(self, init: Prefix):
        super().__init__()
        self.keys = torch.nn.ParameterList(
            torch.nn.Parameter(k.detach().float().clone()) for k, _ in init.layers
        )
        self.values = torch.nn.ParameterList(
            torch.nn.Parameter(v.detach().float().clone()) for _, v in init.layers
        )
        self.register_buffer("positions", init.positions.clone())

    def forward(self, source: Prefix) -> Prefix:
        dtype = source.layers[0][0].dtype
        return Prefix(
            [(k.to(dtype), v.to(dtype)) for k, v in zip(self.keys, self.values)],
            self.positions,
            source.start,
        )
