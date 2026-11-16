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
from contextlib import contextmanager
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
    # logical position of every physical row; None when the rows differ
    # by layer and head, and ``index`` holds them instead
    positions: torch.Tensor | None
    start: int  # logical position of the first continuation token
    # [layers, heads, rows] logical positions, one row set per layer
    # and key-value head
    index: torch.Tensor | None = None
    # [layers, rows] bool: the rows that each layer reads; None: all.
    # A layer never reads a row that its band closes, so that row
    # needs no storage in that layer.
    # [layers, heads, rows] bool closes a row in chosen key-value
    # heads of a layer.
    # A list with one [rows] or [heads, rows] bool tensor for each
    # layer: the layers hold different numbers of rows.
    band: torch.Tensor | list[torch.Tensor] | None = None

    @property
    def rows(self) -> int:
        """The rows of the first layer. The reader counts its cached
        rows there, also when the layers hold different numbers."""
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


def recent_rows(n: int, slots: int = 64) -> torch.Tensor:
    """Row 0 (the sink) and the last ``slots - 1`` rows of ``n``."""
    assert n >= slots, (n, slots)
    return torch.cat(
        [torch.zeros(1, dtype=torch.long), torch.arange(n - (slots - 1), n)]
    )


def uniform_rows(n: int, slots: int = 64) -> torch.Tensor:
    """Row 0 and ``slots - 1`` evenly spaced rows of ``n``.

    Non-sink row j of m = slots - 1 is 1 + floor(j (n - 2) / (m - 1) + 1/2),
    so the first is row 1 and the last is row n - 1. The rule reads only
    the source length."""
    m = slots - 1
    assert n >= slots and m >= 2, (n, slots)
    rows = [0] + [1 + (2 * j * (n - 2) + (m - 1)) // (2 * (m - 1)) for j in range(m)]
    assert len(set(rows)) == slots and rows == sorted(rows), rows
    assert rows[0] == 0 and rows[-1] == n - 1, rows
    return torch.tensor(rows, dtype=torch.long)


def select(prefix: Prefix, rows: torch.Tensor) -> Prefix:
    """Exact rows of a prefix at their own logical positions, same
    continuation start."""
    idx = rows.to(prefix.layers[0][0].device)
    return Prefix(
        [(k[:, :, idx], v[:, :, idx]) for k, v in prefix.layers],
        prefix.positions[rows.cpu()],
        prefix.start,
    )


def select_heads(prefix: Prefix, index: torch.Tensor) -> Prefix:
    """Exact rows of a prefix, a different set for every layer and
    key-value head: ``index[layer, head]`` lists the kept rows in
    increasing order. Keys stay rotated at their own positions and the
    continuation start is unchanged, so the reader needs no position
    for a stored row."""
    layers, heads = len(prefix.layers), prefix.layers[0][0].shape[1]
    assert index.dim() == 3 and tuple(index.shape[:2]) == (layers, heads), index.shape
    assert int(index.min()) >= 0 and int(index.max()) < prefix.rows
    assert bool((index[..., 1:] > index[..., :-1]).all()), "rows not increasing"
    out = []
    for (k, v), rows in zip(prefix.layers, index):
        g = rows.to(k.device)[None, :, :, None].expand(-1, -1, -1, k.shape[-1])
        out.append((k.gather(2, g), v.gather(2, g)))
    return Prefix(out, None, prefix.start, index.cpu())


class LayerMask:
    """Hides prefix rows from the attention of chosen layers.

    ``keep`` is a [layers, prefix rows] boolean tensor, or None for
    no change. Every decoder layer gets its own copy of the attention
    mask with the hidden rows of that layer closed. ``keep`` can also
    be [layers, key-value heads, prefix rows]: a row is then closed in
    chosen heads of a layer, for every query head that reads that
    key-value head. ``keep`` can also be a list with one such tensor
    for each layer, when the layers hold different numbers of prefix
    rows; every layer then gets a causal mask of its own width, because
    the mask of the reader has the width of the first layer. ``extra``
    is the number of cached rows that follow the prefix."""

    def __init__(self, model):
        self.keep, self.extra = None, 0
        self.heads = model.config.num_attention_heads
        self.handles = [
            layer.register_forward_pre_hook(self._hook(i), with_kwargs=True)
            for i, layer in enumerate(model.model.layers)
        ]

    def _hook(self, i):
        def fn(module, args, kwargs):
            if self.keep is None:
                return None
            hidden = args[0] if args else kwargs["hidden_states"]
            col = self.keep[i]
            t, p = hidden.shape[1], col.shape[-1]
            old = p + self.extra
            mask = kwargs.get("attention_mask")
            if mask is None or not torch.is_tensor(self.keep):
                low = torch.finfo(hidden.dtype).min
                mask = torch.zeros(1, 1, t, old + t, dtype=hidden.dtype)
                later = torch.ones(t, t, dtype=torch.bool).triu(1)
                mask[..., old:].masked_fill_(later, low)
                mask = mask.to(hidden.device)
            assert mask.shape[-2:] == (t, old + t), (tuple(mask.shape), t, old)
            col = col.to(mask.device)
            if col.dim() == 2:
                group = self.heads // col.shape[0]
                col = col.repeat_interleave(group, 0)[None, :, None, :]
                mask = mask.expand(-1, self.heads, -1, -1)
            mask = mask.clone()
            if mask.dtype == torch.bool:
                mask[..., :p] &= col
            else:
                low = torch.finfo(mask.dtype).min
                mask[..., :p] = mask[..., :p].masked_fill(~col, low)
            kwargs["attention_mask"] = mask
            return args, kwargs

        return fn

    def remove(self):
        for h in self.handles:
            h.remove()


@contextmanager
def banded(model, prefix: Prefix | None, extra: int = 0):
    """Runs the reader with the band of ``prefix`` in force. ``extra``
    is the number of cached rows that follow the prefix."""
    band = None if prefix is None else prefix.band
    if band is None:
        yield
        return
    assert len(band) == len(prefix.layers), len(band)
    if torch.is_tensor(band):
        assert band.shape[-1] == prefix.rows and band.dim() in (2, 3), band.shape
    else:
        for col, (k, _) in zip(band, prefix.layers):
            assert col.shape[-1] == k.shape[2] and col.dim() in (1, 2), col.shape
    mask = getattr(model, "_row_band", None)
    if mask is None:
        mask = model._row_band = LayerMask(model)
    mask.keep, mask.extra = band, extra
    try:
        yield
    finally:
        mask.keep, mask.extra = None, 0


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
    with banded(model, prefix):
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
        with banded(model, prefix, phys - prefix.rows if prefix else 0):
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

    def forward(self, source: Prefix, final_norm: bool = True) -> Prefix:
        """``final_norm=False`` skips the last normalization in every
        layer and changes nothing else (a scale diagnostic)."""
        n = source.rows
        pos = torch.arange(1, n, device=source.layers[0][0].device)
        out = []
        out_pos = None
        for layer, (k, v) in zip(self.layers, source.layers):
            dtype = next(layer.parameters()).dtype
            k_src = self._still.apply_rope(
                k[0, :, 1:].to(dtype), pos, self.theta, inverse=True
            )
            ck, cv, out_pos = layer(
                k_src, v[0, :, 1:].to(dtype), pos, final_norm=final_norm
            )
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


class ExactRows(torch.nn.Module):
    """The sink and exact source rows chosen from the source length
    alone: keys and values are copied unchanged in every layer and keep
    their logical positions."""

    def __init__(self, rule, slots: int = 64):
        super().__init__()
        self.rule, self.slots = rule, slots

    def forward(self, source: Prefix) -> Prefix:
        return select(source, self.rule(source.rows, self.slots))


class WithoutFinalNorm(torch.nn.Module):
    """A compactor read without its last normalization; the weights are
    the wrapped compactor's own."""

    def __init__(self, compactor: Compactor):
        super().__init__()
        self.compactor = compactor

    def forward(self, source: Prefix) -> Prefix:
        return self.compactor(source, final_norm=False)


BUILTIN = ("recent", "uniform", "untrained_v2", "untrained_v2_nonorm")


def builtin_arms(config, slots: int, device, names) -> dict:
    """Arms that need no checkpoint. The two untrained arms share one
    module, so they differ only in the last normalization."""
    unknown = set(names) - set(BUILTIN)
    if unknown:
        raise ValueError(f"unknown built-in arms: {sorted(unknown)}")
    arms, compactor = {}, None
    for name in names:
        if name == "recent":
            arms[name] = ExactRows(recent_rows, slots)
        elif name == "uniform":
            arms[name] = ExactRows(uniform_rows, slots)
        else:
            if compactor is None:
                compactor = Compactor(config, slots, "v2").to(device, torch.float32)
                compactor.eval()
            arms[name] = (
                compactor if name == "untrained_v2" else WithoutFinalNorm(compactor)
            )
    return arms
