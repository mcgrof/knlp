# SPDX-License-Identifier: MIT
"""Exact-row arms and the compactor read without its last
normalization, on a tiny random Qwen3: the row rules pick what they
say, copies are exact in every layer, positions and the continuation
start survive, and the two untrained arms share weights and differ
only by the last normalization."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from research.kv_compactor import kvpath as K
from research.kv_compactor import train as T


def _model():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        rope_theta=10000.0,
    )
    m = transformers.Qwen3ForCausalLM(cfg).eval()
    m.requires_grad_(False)
    return m


@pytest.mark.parametrize("n", [64, 65, 100, 371, 2000])
def test_row_rules(n):
    rows = K.uniform_rows(n).tolist()
    assert rows == [0] + [1 + int(j * (n - 2) / 62 + 0.5) for j in range(63)]
    assert len(set(rows)) == 64 and rows == sorted(rows)
    assert rows[:2] == [0, 1] and rows[-1] == n - 1
    recent = K.recent_rows(n).tolist()
    assert recent == [0] + list(range(n - 63, n)) and len(set(recent)) == 64


def test_row_rules_refuse_a_short_source():
    with pytest.raises(AssertionError):
        K.uniform_rows(63)
    with pytest.raises(AssertionError):
        K.recent_rows(63)


@pytest.mark.parametrize("name", ["recent", "uniform"])
def test_exact_rows_copy_every_layer(name):
    m = _model()
    ids = list(range(3, 50))
    src = K.full_prefix(m, ids[:40])
    arm = K.builtin_arms(m.config, 8, "cpu", [name])[name]
    out = arm(src)
    rule = K.recent_rows if name == "recent" else K.uniform_rows
    rows = rule(40, 8)
    assert out.rows == 8 and out.start == 40
    assert out.positions.tolist() == rows.tolist() and rows[0] == 0
    for (k, v), (sk, sv) in zip(out.layers, src.layers):
        assert k.dtype == sk.dtype and v.dtype == sv.dtype
        assert torch.equal(k, sk[:, :, rows]) and torch.equal(v, sv[:, :, rows])
        assert torch.equal(k[:, :, 0], sk[:, :, 0])
        assert torch.equal(v[:, :, 0], sv[:, :, 0])
    with torch.no_grad():
        logits, cache = K.forward(m, out, ids[40:])
    assert torch.isfinite(logits).all()
    assert cache.get_seq_length() == 8 + len(ids[40:])


def test_uniform_rows_of_the_whole_source_match_the_full_prefix():
    m = _model()
    ids = list(range(3, 50))
    src = K.full_prefix(m, ids[:40])
    every = K.ExactRows(K.uniform_rows, 40)(src)
    assert every.positions.tolist() == list(range(40))
    with torch.no_grad():
        a, _ = K.forward(m, src, ids[40:])
        b, _ = K.forward(m, every, ids[40:])
    assert torch.equal(a, b)


def test_untrained_arms_share_weights_and_differ_by_the_last_norm():
    m = _model()
    src = K.full_prefix(m, list(range(3, 43)))
    arms = K.builtin_arms(m.config, 8, "cpu", K.BUILTIN)
    comp, bare = arms["untrained_v2"], arms["untrained_v2_nonorm"]
    assert bare.compactor is comp and not comp.training
    with torch.no_grad():
        a, b = comp(src), bare(src)
        c = comp(src, final_norm=False)
    assert a.positions.tolist() == b.positions.tolist() and a.start == b.start
    for (ak, av), (bk, bv), (ck, cv), (sk, sv) in zip(
        a.layers, b.layers, c.layers, src.layers
    ):
        assert torch.equal(bk, ck) and torch.equal(bv, cv)
        assert not torch.equal(ak[:, :, 1:], bk[:, :, 1:])
        for k, v in ((ak, av), (bk, bv)):
            assert torch.equal(k[:, :, 0], sk[:, :, 0])
            assert torch.equal(v[:, :, 0], sv[:, :, 0])
    with pytest.raises(ValueError):
        K.builtin_arms(m.config, 8, "cpu", ["recent", "other"])


@pytest.mark.parametrize("trained", [False, True])
def test_only_the_last_normalization_is_skipped(trained):
    still = K.still_module()
    torch.manual_seed(3)
    layer = still.STILLCompactorLayer(2, 8, t=4, init_version="v2")
    if trained:
        with torch.no_grad():
            for p in layer.parameters():
                p.add_(0.05 * torch.randn_like(p))
    seen = []
    layer.W_key.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
    g = torch.Generator().manual_seed(1)
    k, v = torch.randn(2, 12, 8, generator=g), torch.randn(2, 12, 8, generator=g)
    with torch.no_grad():
        normed = layer(k, v, torch.arange(12))
        bare = layer(k, v, torch.arange(12), final_norm=False)
    assert torch.equal(seen[0], still.rmsnorm(seen[1]))
    assert not torch.equal(seen[0], seen[1])
    assert torch.equal(normed[2], bare[2])


def test_untrained_v2_does_not_depend_on_the_seed():
    m = _model()
    src = K.full_prefix(m, list(range(3, 43)))
    outs = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        with torch.no_grad():
            outs.append(K.Compactor(m.config, 8, "v2")(src))
    for (ak, av), (bk, bv) in zip(outs[0].layers, outs[1].layers):
        assert torch.equal(ak, bk) and torch.equal(av, bv)


def test_condition_flags(monkeypatch):
    m = _model()
    monkeypatch.setattr(T, "system_block", lambda tok, record: record)
    rec, other = list(range(3, 43)), list(range(50, 85))
    comp = K.Compactor(m.config, 8, "v2").eval()
    arms = {"slots": 8, "v2": comp}

    def same(a, b):
        return a.positions.tolist() == b.positions.tolist() and all(
            torch.equal(x, y) for p, q in zip(a.layers, b.layers) for x, y in zip(p, q)
        )

    src, osrc = K.full_prefix(m, rec), K.full_prefix(m, other)
    with torch.no_grad():
        want = {
            "v2": (comp(src), rec),
            "v2@nonorm": (comp(src, final_norm=False), rec),
            "v2@wrong": (comp(osrc), other),
            "v2@wrong+nonorm": (comp(osrc, final_norm=False), other),
            "sink_uniform": (K.select(src, K.uniform_rows(40, 8)), rec),
            "sink_recent": (K.select(src, K.recent_rows(40, 8)), rec),
        }
    for cond, (prefix, text) in want.items():
        got, shown = T.condition_prefix(cond, m, None, arms, rec, other)
        assert same(got, prefix) and shown == text, cond
    assert not same(want["v2"][0], want["v2@nonorm"][0])
    with pytest.raises(ValueError):
        T.condition_prefix("v2@other", m, None, arms, rec, other)
