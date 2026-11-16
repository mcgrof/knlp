# SPDX-License-Identifier: MIT
"""The prefix path on a tiny random Qwen3: continuing from a stored KV
cache equals the full pass; logical and physical positions split
correctly; RoPE round-trips; gradients reach the compactor; the
schedule warms up from its first update."""

import math

import pytest
import torch

transformers = pytest.importorskip("transformers")

from research.kv_compactor import choice as CH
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


def test_full_prefix_continuation_matches_one_pass():
    m = _model()
    ids = list(range(3, 40))
    with torch.no_grad():
        whole, _ = K.forward(m, None, ids)
        pre = K.full_prefix(m, ids[:25])
        part, _ = K.forward(m, pre, ids[25:])
    assert torch.allclose(whole[25:], part, atol=1e-4)
    eos = {1}
    assert K.greedy(m, None, ids, 6, eos) == K.greedy(m, pre, ids[25:], 6, eos)


def test_selected_rows_keep_logical_positions():
    m = _model()
    ids = list(range(3, 40))
    pre = K.full_prefix(m, ids[:25])
    sub = K.select(pre, torch.tensor([0, 22, 23, 24]))
    assert sub.rows == 4 and sub.start == 25
    assert sub.positions.tolist() == [0, 22, 23, 24]
    with torch.no_grad():
        logits, cache = K.forward(m, sub, ids[25:])
    assert torch.isfinite(logits).all()
    assert cache.get_seq_length() == 4 + len(ids[25:])


def test_rope_round_trip_at_offsets():
    still = K.still_module()
    x = torch.randn(2, 7, 16)
    pos = torch.arange(300, 307)
    back = still.apply_rope(still.apply_rope(x, pos, 1e6), pos, 1e6, inverse=True)
    assert (back - x).abs().max() < 1e-4


def test_compactor_shapes_gradients_and_reload(tmp_path):
    m = _model()
    ids = list(range(3, 40))
    src = K.full_prefix(m, ids[:30])
    comp = K.Compactor(m.config, slots=8)
    out = comp(src)
    assert out.rows == 8 and out.start == 30 and out.positions[0] == 0
    assert out.positions[1] == 1 and out.positions[-1] == 29
    # the sink row is copied exactly
    assert torch.equal(out.layers[0][0][:, :, :1], src.layers[0][0][:, :, :1])
    logits, _ = K.forward(m, out, ids[30:])
    logits.float().pow(2).mean().backward()
    grads = [p.grad for p in comp.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
    torch.save(comp.state_dict(), tmp_path / "c.pt")
    again = K.Compactor(m.config, slots=8)
    again.load_state_dict(torch.load(tmp_path / "c.pt"))
    with torch.no_grad():
        a, b = comp(src), again(src)
    assert all(torch.equal(x[0], y[0]) for x, y in zip(a.layers, b.layers))


def test_fixed_prefix_ignores_the_source_but_follows_its_length():
    m = _model()
    src = K.full_prefix(m, list(range(3, 33)))
    other = K.full_prefix(m, list(range(50, 70)))
    fixed = K.FixedPrefix(K.Compactor(m.config, slots=8)(src))
    a, b = fixed(src), fixed(other)
    assert all(torch.equal(x[0], y[0]) for x, y in zip(a.layers, b.layers))
    assert a.start == 30 and b.start == 20


def test_schedule_sets_each_update_rate_from_its_own_index():
    peak, n = 4e-5, 2000
    assert T.lr_at(0, n, peak) == pytest.approx(peak / 100)
    assert T.lr_at(99, n, peak) == pytest.approx(peak)
    assert T.lr_at(100, n, peak) == pytest.approx(peak)
    assert T.lr_at(1049, n, peak) == pytest.approx(
        peak * 0.5 * (1 + math.cos(math.pi * 949 / 1900))
    )
    assert T.lr_at(1999, n, peak) < peak * 1e-4


def test_band_closes_rows_by_layer():
    m = _model()
    ids = list(range(3, 40))
    pre = K.full_prefix(m, ids[:25])
    layers = len(pre.layers)
    kept = torch.tensor([0, 1, 22, 23, 24])

    def read(band):
        p = K.Prefix(pre.layers, pre.positions, pre.start, band=band)
        with torch.no_grad():
            return K.forward(m, p, ids[25:])[0]

    with torch.no_grad():
        whole = K.forward(m, pre, ids[25:])[0]
        stored = K.forward(m, K.select(pre, kept), ids[25:])[0]
    # a band that keeps every row is the plain prefix
    assert torch.equal(read(torch.ones(layers, 25, dtype=torch.bool)), whole)
    # rows closed in every layer read as rows that are not stored
    closed = torch.zeros(layers, 25, dtype=torch.bool)
    closed[:, kept] = True
    assert torch.allclose(read(closed), stored, atol=1e-4)
    # rows closed in one layer only are a third reading
    half = closed.clone()
    half[0] = True
    part = read(half)
    assert not torch.allclose(part, whole, atol=1e-4)
    assert not torch.allclose(part, stored, atol=1e-4)
    # the mask is gone after the pass
    with torch.no_grad():
        assert torch.equal(K.forward(m, pre, ids[25:])[0], whole)


def test_layers_can_hold_different_row_counts():
    m = _model()
    ids = list(range(3, 40))
    pre = K.full_prefix(m, ids[:25])
    kept = torch.tensor([0, 1, 22, 23, 24])
    closed = torch.zeros(len(pre.layers), 25, dtype=torch.bool)
    closed[:, kept] = True
    closed[0] = True
    with torch.no_grad():
        banded = K.Prefix(pre.layers, None, pre.start, band=closed)
        want = K.forward(m, banded, ids[25:])[0]
        said = K.greedy(m, banded, ids[25:], 6, set())
    # the same reading with the closed rows of each layer left out
    pairs = [(k[:, :, c], v[:, :, c]) for (k, v), c in zip(pre.layers, closed)]
    assert [k.shape[2] for k, _ in pairs] == [25, 5]
    band = [torch.ones(k.shape[2], dtype=torch.bool) for k, _ in pairs]
    short = K.Prefix(pairs, None, pre.start, band=band)
    assert short.rows == 25
    with torch.no_grad():
        assert torch.allclose(K.forward(m, short, ids[25:])[0], want, atol=1e-4)
        assert K.greedy(m, short, ids[25:], 6, set()) == said
    # the order of the layers does not matter: the short layer first
    pairs = [(k[:, :, c], v[:, :, c]) for (k, v), c in zip(pre.layers, closed.flip(0))]
    band = [torch.ones(k.shape[2], dtype=torch.bool) for k, _ in pairs]
    short = K.Prefix(pairs, None, pre.start, band=band)
    flipped = K.Prefix(pre.layers, None, pre.start, band=closed.flip(0))
    assert short.rows == 5
    with torch.no_grad():
        want = K.forward(m, flipped, ids[25:])[0]
        assert torch.allclose(K.forward(m, short, ids[25:])[0], want, atol=1e-4)
        said = K.greedy(m, flipped, ids[25:], 6, set())
        assert K.greedy(m, short, ids[25:], 6, set()) == said
    # a band whose width is not that of its layer is refused
    short.band[1] = torch.ones(7, dtype=torch.bool)
    with pytest.raises(AssertionError):
        K.forward(m, short, ids[25:])


def test_mask_closes_rows_by_head():
    m = _model()
    ids = list(range(3, 40))
    pre = K.full_prefix(m, ids[:25])
    layers = len(pre.layers)
    heads = pre.layers[0][0].shape[1]
    assert heads == 2 and m.config.num_attention_heads == 4
    index = torch.tensor([[0, 1, 5, 9, 24], [0, 1, 7, 8, 20]])
    index = index.expand(layers, -1, -1).clone()
    keep = torch.zeros(layers, heads, 25, dtype=torch.bool)
    keep.scatter_(2, index, True)
    mask = K.LayerMask(m)

    def read(k):
        mask.keep = k
        with torch.no_grad():
            out = K.forward(m, pre, ids[25:])[0]
        mask.keep = None
        return out

    with torch.no_grad():
        whole = K.forward(m, pre, ids[25:])[0]
        stored = K.forward(m, K.select_heads(pre, index), ids[25:])[0]
    # rows closed in a head read as rows that this head does not store
    assert torch.allclose(read(keep), stored, atol=1e-4)
    assert not torch.allclose(read(keep), whole, atol=1e-4)
    # the head matters: the same rows in the other heads read differently
    assert not torch.allclose(read(keep.flip(1)), stored, atol=1e-4)
    # equal rows in every head are the mask by layer
    same = torch.zeros(layers, 25, dtype=torch.bool)
    same[:, torch.tensor([0, 1, 22, 23, 24])] = True
    by_head = same[:, None].expand(-1, heads, -1).clone()
    assert torch.allclose(read(by_head), read(same), atol=1e-5)
    # an open mask by head is the plain prefix
    assert torch.equal(read(torch.ones(layers, heads, 25, dtype=torch.bool)), whole)
    mask.remove()


def test_view_keeps_note_rows_computed_after_the_record():
    m = _model()
    head, record, sep = [3, 4], list(range(10, 30)), [5, 6, 7]
    note, trail, ask = list(range(40, 49)), [8, 9], list(range(50, 60))
    plain = K.full_prefix(m, head + note + trail)
    # with no record and no separator the view is the plain text prefix
    same = CH.view_prefix(m, head, [], [], note, trail)
    assert same.start == plain.start
    assert torch.equal(same.positions, plain.positions)
    for (k, v), (pk, pv) in zip(same.layers, plain.layers):
        assert torch.equal(k, pk) and torch.equal(v, pv)
    view = CH.view_prefix(m, head, record, sep, note, trail)
    whole = K.full_prefix(m, head + record + sep + note + trail)
    at = len(head) + len(record) + len(sep)
    # the frame and note rows are kept at their own positions
    assert view.rows == plain.rows and view.start == whole.start
    assert view.positions.tolist() == [0, 1] + list(range(at, whole.start))
    for (k, v), (wk, wv) in zip(view.layers, whole.layers):
        assert torch.equal(k[:, :, 2:], wk[:, :, at:])
        assert torch.equal(v[:, :, 2:], wv[:, :, at:])
    # a note row holds what it read in the record: past the first
    # layer its value differs from the row of the note alone
    assert not torch.allclose(view.layers[1][1], plain.layers[1][1], atol=1e-4)
    with torch.no_grad():
        a = K.forward(m, view, ask)[0]
        b = K.forward(m, whole, ask)[0]
    assert torch.isfinite(a).all() and not torch.allclose(a, b, atol=1e-4)
