# SPDX-License-Identifier: MIT
"""A saved prefix with another row count in every head: it reads as
the masked record does, the coders keep their error bounds, and the
file holds the cells that the mask keeps and no more."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from research.kv_compactor import headstore as H
from research.kv_compactor import kvpath as K


def _model():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        rope_theta=10000.0,
    )
    m = transformers.Qwen3ForCausalLM(cfg).eval()
    m.requires_grad_(False)
    return m


def _ragged(layers, heads, n, protected):
    """Another row set and count in every head; the last layer keeps
    the template rows only."""
    g = torch.Generator().manual_seed(3)
    keep = torch.rand(layers, heads, n, generator=g) < 0.4
    keep[1, 0] = torch.rand(n, generator=g) < 0.9
    keep[-1] = False
    keep[:, :, protected] = True
    return keep


def test_pack4_round_trip():
    q = torch.randint(-7, 8, (11, 16), dtype=torch.int8)
    p = H.pack4(q)
    assert p.shape == (11, 8) and p.dtype == torch.uint8
    assert torch.equal(H.unpack4(p), q)


@pytest.mark.parametrize("bits,bound", [(8, 1 / 254), (4, 1 / 14)])
def test_coder_error_is_half_a_step_of_the_channel_scale(bits, bound):
    torch.manual_seed(1)
    counts = torch.tensor([5, 0, 9])
    x = torch.randn(14, 16) * torch.tensor([1.0] * 8 + [30.0] * 8)
    stored, scale = H.encode(x, counts, bits)
    assert stored.numel() * stored.element_size() == 14 * 16 * bits // 8
    back = H.decode(stored, scale, counts, bits, torch.float32)
    each = scale.repeat_interleave(counts, dim=0)
    assert bool(((back - x).abs() <= each * bound * 1.0001).all())
    assert torch.equal(scale[1], torch.ones(16))


def test_pack2_round_trip():
    u = torch.randint(0, 4, (11, 16), dtype=torch.uint8)
    p = H.pack2(u)
    assert p.shape == (11, 4) and p.dtype == torch.uint8
    assert torch.equal(H.unpack2(p), u)


@pytest.mark.parametrize("bits", [4, 2])
def test_row_coder_error_is_half_a_step_of_the_row(bits):
    torch.manual_seed(2)
    x = torch.randn(40, 16) * torch.rand(40, 1) * 20 + torch.randn(40, 1) * 50
    x[3] = 0.25  # a row with one number
    stored, grid = H.encode_rows(x, bits)
    assert grid.dtype == torch.float16 and tuple(grid.shape) == (40, 2)
    assert stored.numel() == 40 * 16 * bits // 8
    back = H.decode_rows(stored, grid, bits, torch.float32)
    step = grid[:, 1].float()[:, None]
    assert bool(((back - x).abs() <= step * 0.5 * (1 + 1e-3)).all())
    assert float((back[3] - 0.25).abs().max()) <= float(step[3]) * 0.5


@pytest.mark.parametrize("bits", [3, 5, 6, 7])
def test_packbits_round_trip(bits):
    u = torch.randint(0, 2**bits, (9, 16), dtype=torch.uint8)
    p = H.packbits(u, bits)
    assert p.shape == (9, 16 * bits // 8) and p.dtype == torch.uint8
    assert torch.equal(H.unpackbits(p, bits), u)


def test_groups_restart_at_every_head():
    g = H._groups(torch.tensor([5, 0, 3, 4]), 2)
    assert g.tolist() == [0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 6]


@pytest.mark.parametrize("bits", [4, 5, 6])
def test_group_coder_error_is_half_a_step_of_its_group(bits):
    torch.manual_seed(5)
    counts = torch.tensor([70, 0, 9, 130])
    x = torch.randn(209, 16) * torch.tensor([1.0] * 8 + [30.0] * 8)
    x[:64] *= 0.01  # a quiet first group
    stored, scale = H.encode(x, counts, bits, group=64)
    assert scale.dtype == torch.float16 and scale.shape == (2 + 1 + 3, 16)
    assert stored.numel() == 209 * 16 * bits // 8
    back = H.decode(stored, scale, counts, bits, torch.float32, group=64)
    each = scale.float()[H._groups(counts, 64)]
    step = each / (2 ** (bits - 1) - 1)
    assert bool(((back - x).abs() <= step * 0.5 * (1 + 1e-3)).all())
    one = H.decode(*H.encode(x, counts, bits), counts, bits, torch.float32)
    quiet = float((back[:64] - x[:64]).abs().mean())
    assert quiet < 0.2 * float((one[:64] - x[:64]).abs().mean())


def test_rotation_turns_back():
    torch.manual_seed(4)
    x = torch.randn(30, 16)
    pos = torch.randint(0, 5000, (30,))
    there = H.rotate(H.rotate(x, pos, 1e6, back=True), pos, 1e6)
    assert torch.allclose(there, x, atol=1e-5)


def test_first_layer_key_of_one_token_is_one_key_before_rotation():
    m = _model()
    ids = [5, 9, 11, 40, 7, 12, 40, 3, 8, 21, 2, 40]
    with torch.no_grad():
        source = K.full_prefix(m, ids)
    k = source.layers[0][0][0]  # [heads, rows, dim]
    theta = K.rope_theta(m.config)
    at = torch.tensor([3, 6, 11])
    back = torch.stack([H.rotate(k[h, at], at, theta, back=True) for h in range(2)])
    assert torch.allclose(back[:, 0], back[:, 1], atol=1e-5)
    assert torch.allclose(back[:, 0], back[:, 2], atol=1e-5)
    assert not torch.allclose(k[:, 3], k[:, 6], atol=1e-2), "no rotation seen"


def test_store_reads_as_the_masked_record(tmp_path):
    m = _model()
    ids = list(range(3, 43))
    protected = [0, 1, 29]
    with torch.no_grad():
        source = K.full_prefix(m, ids[:30])
        keep = _ragged(3, 2, 30, protected)
        mask = K.LayerMask(m)
        mask.keep = keep
        want, _ = K.forward(m, source, ids[30:])
        mask.keep = None
        t = H.cut(source, keep, protected, "bf16")
        H.save(tmp_path / "s.safetensors", t, {"coder": "bf16"})
        got, meta = H.load(tmp_path / "s.safetensors")
        assert meta["coder"] == "bf16"
        prefix = H.to_prefix(got, "bf16", "cpu", torch.float32)
        have, _ = K.forward(m, prefix, ids[30:])
        whole, _ = K.forward(m, source, ids[30:])
        mask.remove()
    counts = keep.sum(2) - len(protected)
    assert torch.equal(got["counts"].long(), counts)
    assert len({int(c) for c in counts.flatten()}) > 2, "heads hold equal counts"
    assert prefix.rows == len(protected) + int(counts.max())
    assert prefix.start == 30 and tuple(prefix.band.shape) == (3, 2, prefix.rows)
    assert torch.equal(prefix.band.sum(2), keep.sum(2))
    assert torch.allclose(want, have, atol=1e-4)
    assert not torch.allclose(want, whole, atol=1e-2), "the mask hides nothing"
    cells = int(counts.sum())
    assert H.cell_bytes(got) == cells * 16 * 2 * 4  # float32 key and value


def test_padding_rows_do_not_reach_the_reader():
    m = _model()
    ids = list(range(3, 43))
    protected = [0, 1, 29]
    with torch.no_grad():
        source = K.full_prefix(m, ids[:30])
        t = H.cut(source, _ragged(3, 2, 30, protected), protected, "bf16")
        prefix = H.to_prefix(t, "bf16", "cpu", torch.float32)
        a, _ = K.forward(m, prefix, ids[30:])
        for i, (k, v) in enumerate(prefix.layers):
            hole = ~prefix.band[i][None, :, :, None].expand_as(k)
            k[hole], v[hole] = 5.0, -5.0
        b, _ = K.forward(m, prefix, ids[30:])
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("coder", ["bf16", "k8v4r", "p4v4r"])
def test_layer_rows_read_as_equal_rows(coder):
    m = _model()
    ids = list(range(3, 43))
    protected = [0, 1, 29]
    with torch.no_grad():
        source = K.full_prefix(m, ids[:30])
        keep = _ragged(3, 2, 30, protected)
        t = H.cut(source, keep, protected, coder, K.rope_theta(m.config))
        equal = H.to_prefix(t, coder, "cpu", torch.float32)
        short = H.to_prefix(t, coder, "cpu", torch.float32, layer_rows=True)
        want, _ = K.forward(m, equal, ids[30:])
        have, _ = K.forward(m, short, ids[30:])
        said = K.greedy(m, equal, ids[30:], 6, set())
        assert K.greedy(m, short, ids[30:], 6, set()) == said
    counts = keep.sum(2) - len(protected)
    rows = [k.shape[2] for k, _ in short.layers]
    assert rows == [len(protected) + int(c.max()) for c in counts]
    assert rows[-1] == len(protected) and len(set(rows)) == 3, rows
    assert all(k.shape[2] == equal.rows for k, _ in equal.layers)
    assert sum(rows) < 3 * equal.rows
    assert [int(b.sum()) for b in short.band] == keep.sum((1, 2)).tolist()
    for (k, v), b, (ke, ve), be in zip(
        short.layers, short.band, equal.layers, equal.band
    ):
        assert tuple(b.shape) == tuple(k.shape[1:3])
        # the same cells in the same order, without the last zero rows
        assert torch.equal(k, ke[:, :, : k.shape[2]])
        assert torch.equal(v, ve[:, :, : v.shape[2]])
        assert torch.equal(b, be[:, : b.shape[1]])
        assert not bool(be[:, b.shape[1] :].any())
    assert torch.allclose(want, have, atol=1e-4)


def test_layer_rows_padding_does_not_reach_the_reader():
    m = _model()
    ids = list(range(3, 43))
    protected = [0, 1, 29]
    with torch.no_grad():
        source = K.full_prefix(m, ids[:30])
        t = H.cut(source, _ragged(3, 2, 30, protected), protected, "bf16")
        prefix = H.to_prefix(t, "bf16", "cpu", torch.float32, layer_rows=True)
        a, _ = K.forward(m, prefix, ids[30:])
        holes = 0
        for (k, v), b in zip(prefix.layers, prefix.band):
            hole = ~b[None, :, :, None].expand_as(k)
            k[hole], v[hole] = 5.0, -5.0
            holes += int((~b).sum())
        b, _ = K.forward(m, prefix, ids[30:])
    assert holes > 0, "no head is shorter than its layer"
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize(
    "coder",
    [
        "v8",
        "k8v8",
        "k8v4",
        "k4v4",
        "k8v4r",
        "k4v4r",
        "k4v2r",
        "k4v8",
        "p4v8",
        "p4v4r",
        "c6v4r",
        "g6v4r",
        "g5v4r",
        "g4v4r",
    ],
)
def test_coded_store_is_smaller_and_close(coder):
    m = _model()
    ids = list(range(3, 43))
    protected = [0, 1, 29]
    kbits, vbits = H.CODERS[coder]
    with torch.no_grad():
        source = K.full_prefix(m, ids[:30])
        keep = _ragged(3, 2, 30, protected)
        exact = H.cut(source, keep, protected, "bf16")
        t = H.cut(source, keep, protected, coder, K.rope_theta(m.config))
        a, _ = K.forward(m, H.to_prefix(exact, "bf16", "cpu", torch.float32), ids[30:])
        b, _ = K.forward(m, H.to_prefix(t, coder, "cpu", torch.float32), ids[30:])
    cells = int(t["counts"].sum())
    numbers = cells * 16 * (kbits + vbits) // 8
    scales = sum(v.numel() * v.element_size() for k, v in t.items() if ".scale." in k)
    # 16 bits here are the 32 bits of the float32 test reader
    numbers += cells * 16 * 2 * ((kbits == 16) + (vbits == 16))
    numbers += cells * 2 * (coder in H.ROT_KEYS)  # 16-bit positions
    assert H.cell_bytes(t) == numbers + scales
    assert torch.isfinite(b).all()
    worst = float((a - b).abs().max())
    assert worst < (0.05 if coder in ("v8", "k8v8") else 1.0), worst
    if coder in H.ROW_VALUES:
        assert t["value.scale.0"].shape == (int(t["counts"][0].sum()), 2)


def test_ask_rotates_four_or_five_options():
    from research.kv_compactor.choice import ask, options

    five = {"question": "Q?", "correct": "c"}
    five.update({"answer_" + k: k for k in "abcde"})
    four = {k: v for k, v in five.items() if k != "answer_e"}
    assert options(five) == list("abcde") and options(four) == list("abcd")
    for q, n in ((five, 5), (four, 4)):
        for shift in range(n):
            text, gold = ask(q, shift)
            lines = text.split("\n")[1 : n + 1]
            assert len(lines) == n and lines[gold].endswith(". c")
    text, gold = ask(five, 4)
    assert gold == 3 and text.split("\n")[1] == "A. e"


def test_kept_scores_are_written_once_and_read_back(tmp_path, monkeypatch):
    from research.kv_compactor import recon as C

    calls = []

    def fake(model, source, ids, chunk):
        calls.append(1)
        return torch.rand(2, 3, source.rows)

    monkeypatch.setattr(C, "recon_scores", fake)
    source = type("S", (), {"rows": 5})()
    path = tmp_path / "s" / "rec.pt"
    first, a = C.kept_scores(None, source, [1], 0, "record", path)
    again, b = C.kept_scores(None, source, [1], 0, "record", path)
    assert len(calls) == 1 and a == b and torch.equal(first, again)
    with pytest.raises(AssertionError):
        C.kept_scores(None, source, [1], 0, "another record", path)
    fresh, c = C.kept_scores(None, source, [1], 0, "record", None)
    assert len(calls) == 2 and c != a


def _gate(layers, heads, hidden, dim=8, queries=2, base=4):
    g = torch.Generator().manual_seed(5)
    r = lambda *s: torch.randn(*s, generator=g)
    out = {}
    for i in range(layers):
        out[i] = {
            "q_proj.weight": r(heads * queries * dim, hidden) / hidden**0.5,
            "q_proj.bias": r(heads * queries * dim) * 0.1,
            "k_proj.weight": r(heads * dim, hidden) / hidden**0.5,
            "q_norm.weight": 1 + 0.1 * r(dim),
            "k_norm.weight": 1 + 0.1 * r(dim),
            "b": r(heads, 1, queries) * 0.1,
            "k_base": r(heads, 1, base, dim),
        }
    return out


def test_gate_scores_the_attention_input_of_the_one_prefill():
    from research.kv_compactor import gate as G

    m = _model()
    cfg = m.config
    gate = _gate(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.hidden_size)
    ids = list(range(3, 40))
    with G.scoring(m, gate) as seen:
        K.full_prefix(m, ids)
    got = G.stack(seen)
    assert got.shape == (cfg.num_hidden_layers, cfg.num_key_value_heads, len(ids))
    hs = m(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
    for i, layer in enumerate(m.model.layers):
        want = G.score(gate[i], layer.input_layernorm(hs[i])[0])
        assert torch.allclose(got[i], want, atol=1e-6)
    assert ((got > 0) & (got < 1)).all()
    with G.scoring(m, gate) as seen:
        pass
    assert not seen
    assert all(not layer.self_attn._forward_pre_hooks for layer in m.model.layers)


def test_window_gives_the_last_document_rows_the_highest_score():
    from research.kv_compactor import gate as G

    s = torch.rand(2, 3, 110)
    protected = [0, 1, 2, 107, 108, 109]
    got, count = G.window(s, protected, "2%")
    assert count == 2
    top = s[:, :, 3:107].max()
    assert (got[:, :, 105:107] == top).all()
    assert torch.equal(got[:, :, :105], s[:, :, :105])
    assert torch.equal(got[:, :, 107:], s[:, :, 107:])
    assert torch.equal(G.window(s, protected, "0")[0], s)
    assert G.window(s, protected, "5")[1] == 5
