# SPDX-License-Identifier: MIT
"""The panel's batch sampler reads a prefix as one prompt alone does:
with a store whose heads hold different rows and whose layers hold
different counts, with a plain prefix, and with none."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from research.kv_compactor import headstore as H
from research.kv_compactor import kvpath as K
from research.kv_compactor import panel as P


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


def _store(m, n=40):
    source = P.prefill(m, list(range(3, 3 + n)))
    protected = [0, 1, 2]
    g = torch.Generator().manual_seed(4)
    keep = torch.rand(3, 2, n, generator=g) < 0.5
    keep[-1] = False
    keep[:, :, protected] = True
    t = H.cut(source, keep, protected, "bf16")
    return source, H.to_prefix(t, "bf16", m.device, torch.float32, layer_rows=True)


@pytest.mark.parametrize("kind", ["store", "plain", "none"])
def test_batch_reads_as_one_prompt_alone(kind):
    m = _model()
    source, store = _store(m)
    prefix = {"store": store, "plain": source, "none": None}[kind]
    prompts = [[5, 6, 7], [8, 9, 10, 11, 12, 13], [14]]
    batch = []
    P.sample(m, prefix, prompts, [0, 1, 2], 1, set(), logits_out=batch)
    for j, ids in enumerate(prompts):
        one = K.forward(m, prefix, ids)[0][-1].float()
        assert torch.allclose(one, batch[0][j], atol=1e-4), (kind, j)


def test_sampled_tokens_follow_their_own_positions():
    m = _model()
    _, store = _store(m)
    prompts = [[5, 6, 7], [8, 9, 10, 11]]
    got = P.sample(m, store, prompts, [3, 4], 6, set(), temperature=1e-4)
    for ids, out in zip(prompts, got):
        assert out == K.greedy(m, store, ids, 6, set())


def _cart(tmp_path, rows=6):
    g = torch.Generator().manual_seed(5)

    def part(n):
        return [torch.randn(1, 2, n, 16, generator=g) for _ in range(3)]

    ck = {
        "frozen_keys": part(1),
        "frozen_values": part(1),
        "trainable_keys": [torch.nn.Parameter(x) for x in part(rows)],
        "trainable_values": [torch.nn.Parameter(x) for x in part(rows)],
    }
    path = tmp_path / "cart.pt"
    torch.save(ck, path)
    return path, ck


def test_cartridge_rows_are_the_sink_then_the_trained_rows(tmp_path):
    path, ck = _cart(tmp_path)
    prefix, sink = P.cart_source(path)
    assert sink == [0] and prefix.rows == 7 and prefix.start == 7
    assert P.cart_tokens(path) == 7
    for i, (k, v) in enumerate(prefix.layers):
        assert torch.equal(k[:, :, :1], ck["frozen_keys"][i].bfloat16())
        assert torch.equal(v[:, :, 1:], ck["trainable_values"][i].data.bfloat16())
    # at 16 bits the coded cartridge reads back its own rows
    t = P.cart_coded(path, "bf16")
    back = H.to_prefix(t, "bf16", "cpu", layer_rows=True)
    assert back.start == 7
    for (k, v), (k2, v2) in zip(prefix.layers, back.layers):
        assert torch.equal(k, k2) and torch.equal(v, v2)
    # the coder keeps the sink exactly and every cell of every head
    t = P.cart_coded(path, "k8v4r")
    assert t["counts"].tolist() == [[6, 6]] * 3
    back = H.to_prefix(t, "k8v4r", "cpu", layer_rows=True)
    assert torch.equal(back.layers[0][0][:, :, :1], prefix.layers[0][0][:, :, :1])


def test_batch_reads_a_cartridge_as_one_prompt_alone(tmp_path):
    m = _model()
    path, _ = _cart(tmp_path)
    t = P.cart_coded(path, "k8v4r")
    prefix = H.to_prefix(t, "k8v4r", m.device, torch.float32, layer_rows=True)
    prompts = [[5, 6, 7], [8, 9, 10, 11], [14]]
    batch = []
    P.sample(m, prefix, prompts, [0, 1, 2], 1, set(), logits_out=batch)
    for j, ids in enumerate(prompts):
        one = K.forward(m, prefix, ids)[0][-1].float()
        assert torch.allclose(one, batch[0][j], atol=1e-4), j


def _block(m, n=40):
    return list(range(3, 3 + n)), [0, 1, 2]


def test_scorers_shape_and_window():
    """Each scorer gives finite [layers, kv heads, rows] scores of the
    source; the window puts the last document rows at the top."""
    m = _model()
    cfg = m.config
    block, protected = _block(m)
    source = P.prefill(m, block)
    ids = list(range(5, 25)) + block[3:]
    plain = P.C.recon_scores(m, source, ids, 8)
    plus = P.plus_scores(m, source, ids, 8)
    want = (cfg.num_hidden_layers, cfg.num_key_value_heads, len(block))
    assert plain.shape == plus.shape == want
    assert torch.isfinite(plus).all() and (plus >= 0).all()
    # a gate and a KVzap head of random weights score the one prefill
    g = torch.Generator().manual_seed(1)
    dim, groups, sink = 8, cfg.num_attention_heads // cfg.num_key_value_heads, 4
    kv = cfg.num_key_value_heads
    gate = {}
    for i in range(cfg.num_hidden_layers):
        gate[i] = {
            "q_proj.weight": torch.randn(
                kv * groups * dim, cfg.hidden_size, generator=g
            ),
            "q_proj.bias": torch.randn(kv * groups * dim, generator=g),
            "k_proj.weight": torch.randn(kv * dim, cfg.hidden_size, generator=g),
            "q_norm.weight": torch.ones(dim),
            "k_norm.weight": torch.ones(dim),
            "b": torch.randn(kv, 1, groups, generator=g),
            "k_base": torch.randn(kv, 1, sink, dim, generator=g),
        }
    zap = {
        i: {
            "0.weight": torch.randn(16, cfg.hidden_size, generator=g),
            "0.bias": torch.zeros(16),
            "2.weight": torch.randn(kv, 16, generator=g),
            "2.bias": torch.zeros(kv),
        }
        for i in range(cfg.num_hidden_layers - 1)
    }
    for scorer, weights in (("gate", gate), ("zap", zap)):
        fn = (
            (lambda i, h: P.G.score(weights[i], h))
            if scorer == "gate"
            else (
                lambda i, h: (
                    P.zap_score(weights[i], h)
                    if i in weights
                    else torch.zeros(kv, h.shape[0])
                )
            )
        )
        with P.hidden_scoring(m, fn) as out:
            P.prefill(m, block)
        s = torch.stack([out[i] for i in range(len(out))])
        assert s.shape == want and torch.isfinite(s).all()
        if scorer == "gate":
            assert (s > 0).all() and (s < 1).all()
        else:
            assert (s[-1] == 0).all()
    w, count = P.G.window(plain, protected, "10%")
    assert count == 3  # 37 document rows
    assert (w[:, :, -3:] == plain[:, :, 3:].max()).all()
    assert torch.equal(w[:, :, :-3], plain[:, :, :-3])


def test_cut_and_prefix_bf16():
    """The 16-bit coder stores and restores the cells exactly."""
    m = _model()
    block, protected = _block(m)
    source = P.prefill(m, block)
    g = torch.Generator().manual_seed(4)
    keep = torch.rand(3, 2, len(block), generator=g) < 0.5
    keep[:, :, protected] = True
    t16 = H.cut(source, keep, protected, "bf16")
    p = H.to_prefix(t16, "bf16", "cpu", torch.float32, layer_rows=True)
    for i, (k, v) in enumerate(p.layers):
        got = k[0][p.band[i]].reshape(-1, k.shape[-1])
        want = source.layers[i][0][0][keep[i]]
        assert torch.equal(got, want)


class _Tok:
    def __init__(self, name):
        self.name_or_path = name


@pytest.mark.parametrize(
    "name,think,want",
    [
        ("Qwen/Qwen3-14B", True, {"enable_thinking": True}),
        ("Qwen/Qwen3-14B", False, {"enable_thinking": False}),
        # Seed-OSS: thinking off would insert a system turn ahead of the
        # record, so the panel always asks for the unlimited budget
        ("ByteDance-Seed/Seed-OSS-36B-Instruct", True, {"thinking_budget": -1}),
        ("ByteDance-Seed/Seed-OSS-36B-Instruct", False, {"thinking_budget": -1}),
        ("meta-llama/Llama-3.1-8B-Instruct", True, {}),
    ],
)
def test_think_kwargs_follow_the_reader(name, think, want):
    assert P.think_kwargs(_Tok(name), think) == want
