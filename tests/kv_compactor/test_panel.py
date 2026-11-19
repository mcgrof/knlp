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
