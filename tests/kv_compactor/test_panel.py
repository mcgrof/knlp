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
