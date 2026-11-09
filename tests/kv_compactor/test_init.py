# SPDX-License-Identifier: MIT
"""The Still initializer versions on CPU fixtures: v1 leaves the second
cross-attention branch unable to learn, v2 keeps it trainable without
changing the function or the random-number use at initialization; the
training statistics read no random-number stream; pair scoring rejects
incomplete pairs."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from research.kv_compactor import kvpath as K
from research.kv_compactor import train as T

still = K.still_module()
H, D, SLOTS, SRC = 2, 8, 4, 12


def _layer(version, seed=0):
    torch.manual_seed(seed)
    return still.STILLCompactorLayer(H, D, t=SLOTS, init_version=version)


def _source(seed=1):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(H, SRC, D, generator=g)
    v = torch.randn(H, SRC, D, generator=g)
    return k, v, torch.arange(SRC)


def _backward(layer, seed=2):
    k, v, pos = _source()
    ck, cv, _ = layer(k, v, pos)
    g = torch.Generator().manual_seed(seed)
    target = torch.randn(ck.shape, generator=g), torch.randn(cv.shape, generator=g)
    loss = (ck * target[0]).sum() + (cv * target[1]).sum()
    layer.zero_grad(set_to_none=True)
    loss.backward()


def _grad(p):
    return 0.0 if p.grad is None else float(p.grad.abs().max())


def branch_live(layer):
    """Second-block cross-attention output projection receives a gradient."""
    return all(_grad(blk.W_o.weight) > 0 for blk in layer.blocks[1:])


def test_v1_second_branch_gets_no_gradient():
    layer = _layer("v1")
    _backward(layer)
    blk = layer.blocks[1]
    for p in (blk.W_v.weight, blk.W_o.weight, blk.W_q.weight, blk.W_k.weight):
        assert _grad(p) == 0.0
    # the rest of the module still learns
    assert _grad(layer.blocks[0].W_o.weight) > 0
    assert _grad(layer.blocks[1].so.weight) > 0
    with pytest.raises(AssertionError):
        assert branch_live(layer)


def test_v2_output_projection_learns_first_then_upstream():
    layer = _layer("v2")
    _backward(layer)
    blk = layer.blocks[1]
    assert branch_live(layer)
    assert torch.isfinite(blk.W_o.weight.grad).all()
    # with W_o still zero nothing upstream can move yet
    assert _grad(blk.W_v.weight) == 0.0
    opt = torch.optim.Adam(layer.parameters(), lr=1e-2)
    opt.step()
    assert float(blk.W_o.weight.detach().abs().max()) > 0
    _backward(layer)
    for p in (blk.W_v.weight, blk.W_q.weight, blk.W_k.weight, blk.W_q.bias):
        assert _grad(p) > 0 and torch.isfinite(p.grad).all()


def test_versions_share_function_and_random_use_at_init():
    a = _layer("v1")
    state_a = torch.get_rng_state()
    b = _layer("v2")
    state_b = torch.get_rng_state()
    assert torch.equal(state_a, state_b)
    k, v, pos = _source()
    with torch.no_grad():
        out_a, out_b = a(k, v, pos), b(k, v, pos)
    assert torch.equal(out_a[0], out_b[0]) and torch.equal(out_a[1], out_b[1])
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    differ = {n for n in pa if not torch.equal(pa[n], pb[n])}
    assert differ == {"blocks.1.W_v.weight"}
    assert torch.equal(pb["blocks.1.W_v.weight"], torch.eye(2 * D))


def test_v2_needs_a_wide_latent():
    with pytest.raises(ValueError):
        still.STILLCompactorLayer(H, D, t=SLOTS, d_latent=D, init_version="v2")
    with pytest.raises(ValueError):
        still.STILLCompactorLayer(H, D, t=SLOTS, init_version="v3")


def _reader():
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


@pytest.mark.parametrize("version,live", [("v1", False), ("v2", True)])
def test_every_reader_layer_branch(version, live):
    m = _reader()
    ids = list(range(3, 40))
    src = K.full_prefix(m, ids[:30])
    torch.manual_seed(5)
    comp = K.Compactor(m.config, slots=8, init_version=version)
    assert comp.init_version == version
    logits, _ = K.forward(m, comp(src), ids[30:])
    logits.float().pow(2).mean().backward()
    assert [branch_live(layer) for layer in comp.layers] == [live] * 3


def test_update_stats_use_no_random_numbers():
    m = _reader()
    src = K.full_prefix(m, list(range(3, 33)))
    comp = K.Compactor(m.config, slots=8, init_version="v2")
    logits, _ = K.forward(m, comp(src), [40, 41, 42])
    logits.float().pow(2).mean().backward()
    stats = T.UpdateStats(comp)
    before = torch.get_rng_state()
    pre = stats.before_clip()
    torch.optim.AdamW(comp.parameters(), lr=1e-3).step()
    post = stats.after_step()
    assert torch.equal(before, torch.get_rng_state())
    assert pre["live_layers"]["blocks.1.W_o.weight"] == 3
    assert pre["live_layers"]["blocks.1.W_v.weight"] == 0
    assert set(pre["grad"]) == set(post["change"]) == set(stats.groups)
    assert post["change"]["blocks.1.W_o.weight"] > 0
    assert all(v == 0 for v in pre["nonfinite"].values())
    assert T.group_of("layers.12.blocks.0.W_q.bias") == "blocks.0.W_q.bias"
    assert T.group_of("keys.3") == "keys"


def _rows(spec):
    return [{"probe": p, "version": v} for p, v in spec]


def test_pair_check_accepts_only_complete_pairs():
    T.check_pairs(_rows([("a", 0), ("a", 1), ("b", 1), ("b", 0)]), {"a", "b"})
    for bad in (
        [("a", 0), ("a", 1), ("b", 0)],
        [("a", 0), ("a", 1), ("b", 0), ("b", 0)],
        [("a", 0), ("a", 1), ("b", 0), ("b", 1), ("c", 0), ("c", 1)],
        [("a", 0), ("a", 1)],
    ):
        with pytest.raises(RuntimeError):
            T.check_pairs(_rows(bad), {"a", "b"})


class _Tok:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def test_fact_index_finds_the_answer_token():
    tok = _Tok()
    assert T.fact_index(tok, [ord(c) for c in "Bergen"], "Bergen") == 0
    reply = [ord(c) for c in "It is Bergen."]
    assert T.fact_index(tok, reply, "Bergen") == 6
    assert T.fact_index(tok, reply, "Oslo") == 0


def test_direct_prefix_keeps_the_sink_and_learns(monkeypatch):
    from research.kv_compactor import direct as DR

    m = _reader()
    monkeypatch.setattr(DR, "system_block", lambda tok, record: list(range(3, 33)))
    monkeypatch.setattr(
        DR, "kl_loss", lambda model, arm, tok, rec, q, r: _toy_loss(model, arm)
    )
    prefix, source, losses, sink = DR.fit_one(
        m, None, "rec", [("q", [1, 2])], 20, 0.02, "cpu"
    )
    assert len(sink) == 4 and all(sink.values()) and losses[-1] < losses[0]
    # a changed first value row must be seen, not only a changed key row
    with torch.no_grad():
        prefix.values[1][:, :, 0] += 1.0
    start = K.Compactor(m.config, 64, "v2")(source)
    after = DR.first_row(prefix, start, source)
    assert after["parameter_keys_equal_start"] and after["keys_equal_source"]
    assert not after["parameter_values_equal_start"]
    assert not after["values_equal_source"]
    assert all(torch.isfinite(torch.tensor(losses)))


def _toy_loss(model, arm):
    src = K.full_prefix(model, list(range(3, 33)))
    logits, _ = K.forward(model, arm(src), [40, 41, 42])
    return logits.float().pow(2).mean(), 3, None
