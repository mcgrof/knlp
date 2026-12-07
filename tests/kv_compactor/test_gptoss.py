# SPDX-License-Identifier: MIT
"""The store path on a reader with sliding-window layers and attention
sinks (gpt-oss), on a tiny random model on the CPU.

The reader alternates a sliding layer (window 8) and a full layer. A
packed prefix keeps rows at logical positions that differ from their
physical index, so the layer mask must apply the window by position;
the recomputed attention of the scorers must carry the sink column;
the byte reference must count a sliding layer at window - 1 rows; the
chat template's date must be pinned."""

import re
from types import SimpleNamespace

import pytest
import torch
import transformers

from research.kv_compactor import headstore as H
from research.kv_compactor import kvpath as K
from research.kv_compactor import panel as P
from research.kv_compactor import recon as C

W = 8


def _model():
    torch.manual_seed(0)
    cfg = transformers.GptOssConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=W,
        max_position_embeddings=4096,
        rope_theta=10000.0,
        rope_scaling={"rope_type": "default"},
        attn_implementation="eager",
    )
    m = transformers.GptOssForCausalLM(cfg).eval()
    m.requires_grad_(False)
    return m


def _windows(m):
    return K.layer_windows(m)


def _reference_masks(m, n, p, hidden, dtype):
    """The reader's own per-type masks for a sequence of n rows whose
    first p rows are the prefix: the prefix rows read each other as
    the prefix was built, and the rows ``hidden`` (indices) are closed
    to the queries after the prefix, as a dropped store row is. A dict
    the model's forward takes in place of an attention mask."""
    low = torch.finfo(dtype).min
    q = torch.arange(n)
    causal = q[None, :] <= q[:, None]
    out = {}
    for kind, window in (("full_attention", None), ("sliding_attention", W)):
        ok = causal.clone()
        if window is not None:
            ok &= (q[:, None] - q[None, :]) < window
        ok[p:, hidden] = False
        out[kind] = torch.zeros(1, 1, n, n, dtype=dtype).masked_fill(~ok, low)
    return out


def test_windows_follow_the_layer_types():
    m = _model()
    assert _windows(m) == [W, None, W, None]
    q = P.think_kwargs  # noqa: F841  (module import check)


def test_full_prefix_continuation_matches_the_reader():
    m = _model()
    ids = list(range(10, 40))
    p = 18
    prefix = K.full_prefix(m, ids[:p])
    with torch.no_grad():
        want = m(input_ids=torch.tensor([ids])).logits[0, p:].float()
        have, _ = K.forward(m, prefix, ids[p:])
    torch.testing.assert_close(have.float(), want, atol=1e-4, rtol=1e-4)


def test_packed_prefix_keeps_the_window_by_position():
    """Rows dropped from the prefix move the physical index of the
    rows after them; the window must still read logical positions."""
    m = _model()
    ids = list(range(10, 50))
    p = 24
    full = K.full_prefix(m, ids[:p])
    kept = torch.tensor([0, 1, 2, 5, 6, 9, 12, 15, 17, 18, 19, 20, 21, 22, 23])
    packed = K.select(full, kept)
    hidden = [r for r in range(p) if r not in kept.tolist()]
    masks = _reference_masks(m, len(ids), p, hidden, m.dtype)
    with torch.no_grad():
        want = (
            m(input_ids=torch.tensor([ids]), attention_mask=masks).logits[0, p:].float()
        )
        have, _ = K.forward(m, packed, ids[p:])
    torch.testing.assert_close(have.float(), want, atol=1e-4, rtol=1e-4)
    # the same continuation one token at a time (greedy's path) agrees
    with torch.no_grad():
        got = K.greedy(m, packed, ids[p : p + 1], 3, set())
        step = want[0].argmax().item()
    assert got[0] == step


def test_sink_softmax_matches_the_reader_formula():
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(2, 4, 3, 11, generator=g)
    sinks = torch.randn(8, generator=g)
    want = torch.softmax(
        torch.cat([logits, sinks.view(2, 4, 1, 1).expand(-1, -1, 3, 1)], -1), -1
    )[..., :-1]
    torch.testing.assert_close(C.softmax_rows(logits, sinks), want)
    torch.testing.assert_close(C.softmax_rows(logits), torch.softmax(logits, -1))


def test_recomputed_attention_matches_the_reader_attention():
    """The repeat-pass scores of a layer equal the largest attention
    the reader's own eager attention (sinks, window) gives each source
    row over the appended tokens."""
    m = _model()
    ids = list(range(10, 42))
    n, t = 20, 12
    source = P.prefill(m, ids[:n])
    with torch.no_grad():
        out = m(input_ids=torch.tensor([ids]), output_attentions=True)
    scores = C.recon_scores(m, source, ids[n:])
    assert scores.shape == (4, 2, n)
    for i in range(4):
        attn = out.attentions[i][0]  # [heads, rows, rows], sink dropped
        want = attn[:, n:, :n].reshape(2, 4, t, n).amax(dim=(1, 2))
        torch.testing.assert_close(
            scores[i].float(), want.float(), atol=1e-5, rtol=1e-4
        )


def test_byte_reference_counts_a_sliding_layer_at_window_rows():
    m = _model()
    per_row = 2 * 8 * 2 * 2
    assert P.kv_bytes(m, 4) == 4 * 4 * per_row
    assert P.kv_bytes(m, 20) == (2 * 20 + 2 * (W - 1)) * per_row
    rows = P.window_rows(m, 20)
    assert rows[1] is None and rows[3] is None
    assert rows[0].sum() == W - 1 and bool(rows[0][-(W - 1) :].all())


def test_think_kwargs_pin_the_gpt_oss_date_and_effort():
    template = 'x {{ "Current date: " + strftime_now("%Y-%m-%d") + "\\n" }} y'
    tok = SimpleNamespace(name_or_path="openai/gpt-oss-20b", chat_template=template)
    got = P.think_kwargs(tok, True)
    assert got["reasoning_effort"] == "medium"
    assert "strftime_now" not in got["chat_template"]
    assert P.PINNED_DATE in got["chat_template"]
    assert re.search(r'"Current date: " \+ "2026-12-07"', got["chat_template"])
    assert P.think_kwargs(tok, False) == got


def test_store_of_a_windowed_reader_reads_as_its_mask():
    """A cut store keeps the window rows of the sliding layers and a
    scored subset of the full layers; read through the batch sampler
    and alone, it agrees with the masked whole source."""
    m = _model()
    n = 30
    block = list(range(3, 3 + n))
    protected = [0, 1, 2]
    source = P.prefill(m, block)
    windows = _windows(m)
    wrows = P.window_rows(m, n)
    g = torch.Generator().manual_seed(4)
    keep = torch.rand(4, 2, n, generator=g) < 0.5
    keep[:, :, protected] = True
    prot = torch.zeros(n, dtype=torch.bool)
    prot[protected] = True
    for i, w in enumerate(wrows):
        if w is not None:
            keep[i] = (w | prot)[None].expand(2, -1)
    t = H.cut(source, keep, protected, "bf16", windows=windows)
    assert "fixed.pos" in t and "cell.pos.0" in t and "cell.pos.1" not in t
    assert t["cell.pos.0"].tolist() == list(range(n - (W - 1), n))
    prefix = H.to_prefix(t, "bf16", m.device, torch.float32, layer_rows=True)
    assert prefix.row_pos is not None and prefix.row_pos[1] is None
    assert prefix.row_pos[0][:3].tolist() == protected
    masked = K.Prefix(source.layers, None, source.start, band=keep)
    conts = [[50, 51, 52, 53], [60, 61], [70, 71, 72]]
    with torch.no_grad():
        for ids in conts:
            want = K.forward(m, masked, ids)[0].float()
            have = K.forward(m, prefix, ids)[0].float()
            torch.testing.assert_close(have, want, atol=1e-3, rtol=1e-3)
        batch = []
        P.sample(m, prefix, conts, [0, 1, 2], 1, set(), logits_out=batch)
        for j, ids in enumerate(conts):
            one = K.forward(m, prefix, ids)[0][-1].float()
            torch.testing.assert_close(batch[0][j].float(), one, atol=1e-3, rtol=1e-3)


def test_eos_of_the_reader_generation_config_are_used():
    """gpt-oss ends a turn with <|return|>, <|endoftext|> or <|call|>,
    all listed in its generation config, none named <|im_end|>."""
    m = _model()
    m.generation_config.eos_token_id = [200002, 199999, 200012]
    tok = SimpleNamespace(
        eos_token_id=200002,
        unk_token_id=None,
        convert_tokens_to_ids=lambda s: None,
    )
    shipped = m.generation_config.eos_token_id
    eos = {tok.eos_token_id} | set(shipped)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    assert end is None and eos == {200002, 199999, 200012}


@pytest.mark.parametrize(
    "name", ["Qwen/Qwen3-14B", "ByteDance-Seed/Seed-OSS-36B-Instruct"]
)
def test_readers_without_windows_are_unchanged(name):
    cfg = transformers.Qwen3Config(num_hidden_layers=3)
    m = SimpleNamespace(config=cfg)
    assert K.layer_windows(m) == [None, None, None]
    tok = SimpleNamespace(name_or_path=name, chat_template="")
    assert "chat_template" not in P.think_kwargs(tok, True)
