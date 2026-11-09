# SPDX-License-Identifier: MIT
"""Row statistics on a tiny random Qwen3: output size against the
source, routing of the first read, and change from the untrained
compactor."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from research.kv_compactor import kvpath as K
from research.kv_compactor import rowstats as RS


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


def test_row_statistics(monkeypatch):
    m = _model()
    monkeypatch.setattr(RS, "system_block", lambda tok, record: record)
    fams = [
        {"versions": [{"record": list(range(3, 43))}, {"record": list(range(9, 60))}]}
    ]
    arms = K.builtin_arms(m.config, 8, "cpu", K.BUILTIN)
    trained = K.Compactor(m.config, 8, "v2").eval()
    with torch.no_grad():
        for p in trained.parameters():
            p.add_(0.05 * torch.randn_like(p))
    arms["trained"] = trained
    rows, stats = RS.measure(m, None, fams, arms)
    assert rows == [40, 51]
    for name in ("recent", "uniform"):
        assert set(stats[name]) == {"key_size_over_source", "value_size_over_source"}
    base, bare = stats["untrained_v2"], stats["untrained_v2_nonorm"]
    assert "key_change_from_untrained" not in base
    for stat in ("routing_peak", "routing_entropy", "routing_peak_distance"):
        assert base[stat] == bare[stat]
        assert len(base[stat]["mean"]) == 2 and len(base[stat]["mean"][0]) == 2
    assert 0 < base["routing_peak"]["overall_min"] <= 1
    assert 0 <= base["routing_entropy_over_log_rows"]["overall_max"] <= 1
    assert base["value_size_over_source"] != bare["value_size_over_source"]
    assert stats["trained"]["key_change_from_untrained"]["overall_min"] > 0
    assert stats["trained"]["value_change_from_untrained"]["overall_min"] > 0
    s = RS.spread([[[1.0, 2.0]], [[3.0, 6.0]]])
    assert s["mean"] == [[2.0, 4.0]] and s["min"] == [[1.0, 2.0]]
    assert s["overall_max"] == 6.0 and s["layer_mean"] == [3.0]
