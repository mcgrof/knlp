# SPDX-License-Identifier: GPL-2.0
"""Geometry and saved receipts must describe the same rotation."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from research.kv_translate import freeze, pairs


@pytest.mark.parametrize(
    "fields",
    [
        {"rope_theta": 12345.0},
        {"rope_parameters": {"rope_theta": 12345, "rope_type": "default"}},
        {
            "rope_parameters": {"rope_theta": 12345, "rope_type": "default"},
            "rope_scaling": {"rope_theta": 12345, "rope_type": "default"},
        },
    ],
)
def test_default_rotary_is_shared_by_fit_and_manifest(fields):
    cfg = SimpleNamespace(
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=64,
        num_hidden_layers=3,
        vocab_size=11,
        **fields,
    )
    model = SimpleNamespace(config=cfg, parameters=lambda: iter([torch.zeros(1)]))
    tokenizer = SimpleNamespace(get_vocab=lambda: {"a": 0})
    geom = pairs.describe(model, "fixture")
    receipt = freeze.model_identity("fixture", model, tokenizer)
    assert receipt["rope_theta"] == geom.rope_theta == 12345.0
    assert receipt["rope_scaling"] is geom.rope_scaling is None
    assert pairs.check_pair(geom, geom)["blockers"] == []


def test_nondefault_rotary_still_detected():
    scale = {"rope_type": "linear", "factor": 2, "rope_theta": 10000}
    assert pairs.rope_parameters(SimpleNamespace(rope_parameters=scale)) == (
        10000,
        scale,
    )


@pytest.mark.parametrize("theta", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_unusable_rotary_stops_before_forming_regression(theta):
    with pytest.raises(ValueError, match="rotary base"):
        pairs.rope_parameters(SimpleNamespace(rope_theta=theta))
