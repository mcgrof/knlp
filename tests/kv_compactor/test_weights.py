# SPDX-License-Identifier: MIT
"""Weight movement: the size of the difference from the starting
weights per parameter group, and the check of a starting state against
the first recorded update."""

import gzip
import json
import math

import pytest
import torch

from research.kv_compactor import weights as W


def _state():
    return {
        "layers.0.W_v.weight": torch.tensor([3.0, 0.0]),
        "layers.1.W_v.weight": torch.tensor([0.0, 4.0]),
        "layers.0.so.weight": torch.zeros(2),
        "layers.1.so.weight": torch.zeros(2),
        "layers.0.steps": torch.tensor([7]),
    }


def test_movement_is_the_size_of_the_difference():
    init, state = _state(), _state()
    # a rotation of the same size: the size is unchanged, the weights moved
    state["layers.0.W_v.weight"] = torch.tensor([0.0, 3.0])
    state["layers.1.so.weight"] = torch.tensor([0.5, 0.0])
    m = W.movement(init, state)
    assert sorted(m) == ["W_v.weight", "so.weight"]
    v = m["W_v.weight"]
    assert v["start"] == v["checkpoint"] == 5.0
    assert v["difference"] == pytest.approx(math.sqrt(18))
    assert v["difference_over_start"] == pytest.approx(math.sqrt(18) / 5)
    so = m["so.weight"]
    assert so["start"] == 0.0 and so["difference"] == 0.5
    assert so["difference_over_start"] is None
    assert all(x["difference"] == 0 for x in W.movement(init, _state()).values())


@pytest.mark.parametrize("gz", [False, True])
def test_first_update_check(tmp_path, gz):
    line = {
        "update": 0,
        "param": {"W_v.weight": 5.02, "so.weight": 0.01},
        "change": {"W_v.weight": 0.03, "so.weight": 0.01},
    }
    p = tmp_path / ("s.jsonl.gz" if gz else "s.jsonl")
    with (gzip.open if gz else open)(p, "wt") as f:
        f.write(json.dumps(line) + "\n" + json.dumps({"update": 1}) + "\n")
    c = W.first_update_check(_state(), p)
    assert c["W_v.weight"]["consistent"] and c["so.weight"]["consistent"]
    assert c["W_v.weight"]["gap"] == pytest.approx(0.02)
    other = _state()
    other["layers.0.W_v.weight"] = torch.tensor([9.0, 0.0])
    assert not W.first_update_check(other, p)["W_v.weight"]["consistent"]
    p.write_text(json.dumps({"update": 3}) + "\n")
    if not gz:
        with pytest.raises(ValueError):
            W.first_update_check(_state(), p)
