# SPDX-License-Identifier: MIT
"""Family-clustered intervals: counts per family, ratio statistics on
whole-family resamples, and paired differences on the same resamples."""

import json

import numpy as np
import pytest

from research.kv_compactor import boot as B


def _rows(condition, right):
    """Two families, two questions each, two versions per question.
    ``right`` maps (family, probe) to the (version 0, version 1) marks."""
    rows = []
    for (fam, probe), marks in right.items():
        for version, ok in enumerate(marks):
            rows.append(
                {
                    "family": fam,
                    "version": version,
                    "probe": probe,
                    "kind": "lookup" if probe.endswith("0") else "binding",
                    "condition": condition,
                    "correct": ok,
                }
            )
    return rows


GOOD = {
    ("f0", "f0:q0"): (True, True),
    ("f0", "f0:q1"): (True, True),
    ("f1", "f1:q0"): (True, False),
    ("f1", "f1:q1"): (True, True),
}
POOR = {
    ("f0", "f0:q0"): (True, True),
    ("f0", "f0:q1"): (False, True),
    ("f1", "f1:q0"): (False, False),
    ("f1", "f1:q1"): (False, False),
}


def test_family_counts():
    c = B.family_counts(_rows("a", GOOD))
    assert c["f0"]["answers"] == (4, 4) and c["f0"]["pairs"] == (2, 2)
    assert c["f1"]["answers"] == (3, 4) and c["f1"]["pairs"] == (1, 2)
    assert c["f1"]["pairs_lookup"] == (0, 1) and c["f1"]["pairs_binding"] == (1, 1)
    assert c["f1"]["answers_lookup"] == (1, 2)
    with pytest.raises(ValueError):
        B.family_counts(_rows("a", GOOD)[:-1])


def test_resamples_are_whole_families_and_repeatable():
    a = B.resample_index(7, 50, 3)
    assert a.shape == (50, 7) and a.min() >= 0 and a.max() < 7
    assert np.array_equal(a, B.resample_index(7, 50, 3))
    assert not np.array_equal(a, B.resample_index(7, 50, 4))


def test_report_and_paired_difference():
    conditions = {"x:a": _rows("a", GOOD), "x:b": _rows("b", POOR)}
    r = B.report(conditions, [("x:a", "x:b")], resamples=400, seed=1)
    assert r["families"] == 2 and r["resamples"] == 400 and r["seed"] == 1
    a, b = r["conditions"]["x:a"], r["conditions"]["x:b"]
    assert (a["pairs"]["right"], a["pairs"]["of"]) == (3, 4)
    assert a["pairs"]["value"] == 0.75 and a["answers"]["value"] == 7 / 8
    # a resample holds f0 twice, f1 twice, or one of each
    assert (a["pairs"]["low"], a["pairs"]["high"]) == (0.5, 1.0)
    assert (b["pairs"]["low"], b["pairs"]["high"]) == (0.0, 0.5)
    d = r["comparisons"]["x:a minus x:b"]
    assert d["pairs"]["value"] == 0.5
    # the difference is 0.5 in both families, so every resample gives it
    assert d["pairs"]["low"] == d["pairs"]["high"] == 0.5
    assert d["pairs"]["resamples_above_zero"] == 1.0
    assert d["pair_changes"] == {
        "both_right": 1,
        "first_only": 2,
        "second_only": 0,
        "neither": 1,
    }
    same = B.report(conditions, [("x:a", "x:a")], resamples=50, seed=1)
    z = same["comparisons"]["x:a minus x:a"]["pairs"]
    assert z["low"] == z["high"] == 0.0 and z["resamples_above_zero"] == 0.0


def test_conditions_must_hold_the_same_families_and_pairs():
    fewer = {k: v for k, v in POOR.items() if k[0] == "f0"}
    with pytest.raises(ValueError):
        B.report({"x:a": _rows("a", GOOD), "x:b": _rows("b", fewer)}, [])
    renamed = {(f, p + "x"): v for (f, p), v in POOR.items()}
    with pytest.raises(ValueError):
        B.report(
            {"x:a": _rows("a", GOOD), "x:b": _rows("b", renamed)},
            [("x:a", "x:b")],
        )


def test_load_names_conditions_by_file(tmp_path):
    p = tmp_path / "e.json"
    p.write_text(json.dumps({"rows": _rows("a", GOOD) + _rows("b", POOR)}))
    got = B.load([f"new={p}"])
    assert sorted(got) == ["new:a", "new:b"] and len(got["new:a"]) == 8
