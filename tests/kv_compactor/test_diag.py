# SPDX-License-Identifier: MIT
"""Source-intervention bookkeeping: which record each source uses, where
two gold answers diverge, and complete-pair summaries."""

from types import SimpleNamespace

import pytest

from research.kv_compactor import diag as D


class _Tok:
    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])


def test_divergence_uses_the_common_prefix():
    common, own, other = D.divergence(_Tok(), "Esme Halloran", "Esme Holt")
    assert common == [ord(c) for c in "Esme H"]
    assert (own, other) == (ord("a"), ord("o"))
    assert D.divergence(_Tok(), "Lund", "Lund") is None


def test_source_records():
    fams = [
        {"versions": [{"record": "a0"}, {"record": "a1"}]},
        {"versions": [{"record": "b0"}, {"record": "b1"}]},
    ]
    assert D.source_record("correct", fams, 0, 1) == "a1"
    assert D.source_record("swapped", fams, 0, 1) == "a0"
    assert D.source_record("wrong", fams, 1, 0) == "a0"
    assert D.source_record("constant", fams, 0, 0) == D.CONSTANT


def _row(probe, version, source, correct, margin):
    return {
        "probe": probe,
        "version": version,
        "source": source,
        "correct": correct,
        "margin": margin,
        "names_question_gold": correct and source == "correct",
        "names_swapped_gold": False,
    }


def test_summary_counts_pairs_and_margins():
    rows = []
    for src in ("correct", "swapped"):
        rows += [
            _row("p", 0, src, True, 1.0),
            _row("p", 1, src, src == "correct", 0.5 if src == "correct" else -2.0),
        ]
    s = D.summarize(rows)
    assert s["correct"]["pairs_correct"] == 1 and s["swapped"]["pairs_correct"] == 0
    assert s["swapped"]["margin_positive"] == 1
    assert s["margin_positive_under_both_sources"] == 1 and s["margin_items"] == 2
    with pytest.raises(RuntimeError):
        D.summarize(rows[:-1])
