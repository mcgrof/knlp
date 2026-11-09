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


def test_pair_odds_use_one_orientation():
    rows = [
        # reads the source: prefers a under A and b under B
        _row("p", 0, "correct", True, 2.0),
        _row("p", 0, "swapped", True, 1.5),
        # ignores the source: prefers a under both
        _row("q", 0, "correct", True, 3.0),
        _row("q", 0, "swapped", False, -3.0),
        # version 1 rows and other sources are not used
        _row("p", 1, "correct", True, 9.0),
        _row("p", 0, "wrong", False, 9.0),
        # a different question text in the two versions
        _row("r", 0, "correct", True, 1.0),
        _row("r", 0, "swapped", True, 1.0),
    ]
    o = D.pair_odds(rows, same_question={"p", "q"})
    assert o["pairs"] == 2 and o["difference_positive"] == 1
    assert o["both_signs_right"] == 1
    assert o["items"] == [
        {"probe": "p", "a": 2.0, "b": -1.5, "difference": 3.5},
        {"probe": "q", "a": 3.0, "b": 3.0, "difference": 0.0},
    ]
    assert o["difference_mean"] == 1.75 and o["difference_median"] == 1.75
    assert D.pair_odds(rows)["pairs"] == 3
    assert D.pair_odds([])["difference_mean"] is None


def test_same_questions():
    fams = [
        {
            "versions": [
                {"probes": [{"probe_id": "a", "question": "x"}]},
                {"probes": [{"probe_id": "a", "question": "x"}]},
            ]
        },
        {
            "versions": [
                {"probes": [{"probe_id": "b", "question": "x"}]},
                {"probes": [{"probe_id": "b", "question": "y"}]},
            ]
        },
    ]
    assert D.same_questions(fams) == {"a"}


class _ExactRows:
    """A reader whose arm copies 64 exact rows: it cannot take a source
    shorter than that, such as the constant text."""

    tok = None

    def source(self, record):
        assert len(record) >= 64, len(record)
        return record, 0

    def answer(self, prefix, ids):
        return "Bergen" if "Bergen" in prefix else "Odense"

    def margin(self, prefix, ids, div):
        return 1.0


def test_sources_can_leave_out_the_constant_text(monkeypatch):
    monkeypatch.setattr(D, "chat", lambda tok, record, question: [0])
    monkeypatch.setattr(D, "divergence", lambda tok, own, other: ([], 1, 2))
    monkeypatch.setattr(D.S, "score", lambda text, probe: text == probe["gold"])
    fams = []
    for name in ("f0", "f1"):
        versions = [
            {
                "record": f"{name} {gold} " + "x" * 64,
                "probes": [
                    {"probe_id": name, "kind": "lookup", "question": "q", "gold": gold}
                ],
            }
            for gold in ("Bergen", "Odense")
        ]
        fams.append({"family_id": name, "versions": versions})
    with pytest.raises(AssertionError):
        D.run_arm(_ExactRows(), fams)
    sources = ("correct", "swapped", "wrong")
    rows = D.run_arm(_ExactRows(), fams, sources)
    assert len(rows) == 12 and {r["source"] for r in rows} == set(sources)
    s = D.summarize(rows, sources)
    assert sorted(s) == sorted(
        sources + ("margin_items",) + ("margin_positive_under_both_sources",)
    )
    assert s["correct"]["pairs_correct"] == 2 and s["swapped"]["pairs_correct"] == 2
    assert s["wrong"]["answers"] == 4
