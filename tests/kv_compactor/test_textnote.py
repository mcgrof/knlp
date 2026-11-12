#!/usr/bin/env python3
"""The note writer in several turns, with a stub in the place of the
model: the talk it builds, the lines it drops, and the budget it
keeps."""

import pytest
import transformers

from research.kv_compactor import textnote as N

REAL = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained(
            REAL[0], revision=REAL[1], local_files_only=True
        )
    except Exception as err:  # the tokenizer is not in the local cache
        pytest.skip(f"no local tokenizer: {err}")


def test_fresh_drops_a_line_that_came_before():
    seen = set()
    assert N.fresh("Born 1965.\nHb 10.1 g/dL.", seen) == "Born 1965.\nHb 10.1 g/dL."
    assert N.fresh("born  1965.\nCRP 0.8 mg/L.", seen) == "CRP 0.8 mg/L."
    assert N.fresh("CRP 0.8 mg/L.", seen) == ""


def test_turns_end_with_an_open_writer_turn(tok):
    one = N.turns(tok, "RECORD", ["ask"])
    assert one == N.chat(tok, "RECORD", "ask")
    three = N.turns(tok, "RECORD", ["ask", "notes one", "go on"])
    text = tok.decode(three)
    assert text.index("RECORD") < text.index("ask") < text.index("notes one")
    assert text.index("notes one") < text.index("go on")
    assert three[-len(one) // 4 :] == one[-len(one) // 4 :]
    with pytest.raises(AssertionError):
        N.turns(tok, "RECORD", ["ask", "notes one"])


def test_more_asks_again_until_the_budget_is_used(tok, monkeypatch):
    said = []
    lines = [f"Fact {i} is value {i * 7}." for i in range(400)]

    def stub(model, ids, max_new, eos):
        said.append(tok.decode(ids))
        at = 10 * (len(said) - 1)
        # each turn repeats one earlier line and then adds ten new ones
        text = "\n".join(lines[max(0, at - 1) : at + 10])
        return tok.encode(text, add_special_tokens=False)[:max_new]

    monkeypatch.setattr(N, "compose", stub)
    budget = 300
    out = N.written_more(tok, None, set(), "RECORD", budget)
    assert len(said) > 1, "the writer was not asked to go on"
    assert "Continue the notes" in said[1] and lines[0] in said[1]
    got = out.splitlines()
    assert len(got) == len(set(got)), "a line came twice"
    assert got[:12] == lines[:12]
    assert N._count(tok, out) <= budget + N.TURNS


def test_more_stops_when_the_writer_has_nothing_new(tok, monkeypatch):
    calls = []

    def stub(model, ids, max_new, eos):
        calls.append(1)
        return tok.encode("Born 1965.\nHb 10.1 g/dL, CRP 0.8 mg/L, TSH 1.42.")

    monkeypatch.setattr(N, "compose", stub)
    out = N.written_more(tok, None, set(), "RECORD", 2048)
    assert len(calls) == 2
    assert out == "Born 1965.\nHb 10.1 g/dL, CRP 0.8 mg/L, TSH 1.42."


def test_carry_shows_the_notes_so_far_and_keeps_the_titles(tok, monkeypatch):
    record = "Note 1 of 2\n\nFirst body.\n\nNote 2 of 2\n\nSecond body."
    asked = []

    def stub(model, ids, max_new, eos):
        asked.append(tok.decode(ids))
        text = "Shared line.\n" + f"Line of part {len(asked)}."
        return tok.encode(text, add_special_tokens=False)[:max_new]

    monkeypatch.setattr(N, "compose", stub)
    out = N.written_carry(tok, None, set(), record, 200)
    assert len(asked) == 2
    assert "Notes so far" not in asked[0] and "First body." in asked[0]
    assert "Notes so far" in asked[1] and "Line of part 1." in asked[1]
    assert "Second body." in asked[1] and "First body." not in asked[1]
    assert out == (
        "Note 1 of 2\n\nShared line.\nLine of part 1.\n\n"
        "Note 2 of 2\n\nLine of part 2."
    )
