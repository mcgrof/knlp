# SPDX-License-Identifier: MIT
"""Native-teacher capture, verified-answer elements and the answer term."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from research.context_cart import cas_bridge as B
from research.context_cart import distill as DS
from research.context_cart import fit_one as F
from research.context_cart import model as M
from research.context_cart import runs as R

pytest.importorskip("peft")

from test_distill import SPEC, _element, _models, _prepared  # noqa: E402


def test_answer_element_scores_only_the_final_answer():
    prompt = [1, 2, 3]
    generated = [10, F.THINK_END, 11, 12, F.THINK_END, 13, 14]
    element = F.answer_element(prompt, generated, 99, 0, "q", "r1")
    assert element.input_ids == prompt + generated + [99]
    # after the last closing think tag through the stop token
    assert element.target_positions == [8, 9, 10]
    assert element.target_ids[:, 0].tolist() == [13, 14, 99]
    assert np.all(element.target_logprobs == 0) and element.kind == "answer"
    with pytest.raises(ValueError):
        F.answer_element(prompt, [10, 11], 99, 0, "q", "r2")


def test_answer_element_reply_span_scores_the_thinking_too():
    prompt = [1, 2, 3]
    generated = [10, F.THINK_END, 11, 12, F.THINK_END, 13, 14]
    element = F.answer_element(prompt, generated, 99, 0, "q", "r1", "reply")
    assert element.input_ids == prompt + generated + [99]
    # every generated token and the stop token
    assert element.target_positions == list(range(3, 11))
    assert element.target_ids[:, 0].tolist() == generated + [99]
    with pytest.raises(ValueError):
        F.answer_element(prompt, generated, 99, 0, "q", "r1", "thinking")


def test_answer_elements_use_the_first_correct_run():
    class Evaluator:
        @staticmethod
        def task_prompt_ids(tokenizer, question):
            return [len(question)]

    tasks = [{"row": 7, "question": "abc", "family": "f"}]
    raw = [
        {"run": 1, "row": 7, "correct": 1, "token_ids": [F.THINK_END, 5]},
        {"run": 0, "row": 7, "correct": 0, "token_ids": [F.THINK_END, 4]},
        {"run": 2, "row": 7, "correct": 1, "token_ids": [F.THINK_END, 6]},
    ]
    for row in raw:
        row["stop_token"] = 99
    elements, used = F.answer_elements(None, Evaluator, tasks, raw)
    assert used[0]["run"] == 1 and elements[0].input_ids == [3, F.THINK_END, 5, 99]
    with pytest.raises(ValueError):
        F.answer_elements(None, Evaluator, tasks, [dict(raw[1])])


def test_capture_matches_the_reader_and_is_repeatable():
    _, _, reader = _models()
    prefix = [(k.detach(), v.detach()) for k, v in B.sink_rows(reader.model, 3)]
    elements = [_element(1), _element(2)]
    first, stats = F.capture_teacher(reader, prefix, 1, elements, k=4)
    again, _ = F.capture_teacher(reader, prefix, 1, elements, k=4)
    for a, b in zip(first, again):
        assert np.array_equal(a.target_ids, b.target_ids)
        assert np.array_equal(a.target_logprobs, b.target_logprobs)
    ids = torch.tensor([elements[0].input_ids])
    hidden, _ = reader.forward(prefix, ids, torch.ones_like(ids), 1)
    logp = torch.log_softmax(reader.model.lm_head(hidden[0]).float(), -1)
    for t, pos in enumerate(elements[0].target_positions):
        top = logp[pos - 1].topk(4)
        assert first[0].target_ids[t].tolist() == top.indices.tolist()
        assert np.allclose(first[0].target_logprobs[t], top.values.numpy(), atol=1e-6)
    # the retained mass is the true top-k mass, below one
    assert 0 < stats["retained_mass_mean"] < 1
    assert stats["tokens"] == sum(e.scored_tokens for e in elements)


def test_sample_groups_takes_one_row_per_prompt():
    rows = [{"messages": [{"role": "user", "content": c}]} for c in "aabbccd"]
    chosen = F.sample_groups(rows, 3, seed=0)
    prompts = [rows[i]["messages"][0]["content"] for i in chosen]
    assert len(chosen) == 3 and len(set(prompts)) == 3
    assert chosen == sorted(chosen) and F.sample_groups(rows, 3, seed=0) == chosen
    assert len(F.sample_groups(rows, 10, seed=0)) == 4


def test_answer_term_adds_its_own_normalised_gradient():
    _, writer, reader = _models()
    source = DS.Source("p", "r", "d" * 64, [11, 12, 13, 14, 15, 16, 17], rows=4)
    sink = [(k.detach(), v.detach()) for k, v in B.sink_rows(reader.model, 3)]
    elements = [_element(2), _element(3)]
    answers = [F.answer_element([5, 6], [7, F.THINK_END, 8, 9], 1, 0, "q", "a")]
    stats = DS.shared_prefix_step(
        writer, reader, source, elements, sink, torch.float32, False, answers, 0.5
    )
    combined = {
        n: p.grad.clone() for n, p in writer.named_parameters() if p.grad is not None
    }
    assert stats["answer_tokens"] == 3 and stats["prefix_grad_norm_answer"] > 0
    assert stats["prefix_grad_norm_selfstudy"] > 0
    # the same gradient from two separate group losses
    writer.zero_grad(set_to_none=True)
    framed, start = DS.framed_prefix(writer, reader, source, sink, torch.float32, False)
    total = sum(e.scored_tokens for e in elements)
    loss = sum(DS.topk_loss(reader, framed, e, start)["loss_sum"] for e in elements)
    loss = loss / total
    answer = DS.topk_loss(reader, framed, answers[0], start)["loss_sum"]
    (loss + 0.5 * answer / 3).backward()
    for name, grad in combined.items():
        assert torch.allclose(
            grad, dict(writer.named_parameters())[name].grad, atol=1e-5
        )


def test_training_loop_with_answers(tmp_path: Path):
    spec, writer, reader = _models()
    prepared = _prepared(tmp_path, spec, reader.model)
    answers = [
        F.answer_element([5, 6], [7, F.THINK_END, 8 + i, 9], 1, i, "q", f"a{i}")
        for i in range(3)
    ]
    DS.save_elements(prepared / "a_answers.pt", answers)
    manifest = R.load_json(prepared / "prepared.json")
    manifest["answers_file"] = "a_answers.pt"
    R.dump_json(prepared / "prepared.json", manifest)
    cfg = DS.DistillConfig(
        run_dir=str(tmp_path / "run"),
        prepared_dir=str(prepared),
        mode="pilot",
        updates=2,
        examples_per_update=2,
        answers_per_update=2,
        validate_every=2,
        device="cpu",
        model=SPEC,
        seed=1,
    )
    summary = DS.train(cfg)
    rows = [
        json.loads(l)
        for l in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()
    ]
    assert summary["answer_examples"] == 3 and summary["reader_unchanged"]
    assert all(r["answer_examples"] == 2 and r["answer_tokens"] > 0 for r in rows)
    assert all(np.isfinite(r["answer_loss_per_token"]) for r in rows)
