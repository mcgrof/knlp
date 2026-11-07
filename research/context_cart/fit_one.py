# SPDX-License-Identifier: MIT
"""Inputs for the one-source writer fit test.

The writer is trained to imitate a trained native cartridge rather than
the full source text, and to give verified answers to a few training
tasks. This module builds both kinds of training element and the
prepared manifest that ``distill.train`` reads:

- ``capture_teacher`` replaces a Self-Study conversation's stored targets
  (captured from the full-source teacher) with the frozen reader's top-k
  next-token log-probabilities when the native cartridge is its prefix.
  The log-probabilities come from the full softmax, so the retained mass
  is the true mass of the top-k entries, not a renormalised list.
- ``answer_element`` turns a verified answer generated with the native
  cartridge into an element with one-hot targets (log-probability 0).
  With ``span="final"`` only the final answer is scored: everything after
  the closing think tag, through the end-of-turn token. That span can be
  copied from the thinking, which already states the facts, so it does
  not require the cartridge to hold them. ``span="reply"`` scores the
  whole generation, thinking included, so the first mention of each fact
  must come from the cartridge.

Both element kinds are scored by ``distill.topk_loss`` unchanged.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import cas_bridge as B
from . import model as M
from . import runs as R
from . import selfstudy as S

THINK_END = 151668  # ``</think>``


@torch.no_grad()
def capture_teacher(
    reader: M.Reader,
    prefix: list[tuple[torch.Tensor, torch.Tensor]],
    start: int,
    elements: list[S.Element],
    k: int = S.TOP_K,
) -> tuple[list[S.Element], dict[str, Any]]:
    """The same conversations with targets taken from the reader under
    ``prefix``: for every scored token, the top-``k`` ids and their
    log-probabilities under the full softmax. Also reports the mean
    retained mass and how often the new top-1 equals the stored one."""
    device = reader.device
    out, mass, agree, tokens = [], 0.0, 0, 0
    for element in elements:
        ids = torch.tensor([element.input_ids], dtype=torch.long, device=device)
        hidden, _ = reader.forward(prefix, ids, torch.ones_like(ids), start)
        positions = torch.tensor(element.target_positions, device=device) - 1
        logits = reader.model.lm_head(hidden[0, positions]).float()
        logp = torch.log_softmax(logits, dim=-1)
        top_lp, top_ids = logp.topk(k, dim=-1)
        new_ids = top_ids.cpu().numpy().astype(np.int64)
        new_lps = top_lp.cpu().numpy().astype(np.float32)
        old_top = element.target_ids[
            np.arange(len(new_ids)), element.target_logprobs.argmax(1)
        ]
        agree += int((new_ids[:, 0] == old_top).sum())
        mass += float(np.exp(new_lps.astype(np.float64)).sum(1).sum())
        tokens += len(new_ids)
        out.append(
            dataclasses.replace(element, target_ids=new_ids, target_logprobs=new_lps)
        )
    return out, {
        "elements": len(out),
        "tokens": tokens,
        "retained_mass_mean": mass / max(tokens, 1),
        "top1_agreement_with_stored": agree / max(tokens, 1),
    }


def load_evaluator(path: Path) -> Any:
    """The answer evaluator as a module, so training prompts are built by
    the same function that builds the scored prompts."""
    spec = importlib.util.spec_from_file_location("cas_eval_batched", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answer_element(
    prompt_ids: list[int],
    generated_ids: list[int],
    stop_token: int,
    row_index: int,
    prompt: str,
    note_id: str,
    span: str = "final",
) -> S.Element:
    """One verified answer as a training element. ``generated_ids`` is the
    answer as the evaluator recorded it, without its stop token; the
    scored span ends with ``stop_token`` and starts after the last
    ``</think>`` (``span="final"``) or at the first generated token
    (``span="reply"``)."""
    if span not in ("final", "reply"):
        raise ValueError(f"unknown answer span {span!r}")
    if THINK_END not in generated_ids:
        raise ValueError(f"{note_id}: the answer never closes its thinking")
    close = len(generated_ids) - 1 - generated_ids[::-1].index(THINK_END)
    input_ids = list(prompt_ids) + list(generated_ids) + [int(stop_token)]
    first = len(prompt_ids) + (close + 1 if span == "final" else 0)
    positions = list(range(first, len(input_ids)))
    if not positions:
        raise ValueError(f"{note_id}: empty answer span")
    target_ids = np.asarray([[input_ids[p]] for p in positions], dtype=np.int64)
    return S.Element(
        row_index=row_index,
        prompt=prompt,
        input_ids=input_ids,
        target_positions=positions,
        target_ids=target_ids,
        target_logprobs=np.zeros((len(positions), 1), dtype=np.float32),
        truncated=False,
        kind="answer",
        note_id=note_id,
    )


def answer_elements(
    tokenizer: Any,
    evaluator: Any,
    tasks: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    span: str = "final",
) -> tuple[list[S.Element], list[dict[str, Any]]]:
    """For each task, the first correct generation in ``raw_rows`` (run
    order) as an answer element; the record says which run was used."""
    by_row: dict[Any, list[dict[str, Any]]] = {}
    for row in sorted(raw_rows, key=lambda r: r["run"]):
        by_row.setdefault(row["row"], []).append(row)
    elements, used = [], []
    for index, task in enumerate(tasks):
        chosen = next((r for r in by_row.get(task["row"], []) if r["correct"]), None)
        if chosen is None:
            raise ValueError(f"task {task['row']}: no correct generation")
        if chosen.get("token_ids") is None or chosen.get("stop_token") is None:
            raise ValueError(f"task {task['row']}: generation lacks token ids")
        prompt_ids = list(evaluator.task_prompt_ids(tokenizer, task["question"]))
        element = answer_element(
            prompt_ids,
            [int(t) for t in chosen["token_ids"]],
            int(chosen["stop_token"]),
            index,
            task["question"],
            str(task["row"]),
            span,
        )
        elements.append(element)
        used.append(
            {
                "row": task["row"],
                "family": task.get("family"),
                "run": chosen["run"],
                "answer": chosen.get("answer"),
                "scored_tokens": element.scored_tokens,
                "sequence_tokens": len(element.input_ids),
            }
        )
    return elements, used


def sample_groups(rows: list[dict[str, Any]], groups: int, seed: int) -> list[int]:
    """Row indices, one per distinct first user prompt, for ``groups``
    prompt groups drawn with ``seed``; all groups when fewer exist."""
    import random

    first: dict[str, int] = {}
    for i, row in enumerate(rows):
        prompt = next(
            (m["content"] for m in row["messages"] if m["role"] == "user"), ""
        )
        first.setdefault(prompt, i)
    keys = sorted(first)
    random.Random(seed).shuffle(keys)
    return sorted(first[k] for k in keys[:groups])


def prepare_one(
    out_dir: Path,
    tokenizer: Any,
    reader: M.Reader,
    patient: str,
    record: Path,
    reference: Path,
    train_parquet: Path,
    dev_parquet: Path,
    wrong_patient: str,
    wrong_record: Path,
    train_groups: int,
    dev_groups: int,
    seed: int,
    max_tokens: int,
    answers: list[S.Element] | None,
    dtype: torch.dtype,
    repeat_check: int = 0,
) -> dict[str, Any]:
    """Write the manifest and elements of a one-source writer screen whose
    teacher is ``reference``: Self-Study conversations with targets
    captured under the reference, an optional answer set, a held-out loss
    panel and the reference as the native control. ``repeat_check``
    captures the first that many training conversations a second time and
    fails unless both captures are bit-identical."""
    from . import distill as DS

    out_dir.mkdir(parents=True, exist_ok=True)
    cart = B.load_native_cartridge(reference, dtype=dtype)
    source = DS.record_source(patient, record, tokenizer)
    if cart.rows != source.rows:
        raise ValueError(
            f"{patient}: size rule gives {source.rows} rows, reference has {cart.rows}"
        )
    if cart.frozen_rows != 1:
        raise ValueError("reference must carry exactly one frozen sink row")
    source.native_cartridge = str(reference)
    source.native_digest = cart.file_digest
    wrong = DS.record_source(wrong_patient, wrong_record, tokenizer)
    prefix = cart.prefix(reader.device)
    captured: dict[str, Any] = {}
    splits: dict[str, Any] = {}
    for name, path, groups in (
        ("train", train_parquet, train_groups),
        ("dev", dev_parquet, dev_groups),
    ):
        rows = S.read_rows(path)
        chosen = sample_groups(rows, groups, seed)
        stored = [S.element_from_row(rows[i], i, max_tokens, tokenizer) for i in chosen]
        truncated = sum(e.truncated for e in stored)
        if truncated:
            raise ValueError(f"{name}: {truncated} conversations exceed {max_tokens}")
        elements, stats = capture_teacher(reader, prefix, cart.reader_start, stored)
        if name == "train" and repeat_check:
            again, _ = capture_teacher(
                reader, prefix, cart.reader_start, stored[:repeat_check]
            )
            same = all(
                np.array_equal(a.target_ids, b.target_ids)
                and np.array_equal(a.target_logprobs, b.target_logprobs)
                for a, b in zip(elements, again)
            )
            stats["repeat_check"] = {"elements": len(again), "bit_identical": same}
            if not same:
                raise RuntimeError("two captures of the same histories differ")
        file = f"{patient}_{'train' if name == 'train' else 'holdout'}.pt"
        DS.save_elements(out_dir / file, elements)
        captured[name] = stats | {"file": file, "digest": R.file_digest(out_dir / file)}
        splits[name] = {
            "parquet": str(path),
            "parquet_digest": M.sha256_file(path),
            "rows": len(rows),
            "chosen_rows": chosen,
            "scored_tokens": sum(e.scored_tokens for e in elements),
            "max_sequence_tokens": max(len(e.input_ids) for e in elements),
        }
    panels = {f"{patient}_holdout": f"{patient}_holdout.pt"}
    panel_patients = {f"{patient}_holdout": patient}
    if answers:
        DS.save_elements(out_dir / f"{patient}_answers.pt", answers)
        panels[f"{patient}_answers"] = f"{patient}_answers.pt"
        panel_patients[f"{patient}_answers"] = patient
    sink_cart = cart
    prepared = {
        "teacher": "native_cartridge",
        "reference": {
            "path": str(reference),
            "file_digest": cart.file_digest,
            "native_tensor_digest": B.digest_native(cart),
            "rows": cart.rows,
        },
        "records": {patient: str(record), wrong_patient: str(wrong_record)},
        "train_patients": [patient],
        "selection_patient": patient,
        "wrong_source_patient": wrong_patient,
        "selection_panel": f"{patient}_holdout",
        "panels": panels,
        "panel_patients": panel_patients,
        "answers_file": f"{patient}_answers.pt" if answers else None,
        "controls": {f"native_{patient}": str(reference)},
        "sink": {
            "patient": patient,
            "path": str(reference),
            "native_tensor_digest": B.digest_native(sink_cart),
        },
        "sources": {
            patient: dataclasses.asdict(source),
            wrong_patient: dataclasses.asdict(wrong),
        },
        "memory_bank_rows": source.content_rows,
        "splits": splits,
        "captured": captured,
        "max_reader_tokens": max_tokens,
        "seed": seed,
    }
    R.dump_json(out_dir / "prepared.json", prepared)
    return prepared
