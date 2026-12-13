# SPDX-License-Identifier: GPL-2.0
"""Retained KV-Lingo against two matched native controls in each order."""

import json
from statistics import fmean

from .common import check, fraction, integer, jsonl, path, row, sha256


def validate(algorithm_id, params):
    files = ("conversations", "forward", "reverse")
    check(
        algorithm_id,
        "kv_lingo",
        params,
        files,
        ("turns", "limit", "prefix_bank", "prefix_bank_sha256"),
    )
    if "prefix_bank" in params or "prefix_bank_sha256" in params:
        from . import integrity

        integrity.validate(params)
    for key in files:
        path(params[key])
    if params["forward"] == params["reverse"]:
        raise ValueError("two different directed checkpoints are required")
    integer(params.get("turns", 10), 2, 10)
    integer(params.get("limit", 1), 1, 10000)


def _cohort(raw, native, ids, turns):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("expected distinct conversations")
    expected = {
        (key, start, turn)
        for key in ids
        for start in ("4B", "8B")
        for turn in range(1, turns + 1)
    }

    def index(records):
        result = {
            (r["conversation_id"], r["starting_model"], r["turn"]): r for r in records
        }
        if result.keys() != expected or len(result) != len(records):
            raise ValueError(
                "missing or duplicate conversation, starting model or turn"
            )
        return result

    translated, trajectory = index(raw), index(native)
    rows = []
    for first in ("4B", "8B"):
        same, alternating = [], []
        for key in ids:
            keys = [(key, first, i) for i in range(1, turns + 1)]
            candidate = fmean(fraction(translated[k]["translated_f1"]) for k in keys)
            same.append(
                [
                    fmean(
                        fraction(translated[k]["same_transcript_native_f1"])
                        for k in keys
                    ),
                    candidate,
                ]
            )
            alternating.append(
                [
                    fmean(
                        fraction(trajectory[k]["native_trajectory_f1"]) for k in keys
                    ),
                    candidate,
                ]
            )
        # A whole conversation is one paired sampling unit.
        rows.append(row(f"coqa_{first}_same_transcript", "f1", same))
        rows.append(row(f"coqa_{first}_alternating", "f1", alternating))
    return rows


def _prefix_checks(pair, params):
    from . import integrity
    from transformers import AutoTokenizer
    from research.kv_translate.published.capture import cache_layers
    from research.kv_translate.published.kv_lingo_train import PINS

    receiver_tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-8B", revision=PINS["Qwen/Qwen3-8B"], local_files_only=True
    )

    def transfer(ids):
        pair.reset()
        pair._append_native("4B", ids)
        pair.catch_up("8B")
        return cache_layers(pair.caches["8B"])

    checks = integrity.check(
        pair.models["8B"], [pair.tokenizer, receiver_tokenizer], transfer, params
    )
    checks["prefix_integrity"]["direction"] = "4b-to-8b"
    return checks


def run(algorithm_id, params, out):
    validate(algorithm_id, params)
    import torch
    from research.kv_translate.published import (
        coqa,
        kv_lingo_coqa_runner,
        kv_lingo_eval,
    )

    work = out / "lingo"
    work.mkdir()
    turns = params.get("turns", 10)
    stories = json.loads(path(params["conversations"]).read_text())[
        : params.get("limit")
    ]
    ids = [story["id"] for story in stories]
    for name, direction in (("forward", "4b-to-8b"), ("reverse", "8b-to-4b")):
        # Only operator-trusted checkpoints. Existing translator loaders also
        # support legacy pickle artifacts with training state.
        artifact = torch.load(params[name], map_location="cpu", weights_only=False)
        if artifact["direction"] != direction:
            raise ValueError("wrong translator direction")
        del artifact
    argv = ["--out", str(work)]
    for key in ("conversations", "forward", "reverse", "turns", "limit"):
        if key in params:
            argv.extend(["--" + key, str(params[key])])
    prefix_checks = {}

    def after_evaluation(pair):
        prefix_checks.update(_prefix_checks(pair, params))

    callback = after_evaluation if "prefix_bank" in params else None
    if kv_lingo_coqa_runner.main(argv, after_evaluation=callback):
        raise RuntimeError("retained evaluation failed")
    raw = jsonl(work / "RAW.jsonl")
    native = jsonl(work / "NATIVE_TRAJECTORY.jsonl")
    rows = _cohort(raw, native, ids, turns)
    summary = json.loads((work / "RESULT.json").read_text())
    diagnostics = {
        **prefix_checks,
        "conversation_count": len(ids),
        "turns": turns,
        "peak_allocated_gib": summary["peak_allocated_gib"],
        "translated_bytes": sum(
            r["bytes_translated_cumulative"] for r in raw if r["turn"] == turns
        ),
        "input_sha256": {
            name: sha256(path(params[name]))
            for name in ("conversations", "forward", "reverse")
        },
        "equal_domain_gates": None,
    }
    if turns == 10 and set(r["domain"] for r in raw) == set(coqa.DOMAINS):
        gates = kv_lingo_eval.summarize(raw, native, bootstrap=False)
        (work / "GATES.json").write_text(json.dumps(gates, allow_nan=False))
        diagnostics["equal_domain_gates"] = {
            first: {
                control: g[control]["gates"]
                for control in (
                    "same_transcript_native",
                    "alternating_native_trajectory",
                )
            }
            for first, g in gates["starting_models"].items()
        }
    return {"rows": rows, "diagnostics": diagnostics}
