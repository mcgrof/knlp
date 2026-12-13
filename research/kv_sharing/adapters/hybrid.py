# SPDX-License-Identifier: GPL-2.0
"""One-hop quality oracle. Full receiver prefill supplies the bottom layers."""

import json
from collections import defaultdict
from statistics import fmean

from .common import check, fraction, integer, jsonl, path, row, sha256


def validate(algorithm_id, params):
    check(
        algorithm_id,
        "knlp_hybrid",
        params,
        ("rows", "translator", "direction", "layers"),
    )
    path(params["rows"])
    path(params["translator"])
    if params["direction"] not in ("4b-to-8b", "8b-to-4b"):
        raise ValueError("expected a Qwen3 direction")
    if integer(params["layers"], 2, 12) not in (2, 4, 8, 12):
        raise ValueError("supported layer counts are 2, 4, 8 and 12")


def _replace(mapped, exact, count):
    keys, values = mapped
    if not 0 < count < len(keys) or len(keys) != len(values) or len(keys) != len(exact):
        raise ValueError("invalid hybrid cache depth")
    for i, (key, value) in enumerate(exact[:count]):
        if key.shape != keys[i].shape or value.shape != values[i].shape:
            raise ValueError("receiver cache geometry mismatch")
        keys[i], values[i] = key, value
    return keys, values


def _rows(records, direction):
    grouped = defaultdict(list)
    seen = set()
    for record in records:
        key = (record["conversation_id"], record["turn"])
        if key in seen:
            raise ValueError("duplicate CoQA turn")
        seen.add(key)
        grouped[key[0]].append(record)
    result = []
    for arm in ("translated", "hybrid"):
        pairs = [
            [fmean(fraction(r[side]) for r in group) for side in ("native", arm)]
            for group in grouped.values()
        ]
        result.append(row(f"coqa_{direction}_{arm}", "f1", pairs))
    return result


def run(algorithm_id, params, out):
    validate(algorithm_id, params)
    import torch
    from transformers import AutoTokenizer
    from research.kv_translate.published import kv_lingo_onehop_runner as runner
    from research.kv_translate.published.capture import cache_layers

    direction = params["direction"]
    checkpoint = path(params["translator"])
    if runner.artifact_direction(checkpoint) != direction:
        raise ValueError("wrong translator direction")
    rows = jsonl(path(params["rows"]))
    for item in rows:
        if (
            item["schema"] != "kv_lingo_onehop_row_v1"
            or runner.token_sha256(item["token_ids"]) != item["token_ids_sha256"]
            or len(item["token_ids"]) - 1 != item["prefix_tokens"]
            or item["prefix_tokens"] < 1
        ):
            raise ValueError("invalid frozen one-hop input")
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-4B", revision=runner.PINS["Qwen/Qwen3-4B"], local_files_only=True
    )
    models = runner.load_models("cuda")
    source, target = (models[k] for k in direction.split("-to-"))
    translator, _ = runner.load_translator(checkpoint, "cuda")
    records = []
    with torch.inference_mode(), (out / "hybrid.jsonl").open("x") as stream:
        for item in rows:
            ids = item["token_ids"]
            prefix = torch.tensor([ids[:-1]], dtype=torch.long, device="cuda")
            span = runner.capture_pre_norm_span(source, prefix)
            # This is an upper-layer translation quality experiment. The
            # measured work includes a real full native prefill for the oracle.
            exact = cache_layers(
                target.model(input_ids=prefix, use_cache=True).past_key_values
            )

            def repaired(span, receiver, positions):
                return _replace(
                    translator(span, receiver, positions), exact, params["layers"]
                )

            generated = {
                "native": runner.native_generate(
                    tokenizer, target, ids, runner.coqa.MAX_NEW_TOKENS
                ),
                "translated": runner.translated_generate(
                    tokenizer, target, translator, ids, span
                ),
                "hybrid": runner.translated_generate(
                    tokenizer, target, repaired, ids, span
                ),
            }
            record = {
                "conversation_id": item["conversation_id"],
                "turn": item["turn"],
                "token_ids_sha256": item["token_ids_sha256"],
                **{
                    name: runner.coqa.turn_score(item["references"], answer["answer"])[
                        "f1"
                    ]
                    for name, answer in generated.items()
                },
            }
            stream.write(
                json.dumps({**record, "generated": generated}, allow_nan=False) + "\n"
            )
            records.append(record)
            del span, exact
    return {
        "rows": _rows(records, direction),
        "diagnostics": {
            "quality_oracle_only": True,
            "scope": "oracle",
            "layers": params["layers"],
            "translator_sha256": sha256(checkpoint),
            "rows_sha256": sha256(path(params["rows"])),
        },
    }
