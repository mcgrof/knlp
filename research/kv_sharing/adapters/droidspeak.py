# SPDX-License-Identifier: GPL-2.0
"""Profile DroidSpeak and score the selected interval on disjoint HotpotQA rows."""

import json
import math
import re
from statistics import fmean

from . import integrity
from .common import check, integer, jsonl, path, row, sha256

_HOTPOTQA = "a0005ab2a1bc2ac3a70352dccbf96cccc4e0aac6bb677f6a55180fa51b92ef6f"
_DEFAULTS = {
    "sender_model": "Qwen/Qwen2.5-0.5B",
    "receiver_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "profile_samples": 2,
    "eval_samples": 4,
    "max_context_tokens": 2048,
    "max_new_tokens": 16,
    "seed": 20261013,
}


def validate(algorithm_id, params):
    check(
        algorithm_id,
        "droidspeak",
        params,
        ("dataset", "sender_revision", "receiver_revision"),
        (
            *_DEFAULTS,
            "sender_adapter",
            "sender_adapter_revision",
            "receiver_adapter",
            "receiver_adapter_revision",
            "prefix_bank",
            "prefix_bank_sha256",
        ),
    )
    integrity.validate(params)
    path(params["dataset"])
    cfg = {**_DEFAULTS, **params}
    for key, value in cfg.items():
        if key.endswith(("_model", "_adapter")) and not re.fullmatch(
            r"[\w-]+/[\w-][\w.-]*", str(value)
        ):
            raise ValueError("expected a Hub model or adapter identifier")
        if key.endswith("_revision") and not re.fullmatch(r"[a-f0-9]{40}", str(value)):
            raise ValueError("use a full commit SHA for every revision")
    checkpoints = []
    for side in ("sender", "receiver"):
        if (side + "_adapter" in cfg) != (side + "_adapter_revision" in cfg):
            raise ValueError("supply the adapter and its revision together")
        checkpoints.append(
            tuple(
                cfg.get(side + suffix)
                for suffix in ("_model", "_revision", "_adapter", "_adapter_revision")
            )
        )
    if checkpoints[0] == checkpoints[1]:
        raise ValueError("sender and receiver checkpoints must differ")
    for key in ("profile_samples", "eval_samples"):
        integer(cfg[key], 1, 200)
    integer(cfg["max_context_tokens"], 1, 32768)
    integer(cfg["max_new_tokens"], 1, 512)
    integer(cfg["seed"], 0, 2**32 - 1)


def _results(work, count):
    audit = json.loads((work / "full_recompute_audit.json").read_text())
    if audit["max_key_abs_error"] != 0 or audit["max_value_abs_error"] != 0:
        raise ValueError("full receiver recompute failed the cache parity check")
    summary = json.loads((work / "summary.json").read_text())
    native, chosen = "receiver_full_prefill", "droidspeak_selected"
    controls = ("direct_full_reuse", "sender_full_prefill")
    arms = {key: {} for key in (native, chosen, *controls)}
    for record in jsonl(work / "eval_samples.jsonl"):
        key, sample = record["strategy"], record["sample_id"]
        if record["phase"] != "held_out" or key not in arms or sample in arms[key]:
            raise ValueError("unexpected or duplicate DroidSpeak sample")
        arms[key][sample] = record
    if len(arms[native]) != count or any(
        x.keys() != arms[native].keys() for x in arms.values()
    ):
        raise ValueError("incomplete held-out DroidSpeak comparison")
    ids = sorted(arms[native])
    scores = {}
    timings = {}
    for key, values in arms.items():
        scores[key] = row(
            "hotpotqa", "f1", [(arms[native][i]["f1"], values[i]["f1"]) for i in ids]
        )
        times = [values[i]["ttft_s"] for i in ids]
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError("invalid local first-token timing")
        timings[key] = fmean(times)
    return {
        "rows": [
            scores[chosen],
            {
                "task": "hotpotqa",
                "metric": "local_ttft_no_transport",
                "unit": "seconds",
                "higher_is_better": False,
                "n": count,
                "native": timings[native],
                "candidate": timings[chosen],
                "pairs": [
                    [arms[native][i]["ttft_s"], arms[chosen][i]["ttft_s"]] for i in ids
                ],
            },
        ],
        "diagnostics": {
            "dataset_sha256": _HOTPOTQA,
            "selected_interval": summary["selected_interval"],
            "held_out_selected_meets_quality_budget": summary[
                "held_out_selected_meets_quality_budget"
            ],
            "full_recompute_audit": audit,
            "control_f1": {k: scores[k]["candidate"] for k in controls},
            "local_ttft_seconds": timings,
            "transport_included": False,
        },
    }


def _prefix_checks(pair, interval, cfg):
    from transformers import AutoTokenizer

    sender_tokenizer = AutoTokenizer.from_pretrained(
        cfg["sender_model"],
        revision=cfg["sender_revision"],
        local_files_only=True,
        trust_remote_code=False,
    )
    # PEFT's get_base_model returns the actual decoder with LoRA layers installed.
    receiver = (
        pair.receiver.get_base_model()
        if hasattr(pair.receiver, "get_base_model")
        else pair.receiver
    )

    def transfer(ids):
        tokens = integrity.ids_for(receiver, ids)
        cache = pair._recompute_context(tokens, pair.capture_sender(tokens), interval)
        return [(layer.keys, layer.values) for layer in cache.layers]

    checks = integrity.check(
        receiver, [sender_tokenizer, pair.tokenizer], transfer, cfg
    )
    evidence = checks["prefix_integrity"]
    evidence["sender_layers"] = pair.num_layers - interval.layer_count
    if evidence["sender_layers"] == 0 and evidence["status"] == "pass":
        # Full recomputation gives no evidence about a shared sender cache.
        evidence["status"] = "inconclusive"
    return checks


def run(algorithm_id, params, out):
    validate(algorithm_id, params)
    from research.droidspeak import run_baseline

    if sha256(path(params["dataset"])) != _HOTPOTQA:
        raise ValueError("expected the pinned LongBench HotpotQA file")
    cfg = {**_DEFAULTS, **params}
    work = out / "droidspeak"
    argv = ["--output", str(work), "--device", "cuda"]
    for key, value in cfg.items():
        if key in ("prefix_bank", "prefix_bank_sha256"):
            continue
        argv.extend(["--" + key.replace("_", "-"), str(value)])
    checks = {}

    def after_evaluation(pair, interval):
        checks.update(_prefix_checks(pair, interval, cfg))

    if "prefix_bank" in cfg:
        run_baseline.main(argv, after_evaluation=after_evaluation)
    else:
        run_baseline.main(argv)
    result = _results(work, cfg["eval_samples"])
    result["diagnostics"].update(checks)
    return result
