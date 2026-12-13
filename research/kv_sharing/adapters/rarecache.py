# SPDX-License-Identifier: GPL-2.0
"""Run the fixed 50% RaReCache screen with the pinned external reproduction."""

import json
import os
import subprocess
import sys
from statistics import fmean

from .common import check, jsonl, path, row, sha256

_COMMIT = "9b0bfe161094f482c9783850c1a4e174cd54f6d5"
_ADMISSION = "a33e7637f462cf51132d1427bcb40d753c7a378b4e23e80d2276ad0cca5c1c5a"
_ITEMS = 1319
_SHARDS = 4
_INPUTS = {
    "test": ("inputs/TEST.jsonl", "test_inputs"),
    "mechanics": ("prior/MECHANICS.json", "mechanics"),
    "input-manifest": ("inputs/MANIFEST.json", "input_manifest"),
    "protocol": ("PROTOCOL.json", "protocol"),
    "source-provenance": ("SOURCE_PROVENANCE.json", "source_provenance"),
    "pilot": ("prior/PILOT.json", "pilot"),
    "pilot-raw": ("prior/PILOT.raw.jsonl", "pilot_raw"),
    "native-reference": ("prior/NATIVE_SCORE_VECTORS.json", "native_reference"),
    "native-gate": ("prior/NATIVE_GATE.json", "native_gate"),
    "budget-preflight": ("PREFLIGHT.json", "budget_preflight"),
}


def validate(algorithm_id, params):
    check(
        algorithm_id,
        "rarecache",
        params,
        ("checkout", "campaign", "reference", "mapper"),
    )
    for value in params.values():
        path(value)


def _require_hash(file, digest):
    if sha256(file) != digest:
        raise ValueError(f"RaReCache input mismatch for {file.name}")


def _prepare(checkout, campaign, reference, mapper):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()

    if git("rev-parse", "HEAD") != _COMMIT or git("status", "--porcelain"):
        raise ValueError("expected the clean, pinned RaReCache checkout")
    admission = campaign / "TREATMENT_ADMISSION.json"
    _require_hash(admission, _ADMISSION)
    hashes = json.loads(admission.read_text())["hashes"]
    _require_hash(mapper, hashes["mapper"])
    inputs = {"admission": admission, "mapper": mapper}
    for flag, (filename, key) in _INPUTS.items():
        inputs[flag] = campaign / filename
        _require_hash(inputs[flag], hashes[key])
    provenance = json.loads(inputs["source-provenance"].read_text())
    for relative, digest in provenance["files"].items():
        _require_hash(checkout / relative, digest)
    artifacts = json.loads(inputs["protocol"].read_text())["artifacts"]
    previous = {}
    for arm, directory in (
        ("native_raw", reference),
        ("rank30_raw", reference / "treatments"),
    ):
        previous[arm] = []
        for name, digest in sorted(artifacts[arm].items()):
            _require_hash(directory / name, digest)
            previous[arm].append(directory / name)
    return inputs, previous


def _verify_shard(index, raw, receipt):
    data = json.loads(receipt.read_text())
    count = len(range(index, _ITEMS, _SHARDS))
    expected = {
        "schema": "rarecache_evaluation_shard_receipt_v1",
        "admission_sha256": _ADMISSION,
        "source_commit": _COMMIT,
        "arms": ["rank50", "uniform50"],
        "shard_count": _SHARDS,
        "shard_index": index,
        "assigned_items": count,
        "raw_sha256": sha256(raw),
    }
    if (
        any(data.get(k) != v for k, v in expected.items())
        or len(jsonl(raw)) != 2 * count
    ):
        raise ValueError("invalid RaReCache shard receipt or incomplete paired outputs")


def _results(summary, vectors):
    arms = ("native", "rank30", "rank50", "uniform50")
    values = vectors["vectors"]["v2"]
    if (
        summary["schema"] != "rarecache_fixed50_summary_v1"
        or summary["primary_scorer"] != "explicit_final_v2"
        or vectors["schema"] != "rarecache_fixed50_score_vectors_v1"
        or summary["items"] != _ITEMS
        or vectors["items"] != _ITEMS
        or set(values) != set(arms)
    ):
        raise ValueError("unexpected RaReCache cohort, scorer or arm set")
    for arm, scores in values.items():
        if (
            len(scores) != _ITEMS
            or not all(type(v) is int and v in (0, 1) for v in scores)
            or sum(scores) != summary["by_arm"][arm]["correct"]["v2"]
        ):
            raise ValueError("RaReCache vector disagrees with scorer")
    return {
        "rows": [
            row("gsm8k", "explicit_final_v2", zip(values["native"], values["rank50"]))
        ],
        "diagnostics": {
            "scope": "exposed development set, archived native and rank30 controls",
            "runner_commit": _COMMIT,
            "admission_sha256": _ADMISSION,
            "rank30_accuracy": fmean(values["rank30"]),
            "uniform50_accuracy": fmean(values["uniform50"]),
            "official_gates": summary["gates"],
            "official_comparisons": summary["comparisons"],
        },
    }


def run(algorithm_id, params, out):
    validate(algorithm_id, params)
    config = {key: path(value) for key, value in params.items()}
    inputs, prior = _prepare(**config)
    work = out.resolve() / "rarecache"
    work.mkdir()

    def execute(module, *args):
        subprocess.run(
            [sys.executable, "-m", "research.kv_translate.published." + module, *args],
            check=True,
            cwd=config["checkout"],
            env={**os.environ, "PYTHONPATH": ".", "HF_HUB_OFFLINE": "1"},
        )

    flags = [arg for name, value in inputs.items() for arg in ("--" + name, value)]
    outputs = []
    for index in range(_SHARDS):
        raw = work / f"FIXED50_RAW_{index}.jsonl"
        receipt = work / f"FIXED50_RECEIPT_{index}.json"
        execute(
            "rarecache_runner",
            "evaluate",
            *flags,
            "--arms",
            "rank50",
            "uniform50",
            "--shard-index",
            str(index),
            "--shard-count",
            str(_SHARDS),
            "--max-tokens",
            "1024",
            "--static-decode",
            "--out",
            raw,
            "--receipt",
            receipt,
        )
        _verify_shard(index, raw, receipt)
        outputs.append(raw)
    summary = work / "SUMMARY.json"
    vectors = work / "SCORE_VECTORS.json"
    execute(
        "rarecache_budget",
        "score",
        "--protocol",
        inputs["protocol"],
        "--test",
        inputs["test"],
        "--native-raw",
        *prior["native_raw"],
        "--rank30-raw",
        *prior["rank30_raw"],
        "--new-raw",
        *outputs,
        "--out",
        summary,
        "--vectors-out",
        vectors,
    )
    return _results(json.loads(summary.read_text()), json.loads(vectors.read_text()))
