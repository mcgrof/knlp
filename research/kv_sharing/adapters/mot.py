# SPDX-License-Identifier: GPL-2.0
"""Keep the pinned author evaluation separate from the modified diagnostic."""

import re
from statistics import fmean

from .common import check, integer, jsonl, path, score, sha256

_TASKS = {
    "BoolQ/validation": "boolq",
    "PubMedQA/pqa_labeled/train": "pubmedqa",
    "MMLU-Redux/test": "mmlu_redux",
    "SQuAD-v1.1/validation": "squad_v1_1",
    "NewsQA/validation": "newsqa",
}


def validate(algorithm_id, params):
    required = ("source", "checkpoint")
    if algorithm_id == "knlp_modified_mot":
        required += ("data_manifest",)
        if "anchor_records" in params or "checkpoint_file_sha256" in params:
            required += ("anchor_records",)
            if not re.fullmatch(
                r"[a-f0-9]{64}", str(params.get("checkpoint_file_sha256"))
            ):
                raise ValueError(
                    "four-arm attribution needs the checkpoint file SHA-256"
                )
        check(
            algorithm_id,
            "knlp_modified_mot",
            params,
            required,
            ("checkpoint_file_sha256",),
        )
    else:
        check(algorithm_id, "mot", params, required)
    for key in required:
        path(params[key])


def _metric(task):
    return "f1" if task in ("squad_v1_1", "newsqa") else "accuracy"


def _author_rows(file):
    # The pinned author evaluator exports per-edge aggregates via eval.log.
    # A second edge would mix both directions. Reject ambiguous output.
    rows = {}
    task = None
    for line in file.read_text(encoding="utf-8").splitlines():
        heading = re.search(r"===== (.+?) =====$", line)
        if heading:
            task = _TASKS.get(heading[1])
        match = re.search(
            r"\| (accuracy|f1)=([\d.]+) \| native_\1=([\d.]+) \| count=(\d+)$",
            line,
        )
        if match:
            if not task or task in rows or _metric(task) != match[1]:
                raise ValueError("unexpected or repeated MoT task")
            rows[task] = score(
                task,
                match[1],
                integer(int(match[4]), 1, 100),
                float(match[3]),
                float(match[2]),
            )
    if set(rows) != set(_TASKS.values()):
        raise ValueError("incomplete MoT evaluator log")
    return list(rows.values())


def _modified(summary, directory, attribution):
    if not summary["operational_complete"] or set(summary["aggregates"]) != set(
        _TASKS.values()
    ):
        raise ValueError("incomplete modified MoT run")
    file = directory / (
        "ATTRIBUTION_RECORDS.jsonl" if attribution else "PAIRED_RECORDS.jsonl"
    )
    if sha256(file) != summary["raw_records_sha256"]:
        raise ValueError("MoT evidence digest mismatch")
    records = jsonl(file)
    if len(records) != 500 or len({r["item_id"] for r in records}) != 500:
        raise ValueError("expected 500 unique items")
    rows = []
    controls = {}
    for task, aggregate in summary["aggregates"].items():
        items = [r for r in records if r["task"] == task]
        if not aggregate["operational_complete"] or len(items) != 100:
            raise ValueError("incomplete MoT task")
        if attribution:
            native, candidate = [
                fmean(r["arms"][key]["score"] for r in items) for key in ("N", "T")
            ]
            controls[task] = {
                "replay": aggregate["arm_means"]["R"],
                "native_injection": aggregate["arm_means"]["O"],
                "translation_minus_replay_ci95": aggregate["paired_differences"]["T-R"][
                    "paired_cluster_bootstrap_95_ci"
                ],
            }
        else:
            native, candidate = [
                fmean(r[key]["score"] for r in items) for key in ("native", "candidate")
            ]
            controls[task] = {"difference_ci95": aggregate["paired_bootstrap_95_ci"]}
        # Do not bootstrap per item. The source analysis resamples clusters.
        rows.append(score(task, _metric(task), len(items), native, candidate))
    return {
        "rows": rows,
        "diagnostics": {
            "controls": controls,
            "raw_sha256": summary["raw_records_sha256"],
            "scope": "diagnostic",
            "attribution": attribution,
        },
    }


def run(algorithm_id, params, out):
    validate(algorithm_id, params)
    from research.kv_translate.mot_author import runner

    source = path(params["source"])
    receipt = runner.inspect_source(source)
    runner._require_valid_source(receipt)
    expected = runner.UPSTREAM_SHA if algorithm_id == "mot" else runner.MODIFIED_MOT_SHA
    if receipt["actual_sha"] != expected:
        raise ValueError("wrong MoT variant")
    work = out / "mot"
    work.mkdir()
    if algorithm_id == "mot":
        # Do not inherit an unrelated Kconfig file in the worker directory.
        config = work / "empty.config"
        config.write_text("")
        status = runner.main(
            [
                "--config",
                str(config),
                "--source",
                str(source),
                "--output",
                str(work),
                "eval",
                "--checkpoint",
                params["checkpoint"],
            ]
        )
        if status:
            raise RuntimeError(f"MoT evaluator exited with status {status}")
        rows = _author_rows(work / "evaluation" / "eval.log")
        return {
            "rows": rows,
            "diagnostics": {"upstream": expected, "aggregate_only": True},
        }
    args = {
        "source": source,
        "checkpoint": path(params["checkpoint"]),
        "data_manifest": path(params["data_manifest"]),
        "output": work,
    }
    attribution = "anchor_records" in params
    if attribution:
        summary = runner.run_attribution_eval(
            **args,
            anchor_records=path(params["anchor_records"]),
            checkpoint_file_sha256=params["checkpoint_file_sha256"],
        )
    else:
        summary = runner.run_capped_diagnostic_eval(**args)
    result = _modified(summary, work, attribution)
    result["diagnostics"]["upstream"] = expected
    return result
