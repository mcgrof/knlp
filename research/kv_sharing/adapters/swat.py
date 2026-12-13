# SPDX-License-Identifier: GPL-2.0
"""Paired scores from the pinned, external Swarm Telepathy experiment."""

import json
from pathlib import Path

from .common import check, fraction, integer, path, row

_TASKS = ("hellaswag", "hotpotqa", "squad", "musique")
_LIMITS = {
    "reconstruction_steps": (1, 5000),
    "task_steps": (1, 24000),
    "context": (64, 32768),
    "eval_context": (64, 32768),
    "samples": (1, 10000),
    "seed": (0, 2**31 - 1),
}


def validate(algorithm_id, params):
    dirs = ("upstream", "sender", "receiver")
    check(algorithm_id, "swat", params, dirs, (*_LIMITS, "tasks"))
    for key in dirs:
        path(params[key])
    if params["sender"] == params["receiver"]:
        raise ValueError("SwaT requires distinct models")
    for key in _LIMITS.keys() & params.keys():
        integer(params[key], *_LIMITS[key])
    tasks = params.get("tasks", list(_TASKS))
    if (
        not isinstance(tasks, list)
        or not tasks
        or any(task not in _TASKS for task in tasks)
        or len(tasks) != len(set(tasks))
    ):
        raise ValueError("expected distinct SwaT tasks")


def _scores(file, metric):
    # Preserve the release's key. Fail if dict construction would lose rows.
    scores = {}
    for record in json.loads(file.read_text())["rows"]:
        key = (record["id"], record["index"])
        if key in scores:
            raise ValueError("duplicate SwaT example")
        scores[key] = (
            float(record["grade"] == "correct")
            if metric == "accuracy"
            else fraction(record["grade_result"][metric])
        )
    return scores


def _read(run_dir, tasks, benchmarks):
    output = Path(
        json.loads((run_dir / "config.json").read_text())["eval"]["output_dir"]
    )
    stats = json.loads((run_dir / "paired.json").read_text())
    rows = []
    for task in tasks:
        metric = benchmarks[task][1]
        native, mapped = [
            _scores(output / f"{task}_{arm}.json", metric)
            for arm in ("vanilla", "renderer")
        ]
        if native.keys() != mapped.keys() or len(native) != stats[task]["examples"]:
            raise ValueError("mismatched SwaT evaluation rows")
        rows.append(row(task, metric, [(native[i], mapped[i]) for i in native]))
    return rows


def run(algorithm_id, params, out):
    validate(algorithm_id, params)
    import torch
    from research.kv_translate import swat

    if torch.cuda.device_count() < 2 or torch.version.hip:
        raise RuntimeError("the SwaT training recipe requires two CUDA devices")
    work = out / "swat"
    work.mkdir()
    tasks = params.get("tasks", list(_TASKS))
    argv = ["--run", str(work.resolve())]
    for key, value in params.items():
        if key != "tasks":
            argv.extend(["--" + key.replace("_", "-"), str(value)])
    swat.main([*argv, "--tasks", *tasks])
    return {
        "rows": _read(work, tasks, swat.BENCHMARKS),
        "diagnostics": {
            "upstream": swat.UPSTREAM,
            "reconstruction_steps": params.get("reconstruction_steps", 1000),
            "task_steps": params.get("task_steps", 2000),
            "seed": params.get("seed", 44),
        },
    }
