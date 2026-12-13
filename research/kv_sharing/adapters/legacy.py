# SPDX-License-Identifier: GPL-2.0
"""Expose fixed historical experiments without permitting arbitrary command lines."""

import json
from statistics import fmean
import subprocess
import sys

from ..catalog import entry, method
from .common import integer, jsonl, path, sha256

EXTRA = {
    "run_a0": "n_prompts",
    "run_a1": "calib dev eval",
    "run_a2": "calib dev eval k",
    "run_a3": "calib train eval steps hidden k",
    "run_a4": "calib eval k",
    "run_h1": "calib train eval steps hidden k_best k_bytes",
    "train_probe_distillation": "signal_result max_steps",
    "recovery_runner": "manifest conditions arm time_docs",
}
SPARSE = "sharing.run_repair_screen"


def validate(algorithm_id, params):
    name = method(algorithm_id)["entry"]
    if name == SPARSE:
        if set(params) != {"config"}:
            raise ValueError("expected frozen sparse repair config")
        path(params["config"])
        return
    allowed = {"source", "target", "ctx", "seed", "dtype", *EXTRA[name].split()}
    if name not in ("train_probe_distillation", "recovery_runner"):
        allowed.add("cont_len")
    if name == "recovery_runner":
        allowed.remove("seed")
    if not {"source", "target"} <= params.keys() <= allowed:
        raise ValueError("check source, target and runner fields")
    if name == "train_probe_distillation" and "signal_result" not in params:
        raise ValueError("missing signal result")
    if (
        name == "recovery_runner"
        and not {"manifest", "conditions", "arm"} <= params.keys()
    ):
        raise ValueError("missing replay inputs")
    for key, value in params.items():
        if key in ("manifest", "conditions", "signal_result"):
            path(value)
        elif key == "arm":
            if not isinstance(value, list) or not value:
                raise ValueError("supply named mapper artifacts")
            for arm in value:
                alias, _, file = arm.partition("=")
                if not alias.isidentifier():
                    raise ValueError("invalid arm name")
                path(file)
        elif key == "dtype":
            if value not in ("float32", "bfloat16"):
                raise ValueError("invalid runner dtype")
        elif key in ("source", "target"):
            if not isinstance(value, str) or not value or value.startswith("-"):
                raise ValueError("invalid staged model")
        else:
            integer(value, 0 if key in ("seed", "time_docs") else 1, 1000000)


def paired(rows, arm):
    def keyed(role):
        data = {}
        for row in rows:
            if row["arm"] != role:
                continue
            if row["context"] in data:
                raise ValueError("repeated evaluation context")
            data[row["context"]] = row
        return data

    baseline, candidate = keyed("target_native"), keyed(arm)
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("unpaired continuation rows")
    result = []
    for metric in ("kl", "nll", "delta_nll", "argmax_flip"):
        pairs = [[a[metric], candidate[k][metric]] for k, a in baseline.items()]
        native, translated = zip(*pairs)
        result.append(
            {
                "task": "continuation_" + arm,
                "metric": metric,
                "unit": "fraction" if metric == "argmax_flip" else "nats/token",
                "n": len(pairs),
                "higher_is_better": False,
                "native": fmean(native),
                "candidate": fmean(translated),
                "pairs": pairs,
            }
        )
    return result


def run(algorithm_id, params, out):
    validate(algorithm_id, params)
    spec = method(algorithm_id)
    name = spec["entry"]
    command = [sys.executable, "-m", entry(spec)]
    if name == SPARSE:
        config = json.loads(path(params["config"]).read_text())
        config.update(out=str(out), cache_dir=str(out / "caches"))
        frozen = out / "config.json"
        frozen.write_text(json.dumps(config))
        command += ["--config", str(frozen)]
        receipt = out / "COMPLETE.json"
    else:
        command += ["--out-dir", str(out)]
        for k, value in params.items():
            for v in value if isinstance(value, list) else [value]:
                command.append("--" + k.replace("_", "-") + "=" + str(v))
        if name.startswith("run_a"):
            receipt = out / name[4:] / (name[4:] + ".json")
        else:
            receipt = (
                out
                / {
                    "run_h1": "h1.json",
                    "recovery_runner": "RECEIPT.json",
                    "train_probe_distillation": "RESULT.json",
                }[name]
            )
    result = subprocess.run(command, check=False)
    if result.returncode and not (
        name == "run_a0" and result.returncode == 1 and receipt.is_file()
    ):
        result.check_returncode()
    meta = json.loads(receipt.read_text())
    diagnostics = {
        "runner_sha256": sha256(receipt),
        "verdict": meta.get("verdict"),
        "receipt": str(receipt.relative_to(out)),
    }
    rows = []
    if name in ("run_a1", "run_a2", "run_a3", "run_h1"):
        scores = jsonl(receipt.parent / "rows.jsonl")
        arms = {
            "run_a1": ["translated"],
            "run_a2": ["weighted"],
            "run_a3": ["mlp_kv", "mlp_behaviour", "weighted_behaviour"],
            "run_h1": sorted({x["arm"] for x in scores if "+" in x["arm"]}),
        }[name]
        for arm in arms:
            for row in paired(scores, arm):
                if len(arms) == 1:
                    row["task"] = "continuation"
                rows.append(row)
    else:
        diagnostics["scope"] = "diagnostic"
    return {"rows": rows, "diagnostics": diagnostics}
