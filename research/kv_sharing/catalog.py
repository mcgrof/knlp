# SPDX-License-Identifier: MIT
"""The installed catalog is the authority, including in one-method builds."""

import importlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATALOG = json.loads((HERE / "catalog.json").read_text())
SCHEMA = "knlp.kv-sharing.v1"
TESTS = {
    "quality": "Compare held-out task scores or continuation likelihood with native receiver prefill.",
    "distribution": "Measure teacher-forced divergence or next-token drift, separate from task accuracy.",
    "restoration": "Restore receiver KV without translation. Check parity before assigning blame.",
    "shuffle": "Break correspondence with a negative control such as another prompt.",
    "components": "Transfer only K, then only V, with the receiver supplying the other half.",
    "calibration": "Fit on separate rows. Freeze the map before scoring.",
    "repair": "Vary rebuilt positions or layers. Count receiver work against simple controls.",
    "replay": "Compare replay variants under the same context and selection budget.",
    "latency": "Time the runner's declared path. Keep local timings separate from serving.",
    "switching": "Evaluate multi-turn switches and stratify by starting model.",
    "tokenizer": "Exercise the cross-tokenizer alignment in the pinned mapper.",
    "prefix_integrity": "Compare multiple branches on the same prefix with isolated executions. Check mutation.",
}


def method(algorithm_id):
    if not isinstance(algorithm_id, str) or algorithm_id not in CATALOG:
        raise ValueError("algorithm is not installed")
    return CATALOG[algorithm_id]


def adapter(algorithm_id):
    return importlib.import_module(
        ".adapters." + method(algorithm_id)["adapter"], __package__
    )


def entry(spec):
    module = spec["entry"]
    return (
        module
        if not module or module.startswith("research.")
        else "research.kv_translate." + module
    )
