# SPDX-License-Identifier: GPL-2.0
"""One bounded CPU manifest evaluation, launched by PIAService."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path

from .harness import run_validate


def _limits(timeout_seconds):
    # These resource limits bound accidents; trusted adapters still execute
    # arbitrary Python. This worker is not a security sandbox.
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (math.ceil(timeout_seconds) + 1,) * 2)
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024**2,) * 2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))


def _instantiate(entry, config):
    module_name, factory_name = entry["factory"].split(":")
    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.origin is None:
        raise ValueError("registered factory module is unavailable")
    origin = Path(spec.origin)
    if origin.suffix != ".py" or not origin.is_file():
        raise ValueError("factory must come from a hash-pinned Python source module")
    actual = hashlib.sha256(origin.read_bytes()).hexdigest()
    if actual != entry["source_file_sha256"]:
        raise ValueError("registered factory source hash does not match installed code")
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name)
    # Deliberately no TypeError retry: silently dropping config changes the test.
    adapter = factory(**config)
    if getattr(adapter, "mode", None) != entry["mode"]:
        raise ValueError("registered mode does not match the adapter declaration")
    if getattr(adapter, "policy", None) not in {
        "prefix_cache",
        "routing",
        "offload_codec",
    }:
        raise ValueError("adapter must declare a supported policy")
    fields = getattr(adapter, "cache_key_fields", None)
    if (
        not isinstance(fields, (tuple, list))
        or not fields
        or any(not isinstance(field, str) for field in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("adapter must declare distinct cache_key_fields")
    return adapter, actual


def execute(job):
    adapter, source_hash = _instantiate(job["algorithm"], job["config"])
    common = dict(
        cartridge=job["fixture_path"],
        adapter_spec=job["algorithm"]["factory"],
        queries=job["queries"],
        budget_k=job["budget_k"],
        block_size=job["block_size"],
        repeats=job["repeats"],
        adapter=adapter,
    )
    result = run_validate(**common)
    # The snapshot directory is named "fixture" for every run. Preserve the
    # admitted logical name in reports instead of exposing that storage alias.
    if "fixture_id" in job:
        result["identity"]["cartridge_id"] = job["fixture_id"]
    # These are the observations used by the evaluator, not a second invocation
    # which could advance a stateful adapter and produce different evidence.
    manifests = result["per_query_manifests"]
    if job.get("operation") == "run_compression":
        for key in (
            "status",
            "classification",
            "danger_score",
            "violations",
            "warnings",
            "recommendations",
        ):
            result.pop(key, None)
    return {
        "result": result,
        "manifests": manifests,
        "factory_source_sha256": source_hash,
    }


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit("usage: service_worker JOB_JSON RESULT_JSON")
    job = json.loads(Path(args[0]).read_text())
    _limits(job["timeout_seconds"])
    try:
        output = {"execution_status": "COMPLETED", **execute(job)}
    except Exception as exc:
        output = {
            "execution_status": "ERROR",
            "error": {"type": type(exc).__name__, "message": str(exc)[:4096]},
        }
    Path(args[1]).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    return 0 if output["execution_status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
