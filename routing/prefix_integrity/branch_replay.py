# SPDX-License-Identifier: GPL-2.0
"""Reproduce a cross-request selection error with file-backed, real model KV.

Use a new output directory. No downloads, listener, live storage service or
GPU are required. The default Llama model has random weights. Logit parity
here measures isolation, never language quality or production compatibility.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .fixtures import create_synthetic_fixture
from .service import PIAService


def _save_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n")


def run_replay(directory, *, backend="torch", model_dir=None, device="cpu", seed=17):
    """Run the fixed 64-token A/B experiment in a new directory."""

    if backend not in {"torch", "lmcache"}:
        raise ValueError("expected torch or lmcache backend")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    fixtures = directory / "fixtures"
    create_synthetic_fixture(fixtures)
    service = PIAService(fixtures, directory / "evidence")
    evidence = service.test_prefix_integrity("query_aware", "smoke", 8)
    run_id = evidence["run_id"]
    name = str(model_dir) if model_dir else f"tiny-random-llama-{seed}"
    if (
        evidence.get("result", {}).get("classification")
        != "DANGEROUS_FOR_PREFIX_SHARING"
    ):
        raise RuntimeError("expected unsafe cross-query selector control")
    policy_path = directory / "pia.json"
    _save_json(policy_path, service.lmcache_policy(name, [run_id]))
    manifests = service.read_artifact(run_id, "manifests.json")["manifests"]
    positions = [
        [block * 4 + offset for block in m["selected"] for offset in range(4)]
        for m in manifests[:2]
    ]
    if positions[0] == positions[1] or any(len(p) != 32 for p in positions):
        raise ValueError("inconclusive selector control")
    # Running a script outside the repository import root prevents knlp's
    # kernels package from shadowing the loader used by Transformers.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve().with_name("branch_worker.py"))],
        cwd=directory,
        check=True,
        text=True,
        input=json.dumps(
            {
                "name": name,
                "model_dir": str(Path(model_dir).resolve()) if model_dir else None,
                "backend": backend,
                "positions": positions,
                "device": device,
                "seed": seed,
            }
        ),
    )
    result = json.loads((directory / "tensor.json").read_text())
    result.update(
        {
            "backend": backend,
            "device": device,
            "model": name,
            "random_weights": model_dir is None,
            "seed": seed,
            "manifest_verdict": evidence["result"]["status"],
            "run_id": run_id,
            "scope": "file-backed tensor isolation with synthetic selection and token IDs",
        }
    )
    _save_json(directory / "replay.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--backend", choices=["torch", "lmcache"], default="torch")
    parser.add_argument(
        "--model-dir", type=Path, help="local Llama safetensors checkpoint"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    result = run_replay(**vars(args))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
