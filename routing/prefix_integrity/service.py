# SPDX-License-Identifier: GPL-2.0
"""Bounded PIA evaluations and persistent evidence, independent of MCP."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .registry import AlgorithmRegistry, canonical_json, checked_id, digest

MAX_FILE_BYTES = 1024 * 1024
MAX_ARTIFACT_BYTES = 8 * 1024 * 1024
MAX_QUERIES = 64
MAX_BLOCKS = 4096
RUN_PATTERN = re.compile(r"run-[0-9a-f]{32}\Z")
NOT_MEASURED = [
    "kv_payload_bytes",
    "tensor_restoration",
    "model_quality",
    "serving_compatibility",
    "throughput",
]


def _bounded_int(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _file_bytes(path, root, limit=MAX_FILE_BYTES):
    path = Path(path)
    root = Path(root).resolve()
    if not path.absolute().is_relative_to(root) or not path.resolve().is_relative_to(
        root
    ):
        raise ValueError(
            "file must remain inside its configured root without a symlink"
        )
    cursor = path.absolute()
    while cursor != root:
        if cursor.is_symlink():
            raise ValueError("artifact and fixture symlinks are unsupported")
        cursor = cursor.parent
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"missing file or file exceeds {limit} bytes: {path.name}")
    with path.open("rb") as stream:
        value = stream.read(limit + 1)
    if len(value) > limit:
        raise ValueError("file grew beyond the read limit")
    return value


def _write_json(path, value):
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(data)
    temp.replace(path)


def _source_record():
    package = Path(__file__).resolve().parent
    root = package.parents[1]
    files = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.glob("*.py"))
    }
    versions = {}
    for name in ("jsonschema", "mcp"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    record = {
        "package_files_sha256": files,
        "python_version": sys.version.split()[0],
        "dependency_versions": versions,
        "dependency_scope": "Factory-module and PIA source bytes are pinned; transitive candidate dependencies require a separately frozen environment.",
    }
    try:
        record["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        record["tracked_worktree_dirty"] = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        record["git_commit"] = None
        record["tracked_worktree_dirty"] = None
    return record


class PIAService:
    """Run reviewed registry entries against bounded metadata fixtures.

    The CPU service observes manifests. Legacy classifications are scoped to
    those observations and declared adapter properties, never serving proof.
    """

    def __init__(
        self, fixtures_root, artifacts_root, registry_path=None, timeout_seconds=30
    ):
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not 0 < timeout_seconds <= 120
        ):
            raise ValueError(
                "timeout_seconds must be greater than zero and at most 120"
            )
        self.fixtures_root = Path(fixtures_root).resolve()
        self.artifacts_root = Path(artifacts_root).resolve()
        if (
            self.fixtures_root == self.artifacts_root
            or self.fixtures_root.is_relative_to(self.artifacts_root)
            or self.artifacts_root.is_relative_to(self.fixtures_root)
        ):
            raise ValueError(
                "fixture and artifact roots must be separate, nonnested directories"
            )
        if not self.fixtures_root.is_dir():
            raise ValueError("fixtures_root must exist")
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = float(timeout_seconds)
        self.registry = AlgorithmRegistry(registry_path)

    def list_algorithms(self):
        return self.registry.list()

    def describe_algorithm(self, algorithm_id):
        return self.registry.describe(algorithm_id)

    def _fixture(self, fixture_id):
        checked_id(fixture_id, "fixture id")
        directory = self.fixtures_root / fixture_id
        if (
            directory.is_symlink()
            or not directory.is_dir()
            or not directory.resolve().is_relative_to(self.fixtures_root)
        ):
            raise ValueError("unknown fixture or fixture directory is a symlink")
        meta_bytes = _file_bytes(directory / "meta.json", self.fixtures_root)
        queries_bytes = _file_bytes(directory / "queries.jsonl", self.fixtures_root)
        meta = json.loads(meta_bytes)
        if not isinstance(meta, dict):
            raise ValueError("fixture meta.json must contain an object")
        for name, maximum in (
            ("budget_tokens", 65536),
            ("n_layers", 256),
            ("n_heads", 256),
            ("head_dim", 1024),
        ):
            _bounded_int(meta.get(name), name, 1, maximum)
        block_size = _bounded_int(meta.get("block_size", 16), "block_size", 1, 1024)
        if meta["budget_tokens"] % block_size:
            raise ValueError("metadata fixture must contain complete logical blocks")
        blocks = meta["budget_tokens"] // block_size
        _bounded_int(blocks, "num_blocks", 1, MAX_BLOCKS)
        for field in ("model", "dtype"):
            if not isinstance(meta.get(field), str) or not meta[field]:
                raise ValueError(f"fixture requires {field}")
        if not isinstance(meta.get("prefix_token_ids_sha256"), str) or not re.fullmatch(
            r"[0-9a-f]{64}", meta["prefix_token_ids_sha256"]
        ):
            raise ValueError("fixture requires a SHA256 prefix identity")
        queries = [
            json.loads(line) for line in queries_bytes.splitlines() if line.strip()
        ]
        if not 1 <= len(queries) <= MAX_QUERIES or any(
            not isinstance(q, dict) for q in queries
        ):
            raise ValueError(f"fixture needs 1-{MAX_QUERIES} query objects")
        if any(not isinstance(q.get("query"), str) or not q["query"] for q in queries):
            raise ValueError("each fixture query requires nonempty query text")
        if len({canonical_json(q) for q in queries}) != len(queries):
            raise ValueError("fixture contains duplicate query records")
        canonical_json(meta)
        canonical_json(queries)
        return {
            "meta": meta,
            "queries": queries,
            "meta_bytes": meta_bytes,
            "queries_bytes": queries_bytes,
            "block_size": block_size,
            "num_blocks": blocks,
        }

    def list_fixtures(self):
        records = []
        for directory in sorted(self.fixtures_root.iterdir()):
            if not directory.is_dir() or directory.is_symlink():
                continue
            try:
                fixture = self._fixture(directory.name)
                records.append(
                    {
                        "id": directory.name,
                        "status": "AVAILABLE",
                        "num_blocks": fixture["num_blocks"],
                        "block_size": fixture["block_size"],
                        "n_queries": len(fixture["queries"]),
                        "kind": "metadata_only",
                    }
                )
            except (ValueError, OSError) as exc:
                records.append(
                    {"id": directory.name, "status": "INVALID", "reason": str(exc)}
                )
        return records

    def run_compression(self, algorithm_id, fixture_id, budget_k, config=None):
        """Run manifest selection only; no compressed tensor payload is produced."""
        return self._run(
            "run_compression", algorithm_id, fixture_id, budget_k, config, 1
        )

    def test_prefix_integrity(
        self, algorithm_id, fixture_id, budget_k, config=None, repeats=3
    ):
        _bounded_int(repeats, "repeats", 2, 8)
        return self._run(
            "test_prefix_integrity", algorithm_id, fixture_id, budget_k, config, repeats
        )

    def compare_algorithms(
        self, algorithm_ids, fixture_id, budgets, configs=None, repeats=3
    ):
        if (
            not isinstance(algorithm_ids, list)
            or not algorithm_ids
            or len(set(algorithm_ids)) != len(algorithm_ids)
        ):
            raise ValueError("algorithm_ids must be a nonempty list without duplicates")
        if (
            not isinstance(budgets, list)
            or not budgets
            or len(set(budgets)) != len(budgets)
        ):
            raise ValueError("budgets must be a nonempty list without duplicates")
        if len(algorithm_ids) * len(budgets) > 16:
            raise ValueError("comparison is limited to 16 algorithm/budget cells")
        if configs is not None and (
            not isinstance(configs, dict) or set(configs) - set(algorithm_ids)
        ):
            raise ValueError("configs may name only selected algorithms")
        configs = configs or {}
        # Check all requests before starting any work.
        fixture = self._fixture(fixture_id)
        _bounded_int(repeats, "repeats", 2, 8)
        for algorithm_id in algorithm_ids:
            self.registry.configuration(algorithm_id, configs.get(algorithm_id))
        for budget in budgets:
            _bounded_int(budget, "budget_k", 1, fixture["num_blocks"])
        expected_fixture_hashes = {
            "meta.json": hashlib.sha256(fixture["meta_bytes"]).hexdigest(),
            "queries.jsonl": hashlib.sha256(fixture["queries_bytes"]).hexdigest(),
        }
        reports = [
            self.test_prefix_integrity(
                algorithm_id, fixture_id, budget, configs.get(algorithm_id), repeats
            )
            for algorithm_id in algorithm_ids
            for budget in budgets
        ]
        comparable = all(
            report["fixture_files_sha256"] == expected_fixture_hashes
            for report in reports
        )
        return {
            "schema_version": 1,
            "fixture_id": fixture_id,
            "runs": reports,
            "comparable": comparable,
            "comparison_scope": "manifest_contract_only",
            "warning": (
                "Equal block budgets do not establish equal payload bytes or model quality."
                if comparable
                else "Fixture bytes changed during comparison; these runs are not a matched comparison."
            ),
        }

    def _run(self, operation, algorithm_id, fixture_id, budget_k, config, repeats):
        entry = self.registry.describe(algorithm_id)
        config = self.registry.configuration(algorithm_id, config)
        fixture = self._fixture(fixture_id)
        _bounded_int(budget_k, "budget_k", 1, fixture["num_blocks"])
        if (
            operation == "test_prefix_integrity"
            and len({q["query"] for q in fixture["queries"]}) < 2
        ):
            raise ValueError("integrity replay requires at least two distinct queries")
        run_id = "run-" + uuid.uuid4().hex
        pending = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.artifacts_root))
        record = {
            "schema_version": 1,
            "run_id": run_id,
            "operation": operation,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "algorithm": entry,
            "algorithm_registration_sha256": digest(entry),
            "fixture_id": fixture_id,
            "fixture_files_sha256": {
                "meta.json": hashlib.sha256(fixture["meta_bytes"]).hexdigest(),
                "queries.jsonl": hashlib.sha256(fixture["queries_bytes"]).hexdigest(),
            },
            "config": config,
            "config_sha256": digest(config),
            "budget_k": budget_k,
            "repeats": repeats,
            "timeout_seconds": self.timeout_seconds,
            "source": _source_record(),
            "execution_status": "ERROR",
            "evidence_kind": entry["evidence_kind"],
            "object_role": entry["object_role"],
            "scope": {
                "measured": [],
                "not_measured": list(NOT_MEASURED),
                "classification_scope": "manifest observations and adapter declarations only",
                "object_role_source": "registry declaration, not independently verified",
                "reference_parity": "not_measured",
                "payload_generated": False,
            },
            "artifacts": [],
        }
        started = time.monotonic()
        try:
            snapshot = pending / "fixture"
            snapshot.mkdir()
            (snapshot / "meta.json").write_bytes(fixture["meta_bytes"])
            (snapshot / "queries.jsonl").write_bytes(fixture["queries_bytes"])
            available = {"cartridge_metadata", "queries"}
            if all("selected_positions" in query for query in fixture["queries"]):
                available.add("selected_positions")
            meta = fixture["meta"]
            if meta["budget_tokens"] == 512 and meta[
                "prefix_token_ids_sha256"
            ] == digest(list(range(512))):
                available.add("synthetic_range_512")
            missing = sorted(set(entry["required_inputs"]) - available)
            if "manifest_contract" not in entry["supported_operations"] or missing:
                record.update(
                    execution_status="UNSUPPORTED",
                    reason={
                        "missing_inputs": missing,
                        "supported_runner": "manifest_contract",
                        "message": "No substitute inputs or simulated tensor implementation were used.",
                    },
                )
            else:
                job = {
                    "operation": operation,
                    "algorithm": entry,
                    "config": config,
                    "fixture_id": fixture_id,
                    "fixture_path": str(snapshot),
                    "queries": fixture["queries"],
                    "block_size": fixture["block_size"],
                    "budget_k": budget_k,
                    "repeats": repeats,
                    "timeout_seconds": self.timeout_seconds,
                }
                job_path, result_path = (
                    pending / "job.json",
                    pending / "worker-result.json",
                )
                _write_json(job_path, job)
                status = self._launch(job_path, result_path, pending / "worker.log")
                record["execution_status"] = status
                if status != "TIMEOUT" and result_path.is_file():
                    outcome = json.loads(
                        _file_bytes(result_path, pending, MAX_ARTIFACT_BYTES)
                    )
                    record["execution_status"] = outcome["execution_status"]
                    if outcome["execution_status"] == "COMPLETED":
                        result = outcome["result"]
                        _write_json(pending / "result.json", result)
                        _write_json(
                            pending / "manifests.json",
                            {
                                "kind": "block_manifest",
                                "tensor_payload": False,
                                "manifests": outcome["manifests"],
                            },
                        )
                        record["factory_source_sha256"] = outcome[
                            "factory_source_sha256"
                        ]
                        record["result"] = {
                            key: value
                            for key, value in result.items()
                            if key
                            not in {
                                "block_survival",
                                "per_query_selected",
                                "per_query_manifests",
                            }
                        }
                        record["scope"]["measured"] = [
                            "manifest_geometry",
                            "cross_query_manifest_variation",
                        ]
                        if "identity_probe" in result["metrics"]:
                            record["scope"]["measured"].append(
                                "synthetic_replay_identity"
                            )
                            record["scope"][
                                "classification_scope"
                            ] = "Manifest and scalar surrogate under a hypothetical publication key"
                        if repeats > 1:
                            record["scope"]["measured"].append("manifest_repeatability")
                            record["scope"][
                                "evaluation_status"
                            ] = "bounded_contract_replay"
                        else:
                            record["scope"]["not_measured"].append(
                                "manifest_repeatability"
                            )
                            record["scope"][
                                "evaluation_status"
                            ] = "single_pass_no_integrity_verdict"
                        record["scope"][
                            "cache_key_validation"
                        ] = "declared field coverage; no cache backend lookup"
                    else:
                        record["error"] = outcome.get(
                            "error", {"message": "worker failed"}
                        )
                elif status == "TIMEOUT":
                    record["error"] = {
                        "message": "worker exceeded the wall-clock limit"
                    }
                else:
                    record["error"] = {
                        "message": "worker exited without a result; inspect worker.log"
                    }
                # The job embeds internal execution paths. Input snapshots and the
                # public evidence record contain the reproducible information.
                job_path.unlink(missing_ok=True)
                result_path.unlink(missing_ok=True)
        except Exception as exc:
            record["execution_status"] = "ERROR"
            record["error"] = {"type": type(exc).__name__, "message": str(exc)[:4096]}
        finally:
            record["elapsed_seconds"] = round(time.monotonic() - started, 6)
            (pending / "job.json").unlink(missing_ok=True)
            (pending / "worker-result.json").unlink(missing_ok=True)
            for name in (
                "fixture/meta.json",
                "fixture/queries.jsonl",
                "result.json",
                "manifests.json",
                "worker.log",
            ):
                path = pending / name
                if path.exists():
                    try:
                        data = _file_bytes(path, pending, MAX_ARTIFACT_BYTES)
                    except (OSError, ValueError) as exc:
                        record["execution_status"] = "ERROR"
                        record["error"] = {"message": f"cannot retain {name}: {exc}"}
                        continue
                    record["artifacts"].append(
                        {
                            "name": name,
                            "uri": f"pia://runs/{run_id}/{name}",
                            "sha256": hashlib.sha256(data).hexdigest(),
                            "size_bytes": len(data),
                        }
                    )
            _write_json(pending / "evidence.json", record)
            pending.rename(self.artifacts_root / run_id)
        return record

    def _launch(self, job_path, result_path, log_path):
        env = dict(os.environ)
        env.update(
            CUDA_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "routing.prefix_integrity.service_worker",
                    str(job_path),
                    str(result_path),
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                return_code = process.wait(timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired:
                return_code = None
            finally:
                # Also remove descendants if an adapter left a background child.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            if return_code is None:
                return "TIMEOUT"
        return "COMPLETED" if return_code == 0 else "ERROR"

    def _run_path(self, run_id):
        if not isinstance(run_id, str) or not RUN_PATTERN.fullmatch(run_id):
            raise ValueError("invalid run id")
        path = self.artifacts_root / run_id
        if (
            path.is_symlink()
            or not path.is_dir()
            or not path.resolve().is_relative_to(self.artifacts_root)
        ):
            raise ValueError("unknown run id")
        return path

    def _evidence(self, run_id):
        path = self._run_path(run_id)
        record = json.loads(
            _file_bytes(path / "evidence.json", path, MAX_ARTIFACT_BYTES)
        )
        if record.get("run_id") != run_id or record.get("schema_version") != 1:
            raise ValueError("invalid saved evidence identity")
        return path, record

    def get_evidence(self, run_id):
        path, record = self._evidence(run_id)
        for artifact in record["artifacts"]:
            self._artifact_bytes(path, artifact)
        return record

    def lmcache_policy(self, model: str, run_ids: list[str]) -> dict:
        """Export reviewed selector observations. This never grants writes or deploys.

        The model is a deployment target supplied by the caller. The CPU
        fixture may be synthetic and does not qualify that model.
        """
        if not isinstance(model, str) or not model.strip() or len(model) > 512:
            raise ValueError("expected a model identifier (1-512 characters)")
        if not isinstance(run_ids, list) or not 1 <= len(run_ids) <= 32:
            raise ValueError("supply 1-32 completed integrity run IDs")
        rules = {}
        for run_id in run_ids:
            evidence = self.get_evidence(run_id)
            if (
                evidence["operation"] != "test_prefix_integrity"
                or evidence["execution_status"] != "COMPLETED"
                or evidence["repeats"] < 2
            ):
                raise ValueError("expected a completed, repeated integrity test")
            entry = evidence["algorithm"]
            name = entry["id"]
            if (
                entry["mode"] != "selector"
                or entry["object_role"] == "continuation_state"
            ):
                raise ValueError(
                    "only prefix and working-set selector tests are supported"
                )
            if (
                entry != self.registry.describe(name)
                or digest(entry) != evidence["algorithm_registration_sha256"]
                or entry["source_file_sha256"] != evidence["factory_source_sha256"]
            ):
                raise ValueError(
                    "adapter registration differs from the evaluated source"
                )
            config = self.registry.configuration(name, evidence["config"])
            if digest(config) != evidence["config_sha256"] or "budget_k" in config:
                raise ValueError("invalid config identity or reserved budget_k field")
            result = self.read_artifact(run_id, "result.json")
            budget = evidence["budget_k"]
            if result["metrics"]["budget_k"] != budget or type(budget) is not int:
                raise ValueError("saved result and evidence budget disagree")
            if any(
                result[k] != evidence["result"][k] for k in ("status", "classification")
            ):
                raise ValueError("saved result and evidence verdict disagree")
            config_hash = digest({**config, "budget_k": budget})
            key = name, config_hash
            if key in rules:
                raise ValueError("duplicate algorithm and request configuration")
            rules[key] = {
                "algorithm": name,
                "adapter_version": entry["version"],
                "registration_sha256": digest(entry),
                "config_sha256": config_hash,
                "budget_k": budget,
                "run_id": run_id,
                "result_sha256": next(
                    a["sha256"]
                    for a in evidence["artifacts"]
                    if a["name"] == "result.json"
                ),
                "evidence_kind": entry["evidence_kind"],
                "status": result["status"],
                "classification": result["classification"],
                "repeatable": (
                    result["observation_granularity"] == "token_positions"
                    and result["metrics"]["same_query_artifact_count"] == 1
                ),
            }
        return {
            "schema": "lmcache.pia.v1",
            "model": model,
            "rules": [rules[key] for key in sorted(rules)],
        }

    def _artifact_bytes(self, run_path, artifact):
        name = artifact["name"]
        if (
            not isinstance(name, str)
            or Path(name).is_absolute()
            or ".." in Path(name).parts
        ):
            raise ValueError("invalid saved artifact name")
        data = _file_bytes(run_path / name, run_path, MAX_ARTIFACT_BYTES)
        if (
            len(data) != artifact["size_bytes"]
            or hashlib.sha256(data).hexdigest() != artifact["sha256"]
        ):
            raise ValueError("artifact checksum mismatch")
        return data

    def read_artifact(self, run_id, name):
        path, record = self._evidence(run_id)
        artifacts = {artifact["name"]: artifact for artifact in record["artifacts"]}
        if not isinstance(name, str) or name not in artifacts:
            raise ValueError("unknown artifact name")
        data = self._artifact_bytes(path, artifacts[name])
        if name.endswith(".json"):
            return json.loads(data)
        return data.decode("utf-8", errors="replace")
