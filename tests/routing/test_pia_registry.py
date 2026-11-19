# SPDX-License-Identifier: GPL-2.0
"""Registration, bounded execution and evidence integrity controls."""

import hashlib
import json

import pytest

from routing.prefix_integrity.fixtures import create_synthetic_fixture
from routing.prefix_integrity.registry import AlgorithmRegistry
from routing.prefix_integrity.service import PIAService


@pytest.fixture
def service(tmp_path):
    create_synthetic_fixture(tmp_path / "fixtures", "smoke")
    return PIAService(tmp_path / "fixtures", tmp_path / "runs")


def candidate(tmp_path, monkeypatch, source, *, fields=None, timeout=30):
    module = tmp_path / "candidate_adapter.py"
    module.write_text(source)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    entry = AlgorithmRegistry().describe("full")
    entry.update(
        id="candidate",
        factory="candidate_adapter:Factory",
        source_file_sha256=hashlib.sha256(module.read_bytes()).hexdigest(),
    )
    entry["source"] = {
        "repository": "synthetic-unit-fixture",
        "revision": "fixture-v1",
        "path": "candidate_adapter.py",
    }
    entry.update(fields or {})
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"schema_version": 1, "algorithms": [entry]}))
    return PIAService(
        tmp_path / "fixtures", tmp_path / "candidate-runs", registry, timeout
    )


def test_controls_preserve_scientific_failure(service):
    positive = service.test_prefix_integrity("full", "smoke", 16)
    negative = service.test_prefix_integrity("query_aware", "smoke", 8)
    scoped = service.test_prefix_integrity("query_aware_scoped", "smoke", 8)
    assert positive["execution_status"] == negative["execution_status"] == "COMPLETED"
    assert positive["result"]["status"] == "PASS"
    assert negative["result"]["classification"] == "DANGEROUS_FOR_PREFIX_SHARING"
    assert negative["result"]["status"] == "FAIL"
    assert scoped["result"]["classification"] == "SAFE_ONLY_WITH_EXTENDED_CACHE_KEY"
    assert "model_quality" in positive["scope"]["not_measured"]
    assert positive["scope"]["payload_generated"] is False


def test_single_pass_returns_manifest_without_integrity_verdict(service):
    result = service.run_compression("full", "smoke", 16)
    assert result["execution_status"] == "COMPLETED"
    assert "classification" not in result["result"]
    assert "manifest_repeatability" not in result["scope"]["measured"]
    artifact = service.read_artifact(result["run_id"], "manifests.json")
    assert artifact["tensor_payload"] is False
    assert len(artifact["manifests"]) == 16


def test_unknown_config_cannot_silently_fall_back(service):
    with pytest.raises(ValueError, match="invalid algorithm config"):
        service.test_prefix_integrity("query_aware", "smoke", 8, {"typo": True})
    with pytest.raises(ValueError, match="invalid algorithm config"):
        service.test_prefix_integrity(
            "query_aware_scoped", "smoke", 8, {"declare_query_hash": False}
        )


def test_custom_registered_adapter_runs(service, tmp_path, monkeypatch):
    custom = candidate(
        tmp_path,
        monkeypatch,
        "from routing.prefix_integrity.adapters import FullAdapter\nFactory = FullAdapter\n",
    )
    result = custom.test_prefix_integrity("candidate", "smoke", 16)
    assert result["execution_status"] == "COMPLETED"
    assert result["result"]["status"] == "PASS"
    assert (
        result["factory_source_sha256"]
        == custom.describe_algorithm("candidate")["source_file_sha256"]
    )


def test_changed_candidate_code_fails_pin(service, tmp_path, monkeypatch):
    custom = candidate(
        tmp_path,
        monkeypatch,
        "from routing.prefix_integrity.adapters import FullAdapter\nFactory = FullAdapter\n",
    )
    with (tmp_path / "candidate_adapter.py").open("a") as stream:
        stream.write("# changed after registration\n")
    result = custom.test_prefix_integrity("candidate", "smoke", 16)
    assert result["execution_status"] == "ERROR"
    assert "hash" in result["error"]["message"]
    assert custom.get_evidence(result["run_id"]) == result


def test_missing_inputs_are_unsupported_without_import(service, tmp_path, monkeypatch):
    custom = candidate(
        tmp_path,
        monkeypatch,
        "raise AssertionError('must not import')\n",
        fields={"required_inputs": ["kv_tensors", "queries"]},
    )
    result = custom.test_prefix_integrity("candidate", "smoke", 16)
    assert result["execution_status"] == "UNSUPPORTED"
    assert result["reason"]["missing_inputs"] == ["kv_tensors"]
    assert result["scope"]["measured"] == []


def test_bad_manifest_is_execution_error(service, tmp_path, monkeypatch):
    custom = candidate(
        tmp_path,
        monkeypatch,
        "from routing.prefix_integrity.adapters import FullAdapter\n"
        "class Factory(FullAdapter):\n"
        "    def select_blocks(self, request, num_blocks, budget_k):\n"
        "        return [-1]\n",
    )
    result = custom.test_prefix_integrity("candidate", "smoke", 8)
    assert result["execution_status"] == "ERROR"
    assert "classification" not in result


def test_factory_typeerror_is_not_retried(service, tmp_path, monkeypatch):
    custom = candidate(
        tmp_path,
        monkeypatch,
        "from routing.prefix_integrity.adapters import FullAdapter\n"
        "def Factory(**kwargs):\n"
        "    if kwargs: raise TypeError('do not discard config')\n"
        "    return FullAdapter()\n",
        fields={
            "config_schema": {
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "additionalProperties": False,
            }
        },
    )
    result = custom.test_prefix_integrity("candidate", "smoke", 8, {"value": 1})
    assert result["execution_status"] == "ERROR"
    assert "do not discard config" in result["error"]["message"]


def test_timeout_retains_receipt(service, tmp_path, monkeypatch):
    custom = candidate(
        tmp_path,
        monkeypatch,
        "import time\n"
        "from routing.prefix_integrity.adapters import FullAdapter\n"
        "def Factory():\n"
        "    time.sleep(2)\n"
        "    return FullAdapter()\n",
        timeout=0.15,
    )
    result = custom.test_prefix_integrity("candidate", "smoke", 8)
    assert result["execution_status"] == "TIMEOUT"
    assert custom.get_evidence(result["run_id"]) == result


def test_restart_reads_evidence_and_detects_corruption(service):
    result = service.test_prefix_integrity("full", "smoke", 16)
    restarted = PIAService(service.fixtures_root, service.artifacts_root)
    assert restarted.get_evidence(result["run_id"]) == result
    path = service.artifacts_root / result["run_id"] / "manifests.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        restarted.get_evidence(result["run_id"])


@pytest.mark.parametrize("fixture", ["../smoke", "/tmp/smoke", "smoke/a", ""])
def test_fixture_traversal_rejected(service, fixture):
    with pytest.raises(ValueError):
        service.run_compression("full", fixture, 16)


def test_symlink_fixture_and_artifact_rejected(service):
    (service.fixtures_root / "alias").symlink_to(
        service.fixtures_root / "smoke", target_is_directory=True
    )
    with pytest.raises(ValueError, match="symlink"):
        service.run_compression("full", "alias", 16)
    result = service.test_prefix_integrity("full", "smoke", 16)
    path = service.artifacts_root / result["run_id"] / "result.json"
    path.unlink()
    path.symlink_to(service.fixtures_root / "smoke" / "meta.json")
    with pytest.raises(ValueError):
        service.get_evidence(result["run_id"])


@pytest.mark.parametrize("value", [True, 1.0, "1", 2])
def test_registry_rejects_nonversion_schema_values(tmp_path, value):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"schema_version": value, "algorithms": []}))
    with pytest.raises(ValueError, match="schema_version: 1"):
        AlgorithmRegistry(path)


def test_registry_cannot_self_award_reference_validation(tmp_path):
    entry = AlgorithmRegistry().describe("full")
    entry.update(id="candidate", reference_validation="passed")
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"schema_version": 1, "algorithms": [entry]}))
    with pytest.raises(ValueError, match="separate evidence"):
        AlgorithmRegistry(path)


def test_comparison_has_fixed_work_bound(service):
    with pytest.raises(ValueError, match="16 algorithm/budget"):
        service.compare_algorithms(["full", "snapkv"], "smoke", list(range(1, 10)))
    report = service.compare_algorithms(["full", "query_aware"], "smoke", [8])
    assert report["comparable"] is True
    assert len(report["runs"]) == 2
    assert (
        report["runs"][0]["fixture_files_sha256"]
        == report["runs"][1]["fixture_files_sha256"]
    )


def test_comparison_marks_changed_fixture_unmatched(service, monkeypatch):
    original = service.test_prefix_integrity
    calls = 0

    def changed(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            path = service.fixtures_root / "smoke" / "queries.jsonl"
            path.write_text(path.read_text().replace("question", "different question"))
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "test_prefix_integrity", changed)
    report = service.compare_algorithms(["full", "query_aware"], "smoke", [8])
    assert report["comparable"] is False
