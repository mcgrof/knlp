# SPDX-License-Identifier: GPL-2.0
"""Validate export of saved PIA evidence without an LMCache installation."""

import hashlib
import json
import subprocess
import sys

import pytest

from routing.prefix_integrity.fixtures import create_synthetic_fixture
from routing.prefix_integrity.service import PIAService


@pytest.fixture
def service(tmp_path):
    create_synthetic_fixture(tmp_path / "fixtures")
    return PIAService(tmp_path / "fixtures", tmp_path / "runs")


def test_export_preserves_failed_verdict_and_hashes_config(service):
    unsafe = service.test_prefix_integrity("query_aware", "smoke", 8, {"anchor": 1})
    scoped = service.test_prefix_integrity("query_aware_scoped", "smoke", 8)
    runs = [scoped["run_id"], unsafe["run_id"]]
    policy = service.lmcache_policy("test-model", runs)
    assert policy == service.lmcache_policy("test-model", runs[::-1])
    assert policy["schema"] == "lmcache.pia.v1"
    first, second = policy["rules"]
    assert first["status"] == "FAIL"
    assert first["classification"] == "DANGEROUS_FOR_PREFIX_SHARING"
    assert first["repeatable"] is True
    assert first["evidence_kind"] == "synthetic_control"
    assert (
        first["config_sha256"]
        == hashlib.sha256(b'{"anchor":1,"budget_k":8}').hexdigest()
    )
    assert (
        second["config_sha256"]
        == hashlib.sha256(b'{"budget_k":8,"declare_query_hash":true}').hexdigest()
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "routing.prefix_integrity.service_cli",
            "--fixtures-root",
            str(service.fixtures_root),
            "--artifacts-root",
            str(service.artifacts_root),
            "export-lmcache",
            "--model",
            "test-model",
            "--run-id",
            runs[0],
            "--run-id",
            runs[1],
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == policy
    with pytest.raises(ValueError, match="duplicate"):
        service.lmcache_policy("test-model", runs * 2)


def test_export_rejects_incomplete_and_changed_evidence(service):
    single = service.run_compression("full", "smoke", 16)
    with pytest.raises(ValueError, match="integrity"):
        service.lmcache_policy("test-model", [single["run_id"]])
    run = service.test_prefix_integrity("full", "smoke", 16)["run_id"]
    folder = service.artifacts_root / run
    metadata = json.loads((folder / "evidence.json").read_text())
    metadata["budget_k"] = 4
    (folder / "evidence.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="budget"):
        service.lmcache_policy("test-model", [run])
    (folder / "result.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        service.lmcache_policy("test-model", [run])


def test_codec_is_not_a_selector(service):
    codec = service.test_prefix_integrity("kivi", "smoke", 8)
    with pytest.raises(ValueError, match="selector"):
        service.lmcache_policy("test-model", [codec["run_id"]])
