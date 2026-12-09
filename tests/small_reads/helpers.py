# SPDX-License-Identifier: MIT
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

from research.small_reads.adapters import empty_capture
from research.small_reads.common import ROOT


def capture():
    value = empty_capture("kumo", "baseline")
    value["controls"].update(
        dataset_id="fixture",
        query_id="fixed-query-order",
        scope_id="edge-files",
        cache_state="cold",
        memory_limit_bytes=1 << 20,
        environment_id="test-environment",
        comparison_group="matched-fixture",
    )
    value["intent_definition"] = "Fixture record bytes including repeats"
    value["counts"].update(
        intent_bytes=64,
        unique_intent_bytes=64,
        file_submitted_bytes=8192,
        file_completed_bytes=8192,
        nvme_read_bytes=4096,
        file_requests=2,
        nvme_requests=1,
        operations=1,
    )
    value["checks"].update(
        intent_complete=True,
        device_capture_complete=True,
        dropped_events=0,
        read_errors=0,
        unpaired_reads=0,
        attribution_valid=True,
        output_digest="a" * 64,
    )
    value["features"].update(immutable_records=True, repeated_pages_within_batch=True)
    value["timing"].update(wall_seconds=1.0, cpu_seconds=0.5, p95_ms=1000)
    return value


def candidate(queue="papers"):
    return {
        "queue": queue,
        "source_url": (
            "https://example.org/paper"
            if queue == "papers"
            else "https://example.org/repository/pull/1"
        ),
        "revision": "v1" if queue == "papers" else "a" * 40,
        "title": "Fixture candidate",
        "event_kind": "paper" if queue == "papers" else "merge",
        "summary": "Fixture for queue and agent-contract tests",
        "evidence": [],
    }


def profile(name="demo", command=None, kind="experiment", timeout=5):
    value = {
        "id": name,
        "kind": kind,
        "command": command
        or [sys.executable, "-m", "research.small_reads.demo_worker"],
        "environment": {"PYTHONPATH": str(ROOT)},
        "timeout_seconds": timeout,
        "max_log_bytes": 65536,
    }
    if kind == "experiment":
        value["workflow_ids"] = ["synthetic"]
    return value


def operator(directory, profiles, inputs=None):
    path = Path(directory) / "operator.json"
    path.write_text(
        json.dumps({"schema_version": 1, "profiles": profiles, "inputs": inputs or []})
    )
    return path


def finished(service, job, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = service.get_job(job["job_id"])
        if result["state"] not in ("QUEUED", "RUNNING"):
            return result
        time.sleep(0.05)
    service.cancel_job(job["job_id"])
    raise AssertionError("Fixture job did not terminate")


def nvme_events(size=4096):
    return [
        {
            "event_type": "capture_meta",
            "schema_version": 1,
            "emitter": "nvme_tp_monitor",
            "lba_bytes": 512,
            "disk_filter": True,
            "disk": "nvme0n1",
        },
        {"event_type": "clock_anchor", "monotonic_ns": 0, "realtime_ns": 0},
        {
            "event_type": "nvme_cmd",
            "ts": 20,
            "hwq": 0,
            "cid": 1,
            "op_name": "read",
            "slba": 8,
            "bytes": size,
        },
        {
            "event_type": "nvme_cmp",
            "ts": 120,
            "hwq": 0,
            "cid": 1,
            "lat_ns": 100,
            "status": 0,
        },
        {"event_type": "drops", "dropped": 0},
    ]


def write_jsonl(path, values):
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in values))
