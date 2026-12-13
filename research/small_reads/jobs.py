# SPDX-License-Identifier: MIT
"""Bounded background jobs selected from operator-installed command profiles."""

import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

from .common import ROOT, atomic_json, digest, identifier, locked, read_json
from .job_metrics import empty_metrics

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT", "INTERRUPTED"}
KINDS = {"experiment", "assessment", "implementation"}


def process_identity(pid):
    try:
        # comm can contain spaces and parentheses; fields follow its last ')'.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return fields[19]
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def validate_profile(profile):
    required = {"id", "kind", "command", "timeout_seconds", "max_log_bytes"}
    optional = {
        "repository",
        "revision",
        "environment",
        "inherit_environment",
        "output",
        "working_directory",
        "inputs_sha256",
        "workflow_ids",
        "max_file_bytes",
    }
    if not required <= profile.keys() or profile.keys() - required - optional:
        raise ValueError("Invalid operator command profile fields")
    identifier(profile["id"])
    if profile["kind"] not in KINDS:
        raise ValueError("Invalid job kind")
    if profile["kind"] == "experiment" and not profile.get("workflow_ids"):
        raise ValueError("Experiment profiles must name their allowed workflows")
    if (
        not isinstance(profile["command"], list)
        or not profile["command"]
        or not all(
            isinstance(v, str) and v and "\x00" not in v for v in profile["command"]
        )
    ):
        raise ValueError("Profile command must be a nonempty argv list")
    if (
        type(profile["timeout_seconds"]) is not int
        or not 1 <= profile["timeout_seconds"] <= 3600
    ):
        raise ValueError("Profile timeout must be 1..3600 seconds")
    if (
        type(profile["max_log_bytes"]) is not int
        or not 1024 <= profile["max_log_bytes"] <= 16 * 1024 * 1024
    ):
        raise ValueError("Profile log limit must be 1 KiB..16 MiB")
    if (
        type(profile.get("max_file_bytes", 1 << 28)) is not int
        or not 1024 <= profile.get("max_file_bytes", 1 << 28) <= 1 << 30
    ):
        raise ValueError("Per-file output limit must be 1 KiB..1 GiB")
    if profile.get("repository"):
        if not Path(profile["repository"]).is_dir() or not re.fullmatch(
            "[0-9a-f]{40}", profile.get("revision", "")
        ):
            raise ValueError(
                "A repository profile requires a local checkout and full commit pin"
            )
    elif "revision" in profile:
        raise ValueError("Revision without a repository")
    if not isinstance(profile.get("environment", {}), dict) or not all(
        isinstance(k, str) and isinstance(v, str)
        for k, v in profile.get("environment", {}).items()
    ):
        raise ValueError("Profile environment must map strings to strings")
    if not isinstance(profile.get("inherit_environment", []), list) or not all(
        isinstance(v, str) for v in profile.get("inherit_environment", [])
    ):
        raise ValueError("Invalid inherited environment list")
    return profile


class Jobs:
    def __init__(self, store, profiles=None, max_active=1):
        if type(max_active) is not int or not 1 <= max_active <= 8:
            raise ValueError("max_active must be 1..8")
        self.store, self.max_active = store, max_active
        self.root = store.root / "jobs"
        self.root.mkdir(exist_ok=True, mode=0o700)
        self.profiles = {}
        for profile in profiles or []:
            validate_profile(profile)
            if profile["id"] in self.profiles:
                raise ValueError("Duplicate profile ID")
            self.profiles[profile["id"]] = profile

    def path(self, job_id):
        identifier(job_id)
        if not re.fullmatch("job-[0-9a-f]{32}", job_id):
            raise ValueError("Invalid job ID")
        return self.root / job_id

    def _read(self, job_id):
        path = self.path(job_id) / "job.json"
        record = read_json(path)
        if record["state"] not in TERMINAL and record.get("worker_pid"):
            if process_identity(record["worker_pid"]) != record.get("worker_start"):
                record.update(
                    state="INTERRUPTED",
                    error="Worker ended without a terminal receipt",
                    finished_at=time.time(),
                )
                atomic_json(path, record)
        return record

    def get(self, job_id):
        with locked(self.store.root / "jobs.lock"):
            record = self._read(job_id)
        if any(a["name"] == "metrics.json" for a in record.get("artifacts", [])):
            metrics = read_json(self.path(job_id) / "metrics.json")
            if digest(metrics) != digest(record.get("metrics")):
                raise ValueError("Job metrics digest mismatch")
        if record.get("result_id"):
            record["result"] = self.store.get(record["result_id"])
        return record

    def start(self, kind, profile_id, request, idempotency_key=None):
        identifier(profile_id)
        profile = self.profiles.get(profile_id)
        if not profile or profile["kind"] != kind:
            raise ValueError("No operator-installed profile for this job kind")
        if idempotency_key is not None:
            identifier(idempotency_key)
        fingerprint = digest({"kind": kind, "profile": profile, "request": request})
        with locked(self.store.root / "jobs.lock"):
            active = 0
            for path in self.root.glob("job-*/job.json"):
                previous = self._read(path.parent.name)
                if (
                    idempotency_key
                    and previous.get("idempotency_key") == idempotency_key
                ):
                    if previous["request_fingerprint"] != fingerprint:
                        raise ValueError(
                            "Idempotency key already binds a different request"
                        )
                    return previous
                active += previous["state"] not in TERMINAL
            if active >= self.max_active:
                raise ValueError(
                    "Active-job limit reached; poll or cancel the existing job"
                )
            job_id = "job-" + uuid.uuid4().hex
            directory = self.path(job_id)
            directory.mkdir(mode=0o700)
            request_path = directory / "request.json"
            atomic_json(request_path, request)
            atomic_json(directory / "profile.json", profile)
            record = {
                "schema_version": 1,
                "job_id": job_id,
                "kind": kind,
                "candidate_id": request.get("candidate_id"),
                "workflow_id": request.get("workflow_id"),
                "metrics": empty_metrics(),
                "state": "QUEUED",
                "profile_id": profile_id,
                "profile_sha256": digest(profile),
                "request_sha256": digest(request),
                "request_fingerprint": fingerprint,
                "idempotency_key": idempotency_key,
                "created_at": time.time(),
                "result_id": None,
            }
            atomic_json(directory / "job.json", record)
            environment = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONPATH": str(ROOT),
                "PYTHONUNBUFFERED": "1",
            }
            for key in profile.get("inherit_environment", []):
                if key in os.environ:
                    environment[key] = os.environ[key]
            try:
                with (directory / "worker.log").open("xb") as log:
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "research.small_reads.worker",
                            "--state-root",
                            str(self.store.root),
                            "--job-id",
                            job_id,
                        ],
                        cwd=ROOT,
                        env=environment,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                # Reap detached children while this service remains alive.
                # The daemon waiter does not keep a disconnected client open.
                threading.Thread(target=process.wait, daemon=True).start()
                record.update(
                    worker_pid=process.pid, worker_start=process_identity(process.pid)
                )
                if record["worker_start"] is None:
                    raise RuntimeError("Worker exited before admission")
            except Exception as error:
                record.update(state="FAILED", error=str(error), finished_at=time.time())
                atomic_json(directory / "job.json", record)
                raise
            atomic_json(directory / "job.json", record)
            return record

    def cancel(self, job_id):
        with locked(self.store.root / "jobs.lock"):
            record = self._read(job_id)
            if record["state"] not in TERMINAL:
                atomic_json(
                    self.path(job_id) / "cancel.json", {"requested_at": time.time()}
                )
                record["cancel_requested"] = True
                atomic_json(self.path(job_id) / "job.json", record)
            return record
