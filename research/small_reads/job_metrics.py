# SPDX-License-Identifier: MIT
"""Work spent per admitted job. Keep unavailable counters distinct from zero."""

import resource
import subprocess
import time

from .common import MAX_JSON_BYTES, beneath, loads, read_json


def empty_metrics():
    return dict.fromkeys(
        (
            "queue_ms",
            "elapsed_ms",
            "cpu_ms",
            "provider",
            "input_tokens",
            "output_tokens",
            "cache_read_tokens",
            "cache_creation_tokens",
            "cost_usd",
            "patch_bytes",
            "files_changed",
            "lines_added",
            "lines_deleted",
            "test_report_bytes",
            "test_report_sha256",
        )
    )


def local_cpu_seconds():
    """Include reaped subprocesses. Remote inference time is outside this scope."""
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def provider_usage(command, output):
    """Read only provider receipts from the installed adapter, never model text."""
    if command[1:3] != ["-m", "research.small_reads.agent_cli"] or len(command) < 4:
        return {}
    provider = command[3]
    if provider not in ("claude", "codex"):
        return {}
    result = {"provider": provider}
    try:
        path = beneath(output, "agent-response.json")
        if provider == "claude":
            event = read_json(path)
            if not isinstance(event, dict) or event.get("type") != "result":
                return result
            cost = event.get("total_cost_usd")
            if type(cost) in (int, float) and cost >= 0:
                result["cost_usd"] = cost
            cache_key = "cache_read_input_tokens"
        else:
            # A fresh codex exec invocation has one completed turn. Reject
            # ambiguous, incomplete and damaged logs rather than undercount.
            if not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
                return result
            event = None
            with path.open("rb") as stream:
                for line in stream:
                    item = loads(line)
                    if not isinstance(item, dict) or item.get("type") in (
                        "error",
                        "turn.failed",
                    ):
                        return result
                    if item.get("type") == "turn.completed":
                        if event is not None:
                            return result
                        event = item
            if event is None:
                return result
            cache_key = "cached_input_tokens"
    except (OSError, ValueError, RecursionError):
        return result
    # Preserve each provider's input counter as reported. Cache counters
    # have provider-specific overlap and must not be summed blindly.
    usage = event.get("usage")
    if isinstance(usage, dict):
        for source, target in (
            ("input_tokens", "input_tokens"),
            ("output_tokens", "output_tokens"),
            (cache_key, "cache_read_tokens"),
            ("cache_creation_input_tokens", "cache_creation_tokens"),
        ):
            value = usage.get(source)
            if type(value) is int and value >= 0:
                result[target] = value
    return result


def proposal_metrics(output, artifacts):
    """Measure proposal size. A test report is evidence to review, not a pass."""
    patch, report = artifacts
    path = beneath(output, patch["name"])
    result = {
        "patch_bytes": path.stat().st_size,
        "test_report_bytes": beneath(output, report["name"]).stat().st_size,
        "test_report_sha256": report["sha256"],
    }
    if result["patch_bytes"] > MAX_JSON_BYTES:
        return result
    try:
        # --numstat disables applying the patch. No checkout is required.
        stats = subprocess.check_output(
            ["git", "apply", "--numstat", "-z"],
            input=path.read_bytes(),
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        if not stats:
            return result
        rows = [row.split(b"\t", 2) for row in stats.rstrip(b"\0").split(b"\0")]
        result["files_changed"] = len({name for _, _, name in rows})
        if all(a.isdigit() and d.isdigit() for a, d, _ in rows):
            result["lines_added"] = sum(int(a) for a, _, _ in rows)
            result["lines_deleted"] = sum(int(d) for _, d, _ in rows)
    except (OSError, ValueError, subprocess.SubprocessError):
        # Binary or non-diff proposals can still be inspected independently.
        pass
    return result
