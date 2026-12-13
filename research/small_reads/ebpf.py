# SPDX-License-Identifier: MIT
"""Collect a bounded application phase under the ebpf-syscall NVMe monitor."""

import argparse
import hashlib
import mmap
import os
from pathlib import Path
import re
import subprocess
import time

from .adapters import empty_capture, jsonl
from .common import atomic_json, encoded, file_digest, loads, read_json


class ReadTrace:
    """Instrument one ordered stream of logical ranges and actual file reads."""

    def __init__(self, workflow_id, variant, intent_definition):
        self.start = {
            "event": "start",
            "workflow_id": workflow_id,
            "variant": variant,
            "intent_definition": intent_definition,
            "clock": "CLOCK_MONOTONIC",
        }
        self.intents = self.reads = 0

    def __enter__(self):
        path = Path(os.environ["SMALL_READS_OUTPUT"]) / "reads.jsonl"
        self.stream = path.open("xb")
        self.emit(**self.start, at_ns=time.monotonic_ns())
        return self

    def emit(self, **event):
        self.stream.write(encoded(event) + b"\n")

    def intent(self, offset, size):
        self.emit(event="intent", offset=offset, size=size)
        self.intents += 1

    def read(self, submitted, completed):
        self.emit(event="read", submitted=submitted, completed=completed)
        self.reads += 1

    def finish(self, output_digest):
        self.emit(
            event="end",
            at_ns=time.monotonic_ns(),
            intent_requests=self.intents,
            file_requests=self.reads,
            output_digest=output_digest,
        )

    def __exit__(self, *exc):
        self.stream.close()


def _integer(row, name, minimum=0):
    value = row.get(name)
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid counter: {name}")
    return value


def _application(path, run):
    events = jsonl(path)
    first = next(events, {})
    if first.get("event") != "start" or first.get("clock") != "CLOCK_MONOTONIC":
        raise ValueError("Missing application start marker")
    capture = empty_capture(
        first["workflow_id"],
        first["variant"],
        (
            "synthetic_workload"
            if run["calibration"] or first.get("synthetic")
            else "observed_capture"
        ),
    )
    capture["intent_definition"] = first["intent_definition"]
    if first.get("query_id"):
        capture["controls"]["query_id"] = first["query_id"]
    if first.get("direct") is True:
        capture["controls"]["cache_state"] = "direct"
    count = capture["counts"]
    features = capture["features"]
    count.update(
        intent_bytes=0, file_submitted_bytes=0, file_completed_bytes=0, file_requests=0
    )
    features.update(
        intent_requests=0,
        intent_under_4096=0,
        intent_noncontiguous=0,
        submission_under_4096=0,
    )
    previous_end = None
    for event in events:
        kind = event.get("event")
        if kind == "intent":
            offset, size = _integer(event, "offset"), _integer(event, "size", 1)
            if offset + size > run["store_bytes"]:
                raise ValueError("Demand exceeds the measured store")
            features["intent_noncontiguous"] += (
                previous_end is not None and offset != previous_end
            )
            previous_end = offset + size
            count["intent_bytes"] += size
            features["intent_requests"] += 1
            features["intent_under_4096"] += size < 4096
        elif kind == "read":
            submitted, completed = _integer(event, "submitted", 1), _integer(
                event, "completed"
            )
            if submitted != completed:
                raise ValueError("Incomplete file read")
            count["file_submitted_bytes"] += submitted
            count["file_completed_bytes"] += completed
            count["file_requests"] += 1
            features["submission_under_4096"] += submitted < 4096
        elif kind == "end":
            if (
                any(True for _ in events)
                or not re.fullmatch("[0-9a-f]{64}", event.get("output_digest") or "")
                or _integer(event, "intent_requests", 1) != features["intent_requests"]
                or _integer(event, "file_requests", 1) != count["file_requests"]
            ):
                raise ValueError("Incomplete application counters")
            capture["checks"].update(
                intent_complete=True, output_digest=event["output_digest"]
            )
            count["operations"] = features["intent_requests"]
            return capture, _integer(first, "at_ns"), _integer(event, "at_ns")
        else:
            raise ValueError("Unknown application event")
    raise ValueError("Missing application end marker")


def _device(path, run, start, end):
    # This adapter requires kseq, loss counters and two positive controls.
    # Earlier archived formats may lack these fields.
    before, after = run["before"], run["after"]
    if not 0 < before[0] < before[1] <= start < end <= after[0] < after[1]:
        raise ValueError("Control probes do not enclose the measured phase")
    rows = jsonl(path)
    meta = next(rows, {})
    anchor = next(rows, {})
    if (
        meta.get("event_type") != "capture_meta"
        or meta.get("schema_version") != 1
        or meta.get("emitter") != "nvme_tp_monitor"
        or meta.get("disk_filter") is not True
        or meta.get("disk") != run["disk"]
        or meta.get("lba_source") != "sysfs"
        or meta.get("lba_bytes") != run["lba_bytes"]
        or run["lba_bytes"] not in (512, 4096)
        or anchor.get("event_type") != "clock_anchor"
        or _integer(anchor, "monotonic_ns") > before[0]
    ):
        raise ValueError("Monitor failed the namespace, geometry or clock check")
    pending = {}
    seen = set()
    probes = [0, 0]
    reads = total = small = 0
    for row in rows:
        kind = row.get("event_type")
        if kind == "clock_anchor":
            continue
        if kind == "drops":
            if (
                any(True for _ in rows)
                or _integer(row, "dropped")
                or _integer(row, "inflight_fail")
                or _integer(row, "commands_seen") != len(seen)
                or max(seen, default=-1) >= len(seen)
                or pending
                or probes != [1, 1]
            ):
                raise ValueError("Missing controls or incomplete NVMe trace")
            return total, reads, small
        if row.get("disk") != run["disk"] or _integer(row, "nsid", 1) != run["nsid"]:
            raise ValueError("Unexpected NVMe namespace")
        key = _integer(row, "kseq")
        ts = _integer(row, "ts")
        if kind == "nvme_cmd" and key not in seen:
            seen.add(key)
            pending[key] = row
            continue
        if kind != "nvme_cmp" or key not in pending:
            raise ValueError("Unpaired or repeated NVMe event")
        command = pending.pop(key)
        at = command["ts"]
        if (
            _integer(row, "status")
            or _integer(row, "retries")
            or ts - at != _integer(row, "lat_ns")
            or any(row[k] != command[k] for k in ("hwq", "cid"))
        ):
            raise ValueError("Failed or mismatched NVMe completion")
        if command["op_name"] != "read":
            if command["nvme_opcode"] == 2:
                raise ValueError("Inconsistent read opcode")
            continue
        size = _integer(command, "bytes", 1)
        if (
            command["nvme_opcode"] != 2
            or command["geom"] != "range"
            or _integer(command, "nlb", 1) * run["lba_bytes"] != size
            or command["data_len"] != size
        ):
            raise ValueError("Invalid NVMe read geometry")
        for index, (left, right) in enumerate((before, after)):
            if left <= at < right:
                if size != 4096 or ts > right:
                    raise ValueError("Unexpected control read")
                probes[index] += 1
        if start <= at < end:
            total += size
            reads += 1
            small += size < 4096
    raise ValueError("Missing final NVMe drop counters")


def ebpf_window(reader, options):
    """Join a measured workload to the collector's filtered host NVMe stream."""
    run = read_json(reader.file("run.json"))
    if (
        run.get("schema_version") != 1
        or type(run.get("calibration")) is not bool
        or not re.fullmatch("[a-f0-9]{64}", run.get("monitor_sha256", ""))
        or run["monitor_sha256"] != options.get("monitor_sha256")
        or not re.fullmatch("nvme[0-9]+n[0-9]+", run.get("disk", ""))
        or run["disk"] != options.get("disk")
        or _integer(run, "store_bytes", 4096) % 4096
    ):
        raise ValueError("Unqualified collector, namespace or input")
    if run["calibration"] != (reader.entry["workflow_id"] == "synthetic"):
        raise ValueError("Use the synthetic workflow only for calibration")
    if options.get("features", {}).keys() & {
        "intent_requests",
        "intent_under_4096",
        "intent_noncontiguous",
        "submission_under_4096",
        "nvme_under_4096",
    }:
        raise ValueError("Operator options cannot override measured counts")
    capture, start, end = _application(reader.file("reads.jsonl"), run)
    total, reads, small = _device(reader.file("nvme.jsonl"), run, start, end)
    capture["timing"]["wall_seconds"] = (end - start) / 1e9
    exclusive = options.get("namespace_exclusive") is True
    for key, value in options.get("controls", {}).items():
        if capture["controls"].get(key) not in (None, "unknown", value):
            raise ValueError("Operator and measured control differ")
    state = options.get("controls", {}).get(
        "cache_state", capture["controls"]["cache_state"]
    )
    if run["calibration"]:
        if state not in ("direct", "unknown"):
            raise ValueError("Calibration uses direct reads")
        capture["controls"]["cache_state"] = "direct"
        if (
            capture["counts"]["intent_bytes"],
            capture["counts"]["file_completed_bytes"],
            capture["counts"]["file_requests"],
            total,
            reads,
        ) != (128, 8192, 2, 8192, 2):
            raise ValueError("Direct calibration did not reproduce the expected totals")
    direct = state == "direct" or run["calibration"]
    valid = (
        exclusive
        and (direct or state in ("warm", "cold", "mixed"))
        and (not direct or total == capture["counts"]["file_completed_bytes"])
    )
    capture["checks"].update(
        device_capture_complete=True,
        dropped_events=0,
        read_errors=0,
        unpaired_reads=0,
        attribution_valid=valid,
    )
    if valid:
        capture["counts"].update(nvme_read_bytes=total, nvme_requests=reads)
        capture["features"]["nvme_under_4096"] = small
    capture["provenance"]["notes"].append(
        "Intent offsets follow application order. Noncontiguous transitions do not prove randomness. "
        "Counts include repeats. Device attribution requires a dedicated namespace and a qualified store. "
        "The two direct-read controls are outside the workload."
    )
    if not valid:
        capture["provenance"]["notes"].append(
            "Missing cache state, namespace isolation or direct byte reconciliation. Device counts withheld."
        )
    return capture


def _geometry(store, disk):
    if not re.fullmatch(r"nvme[0-9]+n[0-9]+", disk) or not store.is_file():
        raise ValueError("Select a regular file on a single local NVMe device")
    info = store.stat()
    leaf = Path(
        f"/sys/dev/block/{os.major(info.st_dev)}:{os.minor(info.st_dev)}"
    ).resolve(strict=True)
    if (leaf / "partition").exists():
        leaf = leaf.parent
    if leaf.name != disk or info.st_size < 4096 or info.st_size % 4096:
        raise ValueError("Store must be page padded on the declared NVMe namespace")
    lba = int((leaf / "queue/logical_block_size").read_text())
    if lba not in (512, 4096):
        raise ValueError("Unsupported logical block size")
    return {
        "disk": disk,
        "nsid": int((leaf / "nsid").read_text()),
        "lba_bytes": lba,
        "store_bytes": info.st_size,
    }


def _probe(store):
    fd = os.open(store, os.O_RDONLY | os.O_DIRECT)
    try:
        with mmap.mmap(-1, 4096) as buffer:
            start = time.monotonic_ns()
            if os.preadv(fd, [buffer], 0) != 4096:
                raise ValueError("Short control read")
            return [start, time.monotonic_ns()]
    finally:
        os.close(fd)


def _calibrate(store):
    # A measurement control only. Read the same 64-byte record twice.
    h = hashlib.sha256()
    with os.fdopen(
        os.open(store, os.O_RDONLY | os.O_DIRECT), "rb", buffering=0
    ) as f, ReadTrace(
        "synthetic",
        "direct-calibration",
        "Repeated 64-byte record in a direct page read.",
    ) as trace, mmap.mmap(
        -1, 4096
    ) as page:
        for _ in range(2):
            trace.intent(0, 64)
            n = os.preadv(f.fileno(), [page], 0)
            trace.read(4096, n)
            h.update(page[:64])
        trace.finish(h.hexdigest())


def _wait_ready(process, trace):
    deadline = time.monotonic() + 10
    with trace.open("rb") as source:
        while process.poll() is None and time.monotonic() < deadline:
            line = source.readline(4096)
            if line and loads(line).get("event_type") == "clock_anchor":
                return
            time.sleep(0.02)
    raise RuntimeError("Monitor failed to attach")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monitor", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--disk", required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if os.geteuid() == 0:
        parser.error("Run workloads without root privileges")
    if args.calibrate:
        if args.command:
            parser.error("Use either --calibrate or an installed workload")
    elif len(args.command) < 2 or args.command[0] != "--":
        parser.error("Expected -- followed by installed workload argv")
    monitor = args.monitor.resolve(strict=True)
    if file_digest(monitor) != args.sha256:
        parser.error("Collector hash differs from the installed pin")
    store = args.store.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use a fresh output directory")
    info = store.stat()
    run = _geometry(store, args.disk)
    run.update(schema_version=1, monitor_sha256=args.sha256, calibration=args.calibrate)
    trace = output / "nvme.jsonl"
    with trace.open("xb") as stream:
        process = subprocess.Popen([monitor, "--disk", args.disk], stdout=stream)
        try:
            _wait_ready(process, trace)
            run["before"] = _probe(store)
            os.environ.update(
                SMALL_READS_STORE=str(store), SMALL_READS_OUTPUT=str(output)
            )
            if args.calibrate:
                _calibrate(store)
            else:
                subprocess.run(args.command[1:], check=True)
            run["after"] = _probe(store)
            time.sleep(0.5)  # drain the monitor's 200 ms polling loop
            if process.poll() is not None:
                raise RuntimeError("Monitor exited before end of capture")
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
    now = store.stat()
    if (
        process.returncode
        or not os.path.samestat(info, now)
        or info.st_ctime_ns != now.st_ctime_ns
    ):
        raise RuntimeError("Monitor failed or immutable store changed")
    atomic_json(output / "run.json", run)


if __name__ == "__main__":
    main()
