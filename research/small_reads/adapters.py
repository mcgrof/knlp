# SPDX-License-Identifier: MIT
"""Normalize existing evidence without upgrading estimates into measurements."""

from pathlib import Path
import re

from .common import beneath, file_digest, loads, read_json, source_record
from .schema import validate

FORMATS = {
    "ebpf-window-v1",
    "normalized-v1",
    "dgraphfin-summary-v1",
    "dgraphfin-trace-v1",
    "kumo-directory-v1",
    "kumo-receipt-v1",
}


def empty_capture(workflow_id, variant, evidence_kind="observed_capture"):
    return {
        "schema_version": 1,
        "workflow_id": workflow_id,
        "variant": variant,
        "evidence_kind": evidence_kind,
        "intent_definition": "Unspecified application demand",
        "controls": {
            "dataset_id": None,
            "query_id": None,
            "scope_id": None,
            "cache_state": "unknown",
            "memory_limit_bytes": None,
            "environment_id": None,
            "comparison_group": None,
        },
        "counts": dict.fromkeys(
            (
                "intent_bytes",
                "unique_intent_bytes",
                "file_submitted_bytes",
                "file_completed_bytes",
                "nvme_read_bytes",
                "file_requests",
                "nvme_requests",
                "operations",
            )
        ),
        "checks": {
            "intent_complete": False,
            "device_capture_complete": None,
            "dropped_events": None,
            "read_errors": None,
            "unpaired_reads": None,
            "attribution_valid": None,
            "output_digest": None,
        },
        "features": {},
        "timing": {"wall_seconds": None, "cpu_seconds": None, "p95_ms": None},
        "provenance": {
            "adapter": "small-reads-v1",
            "code_revision": None,
            "sources": [],
            "notes": [],
        },
    }


def jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            if len(line) > 2 * 1024 * 1024:
                raise ValueError("Trace line exceeds the supported size")
            yield loads(line)


def nvme_window(path, start, end):
    """Validate one leaf-namespace capture and account for completed reads.

    A command belongs to the interval by its submission timestamp. Its
    completion may be after the interval. Pending boundary reads fail closed.
    Namespace totals are not automatically attributable to an application.
    """
    if not 0 <= start < end:
        raise ValueError("Invalid phase interval")
    headers, drops, pending = [], [], {}
    total_bytes = total_reads = errors = orphan_reads = 0
    ended = False
    for row in jsonl(path):
        kind = row.get("event_type")
        if ended:
            raise ValueError("Events follow final drop accounting")
        if kind == "capture_meta":
            headers.append(row)
            if (
                row.get("schema_version") != 1
                or row.get("emitter") != "nvme_tp_monitor"
                or row.get("disk_filter") is not True
                or row.get("lba_bytes") not in (512, 4096)
            ):
                raise ValueError(
                    "Expected a qualified single-namespace nvme_tp_monitor capture"
                )
        elif kind == "drops":
            drops.append(row)
            ended = True
        elif kind in ("nvme_cmd", "nvme_cmp"):
            if len(headers) != 1:
                raise ValueError("Device event lacks unique capture metadata")
            key = row["hwq"], row["cid"]
            if kind == "nvme_cmd":
                if key in pending:
                    raise ValueError("NVMe identity reused before completion")
                pending[key] = row
            else:
                command = pending.pop(key, None)
                if command is None:
                    if start <= row["ts"] < end:
                        orphan_reads += 1
                    continue
                if (
                    row["ts"] < command["ts"]
                    or row["ts"] - command["ts"] != row["lat_ns"]
                ):
                    raise ValueError("NVMe completion time does not reconcile")
                if command["op_name"] != "read" or not start <= command["ts"] < end:
                    continue
                if row["status"] != 0:
                    errors += 1
                    continue
                size = command["bytes"]
                if type(size) is not int or size <= 0 or size % headers[0]["lba_bytes"]:
                    raise ValueError("Invalid device read length")
                total_bytes += size
                total_reads += 1
        elif kind != "clock_anchor":
            raise ValueError(f"Unsupported NVMe event: {kind}")
    if len(headers) != 1 or len(drops) != 1 or type(drops[0].get("dropped")) is not int:
        raise ValueError("Missing capture metadata or final drop accounting")
    unpaired = orphan_reads + sum(
        c["op_name"] == "read" and start <= c["ts"] < end for c in pending.values()
    )
    return {
        "bytes": total_bytes,
        "reads": total_reads,
        "checks": {
            "device_capture_complete": True,
            "dropped_events": drops[0]["dropped"],
            "read_errors": errors,
            "unpaired_reads": unpaired,
        },
    }


class InputReader:
    def __init__(self, entry):
        self.entry = entry
        self.path = Path(entry["path"])
        if self.path.is_symlink():
            raise ValueError("Input root must not be a symlink")
        self.path = self.path.resolve()
        self.sources = []
        self.opened = {}

    def file(self, name=None):
        path = self.path if name is None else beneath(self.path, name)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing input file: {path.name}")
        key = name or path.name
        sha = file_digest(path)
        expected = self.entry.get("sha256", {}).get(key)
        if expected and expected != sha:
            raise ValueError(f"Input digest changed: {key}")
        self.opened[path] = sha
        if not any(s["uri"] == path.as_uri() for s in self.sources):
            self.sources.append({"uri": path.as_uri(), "sha256": sha})
        return path

    def finish(self, capture):
        for path, expected in self.opened.items():
            if file_digest(path) != expected:
                raise ValueError("Input changed during analysis")
        declared = self.entry.get("sha256", {})
        actual_names = {
            p.name if self.path.is_file() else str(p.relative_to(self.path))
            for p in self.opened
        }
        if declared and actual_names - declared.keys():
            raise ValueError("The input pin manifest omits a consumed file")
        capture["provenance"]["sources"].extend(self.sources)
        options = self.entry.get("options", {})
        capture["controls"].update(options.get("controls", {}))
        capture["features"].update(options.get("features", {}))
        if "code_revision" in options:
            capture["provenance"]["code_revision"] = options["code_revision"]
        capture["provenance"]["adapter"] = self.entry["format"]
        return validate("capture", capture)


def kumo_receipt(reader, options):
    variant = options.get("variant", "stock")
    index = options.get("pass_index", 0)
    record = read_json(reader.file())["stack_audit"][variant]
    row = record["passes"][index]
    c = empty_capture("kumo", variant, "archived_receipt")
    c["intent_definition"] = (
        "Encoded planner header and record ranges, counting repeated requests."
    )
    c["controls"].update(
        dataset_id="rel-stack/user-engagement",
        cache_state="cold" if index == 0 else "warm",
        scope_id="tracked-edge-files",
    )
    c["counts"].update(
        intent_bytes=row["planner_bytes"],
        file_submitted_bytes=row["buffered_bytes"],
        nvme_read_bytes=row["nvme_edge_bytes"],
        file_requests=row["buffered_requests"],
        nvme_requests=row["nvme_edge_reads"],
        operations=record["seeds"],
    )
    c["checks"].update(intent_complete=True, output_digest=row["feature_digest"])
    c["timing"].update(
        wall_seconds=row["wall_s"], cpu_seconds=row["cpu_s"], p95_ms=row["batch_p95_ms"]
    )
    c["features"].update(immutable_records=True, repeated_pages_within_batch=None)
    c["provenance"]["notes"].append(
        "Imported audited summary. Repeated-page locality and full comparison controls require the original capture or its documented experiment contract."
    )
    return c


def kumo_directory(reader, options):
    from tools.reproduce.diskgraph.intent import read_trace, shape
    from tools.reproduce.diskgraph.device import load_extents, select

    intent_path = reader.file("intent.jsonl")
    live = read_json(reader.file("live.json"))
    if live["backend"] != "buffered":
        raise ValueError("The raw Kumo adapter requires Buffered intent")
    row = live["passes"][options.get("pass_index", 0)]
    start, end = row["start_ns"], row["end_ns"]
    if not 0 <= start < end:
        raise ValueError("Invalid Kumo phase interval")
    files, demands, waves = read_trace(intent_path)
    demands = [r for r in demands if start <= r["at_ns"] < end]
    waves = [r for r in waves if start <= r["at_ns"] < end]
    if not demands or not waves:
        raise ValueError("Empty application intent interval")
    metrics = shape(files, demands, waves, start, end)
    c = empty_capture("kumo", options.get("variant", "buffered"))
    c["intent_definition"] = (
        "Encoded planner header and record ranges, counting repeated requests."
    )
    c["controls"].update(dataset_id=live["dataset"], scope_id="tracked-edge-files")
    c["counts"].update(
        intent_bytes=metrics["planner_requested_bytes_with_reuse"],
        unique_intent_bytes=metrics["planner_distinct_bytes"],
        file_submitted_bytes=metrics["io_uring_requested_bytes_including_eof"],
        file_requests=metrics["io_uring_requests"],
        operations=live["seeds_per_pass"],
    )
    c["checks"].update(intent_complete=True, output_digest=row.get("feature_digest"))
    c["timing"].update(wall_seconds=row["wall_s"], cpu_seconds=row["cpu_s"])
    c["features"].update(
        immutable_records=True,
        intent_requests=metrics["planner_ranges"],
        intent_under_4096=metrics["planner_ranges_lt_4k"],
        submission_under_4096=sum(
            count
            for size, count in metrics["io_uring_request_size_histogram"].items()
            if size < 4096
        ),
    )
    c["provenance"]["code_revision"] = live.get("runtime")
    c["provenance"]["notes"].append(
        "The Buffered trace records submitted lengths; its EOF completion estimate is not a measured completion counter. Cache state requires an explicit experiment assertion."
    )
    if (reader.path / "nvme.jsonl").exists():
        device_path = reader.file("nvme.jsonl")
        window = nvme_window(device_path, start, end)
        c["checks"].update(window["checks"])
        if any(
            window["checks"][name] != 0
            for name in ("dropped_events", "read_errors", "unpaired_reads")
        ):
            c["provenance"]["notes"].append(
                "Incomplete or failed device capture; no attributed device result."
            )
        else:
            offset_path = reader.file("partition-start-sectors")
            extents = load_extents(
                reader.file("fiemap.txt"), int(offset_path.read_text())
            )
            _, stats = select(
                jsonl(device_path),
                start,
                end,
                extents,
                allow_empty=True,
                keep_events=False,
            )
            c["counts"].update(
                nvme_read_bytes=stats.get("payload_bytes", 0),
                nvme_requests=stats.get("payload_reads", 0),
            )
            c["checks"]["attribution_valid"] = (
                stats.get("unattributed_overlaps_index_bytes", 0) == 0
            )
            c["provenance"]["notes"].append(
                "Extent attribution assumes the qualified immutable local-file mapping. Unrelated namespace reads are excluded."
            )
    return c


def dgraphfin_summary(reader, options):
    value = read_json(reader.file())
    layout, access = options.get("layout", "natural"), options.get("access", "neighbor")
    row = value["results"][layout][access]
    c = empty_capture(
        "dgraphfin",
        f"{layout}-{access}",
        "synthetic_workload" if value["meta"].get("smoke") else "observed_capture",
    )
    c["controls"].update(
        dataset_id=value["meta"]["dataset"],
        cache_state="direct" if row["direct"] else "unknown",
        scope_id="feature-store",
    )
    c["intent_definition"] = (
        "Supervised seed feature bytes, counting repeats; excludes unsupervised neighbor demand."
    )
    c["counts"].update(
        intent_bytes=row["signal_bytes"],
        file_completed_bytes=row["bytes_read"],
        file_requests=row["read_ops"],
    )
    c["checks"]["intent_complete"] = True
    c["timing"]["wall_seconds"] = row["seconds"]
    c["features"].update(immutable_records=True, reorderable_layout=True)
    c["provenance"]["notes"].append(
        "Store read counters are not independently observed NVMe traffic. Time-bounded samplers can consume different amounts of useful work; no output digest is recorded by this legacy summary."
    )
    return c


def _phase_fields(line):
    return dict(re.findall(r"([a-z_]+)=([^\s]+)", line))


def dgraphfin_trace(reader, options):
    markers = (
        reader.file(options.get("markers", "trace.phase.txt")).read_text().splitlines()
    )
    starts = [
        _phase_fields(line) for line in markers if line.startswith("PHASE_START ")
    ]
    ends = [_phase_fields(line) for line in markers if line.startswith("PHASE_END ")]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("Expected exactly one complete DGraphFin phase")
    first, last = starts[0], ends[0]
    window = nvme_window(
        reader.file(options.get("trace", "trace.jsonl")),
        int(first["mono_ns"]),
        int(last["mono_ns"]),
    )
    c = empty_capture("dgraphfin", first["layout"] + "-" + first["access"])
    c["intent_definition"] = (
        "Supervised seed feature bytes, counting repeats; excludes unsupervised neighbor demand."
    )
    c["controls"].update(
        dataset_id="dgraphfin",
        scope_id="isolated-namespace-window",
        cache_state="direct",
    )
    c["counts"].update(
        intent_bytes=int(last["signal_bytes"]),
        file_completed_bytes=int(last["store_bytes"]),
        file_requests=int(last["read_ops"]),
        nvme_read_bytes=window["bytes"],
        nvme_requests=window["reads"],
    )
    c["checks"].update(window["checks"], intent_complete=True)
    c["checks"]["attribution_valid"] = (
        options.get("namespace_exclusive") is True
        and window["bytes"] == int(last["store_bytes"])
        and window["reads"] == int(last["read_ops"])
    )
    c["features"].update(
        immutable_records=True,
        reorderable_layout=True,
        record_bytes=int(first["feat_bytes"]),
    )
    c["timing"]["wall_seconds"] = (int(last["mono_ns"]) - int(first["mono_ns"])) / 1e9
    c["provenance"]["notes"].append(
        "Namespace attribution requires the operator's isolation assertion and exact store/device count reconciliation. O_DIRECT alone is not an attribution or completeness proof."
    )
    return c


def load_input(entry, *, verified_files=None):
    from .ebpf import ebpf_window

    if entry["format"] not in FORMATS:
        raise ValueError("Unsupported capture format")
    reader = InputReader(entry)
    options = entry.get("options", {})
    if entry["format"] == "normalized-v1":
        capture = validate("capture", read_json(reader.file()))
    else:
        adapter = {
            "ebpf-window-v1": ebpf_window,
            "kumo-directory-v1": kumo_directory,
            "kumo-receipt-v1": kumo_receipt,
            "dgraphfin-summary-v1": dgraphfin_summary,
            "dgraphfin-trace-v1": dgraphfin_trace,
        }[entry["format"]]
        capture = adapter(reader, options)
    if capture["workflow_id"] != entry["workflow_id"]:
        raise ValueError("Capture workflow differs from its registration")
    capture = reader.finish(capture)
    if verified_files is not None:
        verified_files.update(reader.opened)
    return capture
