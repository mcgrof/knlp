#!/usr/bin/env python3
# SPDX-License-Identifier: MIT

"""Mark RT-J pilot phases and summarize opt-in Rustler file-range intent."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import wraps
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
import time

KINDS = {
    "offsets_load": "Explicit bytes copied while loading the serialized offset table",
    "node_archive": "Serialized node envelope returned to the sampler",
    "adjacency_root": "Archived adjacency root envelope",
    "adjacency_row": "Archived adjacency vector descriptor envelope",
    "adjacency_candidates": "Archived candidate edge array envelope",
    "text_copy": "Embedding bytes requested and copied into token tensors",
}
EXACT_KINDS = {"offsets_load", "text_copy"}


def private_file(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w")


def emit(stream, event, **fields):
    print(json.dumps({"event": event, **fields}), file=stream, flush=True)


@contextmanager
def phase(stream, name):
    start = time.monotonic_ns()
    completed = False
    try:
        yield
        completed = True
    finally:
        emit(
            stream,
            "phase",
            phase=name,
            start_ns=start,
            end_ns=time.monotonic_ns(),
            complete=completed,
        )


def timed(function, stream, name):
    @wraps(function)
    def call(*args, **kwargs):
        with phase(stream, name):
            return function(*args, **kwargs)

    return call


def capture(args):
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("capture requires `-- /path/to/run.py [runner arguments]`")
    script = Path(command[0]).resolve(strict=True)
    if args.intent:
        os.environ["RTJ_IO_INTENT"] = str(args.intent.resolve())
    spec = spec_from_file_location("_rtj_pilot_capture", script)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load Python runner {script}")
    runner = module_from_spec(spec)
    sys.modules[spec.name] = runner
    sys.argv = [str(script), *command[1:]]
    sys.path.insert(0, str(script.parent))

    with private_file(args.phases) as stream:
        emit(stream, "header", version=1, clock="CLOCK_MONOTONIC", pid=os.getpid())
        finish = None
        with phase(stream, "pilot"):
            if os.environ.get("RTJ_IO_INTENT"):
                from rt import rustler

                finish = getattr(rustler, "finish_io_intent", None)
                if finish is None:
                    raise ValueError(
                        "I/O intent requires the patched Rustler extension"
                    )
            try:
                spec.loader.exec_module(runner)
                runner.Batches.__init__ = timed(
                    runner.Batches.__init__, stream, "graph_open"
                )
                runner.Batches.fragments = timed(
                    runner.Batches.fragments, stream, "sampling"
                )
                runner.Batches.__call__ = timed(
                    runner.Batches.__call__, stream, "prepare_batch"
                )
                runner.DeltaTrainer.fit_batch = timed(
                    runner.DeltaTrainer.fit_batch, stream, "train_update"
                )
                runner.evaluate = timed(runner.evaluate, stream, "evaluate")
                from rt import model

                model.resolve_checkpoint = timed(
                    model.resolve_checkpoint, stream, "resolve_checkpoint"
                )
                model.load_rt_model = timed(
                    model.load_rt_model, stream, "load_checkpoint"
                )
                model.save_model = timed(model.save_model, stream, "save_checkpoint")
                runner.main()
            finally:
                if finish is not None:
                    finish()
        emit(stream, "trailer")


class Phases:
    def __init__(self, path, pid=None):
        self.starts = {}
        self.ends = {}
        if path is None:
            return
        with path.open() as stream:
            entries = [json.loads(line) for line in stream]
        header = entries[0] if entries else {}
        found_pid = header.get("pid")
        if (
            len(entries) < 3
            or not isinstance(found_pid, int)
            or found_pid <= 0
            or (pid is not None and pid != found_pid)
            or header
            != {
                "event": "header",
                "version": 1,
                "clock": "CLOCK_MONOTONIC",
                "pid": found_pid,
            }
            or entries[-1] != {"event": "trailer"}
        ):
            raise ValueError("missing phase trailer or phase clock/pid mismatch")
        spans = defaultdict(list)
        for entry in entries[1:-1]:
            start = entry["start_ns"]
            end = entry["end_ns"]
            if (
                entry["event"] != "phase"
                or not entry["complete"]
                or not 0 <= start < end
            ):
                raise ValueError("invalid phase interval")
            spans[entry["phase"]].append((start, end))
        for name, intervals in spans.items():
            starts, ends = zip(*sorted(intervals))
            if any(end > start for end, start in zip(ends, starts[1:])):
                raise ValueError(f"overlapping intervals for {name}")
            self.starts[name] = starts
            self.ends[name] = ends

    def at(self, timestamp):
        active = []
        for name, starts in self.starts.items():
            i = bisect_right(starts, timestamp) - 1
            if i >= 0 and timestamp < self.ends[name][i]:
                active.append((starts[i], name))
        return [name for _, name in sorted(active)] or ["unscoped"]


def summarize_device(path, phases_path):
    phases = Phases(phases_path)
    inclusive = defaultdict(Counter)
    exclusive = defaultdict(Counter)
    with path.open() as stream:
        rows = json.load(stream)
    for row in rows:
        timestamp = row["ts"]
        filename = Path(row["file"]).name
        size = row["bytes"]
        if (
            not isinstance(timestamp, int)
            or timestamp < 0
            or not isinstance(size, int)
            or size <= 0
        ):
            raise ValueError("invalid NVMe command timestamp or size")
        active = phases.at(timestamp)
        for phase_name in active:
            inclusive[phase_name, filename][size] += 1
        exclusive[active[-1], filename][size] += 1

    def totals(counts):
        return [
            {
                "phase": name,
                "name": filename,
                "requests": sum(sizes.values()),
                "bytes": sum(size * count for size, count in sizes.items()),
                "size_requests": dict(sorted(sizes.items())),
            }
            for (name, filename), sizes in sorted(counts.items())
        ]

    return {
        "schema": 1,
        "clock": "CLOCK_MONOTONIC",
        "assignment": "NVMe setup timestamps matched to phases from the same observed run",
        "exclusive_by_phase": totals(exclusive),
        "inclusive_by_phase": totals(inclusive),
    }


class Totals:
    def __init__(self, page_bytes):
        self.page_bytes = page_bytes
        self.sizes = Counter()
        self.pages = defaultdict(set)
        self.exact_ranges = defaultdict(set)

    def add(self, file_id, offset, length, exact):
        self.sizes[length] += 1
        end = offset + length
        first = offset // self.page_bytes
        last = (end - 1) // self.page_bytes
        self.pages[file_id].update(range(first, last + 1))
        if exact:
            self.exact_ranges[file_id].add((offset, end))

    def unique_exact_bytes(self):
        count = 0
        for ranges in self.exact_ranges.values():
            previous_end = 0
            for start, end in sorted(ranges):
                if end > previous_end:
                    count += end - max(previous_end, start)
                    previous_end = end
        return count

    def as_dict(self):
        data = {
            "requests": sum(self.sizes.values()),
            "logical_bytes": sum(size * count for size, count in self.sizes.items()),
            "unique_file_pages": sum(map(len, self.pages.values())),
            "size_requests": dict(sorted(self.sizes.items())),
        }
        if self.exact_ranges:
            data["unique_exact_bytes"] = self.unique_exact_bytes()
        return data


def summarize(path, phases_path, page_bytes):
    files = {}
    by_kind = defaultdict(lambda: Totals(page_bytes))
    by_phase = defaultdict(lambda: Totals(page_bytes))
    by_file = defaultdict(lambda: Totals(page_bytes))
    rows = 0
    trailer_seen = False
    last_timestamp = 0
    with path.open() as stream:
        header = stream.readline().rstrip("\n").split("\t")
        if len(header) != 4 or header[:3] != ["RTJIO", "1", "CLOCK_MONOTONIC"]:
            raise ValueError("invalid I/O intent header")
        pid = int(header[3])
        phases = Phases(phases_path, pid)
        for line in stream:
            fields = line.rstrip("\n").split("\t")
            if trailer_seen:
                raise ValueError("data after I/O intent trailer")
            if fields[0] == "F" and len(fields) == 4:
                file_id, size = map(int, fields[1:3])
                if file_id != len(files) or size < 0:
                    raise ValueError("invalid I/O intent file registration")
                files[file_id] = (Path(fields[3]).name, size)
            elif fields[0] == "R" and len(fields) == 6:
                timestamp = int(fields[1])
                kind = fields[2]
                file_id, offset, length = map(int, fields[3:])
                if (
                    timestamp < last_timestamp
                    or kind not in KINDS
                    or file_id not in files
                    or offset < 0
                    or length <= 0
                    or offset + length > files[file_id][1]
                ):
                    raise ValueError("invalid I/O intent range or timestamp")
                last_timestamp = timestamp
                rows += 1
                exact = kind in EXACT_KINDS
                by_kind[kind].add(file_id, offset, length, exact)
                by_file[file_id, kind].add(file_id, offset, length, exact)
                for name in phases.at(timestamp):
                    by_phase[name, kind].add(file_id, offset, length, exact)
            elif fields[0] == "E" and len(fields) == 3:
                trailer_seen = list(map(int, fields[1:])) == [rows, len(files)]
                if not trailer_seen:
                    raise ValueError("I/O intent trailer count mismatch")
            else:
                raise ValueError(f"invalid I/O intent record type {fields[0]!r}")
    if not trailer_seen:
        raise ValueError("missing I/O intent trailer")
    return {
        "schema": 1,
        "page_bytes": page_bytes,
        "pid": pid,
        "trace_rows": rows,
        "kinds": KINDS,
        "phase_scope": "Nested phases are inclusive. Sum only non-overlapping phases.",
        "by_kind": {kind: total.as_dict() for kind, total in sorted(by_kind.items())},
        "by_file": [
            {
                "file_id": file_id,
                "name": files[file_id][0],
                "file_bytes": files[file_id][1],
                "kind": kind,
                **total.as_dict(),
            }
            for (file_id, kind), total in sorted(by_file.items())
        ],
        "by_phase": [
            {"phase": name, "kind": kind, **total.as_dict()}
            for (name, kind), total in sorted(by_phase.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    record = sub.add_parser("capture", help="run pilot with phase markers")
    record.add_argument("--phases", type=Path, required=True)
    record.add_argument(
        "--intent", type=Path, help="new raw trace path, needs patched Rustler"
    )
    record.add_argument("command", nargs=argparse.REMAINDER)
    report = sub.add_parser("report", help="summarize a complete Rustler trace")
    report.add_argument("trace", type=Path)
    report.add_argument("--phases", type=Path)
    report.add_argument("--page-bytes", type=int, default=4096)
    report.add_argument("--output", type=Path)
    device = sub.add_parser("device", help="attribute observed NVMe commands to phases")
    device.add_argument("commands", type=Path)
    device.add_argument("--phases", type=Path, required=True)
    device.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "capture":
            capture(args)
        else:
            if args.action == "report":
                if args.page_bytes <= 0:
                    raise ValueError("page size must be positive")
                data = summarize(args.trace, args.phases, args.page_bytes)
            else:
                data = summarize_device(args.commands, args.phases)
            summary = json.dumps(data, indent=2)
            if args.output:
                with private_file(args.output) as stream:
                    print(summary, file=stream)
            else:
                print(summary)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
