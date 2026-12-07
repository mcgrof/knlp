# SPDX-License-Identifier: MIT
"""Measure RT-J input-file residency, mmap faults and completed NVMe commands."""

from argparse import ArgumentParser, REMAINDER
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import ctypes
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diskgraph"))
from device import load_extents, select


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def load_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def store(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def residency(path, evict):
    with path.open("rb") as source:
        if evict:
            os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        size = os.fstat(source.fileno()).st_size
        pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        if pages == 0:
            raise ValueError(f"Empty input file: {path}")
        vec = (ctypes.c_ubyte * pages)()
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
        libc.mincore.restype = ctypes.c_int
        with mmap.mmap(source.fileno(), size, access=mmap.ACCESS_COPY) as area:
            address = ctypes.addressof(ctypes.c_char.from_buffer(area))
            if libc.mincore(address, size, vec):
                errno = ctypes.get_errno()
                raise OSError(errno, os.strerror(errno), str(path))
        return {"pages": pages, "resident_pages": sum(v & 1 for v in vec)}


def file_identity(path):
    stat = path.stat()
    return {
        "inode": stat.st_ino,
        "device": f"{os.major(stat.st_dev)}:{os.minor(stat.st_dev)}",
        "size": stat.st_size,
    }


def namespace(path):
    source, fs = command("findmnt", "-T", str(path), "-no", "SOURCE,FSTYPE").split()
    if fs != "xfs":
        raise ValueError("The extent join requires local XFS")
    device = Path(source).resolve().name
    sysfs = Path("/sys/class/block") / device
    if (sysfs / "partition").exists():
        leaf = command("lsblk", "-ndo", "PKNAME", source)
        start = int((sysfs / "start").read_text())
    else:
        leaf, start = device, 0
    if not re.fullmatch(r"nvme[0-9]+n[0-9]+", leaf):
        raise ValueError("The observer requires a local NVMe namespace")
    return leaf, start


@contextmanager
def observer(root, tool, name, ready, *args):
    stderr_path = root / f"{name}.stderr"
    pidfile = root / f"{name}.pid"
    with stderr_path.open("x") as stderr, (root / f"{name}.stdout").open("x") as stdout:
        process = subprocess.Popen(
            [
                "sudo",
                "-n",
                "sh",
                "-c",
                'umask 022; logpid=$1; shift; echo "$$" > "$logpid"; exec "$@"',
                "sh",
                str(pidfile),
                str(tool.resolve()),
                *args,
                "--jsonl",
                str(root / f"{name}.jsonl"),
            ],
            stdout=stdout,
            stderr=stderr,
        )
        try:
            deadline = time.monotonic() + 15
            while ready not in stderr_path.read_text():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{name} did not attach. See {stderr_path}")
                time.sleep(0.05)
            yield process
            if process.poll() is not None:
                raise RuntimeError(f"{name} ended before the workload")
        finally:
            if process.poll() is None and pidfile.is_file():
                subprocess.run(
                    ["sudo", "-n", "kill", "-INT", str(int(pidfile.read_text()))],
                    check=True,
                )
            if process.wait(timeout=20):
                raise RuntimeError(f"{name} failed. See {stderr_path}")


def capture(args):
    graph = args.graph.resolve()
    model = args.checkpoint.resolve()
    paths = [
        graph / "nodes.rkyv",
        graph / "offsets.rkyv",
        graph / "p2f_adj.rkyv",
        graph / "text_emb_all-MiniLM-L12-v2.bin",
        model,
    ]
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Use unique monitored file names")
    leaf, partition_start = namespace(graph)
    if namespace(model) != (leaf, partition_start):
        raise ValueError("Place the watched inputs on a single XFS mount")
    root = args.output.resolve()
    root.mkdir(parents=True)
    metadata = {
        "cache": args.cache,
        "partition_start_sectors": partition_start,
        "page_bytes": mmap.PAGESIZE,
        "files": {
            str(path): {
                **file_identity(path),
                "before": residency(path, evict=args.cache == "cold"),
            }
            for path in paths
        },
    }
    with (root / "fiemap.txt").open("x") as fiemap:
        subprocess.run(
            [shutil.which("filefrag") or "/usr/sbin/filefrag", "-b512", "-v", *paths],
            stdout=fiemap,
            check=True,
        )
    load_extents(root / "fiemap.txt", partition_start=partition_start)
    argv = args.workload
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise ValueError("Pass the workload after --")
    child = subprocess.Popen(["sh", "-c", 'kill -STOP "$$"; exec "$@"', "sh", *argv])
    try:
        _, status = os.waitpid(child.pid, os.WUNTRACED)
        if not os.WIFSTOPPED(status):
            raise RuntimeError("Could not stop the workload for PID-scoped attach")
        with ExitStack() as stack:
            stack.enter_context(
                observer(
                    root,
                    args.mmap_monitor,
                    "mmap",
                    "tracing filemap_fault",
                    "--pid",
                    str(child.pid),
                    "--dur",
                    "900",
                )
            )
            stack.enter_context(
                observer(
                    root,
                    args.nvme_monitor,
                    "nvme",
                    "attached",
                    "--disk",
                    leaf,
                    "--dur",
                    "900",
                )
            )
            metadata["start_ns"] = time.monotonic_ns()
            child.send_signal(signal.SIGCONT)
            metadata["exit_code"] = child.wait(timeout=870)
            metadata["end_ns"] = time.monotonic_ns()
            time.sleep(0.2)
        for path in paths:
            metadata["files"][str(path)]["after"] = residency(path, evict=False)
        store(root / "run.json", metadata)
        if metadata["exit_code"]:
            raise RuntimeError(f"Observed workload exited {metadata['exit_code']}")
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def summarize(root):
    metadata = json.loads((root / "run.json").read_text())
    extents = load_extents(
        root / "fiemap.txt", partition_start=metadata["partition_start_sectors"]
    )
    start, end = metadata["start_ns"], metadata["end_ns"]
    source = load_jsonl(root / "nvme.jsonl")
    events, coverage = select(source, start, end, extents, allow_empty=True)
    trailer = next(event for event in events if event["event_type"] == "drops")
    if trailer.get("inflight_fail", 0):
        raise RuntimeError("NVMe observer lost in-flight command identities")
    unit = next(
        event["lba_bytes"] for event in events if event["event_type"] == "capture_meta"
    )
    starts = [extent[0] for extent in extents]
    files = {
        Path(path).name: {
            **entry,
            "nvme_read_bytes": 0,
            "nvme_reads_by_size": Counter(),
            "mmap_faults": 0,
            "mmap_major_faults": 0,
            "page_cache_insert_bytes": 0,
            "read_syscall_intent_bytes": 0,
            "read_syscalls": 0,
        }
        for path, entry in metadata["files"].items()
    }
    fd_keys = {(value["device"], value["inode"]): value for value in files.values()}
    mmap_events = load_jsonl(root / "mmap.jsonl")
    if mmap_events[0].get("type") != "meta" or mmap_events[-1].get("type") != "end":
        raise RuntimeError("Incomplete mmap observer output")
    for row in mmap_events:
        target = fd_keys.get((row.get("dev"), row.get("ino")))
        if target is None:
            continue
        if row.get("table") == "faults":
            target["mmap_faults"] += row["faults"]
            target["mmap_major_faults"] += row["major"]
        elif row.get("table") == "pgcache_fill":
            target["page_cache_insert_bytes"] += row["fill_bytes"]
        elif row.get("table") == "syscall_io" and row["rw"] == "R":
            target["read_syscall_intent_bytes"] += row["bytes"]
            target["read_syscalls"] += row["calls"]
    commands = []
    for row in events:
        if row["event_type"] != "nvme_cmd":
            continue
        byte = row["slba"] * unit
        extent = extents[bisect_right(starts, byte) - 1]
        name = Path(extent[2]).name
        files[name]["nvme_read_bytes"] += row["bytes"]
        files[name]["nvme_reads_by_size"][row["bytes"]] += 1
        commands.append({"ts": row["ts"], "file": name, "bytes": row["bytes"]})
    grouped = defaultdict(int)
    for row in commands:
        group = "checkpoint" if row["file"].endswith(".safetensors") else "graph"
        grouped[group] += row["bytes"]
    store(root / "commands.json", commands)
    store(
        root / "summary.json",
        {
            "cache": metadata["cache"],
            "page_bytes": metadata["page_bytes"],
            "wall_seconds": (end - start) / 1e9,
            "files": files,
            "nvme_bytes_by_group": dict(grouped),
            "device_coverage": coverage,
            "nvme_dropped": trailer["dropped"],
        },
    )


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    observed = sub.add_parser("capture")
    observed.add_argument("--graph", type=Path, required=True)
    observed.add_argument("--checkpoint", type=Path, required=True)
    observed.add_argument("--output", type=Path, required=True)
    observed.add_argument("--cache", choices=("cold", "warm"), required=True)
    observed.add_argument("--mmap-monitor", type=Path, required=True)
    observed.add_argument("--nvme-monitor", type=Path, required=True)
    observed.add_argument("workload", nargs=REMAINDER)
    reduced = sub.add_parser("summarize")
    reduced.add_argument("capture", type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        capture(args)
        summarize(args.output)
    else:
        summarize(args.capture)


if __name__ == "__main__":
    main()
