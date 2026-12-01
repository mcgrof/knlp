#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic control for the syscall and NVMe tracers.

The script performs a fixed list of file operations and keeps its own
ledger of what it asked for and what the kernel returned. It runs both
tracers around the operations and then checks the captures against
the ledger.

Syscall level: the capture is filtered to this process, so the check
is exact: every ledger operation must appear once with the same
result, and the loss counters must be zero.

Device level: the drive may be shared, so the check uses only the
commands that fall inside the test file's extents. The file is
preallocated and fully written before the capture starts, and the
timed operations overwrite it in place with direct I/O, so its extent
map does not change during the capture. Direct reads and writes must
appear at the drive byte for byte. Flush and Force Unit Access are
reported for the whole namespace and are not asserted.

Hole punch, rename and unlink use a second file and are checked at
the syscall level only: they change the extent map, so a map taken
once cannot attribute their device traffic.

Usage: tracer_control.py --dir DIR --tracers TRACER_DIR --out OUTDIR
Needs passwordless sudo for the two tracers.
"""

import argparse
import collections
import ctypes
import fcntl
import json
import mmap
import os
import signal
import struct
import subprocess
import sys
import threading
import time

MIB = 1 << 20
FILE_BYTES = 64 * MIB
FS_IOC_FIEMAP = 0xC020660B
FALLOC_FL_KEEP_SIZE = 1
FALLOC_FL_PUNCH_HOLE = 2


def fiemap(fd: int) -> list[tuple[int, int, int]]:
    """Return (logical, physical, length) in bytes for every extent."""
    count = 512
    head = struct.pack("=QQLLLL", 0, 2**64 - 1, 1, 0, count, 0)
    buf = bytearray(head + bytes(56 * count))
    fcntl.ioctl(fd, FS_IOC_FIEMAP, buf)
    mapped = struct.unpack_from("=L", buf, 20)[0]
    out = []
    for i in range(mapped):
        logical, physical, length = struct.unpack_from("=QQQ", buf, 32 + 56 * i)
        out.append((logical, physical, length))
    return out


def device_of(path: str) -> tuple[str, str, int]:
    """Return (partition, whole disk, partition start in bytes)."""
    st = os.stat(path)
    major, minor = os.major(st.st_dev), os.minor(st.st_dev)
    link = os.path.realpath(f"/sys/dev/block/{major}:{minor}")
    part = os.path.basename(link)
    start = 0
    disk = part
    if os.path.exists(f"{link}/partition"):
        start = int(open(f"{link}/start").read()) * 512
        disk = os.path.basename(os.path.dirname(link))
    return part, disk, start


def aligned(n: int, fill: int) -> mmap.mmap:
    b = mmap.mmap(-1, n)
    b.write(bytes([fill]) * n)
    return b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tracers", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.dir, exist_ok=True)
    main_path = os.path.join(a.dir, "control-main.bin")
    side_path = os.path.join(a.dir, "control-side.bin")
    for p in (main_path, side_path, side_path + ".renamed"):
        if os.path.exists(p):
            os.unlink(p)

    # Prepare outside the capture: allocate, write every block, sync.
    fd = os.open(main_path, os.O_RDWR | os.O_CREAT | os.O_DIRECT, 0o600)
    os.posix_fallocate(fd, 0, FILE_BYTES)
    block = aligned(8 * MIB, 0x11)
    for off in range(0, FILE_BYTES, 8 * MIB):
        os.pwrite(fd, block, off)
    os.fsync(fd)
    extents = fiemap(fd)
    part, disk, part_start = device_of(main_path)
    lba = int(open(f"/sys/class/block/{disk}/queue/logical_block_size").read())
    ranges = [
        (part_start + phys, part_start + phys + length) for _, phys, length in extents
    ]

    nvme_out = os.path.join(a.out, "nvme.jsonl")
    sys_out = os.path.join(a.out, "syscalls.jsonl")
    nv = subprocess.Popen(
        [
            "sudo",
            "-n",
            f"{a.tracers}/nvme_tp_monitor",
            "--disk",
            disk,
            "--jsonl",
            nvme_out,
        ],
        stderr=open(os.path.join(a.out, "nvme_tp.err"), "w"),
    )
    sc = subprocess.Popen(
        [
            "sudo",
            "-n",
            f"{a.tracers}/syscall_monitor",
            "--pid",
            str(os.getpid()),
            "--jsonl-out",
            sys_out,
            "--quiet",
        ],
        stderr=open(os.path.join(a.out, "syscall.err"), "w"),
    )
    time.sleep(3)

    ledger = []

    def note(name, ret, count=None, offset=None, err=0, ino=None):
        ledger.append(
            {
                "name": name,
                "ret": ret,
                "count": count,
                "offset": offset,
                "errno": err,
                "ino": ino,
                "tid": threading.get_native_id(),
            }
        )

    main_ino = os.fstat(fd).st_ino
    sizes = [4096, 65536, MIB, 2 * MIB, 8 * MIB]
    direct_w = direct_r = 0
    off = 0
    for i, n in enumerate(sizes):
        buf = aligned(n, 0x20 + i)
        r = os.pwrite(fd, buf, off)
        note("pwrite64", r, n, off, ino=main_ino)
        direct_w += r
        if i % 2 == 0:
            os.fdatasync(fd)
            note("fdatasync", 0, ino=main_ino)
        off += 8 * MIB
    off = 0
    for n in sizes:
        r = len(os.pread(fd, n, off))
        note("pread64", r, n, off, ino=main_ino)
        direct_r += r
        off += 8 * MIB

    # Four threads, each with its own descriptor on the same file.
    def worker(k: int) -> None:
        f = os.open(main_path, os.O_RDWR | os.O_DIRECT)
        b = aligned(MIB, 0x40 + k)
        base = 40 * MIB + k * 4 * MIB
        for j in range(4):
            r = os.pwrite(f, b, base + j * MIB)
            note("pwrite64", r, MIB, base + j * MIB, ino=main_ino)
        os.close(f)

    before = len(ledger)
    ts = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    direct_w += sum(e["ret"] for e in ledger[before:])

    # A read that ends at end of file returns fewer bytes than asked.
    bfd = os.open(main_path, os.O_RDONLY)
    r = len(os.pread(bfd, 8192, FILE_BYTES - 4096))
    note("pread64", r, 8192, FILE_BYTES - 4096, ino=main_ino)
    os.close(bfd)
    # A call that fails.
    try:
        os.pread(bfd, 4096, 0)
        note("pread64", 0, 4096, 0)
    except OSError as e:
        note("pread64", -1, 4096, 0, err=e.errno)

    # Second file: buffered write, sync, hole punch, rewrite, rename, unlink.
    sfd = os.open(side_path, os.O_RDWR | os.O_CREAT, 0o600)
    side_ino = os.fstat(sfd).st_ino
    r = os.pwrite(sfd, b"\x33" * (4 * MIB), 0)
    note("pwrite64", r, 4 * MIB, 0, ino=side_ino)
    os.fdatasync(sfd)
    note("fdatasync", 0, ino=side_ino)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.fallocate.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_longlong,
    ]
    rc = libc.fallocate(sfd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, MIB, 2 * MIB)
    note("fallocate", rc, 2 * MIB, MIB, ino=side_ino)
    r = os.pwrite(sfd, b"\x44" * MIB, MIB)
    note("pwrite64", r, MIB, MIB, ino=side_ino)
    os.fsync(sfd)
    note("fsync", 0, ino=side_ino)
    os.close(sfd)
    os.rename(side_path, side_path + ".renamed")
    note("rename", 0)
    os.unlink(side_path + ".renamed")
    note("unlink", 0)

    os.close(fd)
    time.sleep(3)
    for p in (sc, nv):
        subprocess.run(["sudo", "-n", "kill", "-INT", str(p.pid)], check=False)
    for p in (sc, nv):
        p.wait(timeout=60)
    os.unlink(main_path)

    # ---- check the syscall capture ----
    calls = []
    loss = None
    for line in open(sys_out):
        rec = json.loads(line)
        if rec.get("type") == "call":
            calls.append(rec)
        elif rec.get("type") == "loss":
            loss = rec
    want = collections.Counter()
    for e in ledger:
        want[(e["name"], e["ret"], e["count"], e["offset"], e["errno"], e["ino"])] += 1
    names = {e["name"] for e in ledger}
    got = collections.Counter()
    for c in calls:
        name = c.get("name")
        if name in ("rename", "renameat", "renameat2"):
            name = "rename"
        if name in ("unlink", "unlinkat"):
            name = "unlink"
        if name not in names:
            continue
        ret = c.get("ret")
        err = c.get("errno") or 0
        if name in ("pwrite64", "pread64"):
            key = (
                name,
                -1 if err else ret,
                c.get("count"),
                c.get("offset"),
                err,
                None if err else c.get("ino"),
            )
        elif name == "fallocate":
            key = (name, ret, c.get("count"), c.get("offset"), err, c.get("ino"))
        elif name in ("fdatasync", "fsync"):
            key = (name, ret, None, None, err, c.get("ino"))
        else:
            if c.get("tgid") != os.getpid():
                continue
            key = (name, ret, None, None, err, None)
        got[key] += 1
    missing = want - got
    extra = got - want
    # Sync calls on other files made by the runtime are not ledger errors.
    extra = collections.Counter(
        {
            k: v
            for k, v in extra.items()
            if k[5] in (main_ino, side_ino) or k[0] in ("fallocate",)
        }
    )
    loss_fields = (
        {
            k: loss.get(k)
            for k in ("ringbuf_drops", "join_miss", "stash_fail", "iov_truncated")
        }
        if loss
        else None
    )
    sys_ok = (
        not missing
        and not extra
        and loss is not None
        and all(v == 0 for v in loss_fields.values())
    )

    # ---- check the device capture ----
    def inside(start: int, length: int) -> bool:
        return any(lo <= start and start + length <= hi for lo, hi in ranges)

    dev = collections.Counter()
    sizes_seen = collections.Counter()
    namespace = collections.Counter()
    drops = None
    for line in open(nvme_out):
        rec = json.loads(line)
        et = rec.get("event_type")
        if et == "drops":
            drops = rec
        if et != "nvme_cmd":
            continue
        op = rec["op_name"]
        namespace[op] += 1
        if rec.get("fua"):
            namespace["write_fua"] += 1
        if rec.get("geom") != "range":
            continue
        if inside(rec["slba"] * lba, rec["bytes"]):
            dev[op + "_bytes"] += rec["bytes"]
            dev[op + "_commands"] += 1
            sizes_seen[(op, rec["bytes"])] += 1
    # The end-of-file read and the direct reads both reach the drive.
    want_r = direct_r
    dev_ok = (
        dev["write_bytes"] == direct_w
        and dev["read_bytes"] >= want_r
        and drops is not None
        and drops.get("dropped") == 0
        and drops.get("inflight_fail", 0) == 0
    )

    report = {
        "file_bytes": FILE_BYTES,
        "extents": len(extents),
        "disk": disk,
        "partition": part,
        "lba_bytes": lba,
        "max_sectors_kb": int(
            open(f"/sys/class/block/{disk}/queue/max_sectors_kb").read()
        ),
        "ledger_operations": len(ledger),
        "syscall": {
            "ok": sys_ok,
            "missing": [list(k) + [v] for k, v in missing.items()],
            "extra": [list(k) + [v] for k, v in extra.items()],
            "loss": loss_fields,
            "records": len(calls),
        },
        "device": {
            "ok": dev_ok,
            "ledger_direct_write_bytes": direct_w,
            "ledger_direct_read_bytes": direct_r,
            "in_extent": dict(dev),
            "in_extent_sizes": sorted(
                [[op, b, n] for (op, b), n in sizes_seen.items()]
            ),
            "namespace_commands": dict(namespace),
            "drops": drops,
        },
    }
    with open(os.path.join(a.out, "control_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return 0 if (sys_ok and dev_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
