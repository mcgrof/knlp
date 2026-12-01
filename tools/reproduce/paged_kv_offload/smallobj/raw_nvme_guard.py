#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check that a raw NVMe namespace is a spare that a sweep may overwrite.

The sweeps in this directory save, overwrite and restore a window at
the start of a raw NVMe namespace. This guard refuses the drive with
the given serial number unless all of the following hold:

- the environment variable PKV_RAW_SPARE_SERIAL equals the serial, so
  that the operator names the target twice;
- exactly one whole NVMe namespace reports that serial in sysfs, and a
  /dev/disk/by-id link that carries the serial resolves to it;
- the namespace is below a PCI NVMe controller bound to the nvme
  driver (not a multipath head and not a fabrics device);
- it is writable and has no partitions and no holders;
- wipefs and blkid find no signature on it: no file system, no RAID
  member, no partition table;
- it is not mounted, is not a swap device, and /etc/fstab does not
  name it;
- no process has it open.

The guard only reads. It prints one JSON object. When the drive
passes: passed, device, bytes, logical_block_size and
physical_block_size. When it does not: passed=false and a reason, and
the exit status is 1. It never prints the serial or the model of the
drive.

A pass is not a proof that the drive holds nothing of value. Data
with no signature, for example a raw database volume, looks like a
spare. The operator decides; the guard catches mistakes. It does not
replace the exclusive open and the serial check in the I/O tools.

Usage: sudo env PKV_RAW_SPARE_SERIAL=SERIAL python3 raw_nvme_guard.py SERIAL
"""

import argparse
import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import time

# sudo can drop the sbin directories from PATH.
SBIN = os.pathsep.join([os.environ.get("PATH", ""), "/usr/sbin", "/sbin"])


class Refused(Exception):
    pass


def need(cond, reason):
    if not cond:
        raise Refused(reason)


def find_namespace(serial):
    """The one whole NVMe namespace whose sysfs serial is `serial`."""
    hits = []
    for node in sorted(pathlib.Path("/sys/class/block").glob("nvme*n*")):
        if not re.fullmatch(r"nvme\d+n\d+", node.name):
            continue
        try:
            found = (node / "device" / "serial").read_text().strip()
        except OSError:
            continue
        if found == serial:
            hits.append(node)
    need(hits, "no whole NVMe namespace reports the serial given")
    need(len(hits) == 1, "more than one NVMe namespace reports the serial given")
    return hits[0]


def same_device(path, rdev):
    try:
        st = os.stat(path)
    except OSError:
        return False
    return stat.S_ISBLK(st.st_mode) and st.st_rdev == rdev


def fstab_device(name):
    for prefix, folder in (
        ("UUID=", "by-uuid"),
        ("LABEL=", "by-label"),
        ("PARTUUID=", "by-partuuid"),
        ("PARTLABEL=", "by-partlabel"),
    ):
        if name.startswith(prefix):
            return "/dev/disk/%s/%s" % (folder, name[len(prefix) :].strip('"'))
    return name


def need_no_signature(path):
    """Refuse when wipefs or blkid finds a signature, or neither exists."""
    probed = False
    wipefs = shutil.which("wipefs", path=SBIN)
    if wipefs:
        p = subprocess.run(
            [wipefs, "--no-act", "--json", str(path)], capture_output=True, text=True
        )
        need(p.returncode == 0, "wipefs could not probe the device")
        found = json.loads(p.stdout).get("signatures", []) if p.stdout.strip() else []
        need(not found, "wipefs finds a signature on the device")
        probed = True
    blkid = shutil.which("blkid", path=SBIN)
    if blkid:
        p = subprocess.run([blkid, "-p", str(path)], capture_output=True, text=True)
        need(
            p.returncode == 2 and not p.stdout.strip(),
            "blkid finds a signature on the device",
        )
        probed = True
    need(probed, "neither wipefs nor blkid is installed")


def open_by_a_process(rdev):
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            fds = os.listdir("/proc/%s/fd" % pid)
        except OSError:
            continue
        for fd in fds:
            if same_device("/proc/%s/fd/%s" % (pid, fd), rdev):
                return True
    return False


def check(serial):
    need(
        os.environ.get("PKV_RAW_SPARE_SERIAL") == serial,
        "PKV_RAW_SPARE_SERIAL is not set to the serial given",
    )
    node = find_namespace(serial)
    need(os.geteuid() == 0, "run the guard as root: it probes the device")
    dev = pathlib.Path("/dev") / node.name
    st = dev.stat()
    need(stat.S_ISBLK(st.st_mode), "the device node is not a block device")
    rdev = st.st_rdev

    by_id = pathlib.Path("/dev/disk/by-id")
    tag = serial.replace(" ", "_")
    links = [p for p in by_id.iterdir() if tag in p.name] if by_id.is_dir() else []
    need(
        any(same_device(p, rdev) for p in links),
        "no /dev/disk/by-id link with the serial resolves to the namespace",
    )

    pci = node / "device" / "device"
    need(
        (pci / "driver").exists() and (pci / "driver").resolve().name == "nvme",
        "the namespace is not below a PCI controller bound to the nvme driver",
    )
    need(not (node / "partition").exists(), "the device is a partition")
    need(
        not list(node.glob(node.name + "p[0-9]*")),
        "the namespace has partitions",
    )
    need(not list((node / "holders").iterdir()), "the namespace has holders")
    need((node / "ro").read_text().strip() == "0", "the namespace is read-only")

    need_no_signature(dev)

    for line in pathlib.Path("/proc/mounts").read_text().splitlines():
        source = line.split()[0]
        need(
            not (source.startswith("/") and same_device(source, rdev)),
            "the namespace is mounted",
        )
    for line in pathlib.Path("/proc/swaps").read_text().splitlines()[1:]:
        need(not same_device(line.split()[0], rdev), "the namespace is a swap device")
    fstab = pathlib.Path("/etc/fstab")
    if fstab.exists():
        text = fstab.read_text()
        need(tag not in text and serial not in text, "/etc/fstab names the serial")
        for line in text.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            need(
                not same_device(fstab_device(line.split()[0]), rdev),
                "/etc/fstab names the namespace",
            )

    # udev can hold the device open for a moment after another close.
    deadline = time.monotonic() + 5
    while open_by_a_process(rdev):
        need(time.monotonic() < deadline, "a process has the namespace open")
        time.sleep(0.1)

    return {
        "passed": True,
        "device": str(dev),
        "bytes": int((node / "size").read_text()) * 512,
        "logical_block_size": int((node / "queue/logical_block_size").read_text()),
        "physical_block_size": int((node / "queue/physical_block_size").read_text()),
    }


def main():
    ap = argparse.ArgumentParser(
        description="Check that a raw NVMe namespace is a spare that a sweep "
        "may overwrite. Read-only. Needs root and PKV_RAW_SPARE_SERIAL=SERIAL "
        "in the environment."
    )
    ap.add_argument("serial", help="serial number of the spare drive")
    a = ap.parse_args()
    try:
        out = check(a.serial)
    except Refused as e:
        out = {"passed": False, "reason": str(e)}
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        # The text of the error can hold a path that names the drive.
        out = {"passed": False, "reason": "a check failed: " + type(e).__name__}
    print(json.dumps(out, indent=2))
    if not out["passed"]:
        print("raw_nvme_guard: refused: " + out["reason"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
