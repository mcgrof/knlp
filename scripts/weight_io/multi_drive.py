#!/usr/bin/env python3
"""Check drives for DMA-BUF reads and spread a checkpoint across them.

fastsafetensors' DMA-BUF copier reads a safetensors shard from NVMe
straight into GPU memory. To read from several drives at once, put the
shards on several drives: one XFS or ext4 file system per drive, the
shards spread across them, and one model directory of symbolic links
that a loader opens as usual. No RAID layer is involved, and none can
be: in the kernel series only a raw NVMe namespace driven by nvme-pci
implements DMA-BUF I/O. Software RAID (md), device-mapper (LVM,
dm-raid, dm-crypt), SCSI disks (including NVMe drives behind a
tri-mode HBA or a hardware RAID controller), NVMe over fabrics and
NVMe multipath head devices all refuse the registration with
EOPNOTSUPP. A PCIe switch, a bifurcation adapter or a retimer is
transparent: each drive below it is still its own nvme-pci controller.

  check DIR...    For each directory, report the file system, the
                  drive and how it is attached, the command limits for
                  DMA-BUF reads and for ordinary reads, the PCIe link,
                  and the PCIe path to the GPU. With --probe, also
                  register a udmabuf (host memory, no GPU needed)
                  against a 2 MiB file in the directory and read it
                  back with READ_FIXED; this needs fastsafetensors and
                  read-write access to /dev/udmabuf.

  spread          Copy the shards of --model across the --to
                  directories, balanced by bytes, and build --out: a
                  model directory whose shards are symbolic links and
                  whose other files (config, tokenizer, index) are
                  copies. Run dmabuf_load_bench.py on --out with
                  --files-at-once set to the number of drives.

Nothing here reads a serial number or a model string; drives are named
by their kernel block device and described by geometry and link.

Examples:
  python3 multi_drive.py check /mnt/d0 /mnt/d1 /mnt/d2 /mnt/d3 --probe
  python3 multi_drive.py spread --model /models/Qwen2.5-7B-Instruct \\
      --to /mnt/d0 /mnt/d1 /mnt/d2 /mnt/d3 --out /models/qwen-4drives
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import fcntl
import json
import mmap
import os
import shutil
import struct
import sys
from pathlib import Path

DMABUF_FS = ("xfs", "ext4")

# Block device and PCIe description: geometry and topology only.


def read_sys(p):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return None


def mount_of(path):
    real, best = os.path.realpath(path), ("", "?", "?")
    with open("/proc/self/mountinfo") as f:
        for line in f:
            left, right = line.split(" - ", 1)
            mnt = left.split()[4]
            fstype, source = right.split()[:2]
            if (real == mnt or real.startswith(mnt.rstrip("/") + "/")) and len(
                mnt
            ) > len(best[0]):
                best = (mnt, fstype, source)
    return best[0], best[1]


def disk_of(path):
    """The whole-disk sysfs node under /sys/block for the file system at path."""
    st = os.stat(os.path.realpath(path))
    node = Path(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
    if not node.exists():
        return None, False
    node = node.resolve()
    if (node / "partition").exists():
        return node.parent, True
    return node, False


def pci_chain(dev):
    """PCI functions from the root port down to dev's own function."""
    chain = []
    for part in Path(os.path.realpath(dev)).parts:
        if len(part) == 12 and part[4] == ":" and part[7] == ":" and part[10] == ".":
            chain.append(part)
    return chain


def pci_dir(bdf):
    return Path("/sys/bus/pci/devices") / bdf


def pci_of_disk(disk):
    """The PCI function that owns the disk: the NVMe controller or the HBA."""
    chain = pci_chain(disk)
    return chain[-1] if chain else None


def link(bdf):
    d = pci_dir(bdf)
    cur = (read_sys(d / "current_link_speed"), read_sys(d / "current_link_width"))
    top = (read_sys(d / "max_link_speed"), read_sys(d / "max_link_width"))
    return cur, top


def fmt_link(lk):
    speed, width = lk
    if not speed:
        return "?"
    return f"{speed.replace(' PCIe', '')} x{width}"


def classify(disk):
    """Whether the disk is a raw nvme-pci namespace, and if not, why not."""
    name = disk.name
    if name.startswith("dm-"):
        dm = read_sys(disk / "dm" / "name") or ""
        return False, f"device-mapper volume {dm} (LVM, dm-raid or dm-crypt)"
    if name.startswith("md"):
        level = read_sys(disk / "md" / "level") or "?"
        return False, f"software RAID ({level})"
    if name.startswith("nvme"):
        transport = read_sys(disk / "device" / "transport")
        if transport is None:
            return False, (
                "NVMe multipath head (the drive reports several controllers); "
                "boot with nvme_core.multipath=N to use the namespace directly"
            )
        if transport != "pcie":
            return False, f"NVMe over {transport}"
        return True, "nvme-pci namespace"
    bdf = pci_of_disk(disk)
    driver = None
    if bdf:
        drv = pci_dir(bdf) / "driver"
        driver = os.path.basename(os.path.realpath(drv)) if drv.exists() else None
    return False, f"{name} behind {driver or 'a non-NVMe driver'} (not nvme-pci)"


def integrity(disk):
    fmt = read_sys(disk / "integrity" / "format")
    return None if fmt in (None, "none", "nop") else fmt


def gpus():
    out = []
    for d in Path("/sys/bus/pci/devices").iterdir():
        cls = read_sys(d / "class") or ""
        if not cls.startswith(("0x0300", "0x0302", "0x0380")):
            continue
        drv = d / "driver"
        driver = os.path.basename(os.path.realpath(drv)) if drv.exists() else None
        if driver in ("amdgpu", "nvidia"):
            out.append(d.name)
    return sorted(out)


def relation(a, b):
    """How PCIe traffic from function a reaches function b."""
    ca, cb = pci_chain(pci_dir(a)), pci_chain(pci_dir(b))
    if not ca or not cb:
        return "unknown"
    if ca[0][:7] != cb[0][:7]:
        return "different PCIe root complexes (often a different CPU socket)"
    common = 0
    for x, y in zip(ca, cb):
        if x != y:
            break
        common += 1
    if common == 0:
        return "through the CPU root complex"
    return f"below the same PCIe switch ({ca[common - 1]})"


def iommu_type(bdf):
    return read_sys(pci_dir(bdf) / "iommu_group" / "type") or "none"


def describe(path):
    mnt, fstype = mount_of(path)
    disk, is_part = disk_of(path)
    info = {"dir": str(path), "mount": mnt, "fstype": fstype}
    problems, notes = [], []
    if disk is None:
        problems.append(f"{fstype} is not on a local block device")
        info["ok"] = False
        info["problems"] = problems
        return info
    ok, what = classify(disk)
    info["disk"] = disk.name
    info["partition"] = is_part
    info["attached_as"] = what
    if not ok:
        problems.append(what)
    if fstype not in DMABUF_FS:
        problems.append(f"file system {fstype}: DMA-BUF reads need XFS or ext4")
    elif fstype == "ext4":
        notes.append("ext4 needs the ext4 DMA-BUF patches (RFC) in the kernel")
    q = disk / "queue"
    dmabuf_kb = read_sys(q / "max_hw_dmabuf_sectors_kb")
    info["max_hw_dmabuf_sectors_kb"] = dmabuf_kb
    info["max_hw_sectors_kb"] = read_sys(q / "max_hw_sectors_kb")
    info["max_sectors_kb"] = read_sys(q / "max_sectors_kb")
    info["logical_block_size"] = read_sys(q / "logical_block_size")
    if dmabuf_kb is None:
        problems.append("no max_hw_dmabuf_sectors_kb: the kernel lacks the series")
    pi = integrity(disk)
    if pi:
        info["integrity"] = pi
        problems.append(
            f"protection information format {pi}: the block layer refuses "
            "DMA-BUF I/O on a device with an integrity checksum"
        )
    size = read_sys(disk / "size")
    if size:
        info["capacity_gb"] = round(int(size) * 512 / 1e9)
    bdf = pci_of_disk(disk)
    if bdf:
        info["pci"] = bdf
        cur, top = link(bdf)
        info["link"] = fmt_link(cur)
        info["link_max"] = fmt_link(top)
        if cur != top and top[0]:
            notes.append(f"link runs at {fmt_link(cur)} of {fmt_link(top)}")
        info["iommu"] = iommu_type(bdf)
        info["numa_node"] = read_sys(pci_dir(bdf) / "numa_node")
        if (
            ok
            and info["iommu"].startswith("DMA")
            and info["max_hw_sectors_kb"] == "128"
        ):
            notes.append(
                "ordinary reads are capped at 128 KiB by the IOMMU's "
                "dma_opt_mapping_size; DMA-BUF reads are not. Lift the cap "
                "(nvme.lift_dma_opt_clamp=1 on the test kernel branch, or "
                "iommu.passthrough=1) before comparing with nogds"
            )
    info["ok"] = not problems
    info["problems"] = problems
    info["notes"] = notes
    return info


# The optional functional probe, with a udmabuf in place of GPU memory.

_UDMABUF_CREATE = (1 << 30) | (24 << 16) | (ord("u") << 8) | 0x42
_MFD_ALLOW_SEALING = getattr(os, "MFD_ALLOW_SEALING", 0x0002)
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_F_SEAL_SHRINK = getattr(fcntl, "F_SEAL_SHRINK", 0x0002)


def _memfd(name):
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, _MFD_ALLOW_SEALING)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(name.encode(), ctypes.c_uint(_MFD_ALLOW_SEALING))
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def _udmabuf(size):
    memfd = _memfd("multi-drive-probe")
    os.ftruncate(memfd, size)
    fcntl.fcntl(memfd, _F_ADD_SEALS, _F_SEAL_SHRINK)
    dev = os.open("/dev/udmabuf", os.O_RDWR | os.O_CLOEXEC)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        arg = ctypes.create_string_buffer(struct.pack("IIQQ", memfd, 1, 0, size))
        fd = libc.ioctl(dev, ctypes.c_ulong(_UDMABUF_CREATE), arg)
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
    finally:
        os.close(dev)
    view = mmap.mmap(memfd, size)
    os.close(memfd)
    return fd, view


def probe(directory, size=2 << 20):
    """Register a DMA-BUF against a file in directory and READ_FIXED it."""
    try:
        from fastsafetensors.io_uring_dmabuf import IoUring
    except ImportError as exc:
        return f"skipped: fastsafetensors with the DMA-BUF copier not found ({exc})"
    if not os.access("/dev/udmabuf", os.R_OK | os.W_OK):
        return "skipped: /dev/udmabuf missing or not writable by this user"
    path = os.path.join(directory, f".multi-drive-probe-{os.getpid()}")
    payload = os.urandom(size)
    with open(path, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    target = dmabuf = view = ring = None
    try:
        target = os.open(path, os.O_RDONLY | os.O_DIRECT)
        ring = IoUring(entries=4, buffer_slots=2)
        dmabuf, view = _udmabuf(size)
        try:
            slot = ring.register_dmabuf(dmabuf, target)
        except OSError as exc:
            return f"FAILED: registration refused: {exc}"
        user_data = ring.read_fixed(target, 0, slot, 0, size)
        ring.submit()
        res = ring.wait(user_data)
        ring.unregister(slot)
        if res < 0:
            return f"FAILED: READ_FIXED returned {errno.errorcode.get(-res, res)}"
        if res != size or view[:] != payload:
            return f"FAILED: read {res} bytes, data mismatch"
        return "ok: DMA-BUF registration and READ_FIXED read the file exactly"
    except OSError as exc:
        return f"FAILED: {exc}"
    finally:
        if ring is not None:
            ring.close()
        if view is not None:
            view.close()
        for fd in (dmabuf, target):
            if fd is not None:
                os.close(fd)
        os.unlink(path)


def cmd_check(args):
    infos = [describe(d) for d in args.dirs]
    gpu_list = [args.gpu] if args.gpu else gpus()
    for info in infos:
        if "pci" in info:
            info["to_gpu"] = {g: relation(info["pci"], g) for g in gpu_list}
        if args.probe and "disk" in info:
            info["probe"] = probe(info["dir"])
            if not info["probe"].startswith(("ok", "skipped")):
                info["ok"] = False
    seen = {}
    for info in infos:
        if "disk" in info:
            seen.setdefault(info["disk"], []).append(info["dir"])
    shared = {d: dirs for d, dirs in seen.items() if len(dirs) > 1}
    pcis = [i["pci"] for i in infos if "pci" in i]
    upstream = shared_upstream(pcis)

    for info in infos:
        mark = "OK  " if info["ok"] else "FAIL"
        print(f"{mark} {info['dir']}  ({info['fstype']} on {info.get('disk', '?')})")
        if "attached_as" in info:
            print(f"     attached as: {info['attached_as']}")
        if "pci" in info:
            print(
                f"     PCIe {info['link']} (max {info['link_max']}), IOMMU "
                f"{info['iommu']}, NUMA node {info['numa_node']}"
            )
            print(
                f"     largest command: DMA-BUF read "
                f"{info['max_hw_dmabuf_sectors_kb'] or 'absent'} KiB, ordinary read "
                f"{info['max_hw_sectors_kb']} KiB"
            )
            for g, rel in info.get("to_gpu", {}).items():
                print(f"     to GPU {g}: {rel}")
        for p in info["problems"]:
            print(f"     problem: {p}")
        for n in info.get("notes", []):
            print(f"     note: {n}")
        if "probe" in info:
            print(f"     probe: {info['probe']}")
    for disk, dirs in shared.items():
        print(f"warning: {', '.join(dirs)} are all on {disk}; that is one drive")
    for bdf, (lk, members) in upstream.items():
        print(
            f"note: {', '.join(members)} share the {lk} link above {bdf}; "
            "their combined rate cannot exceed it"
        )
    if args.json:
        Path(args.json).write_text(json.dumps(infos, indent=1) + "\n")
        print(f"wrote {args.json}")
    return 0 if all(i["ok"] for i in infos) and not shared else 1


def shared_upstream(pcis):
    """Bridges below the root port that two or more of the drives sit under."""
    out = {}
    chains = {b: pci_chain(pci_dir(b)) for b in set(pcis)}
    for bdf, chain in chains.items():
        for anc in chain[1:-1]:
            members = [b for b, c in chains.items() if anc in c]
            if len(members) > 1 and anc not in out:
                out[anc] = (fmt_link(link(anc)[0]), sorted(members))
    # Report only the highest shared bridge for each set of drives.
    keep = {}
    for anc, (lk, members) in out.items():
        key = tuple(members)
        if key not in {tuple(m) for _, m in keep.values()}:
            keep[anc] = (lk, members)
    return keep


# Spreading a checkpoint.


def cmd_spread(args):
    src = Path(args.model).resolve()
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        sys.exit(f"no .safetensors files in {src}")
    targets = [Path(t).resolve() / src.name for t in args.to]
    disks = [disk_of(t.parent)[0] for t in targets]
    if len({str(d) for d in disks}) < len(disks):
        print("warning: two --to directories are on the same drive")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    load = [0] * len(targets)
    plan = []
    for shard in sorted(shards, key=lambda p: -p.stat().st_size):
        i = load.index(min(load))
        load[i] += shard.stat().st_size
        plan.append((shard, targets[i]))
    for shard, target in sorted(plan):
        target.mkdir(parents=True, exist_ok=True)
        dst = target / shard.name
        if not (dst.exists() and dst.stat().st_size == shard.stat().st_size):
            print(f"copying {shard.name} -> {target}")
            with open(shard, "rb") as fi, open(dst, "wb") as fo:
                shutil.copyfileobj(fi, fo, 64 << 20)
                fo.flush()
                os.fsync(fo.fileno())
        if args.move:
            shard.unlink()
        lnk = out / shard.name
        if lnk.is_symlink() or lnk.exists():
            lnk.unlink()
        lnk.symlink_to(dst)
    for other in src.iterdir():
        if other.suffix == ".safetensors" or other.name.startswith("."):
            continue
        dst = out / other.name
        if dst.exists() or dst.is_symlink():
            continue
        if other.is_dir():
            dst.symlink_to(other)
        else:
            shutil.copy2(other, dst)
    print()
    for t, b, d in zip(targets, load, disks):
        n = sum(1 for _, tt in plan if tt == t)
        print(f"{d.name if d else '?':10s} {n:3d} shards {b / 1e9:8.2f} GB  {t}")
    print(f"\nmodel directory: {out}")
    print(
        "next: sudo python3 dmabuf_load_bench.py --model "
        f"{out} --files-at-once {len(targets)} --trials 3"
    )
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check directories for DMA-BUF reads")
    c.add_argument("dirs", nargs="+")
    c.add_argument("--gpu", help="GPU PCI address (default: every amdgpu/nvidia GPU)")
    c.add_argument("--probe", action="store_true", help="also do a udmabuf read")
    c.add_argument("--json", help="write the report to this file")
    s = sub.add_parser("spread", help="spread a checkpoint's shards across drives")
    s.add_argument("--model", required=True, help="checkpoint directory")
    s.add_argument("--to", nargs="+", required=True, help="one directory per drive")
    s.add_argument("--out", required=True, help="model directory of links to build")
    s.add_argument(
        "--move", action="store_true", help="remove each source shard after copying"
    )
    args = ap.parse_args()
    return cmd_check(args) if args.cmd == "check" else cmd_spread(args)


if __name__ == "__main__":
    sys.exit(main())
