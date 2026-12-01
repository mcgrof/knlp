#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Digest, damage or compare the files of a cache directory.

digest DIR     print "sha256 size path" for every file. The read goes
               through the page cache, which is then dropped for that
               file, so a later engine read must reach the drive.
tamper DIR     overwrite random bytes over 1 MiB at the middle of
               every 16 MiB of each file, sync and drop the cached
               pages. This is a damage control: an engine that serves
               the file afterwards serves wrong state.
compare A B    compare two digest listings.
"""

import hashlib
import os
import sys

STEP = 16 << 20
SPAN = 1 << 20


def files(root):
    for d, _, names in os.walk(root):
        for n in sorted(names):
            yield os.path.join(d, n)


def digest(root):
    for path in sorted(files(root)):
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        h = hashlib.sha256()
        size = 0
        try:
            while True:
                buf = os.read(fd, 8 << 20)
                if not buf:
                    break
                h.update(buf)
                size += len(buf)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        print(h.hexdigest(), size, os.path.relpath(path, root))


def tamper(root):
    n = b = 0
    for path in sorted(files(root)):
        try:
            fd = os.open(path, os.O_RDWR)
        except OSError:
            continue
        try:
            size = os.fstat(fd).st_size
            span = min(SPAN, size // 4) & ~4095
            if span <= 0:
                continue
            start = 0
            while start < size:
                chunk = min(STEP, size - start)
                off = (start + chunk // 2) & ~4095
                if off + span <= size:
                    os.pwrite(fd, os.urandom(span), off)
                    b += span
                start += STEP
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            n += 1
        finally:
            os.close(fd)
    print(f"tampered files={n} bytes={b}")


def compare(a, b):
    def load(p):
        out = {}
        for line in open(p):
            parts = line.split(None, 2)
            if len(parts) == 3 and len(parts[0]) == 64:
                out[parts[2].strip()] = (parts[0], parts[1])
        return out

    x, y = load(a), load(b)
    both = set(x) & set(y)
    same = sum(x[k] == y[k] for k in both)
    print(
        f"first={len(x)} second={len(y)} in_both={len(both)} "
        f"unchanged={same} changed={len(both) - same} "
        f"only_first={len(set(x) - set(y))} only_second={len(set(y) - set(x))}"
    )


if __name__ == "__main__":
    {"digest": digest, "tamper": tamper, "compare": compare}[sys.argv[1]](*sys.argv[2:])
