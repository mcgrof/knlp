#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Write back and drop the page cache of every file under a directory.

A buffered engine can serve a read from the page cache, so a restore
after a buffered store may never reach the drive. This helper syncs
each file and asks the kernel to drop its cached pages, for the cache
directory only. It never drops caches for the whole host.

The sync calls are extra work that the engine did not ask for. The
harness runs this in its own phase and records the phase times, so
the device traffic of the drain is accounted separately.
"""

import os
import sys

n = b = 0
for root, _, files in os.walk(sys.argv[1]):
    for name in files:
        try:
            fd = os.open(os.path.join(root, name), os.O_RDONLY)
        except OSError:
            continue
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            b += os.fstat(fd).st_size
            n += 1
        finally:
            os.close(fd)
print(f"drained files={n} bytes={b}")
