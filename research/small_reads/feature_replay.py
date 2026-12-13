# SPDX-License-Identifier: MIT
"""Replay fixed DGraphFin demands against a page-padded natural-order store."""

import argparse
import hashlib
import mmap
import os
from pathlib import Path

from .common import digest, read_json
from .ebpf import ReadTrace

PAGE = 4096
ROW = 17 * 4


def replay(store, manifest, policy, direct):
    n = manifest["nodes"]
    if (
        type(n) is not int
        or n < 1
        or store.stat().st_size != ((n * ROW + PAGE - 1) // PAGE) * PAGE
    ):
        raise ValueError("Expected one page-padded natural-order feature file")
    batches = manifest["batches"]
    if not isinstance(batches, list) or not batches:
        raise ValueError("Require fixed ordered node batches")
    for batch in batches:
        if (
            not isinstance(batch, list)
            or not 1 <= len(batch) <= 8192
            or any(type(i) is not int or not 0 <= i < n for i in batch)
        ):
            raise ValueError("Invalid batch or node ID")
    if (
        policy not in ("baseline", "batch_reuse")
        or type(manifest["synthetic"]) is not bool
    ):
        raise ValueError("Unrecognized replay policy or fixture flag")
    expected = manifest["output_sha256"]
    output = hashlib.sha256()
    trace = ReadTrace(
        "dgraphfin",
        "row-replay-" + policy,
        "All requested DGraphFin feature rows in fixed replay order, including neighbors and repeats.",
    )
    trace.start.update(
        query_id=digest(manifest), direct=direct, synthetic=manifest["synthetic"]
    )
    fd = os.open(store, os.O_RDONLY | (os.O_DIRECT if direct else 0))
    try:
        with mmap.mmap(-1, PAGE) as buf, trace:
            for batch in batches:
                pages = {}
                for node in batch:
                    start, end = node * ROW, (node + 1) * ROW
                    trace.intent(start, ROW)
                    for number in range(start // PAGE, (end - 1) // PAGE + 1):
                        base = number * PAGE
                        if number not in pages:
                            completed = os.preadv(fd, [buf], base)
                            trace.read(PAGE, completed)
                            if completed != PAGE:
                                raise ValueError("Short feature page read")
                            pages[number] = buf[:]
                        output.update(pages[number][max(0, start - base) : end - base])
                    if policy == "baseline":
                        pages.clear()
            if output.hexdigest() != expected:
                raise ValueError("Returned rows differ from the reference")
            trace.finish(expected)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--policy", choices=["baseline", "batch_reuse"], required=True)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    replay(
        Path(os.environ["SMALL_READS_STORE"]),
        read_json(args.manifest),
        args.policy,
        args.direct,
    )


if __name__ == "__main__":
    main()
