# SPDX-License-Identifier: MIT
"""Measure real file reads on generated records; do not infer NVMe traffic."""

import hashlib
import os
from pathlib import Path
import tempfile
import time

from .adapters import empty_capture
from .common import digest


def run(parameters, work):
    policy = parameters["policy"]
    count, size, batch = (
        parameters[k] for k in ("records", "record_bytes", "batch_size")
    )
    page_size = 4096
    # Same record order and content for both policies. Each batch has locality.
    order = [(i * 7) % 256 for i in range(count)]
    payload = b"".join(
        hashlib.sha256(str(i).encode()).digest() * (size // 32) for i in range(256)
    )
    payload += bytes((-len(payload)) % page_size)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="records-", dir=work)
    submitted = requests = 0
    actual, expected = hashlib.sha256(), hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as target:
            target.write(payload)
            target.flush()
        fd = os.open(name, os.O_RDONLY)
        start, cpu_start = time.monotonic(), time.process_time()
        try:
            for begin in range(0, count, batch):
                cache = {}
                for record in order[begin : begin + batch]:
                    offset = record * size
                    page = offset // page_size
                    if policy == "baseline" or page not in cache:
                        data = os.pread(fd, page_size, page * page_size)
                        if len(data) != page_size:
                            raise ValueError("Short teaching-workload read")
                        submitted += page_size
                        requests += 1
                        if policy == "batch_reuse":
                            cache[page] = data
                    else:
                        data = cache[page]
                    actual.update(data[offset % page_size : offset % page_size + size])
                    expected.update(payload[offset : offset + size])
            wall, cpu = time.monotonic() - start, time.process_time() - cpu_start
        finally:
            os.close(fd)
    finally:
        os.unlink(name)
    if actual.digest() != expected.digest():
        raise ValueError("Page reuse changed returned records")
    c = empty_capture("synthetic", policy, "synthetic_workload")
    c["intent_definition"] = "Requested record bytes, counting repeated records."
    c["controls"].update(
        dataset_id="generated-256-records-v1:" + str(size),
        query_id=digest(order),
        scope_id="task-owned-buffered-file",
        comparison_group="teaching-v1:" + str(batch),
    )
    c["counts"].update(
        intent_bytes=count * size,
        unique_intent_bytes=len(set(order)) * size,
        file_submitted_bytes=submitted,
        file_completed_bytes=submitted,
        file_requests=requests,
        operations=count,
    )
    c["checks"].update(intent_complete=True, output_digest=actual.hexdigest())
    c["features"].update(
        immutable_records=True,
        repeated_pages_within_batch=batch > 1,
        record_bytes=size,
        intent_requests=count,
        intent_under_4096=count if size < 4096 else 0,
        intent_noncontiguous=sum(b != a + 1 for a, b in zip(order, order[1:])),
        submission_under_4096=0,
        reorderable_layout=True,
        reorderable_queries=True,
        full_backing_available=True,
    )
    c["timing"].update(wall_seconds=wall, cpu_seconds=cpu)
    c["provenance"]["adapter"] = "generated-pread-v1"
    c["provenance"]["notes"].append(
        "Generated data and real buffered pread calls. No NVMe tracer, cache-state control, total-memory cap, or application-quality measurement. Timing includes digest validation."
    )
    return c
