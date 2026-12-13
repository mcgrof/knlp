# SPDX-License-Identifier: MIT
"""Run an admitted adapter under a wall clock limit. Keep logs out of stdio."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from .catalog import method, adapter
from .evidence import analyze, digest, read, write
from .service import validate_profile


def execute(root):
    profile = read(root / "profile.json")
    algorithm = profile["algorithm_id"]
    count = method(algorithm)["gpus"]
    try:
        import torch
    except ImportError:
        return 77
    if not torch.cuda.is_available() or torch.cuda.device_count() < count:
        return 77
    device = "rocm" if torch.version.hip else "cuda"
    validate_profile(profile)
    work = root / "artifacts"
    work.mkdir()
    started = time.monotonic()
    write(
        root / "device.json",
        {"device": device, "gpu_count": count, "started": time.time()},
    )
    payload = adapter(algorithm).run(algorithm, profile["params"], work)
    for index in range(count):
        torch.cuda.synchronize(index)
    elapsed = time.monotonic() - started
    write(root / "result.json", payload)
    peaks = [torch.cuda.max_memory_allocated(i) for i in range(count)]
    # Subprocess allocators and counters reset by individual stages are invisible here.
    write(
        root / "metrics.json",
        {
            "work_seconds": elapsed,
            "work_gpu_hours": elapsed * count / 3600,
            "worker_allocator_peak_bytes": [peak or None for peak in peaks],
        },
    )
    return 0


def supervise(root):
    run = read(root / "run.json")
    start = time.monotonic()
    try:
        profile = read(root / "profile.json")
        if digest(profile) != run["profile_sha256"]:
            raise ValueError("profile changed")
        run.update(status="running")
        write(root / "run.json", run)
        with subprocess.Popen(
            [sys.executable, "-m", "research.kv_sharing.worker", str(root), "child"],
            start_new_session=True,
            env={
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "WANDB_MODE": "disabled",
            },
        ) as child:
            try:
                code = child.wait(timeout=profile["timeout_s"])
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
                run.update(status="timed_out")
                return
        if code == 77:
            run.update(
                status="gpu_required", gpus_required=method(run["algorithm_id"])["gpus"]
            )
        elif code:
            run.update(status="failed", exit_code=code)
        else:
            device = read(root / "device.json")["device"]
            summary = analyze(read(root / "result.json"), profile, device)
            run.update(status="completed", **summary, **read(root / "metrics.json"))
    except Exception:
        traceback.print_exc()
        run.update(status="failed", reason="worker or evidence validation")
    finally:
        if (root / "device.json").exists():
            run.update(read(root / "device.json"))
        run.update(elapsed_seconds=time.monotonic() - start, finished=time.time())
        write(root / "run.json", run)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) == 3:
        raise SystemExit(execute(root))
    supervise(root)
