# SPDX-License-Identifier: MIT
"""Run matched cold and warm RT-J pilots with file and device observation."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from reproduce import CHECKPOINT_SHA256, PILOT_ARGS, check_runtime, verify_file

HERE = Path(__file__).resolve().parent
GRAPH_FILES = (
    "column_index.json",
    "meta.json",
    "nodes.rkyv",
    "offsets.rkyv",
    "p2f_adj.rkyv",
    "table_info.json",
    "text_emb_all-MiniLM-L12-v2.bin",
)


def copy_inputs(source, dest, names):
    dest.mkdir(parents=True)
    for name in names:
        with (source / name).open("rb") as src, (dest / name).open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_content(path):
    # Safetensors can serialize the same metadata keys in different orders.
    with path.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(header_size))
        payload = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "canonical_header_sha256": hashlib.sha256(
            json.dumps(header, sort_keys=True).encode()
        ).hexdigest(),
        "tensor_payload_sha256": payload,
        "config_sha256": digest(path.with_name("config.json")),
    }


def compare(root):
    reports = {}
    for cache in ("cold", "warm"):
        run = root / cache
        results = json.loads((run / "pilot/results.json").read_text())
        if not results["complete"]:
            raise RuntimeError(f"The {cache} pilot was incomplete")
        checkpoints = {
            arm: run / "models" / arm / "model.safetensors"
            for arm in ("new-only", "bounded-replay")
        }
        reports[cache] = {
            "predictions_sha256": digest(run / "pilot/predictions.jsonl"),
            "weights": {
                arm: {
                    "bytes": path.stat().st_size,
                    "sha256": digest(path),
                    "content": checkpoint_content(path),
                }
                for arm, path in checkpoints.items()
            },
            "observed_io": json.loads((run / "summary.json").read_text()),
        }
    cold, warm = reports["cold"], reports["warm"]
    if cold["predictions_sha256"] != warm["predictions_sha256"]:
        raise RuntimeError("Cold and warm predictions differ")
    for arm, model in cold["weights"].items():
        if model["content"] != warm["weights"][arm]["content"]:
            raise RuntimeError(f"Cold and warm checkpoint contents differ for {arm}")
    (root / "comparison.json").write_text(json.dumps(reports, indent=2) + "\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mmap-monitor", type=Path, required=True)
    parser.add_argument("--nvme-monitor", type=Path, required=True)
    args = parser.parse_args()
    check_runtime()
    verify_file(args.checkpoint / "model.safetensors", CHECKPOINT_SHA256)
    if not args.windows.is_file():
        parser.error("provide the prepared window manifest")

    root = args.out.resolve()
    root.mkdir(parents=True)
    prepared = root / "inputs"
    graph = prepared / "rel-amazon"
    checkpoint = root / "checkpoint"
    copy_inputs(args.preprocessed / "rel-amazon", graph, GRAPH_FILES)
    copy_inputs(args.checkpoint, checkpoint, ("config.json", "model.safetensors"))

    for cache in ("cold", "warm"):
        run = root / cache
        print(f"Running {cache} RT-J pilot", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(HERE / "io_observe.py"),
                "capture",
                "--graph",
                str(graph),
                "--checkpoint",
                str(checkpoint / "model.safetensors"),
                "--output",
                str(run),
                "--cache",
                cache,
                "--mmap-monitor",
                str(args.mmap_monitor.resolve()),
                "--nvme-monitor",
                str(args.nvme_monitor.resolve()),
                "--",
                sys.executable,
                str(HERE / "io_intent.py"),
                "capture",
                "--phases",
                str(run / "phases.jsonl"),
                "--",
                str(HERE / "run.py"),
                "--pre-dir",
                str(prepared),
                "--checkpoint",
                str(checkpoint),
                "--windows",
                str(args.windows.resolve()),
                "--device",
                args.device,
                "--seed",
                "42",
                "--out",
                str(run / "pilot"),
                "--checkpoint-out",
                str(run / "models"),
                *PILOT_ARGS,
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(HERE / "io_intent.py"),
                "device",
                str(run / "commands.json"),
                "--phases",
                str(run / "phases.jsonl"),
                "--output",
                str(run / "phase-nvme.json"),
            ],
            check=True,
        )
    compare(root)
    print(f"Matched comparison in {root}", flush=True)


if __name__ == "__main__":
    main()
