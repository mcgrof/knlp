#!/usr/bin/env python3
"""Run synthetic KV transfer projections; real CPU/file replay is native.cpp."""

import argparse
import copy
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys

from model import default_config, make_trace, plan_transfer, simulate

PRESETS = {
    "control": {
        "description": "Full restores with independent GPU and storage units.",
        "source": "Synthetic control; no population frequency is asserted.",
        "patch": {},
    },
    "fast-tools": {
        "description": "Short tool gaps, small replies, separate tool-result growth.",
        "source": "https://knlp.io/kmesh.html#outlook ; July 2026 median gap 1.6 s. Other settings are assumptions.",
        "patch": {
            "workload": {
                "initial_context_tokens": 32768,
                "tool_wait_p50_s": 1.6,
                "wait_distribution": "fixed",
                "output_tokens_per_turn": 128,
                "tool_result_tokens_per_turn": 1024,
            }
        },
    },
    "user-resume": {
        "description": "Long user pauses, distinct from short tool waits.",
        "source": "https://arxiv.org/html/2608.00101v2 ; cross-turn idle p50/p95 160/4431 s. Lognormal fit and other fields are assumptions.",
        "patch": {
            "workload": {
                "initial_context_tokens": 65536,
                "wait_distribution": "lognormal",
                "tool_wait_p50_s": 0,
                "tool_wait_p95_s": 0,
                "user_wait_p50_s": 160,
                "user_wait_p95_s": 4431,
            },
            "cache": {"staging_bytes": 32 * 1024**3},
        },
    },
    "long-context": {
        "description": "One-million-token stress case with compact persistent KV.",
        "source": "https://kvcache.io/context-demand.html ; motivates a stress endpoint, not a typical-request claim. 2048 bytes/token is an assumed geometry.",
        "patch": {
            "geometry": {"kv_bytes_per_token": 2048},
            "workload": {"initial_context_tokens": 1048576},
        },
    },
    "sparse-random": {
        "description": "Select 10% of pages at random; remaining state stays recoverable.",
        "source": "https://kvcache.io/attention-trends.html ; selection density is a stress assumption, not a measured attention sparsity or discard rate.",
        "patch": {
            "geometry": {"kv_bytes_per_token": 2048},
            "layout": {"storage_mode": "coupled"},
            "workload": {
                "initial_context_tokens": 131072,
                "active_fraction": 0.1,
                "selection": "random",
            },
        },
    },
    "sparse-clustered": {
        "description": "Select the same page count in a cluster to isolate locality.",
        "source": "Synthetic locality control for sparse-random.",
        "patch": {
            "geometry": {"kv_bytes_per_token": 2048},
            "layout": {"storage_mode": "coupled"},
            "workload": {
                "initial_context_tokens": 131072,
                "active_fraction": 0.1,
                "selection": "clustered",
            },
        },
    },
    "prefix-churn": {
        "description": "Invalidate prefix identity on every return.",
        "source": "https://openrouter.ai/blog/tutorials/reduce-token-usage-ai-agents/ ; changing the first line invalidated cached prefixes in a controlled replay. This is a synthetic extreme.",
        "patch": {
            "geometry": {"kv_bytes_per_token": 2048},
            "workload": {"mutate_every_turns": 1},
            "cache": {"host_cache_bytes": 1024**3},
        },
    },
    "context-compaction": {
        "description": "Shrink context and change prefix identity every third return.",
        "source": "https://arxiv.org/pdf/2610.22863v1 ; reductions occur in real sessions. Frequency and retention fraction here are sensitivity inputs.",
        "patch": {
            "geometry": {"kv_bytes_per_token": 2048},
            "workload": {
                "initial_context_tokens": 131072,
                "turns": 6,
                "compact_every_turns": 3,
                "context_retention_fraction": 0.25,
            },
            "cache": {"host_cache_bytes": 1024**3},
        },
    },
}


def merge(base, patch):
    """Reject unknown configuration keys, including misspelled nested keys."""
    for key, value in patch.items():
        if key not in base:
            raise ValueError(f"unknown configuration key: {key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be an object")
            merge(base[key], value)
        else:
            base[key] = value
    return base


def configured(args, preset=None):
    config = default_config()
    merge(config, PRESETS[preset or args.preset]["patch"])
    if getattr(args, "config", None):
        merge(config, json.loads(Path(args.config).read_text()))
    for assignment in getattr(args, "set", []):
        path, sep, raw = assignment.partition("=")
        if not sep or len(path.split(".")) != 2:
            raise ValueError("--set requires section.key=JSON_VALUE")
        section, key = path.split(".")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        merge(config, {section: {key: value}})
    return config


def provenance():
    root = Path(__file__).resolve().parent
    files = sorted(root.glob("*.py")) + sorted(root.glob("*.cpp"))
    return {
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
        "python": platform.python_version(),
        "system": platform.system(),
        "machine_architecture": platform.machine(),
        "argv": sys.argv,
    }


def case(
    name, preset, config, axis="preset", value=None, trace=None, summary_only=False
):
    return {
        "name": name,
        "preset": preset,
        "axis": axis,
        "value": value if value is not None else preset,
        "description": PRESETS[preset]["description"],
        "source": PRESETS[preset]["source"],
        "simulation": simulate(config, trace, include_samples=not summary_only),
    }


def suite_cases(args):
    """Small explicit grid, with one changed axis per family."""
    cases = []
    for preset in PRESETS:
        cases.append(
            case(
                preset, preset, configured(args, preset), summary_only=args.summary_only
            )
        )
    base = configured(args, "long-context")
    base["workload"].update(sessions=8, turns=3)
    # Each sweep changes one value. The descriptor sweeps turn the kernel
    # fallback off, because the compact geometry has 910-byte segments.
    no_floor = {"layout": {"batch_min_segment_bytes": 0}}
    sweeps = [
        (
            "context",
            "workload",
            "initial_context_tokens",
            [8192, 32768, 131072, 1048576],
            {},
        ),
        ("sessions", "workload", "sessions", [1, 8, 32, 128], {}),
        ("queue-depth", "cost", "nvme_qd", [1, 4, 16, 64], {}),
        (
            "descriptor-cost",
            "cost",
            "cpu_descriptor_us",
            [0, 0.05, 0.25, 1.0],
            no_floor,
        ),
        ("submit-overlap", "cost", "submit_overlap_norm", [1, 2, 3, 64], no_floor),
        (
            "segment-floor",
            "layout",
            "batch_min_segment_bytes",
            [0, 512, 32768],
            {},
        ),
        ("kernel-bandwidth", "cost", "kernel_gbps", [6, 13, 26, 52], {}),
        ("kernel-segment-cost", "cost", "kernel_segment_us", [0, 0.05, 0.1], {}),
        # The kernel that the batched path uses below its floor, alone.
        (
            "floor-kernel-segment-cost",
            "cost",
            "floor_kernel_segment_us",
            [0, 0.05, 0.1],
            {},
        ),
        (
            "host-cache",
            "cache",
            "host_cache_bytes",
            [0, 2 * 1024**3, 16 * 1024**3],
            {},
        ),
    ]
    for axis, section, key, values, patch in sweeps:
        for value in values:
            config = copy.deepcopy(base)
            merge(config, copy.deepcopy(patch))
            config[section][key] = value
            cases.append(
                case(
                    f"{axis}: {value}",
                    "long-context",
                    config,
                    axis,
                    value,
                    summary_only=args.summary_only,
                )
            )
    for selection in ["random", "clustered"]:
        for fraction in [0.01, 0.1, 1.0]:
            config = configured(args, f"sparse-{selection}")
            config["workload"]["active_fraction"] = fraction
            cases.append(
                case(
                    f"{selection}: {fraction:.0%}",
                    f"sparse-{selection}",
                    config,
                    f"locality-{selection}",
                    fraction,
                    summary_only=args.summary_only,
                )
            )
    return cases


def write_bundle(bundle, directory):
    from report import render_report

    directory.mkdir(parents=True, exist_ok=False)
    (directory / "suite.json").write_text(
        json.dumps(bundle, indent=2, allow_nan=False) + "\n"
    )
    (directory / "report.html").write_text(render_report(bundle))
    print(f"Saved {len(bundle['cases'])} cases to {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("presets", help="List assumptions and source anchors")
    for command in ["run", "suite", "trace", "plan"]:
        p = sub.add_parser(command)
        p.add_argument("--preset", choices=PRESETS, default="control")
        p.add_argument("--config", help="JSON configuration patch")
        p.add_argument(
            "--set", action="append", default=[], help="Override section.key=JSON_VALUE"
        )
        p.add_argument(
            "--out",
            required=True,
            help="New directory (run/suite), or new JSON/JSONL file (plan/trace)",
        )
        if command == "run":
            p.add_argument("--trace", help="JSONL restore events; see README schema")
        if command in ["run", "suite"]:
            p.add_argument(
                "--summary-only",
                action="store_true",
                help="Keep aggregate metrics and inputs; omit per-event output",
            )
    p = sub.add_parser("report")
    p.add_argument("--input", required=True)
    p.add_argument("--native", action="append", default=[])
    p.add_argument(
        "--sweeps",
        help="JSON list of measured sweeps: title, note, x_label and rows of x with ms, lo, hi, reads and bytes per path",
    )
    p.add_argument("--summary", help="JSON object with heading and text")
    p.add_argument(
        "--tables",
        help="JSON list of tables measured outside this tool: id, eyebrow, title, text, columns, rows and note",
    )
    p.add_argument("--out", required=True)
    p = sub.add_parser("build-native")
    p.add_argument("--output", required=True)
    p.add_argument(
        "--uring",
        action="store_true",
        help="Add io_uring queue depth and the system-heap DMA-BUF destination; needs liburing",
    )
    p.add_argument(
        "--gpu",
        choices=["hip"],
        help="Add GPU memory as a DMA-BUF destination (AMD HIP); implies --uring",
    )
    args = parser.parse_args()
    if args.command == "presets":
        print(json.dumps(PRESETS, indent=2))
        return
    if args.command == "build-native":
        if Path(args.output).exists():
            raise ValueError("native output already exists")
        defines, libraries = [], []
        if args.uring or args.gpu:
            defines.append("-DDPB_URING")
            libraries.append("-luring")
        if args.gpu == "hip":
            # The keepalive option runs a second thread.
            defines += ["-DDPB_GPU_HIP", "-pthread"]
            libraries += ["-lamdhip64", "-lhsa-runtime64", "-lhiprtc"]
        subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                *defines,
                str(Path(__file__).with_name("native.cpp")),
                "-o",
                args.output,
                *libraries,
            ],
            check=True,
        )
        return
    if args.command == "report":
        from report import render_report

        bundle = json.loads(Path(args.input).read_text())
        bundle.setdefault("native", []).extend(
            json.loads(Path(p).read_text()) for p in args.native
        )
        if args.sweeps:
            bundle["sweeps"] = json.loads(Path(args.sweeps).read_text())
        if args.summary:
            bundle["summary"] = json.loads(Path(args.summary).read_text())
        if args.tables:
            bundle["tables"] = json.loads(Path(args.tables).read_text())
        with Path(args.out).open("x") as out:
            out.write(render_report(bundle))
        return
    config = configured(args)
    if args.command in ["plan", "trace"]:
        with Path(args.out).open("x") as out:
            if args.command == "trace":
                for event in make_trace(config):
                    out.write(json.dumps(event, allow_nan=False) + "\n")
            else:
                plans = [
                    plan_transfer(
                        config, config["workload"]["initial_context_tokens"], paradigm=p
                    )
                    for p in ["batch", "gather", "contiguous"]
                ]
                out.write(
                    json.dumps(
                        {
                            "kind": "exact_counts",
                            "config": config,
                            "plans": plans,
                            "provenance": provenance(),
                        },
                        indent=2,
                        allow_nan=False,
                    )
                    + "\n"
                )
        return
    trace = None
    if args.command == "run" and args.trace:
        trace = [
            json.loads(line)
            for line in Path(args.trace).read_text().splitlines()
            if line.strip()
        ]
    cases = (
        suite_cases(args)
        if args.command == "suite"
        else [
            case(
                args.preset,
                args.preset,
                config,
                trace=trace,
                summary_only=args.summary_only,
            )
        ]
    )
    bundle = {
        "schema_version": 1,
        "kind": "d_paged_bench_suite",
        "provenance": provenance(),
        "cases": cases,
        "native": [],
    }
    if trace is not None:
        bundle["trace_sha256"] = hashlib.sha256(
            Path(args.trace).read_bytes()
        ).hexdigest()
    write_bundle(bundle, Path(args.out))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"d-paged-bench: {error}") from error
