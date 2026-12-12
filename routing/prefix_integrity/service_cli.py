# SPDX-License-Identifier: GPL-2.0
"""JSON CLI for the same PIA service used by MCP clients."""

from __future__ import annotations

import argparse
import json

from .fixtures import create_synthetic_fixture


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-root", required=True)
    parser.add_argument("--artifacts-root", required=True)
    parser.add_argument("--registry", help="trusted local candidate registry JSON")
    parser.add_argument("--timeout-seconds", type=float, default=30)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init-fixture", help="create a metadata-only smoke fixture")
    init.add_argument("--fixture", default="smoke")
    sub.add_parser("list")
    sub.add_parser("list-fixtures")
    describe = sub.add_parser("describe")
    describe.add_argument("--algorithm", required=True)
    for name in ("run", "test"):
        run = sub.add_parser(name)
        run.add_argument("--algorithm", required=True)
        run.add_argument("--fixture", required=True)
        run.add_argument("--budget", type=int, required=True)
        run.add_argument("--config-json", default="{}")
        if name == "test":
            run.add_argument("--repeats", type=int, default=3)
    compare = sub.add_parser("compare")
    compare.add_argument("--algorithms", required=True, help="comma-separated IDs")
    compare.add_argument("--fixture", required=True)
    compare.add_argument(
        "--budgets", required=True, help="comma-separated block counts"
    )
    compare.add_argument("--configs-json", default="{}")
    compare.add_argument("--repeats", type=int, default=3)
    export = sub.add_parser("export-lmcache", help="print a local PIA selector policy")
    export.add_argument("--model", required=True, help="target deployment model ID")
    export.add_argument(
        "--run-id", required=True, action="append", help="repeat for each rule"
    )
    evidence = sub.add_parser("evidence")
    evidence.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "init-fixture":
            result = create_synthetic_fixture(args.fixtures_root, args.fixture)
        else:
            from .service import PIAService

            service = PIAService(
                fixtures_root=args.fixtures_root,
                artifacts_root=args.artifacts_root,
                registry_path=args.registry,
                timeout_seconds=args.timeout_seconds,
            )
            if args.command == "list":
                result = {"algorithms": service.list_algorithms()}
            elif args.command == "list-fixtures":
                result = {"fixtures": service.list_fixtures()}
            elif args.command == "describe":
                result = service.describe_algorithm(args.algorithm)
            elif args.command == "export-lmcache":
                result = service.lmcache_policy(args.model, args.run_id)
            elif args.command == "evidence":
                result = service.get_evidence(args.run_id)
            elif args.command == "compare":
                result = service.compare_algorithms(
                    args.algorithms.split(","),
                    args.fixture,
                    [int(value) for value in args.budgets.split(",")],
                    json.loads(args.configs_json),
                    args.repeats,
                )
            else:
                config = json.loads(args.config_json)
                if args.command == "run":
                    result = service.run_compression(
                        args.algorithm, args.fixture, args.budget, config
                    )
                else:
                    result = service.test_prefix_integrity(
                        args.algorithm, args.fixture, args.budget, config, args.repeats
                    )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    # Scientific FAIL is a completed evaluation, not a process failure.
    statuses = [result.get("execution_status")]
    for run in result.get("runs", []):
        statuses.append(run.get("execution_status"))
    if any(status in ("ERROR", "TIMEOUT") for status in statuses):
        return 1
    if "UNSUPPORTED" in statuses:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
