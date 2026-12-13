# SPDX-License-Identifier: MIT
"""CLI parity with the small-reads MCP tools."""

import argparse
import json
import os
from pathlib import Path
import sys

from .common import loads
from .service import Service

TOOLS = (
    "capabilities",
    "calculate_amplification",
    "list_workflows",
    "describe_workflow",
    "get_config_contract",
    "resolve_config",
    "get_schema",
    "list_inputs",
    "import_capture",
    "list_captures",
    "analyze_capture",
    "compare_captures",
    "run_cpu_demo",
    "list_recipes",
    "recommend_recipes",
    "plan_experiment",
    "start_experiment",
    "ingest_paper_queue",
    "advance_paper",
    "paper_work_report",
    "enqueue_candidate",
    "list_candidates",
    "start_candidate_assessment",
    "start_workflow_implementation",
    "get_job",
    "cancel_job",
    "get_evidence",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = (
        Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
        / "knlp-small-reads"
    )
    parser.add_argument("--state-root", type=Path, default=default_root)
    parser.add_argument("--operator-config", type=Path)
    sub = parser.add_subparsers(dest="operation", required=True)
    call = sub.add_parser("call", help="Call the same backend used by MCP")
    call.add_argument("tool", choices=TOOLS)
    call.add_argument("--arguments", default="{}")
    ingest = sub.add_parser(
        "ingest-papers", help="Import retained queue XML or JSON from a local file"
    )
    ingest.add_argument("snapshot", type=Path)
    ingest.add_argument("--sha256", required=True)
    sub.add_parser("serve", help="Run a local MCP server over stdio")
    sub.add_parser("demo", help="Compare two generated-record file-read policies")
    args = parser.parse_args(argv)
    try:
        service = Service(args.state_root, args.operator_config)
        if args.operation == "serve":
            from .mcp_server import create_server

            create_server(service).run(transport="stdio")
            return 0
        if args.operation == "ingest-papers":
            from .papers import MAX_BYTES

            if not args.snapshot.is_file() or args.snapshot.stat().st_size > MAX_BYTES:
                raise ValueError("Expected bounded snapshot file")
            result = service.ingest_paper_queue(
                args.snapshot.read_bytes().decode("utf-8"), args.sha256
            )
        elif args.operation == "demo":
            baseline = service.run_cpu_demo({"policy": "baseline"})
            candidate = service.run_cpu_demo({"policy": "batch_reuse"})
            result = {
                "baseline": baseline,
                "candidate": candidate,
                "comparison": service.compare_captures(
                    baseline["capture_id"], candidate["capture_id"], "batch_page_reuse"
                ),
            }
        else:
            arguments = loads(args.arguments)
            if not isinstance(arguments, dict):
                raise ValueError("Arguments must be a JSON object")
            result = getattr(service, args.tool)(**arguments)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
