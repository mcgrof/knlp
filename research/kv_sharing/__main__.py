# SPDX-License-Identifier: MIT
"""The CLI and stdio transport use the same operator-scoped service."""

import argparse
import json
from pathlib import Path

from .service import Service, TOOLS
from .evidence import export, write


def create_server(service):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    server = FastMCP(
        "knlp-kv-sharing",
        log_level="WARNING",
        instructions=(
            "Inspect list_algorithms, list_tests and list_profiles. verify_algorithm checks code only. "
            "evaluate starts one operator-admitted GPU profile. Poll get_run until terminal. "
            "A completed job may have a negative scientific result. Compare only within one cohort."
        ),
    )
    for name in TOOLS:
        read = name != "evaluate"
        server.tool(
            name=name,
            structured_output=True,
            annotations=ToolAnnotations(
                readOnlyHint=read,
                destructiveHint=False,
                idempotentHint=True,
                openWorldHint=not read,
            ),
        )(getattr(service, name))
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", type=Path)
    parser.add_argument(
        "--state", type=Path, default=Path.home() / ".local/state/knlp-kv-sharing"
    )
    sub = parser.add_subparsers(dest="action")
    sub.add_parser("serve")
    call = sub.add_parser("call")
    call.add_argument("tool", choices=TOOLS)
    call.add_argument("params", nargs="?", default="{}")
    artifact = sub.add_parser("evidence")
    artifact.add_argument("run_id")
    artifact.add_argument("--out", type=Path, required=True)
    board = sub.add_parser("export")
    board.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    service = Service(args.state, args.operator)
    if args.action in (None, "serve"):
        create_server(service).run(transport="stdio")
        return
    if args.action == "call":
        result = getattr(service, args.tool)(**json.loads(args.params))
    elif args.action == "evidence":
        result = export(service.get_run(args.run_id), args.out)
    else:
        result = service.leaderboard()
        write(args.out, result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
