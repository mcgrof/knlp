# SPDX-License-Identifier: MIT
"""Optional Codex/Claude command adapter. No model is called unless configured."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .common import atomic_json, loads, read_json

# A fixed envelope works with providers' strict structured-output subsets.
# The actual workflow may itself contain arbitrary parameter JSON Schema.
ENVELOPE = {
    "type": "object",
    "properties": {"result_json": {"type": "string"}},
    "required": ["result_json"],
    "additionalProperties": False,
}


def command(backend, binary, mode, output, max_turns=12, max_budget_usd=2.0):
    output = Path(output)
    if backend == "codex":
        return (
            [
                binary,
                "exec",
                "--json",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only" if mode == "assessment" else "workspace-write",
                "--output-schema",
                str(output / "agent-envelope.schema.json"),
                "--output-last-message",
                str(output / "agent-envelope.json"),
            ]
            + (["--add-dir", str(output)] if mode == "implementation" else [])
            + ["-"]
        )
    tools = (
        "Read,Glob,Grep,WebFetch,WebSearch"
        if mode == "assessment"
        else "Read,Glob,Grep,Edit,Write,Bash"
    )
    return [
        binary,
        "-p",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(ENVELOPE),
        "--tools",
        tools,
        "--allowedTools",
        tools,
        "--add-dir",
        str(output),
        "--max-turns",
        str(max_turns),
        "--max-budget-usd",
        str(max_budget_usd),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["codex", "claude"])
    parser.add_argument("--binary")
    parser.add_argument(
        "--mode", choices=["assessment", "implementation"], default="assessment"
    )
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-budget-usd", type=float, default=2.0)
    args = parser.parse_args(argv)
    if not 1 <= args.max_turns <= 100 or not 0 < args.max_budget_usd <= 100:
        parser.error("Use 1..100 turns and a positive budget no greater than 100 USD")
    output = Path(os.environ["SMALL_READS_OUTPUT"])
    atomic_json(output / "agent-envelope.schema.json", ENVELOPE)
    task_prompt = sys.stdin.read()
    task_prompt += (
        "\nFor the command adapter's final answer, return a JSON object with "
        "one field, result_json. Its string value must encode the actual "
        "assessment or proposal JSON matching the task's result.schema.json. "
        "The adapter writes result.json; you do not need to write that file. "
        "For implementation tasks, still write the patch and test report "
        "under the supplied output directory.\n"
    )
    argv = command(
        args.backend,
        args.binary or args.backend,
        args.mode,
        output,
        args.max_turns,
        args.max_budget_usd,
    )
    # Stay in the worker's process group, so cancellation includes this child.
    with (output / "agent-response.json").open("wb") as response:
        result = subprocess.run(
            argv, input=task_prompt.encode(), stdout=response, stderr=sys.stderr
        )
    if result.returncode:
        return result.returncode
    if args.backend == "claude":
        response = read_json(output / "agent-response.json")
        if response.get("is_error") or not isinstance(
            response.get("structured_output"), dict
        ):
            raise ValueError("Claude did not return a structured result")
        envelope = response["structured_output"]
    else:
        envelope = read_json(output / "agent-envelope.json")
    if set(envelope) != {"result_json"} or not isinstance(envelope["result_json"], str):
        raise ValueError("Agent did not return the result_json envelope")
    result = loads(envelope["result_json"])
    if not isinstance(result, dict):
        raise ValueError("Agent result must be a JSON object")
    atomic_json(output / "result.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
