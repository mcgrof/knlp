# SPDX-License-Identifier: GPL-2.0
"""Local MCP access to registered, bounded CPU prefix-contract evaluations.

Install requirements-mcp.txt to use this optional transport. The service and
legacy CLI do not require an LLM, a hosted endpoint, or model credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from pydantic import StrictInt


class _SerialEvaluator:
    """Keep an evaluation's lock until its thread finishes, even on cancel."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._active = set()

    async def run(self, function, *args):
        await self._lock.acquire()
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        # Retain the task independently of its request. A cancelled client must
        # not release the lock while the worker is still persisting evidence.
        self._active.add(task)
        task.add_done_callback(self._finished)
        return await asyncio.shield(task)

    def _finished(self, task):
        self._active.remove(task)
        self._lock.release()
        # Retrieve failures even if the requesting client has disconnected.
        if not task.cancelled():
            task.exception()


def create_server(service):
    """Create the stdio server around an operator-configured PIA service."""
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    server = FastMCP(
        "knlp-pia",
        instructions=(
            "Inspect describe_algorithm and list_fixtures before evaluation. "
            "This service runs bounded CPU manifest-contract checks. "
            "Design emulations are not executions of the original algorithms. "
            "A COMPLETED execution may have a scientific FAIL verdict. "
            "A manifest PASS does not establish tensor restoration, model "
            "quality, or serving compatibility. Read the evidence scopes. "
            "Only the operator can install adapters or change the registry."
        ),
        log_level="WARNING",
    )
    read = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    run = ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    )
    # A local client can issue concurrent requests. Keep resource use bounded
    # to one evaluation at a time, including a multi-cell comparison.
    evaluator = _SerialEvaluator()

    @server.tool(annotations=read, structured_output=True)
    def list_algorithms() -> dict[str, Any]:
        """List registered algorithms, evidence kinds, and capabilities."""
        return {"algorithms": service.list_algorithms()}

    @server.tool(annotations=read, structured_output=True)
    def describe_algorithm(algorithm_id: str) -> dict[str, Any]:
        """Read a method's provenance, configuration schema, and input needs."""
        return service.describe_algorithm(algorithm_id)

    @server.tool(annotations=read, structured_output=True)
    def list_fixtures() -> dict[str, Any]:
        """List operator-installed CPU fixtures; paths are not client inputs."""
        return {"fixtures": service.list_fixtures()}

    @server.tool(annotations=run, structured_output=True)
    async def run_compression(
        algorithm_id: str,
        fixture_id: str,
        budget_k: StrictInt,
        config: dict | None = None,
    ) -> dict[str, Any]:
        """Run the registered manifest operation and save its evidence.

        budget_k is a block budget. The current backend produces selection
        manifests, not compressed tensor payloads. Unsupported requirements
        are recorded explicitly instead of being simulated implicitly.
        """
        return await evaluator.run(
            service.run_compression, algorithm_id, fixture_id, budget_k, config
        )

    @server.tool(annotations=run, structured_output=True)
    async def test_prefix_integrity(
        algorithm_id: str,
        fixture_id: str,
        budget_k: StrictInt,
        config: dict | None = None,
        repeats: StrictInt = 3,
    ) -> dict[str, Any]:
        """Replay shared-prefix queries and report the scoped contract verdict.

        Repeats test manifest repeatability. Payload restoration, quality,
        and real serving remain unmeasured by this CPU backend.
        """
        return await evaluator.run(
            service.test_prefix_integrity,
            algorithm_id,
            fixture_id,
            budget_k,
            config,
            repeats,
        )

    @server.tool(annotations=run, structured_output=True)
    async def compare_algorithms(
        algorithm_ids: list[str],
        fixture_id: str,
        budgets: list[StrictInt],
        configs: dict | None = None,
        repeats: StrictInt = 3,
    ) -> dict[str, Any]:
        """Compare methods on the same fixture and explicit block budgets.

        Retain each method's evidence kind and failure status. A block budget
        is not a measured byte budget, especially for token selectors/codecs.
        """
        return await evaluator.run(
            service.compare_algorithms,
            algorithm_ids,
            fixture_id,
            budgets,
            configs,
            repeats,
        )

    @server.tool(annotations=read, structured_output=True)
    def get_evidence(run_id: str) -> dict[str, Any]:
        """Read a saved run, its provenance, limits, and artifact references."""
        return service.get_evidence(run_id)

    @server.tool(annotations=read, structured_output=True)
    async def get_lmcache_policy(model: str, run_ids: list[str]) -> dict[str, Any]:
        """Return a JSON selector report for 1-32 completed integrity tests.

        Model names the target deployment. This tool does not certify the
        model, write files, approve restoration, or change the running engine.
        """
        return await evaluator.run(service.lmcache_policy, model, run_ids)

    @server.resource("pia://runs/{run_id}/{name}")
    def read_artifact(run_id: str, name: str) -> str:
        """Read a registered run artifact after checking its recorded digest."""
        return json.dumps(
            service.read_artifact(run_id, name), indent=2, allow_nan=False
        )

    @server.resource("pia://runs/{run_id}/fixture/{name}")
    def read_fixture_artifact(run_id: str, name: str) -> str:
        """Read the immutable input snapshot retained with a run."""
        return json.dumps(
            service.read_artifact(run_id, "fixture/" + name), indent=2, allow_nan=False
        )

    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-root", required=True)
    parser.add_argument("--artifacts-root", required=True)
    parser.add_argument("--registry", help="trusted local candidate registry JSON")
    parser.add_argument("--timeout-seconds", type=float, default=30)
    args = parser.parse_args(argv)
    from .service import PIAService

    service = PIAService(
        fixtures_root=args.fixtures_root,
        artifacts_root=args.artifacts_root,
        registry_path=args.registry,
        timeout_seconds=args.timeout_seconds,
    )
    try:
        server = create_server(service)
    except ImportError as exc:
        parser.error(f"install routing/prefix_integrity/requirements-mcp.txt: {exc}")
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
