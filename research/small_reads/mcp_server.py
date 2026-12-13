# SPDX-License-Identifier: MIT
"""Optional local MCP transport for the small-read service."""

import asyncio
import json
from typing import Any, Literal

from pydantic import StrictInt


def create_server(service):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    server = FastMCP(
        "knlp-small-reads",
        instructions=(
            "Read capabilities and describe_workflow before starting work. "
            "Application intent, file submissions, and attributed NVMe reads "
            "are different metrics. Missing device evidence is not zero. "
            "Synthetic workloads and archived receipts are labeled. Recipes "
            "propose experiments, not established benefits. Background jobs "
            "require operator-installed profiles. An agent assessment is "
            "not a measurement; generated workflow proposals remain inactive."
        ),
        log_level="WARNING",
    )
    read = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    write = ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, openWorldHint=False
    )
    external = ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, openWorldHint=True
    )
    semaphore = asyncio.Semaphore(1)
    active = set()

    async def bounded(function, *args):
        await semaphore.acquire()
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        active.add(task)

        def finished(done):
            active.discard(done)
            semaphore.release()
            if not done.cancelled():
                done.exception()

        task.add_done_callback(finished)
        return await asyncio.shield(task)

    @server.tool(annotations=read, structured_output=True)
    def capabilities() -> dict[str, Any]:
        """Report installed profiles, execution limits, and whether an agent backend exists."""
        return service.capabilities()

    @server.tool(annotations=read, structured_output=True)
    def calculate_amplification(
        intent_bytes: StrictInt, device_bytes: StrictInt
    ) -> dict[str, Any]:
        """Divide supplied bytes; this arithmetic does not measure a workload."""
        return service.calculate_amplification(intent_bytes, device_bytes)

    @server.tool(annotations=read, structured_output=True)
    def list_workflows() -> dict[str, Any]:
        """List supported and candidate workflows; distinguish installed runners from adapters."""
        return service.list_workflows()

    @server.tool(annotations=read, structured_output=True)
    def describe_workflow(workflow_id: str) -> dict[str, Any]:
        """Read intent definitions, parameter schema, Kconfig mapping, and limitations."""
        return service.describe_workflow(workflow_id)

    @server.tool(annotations=read, structured_output=True)
    async def get_config_contract(workflow_id: str) -> dict[str, Any]:
        """Read actual Kconfig types, dependencies, help, and preset-resolved values."""
        return await bounded(service.get_config_contract, workflow_id)

    @server.tool(annotations=write, structured_output=True)
    async def resolve_config(
        workflow_id: str, parameters: dict | None = None
    ) -> dict[str, Any]:
        """Validate typed parameters against Kconfig and preserve a resolved configuration."""
        return await bounded(service.resolve_config, workflow_id, parameters)

    @server.tool(annotations=read, structured_output=True)
    def get_schema(
        name: Literal["capture", "candidate", "assessment", "workflow", "proposal"],
    ) -> dict[str, Any]:
        """Get the versioned JSON contract used by adapters and optional coding agents."""
        return service.get_schema(name)

    @server.tool(annotations=read, structured_output=True)
    def list_inputs() -> dict[str, Any]:
        """List operator-installed captures; filesystem paths are not client inputs."""
        return service.list_inputs()

    @server.tool(annotations=write, structured_output=True)
    async def import_capture(input_id: str) -> dict[str, Any]:
        """Normalize registered evidence and preserve its input hashes and limitations."""
        return await bounded(service.import_capture, input_id)

    @server.tool(annotations=read, structured_output=True)
    def list_captures() -> dict[str, Any]:
        """List saved normalized captures and their evidence kinds."""
        return service.list_captures()

    @server.tool(annotations=read, structured_output=True)
    def analyze_capture(capture_id: str) -> dict[str, Any]:
        """Calculate distinct file and device ratios; withhold unsupported device claims."""
        return service.analyze_capture(capture_id)

    @server.tool(annotations=write, structured_output=True)
    def compare_captures(
        baseline_id: str, candidate_id: str, recipe_id: str | None = None
    ) -> dict[str, Any]:
        """Compare matched work, output identity, resource controls, and metric deltas."""
        return service.compare_captures(baseline_id, candidate_id, recipe_id)

    @server.tool(annotations=write, structured_output=True)
    async def run_cpu_demo(parameters: dict | None = None) -> dict[str, Any]:
        """Run bounded generated-record pread tests. File I/O is real; NVMe is unobserved."""
        return await bounded(service.run_cpu_demo, parameters)

    @server.tool(annotations=read, structured_output=True)
    def list_recipes(workflow_id: str | None = None) -> dict[str, Any]:
        """Read intervention prerequisites, controls, quality gates, and regression risks."""
        return service.list_recipes(workflow_id)

    @server.tool(annotations=read, structured_output=True)
    def recommend_recipes(capture_id: str) -> dict[str, Any]:
        """Match observed features to experiment recipes; missing evidence stays explicit."""
        return service.recommend_recipes(capture_id)

    @server.tool(annotations=write, structured_output=True)
    def plan_experiment(
        workflow_id: str,
        recipe_id: str,
        parameters: dict | None = None,
        capture_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a reviewable experiment contract without launching a workload."""
        return service.plan_experiment(workflow_id, recipe_id, parameters, capture_id)

    @server.tool(annotations=external, structured_output=True)
    def start_experiment(
        workflow_id: str,
        profile_id: str,
        parameters: dict | None = None,
        idempotency_key: str | None = None,
        candidate_id: str | None = None,
    ) -> dict[str, Any]:
        """Start a bounded operator-installed runner; return a durable job ID for polling."""
        return service.start_experiment(
            workflow_id, profile_id, parameters, idempotency_key, candidate_id
        )

    @server.tool(annotations=write, structured_output=True)
    async def ingest_paper_queue(snapshot: str, expected_sha256: str) -> dict[str, Any]:
        """Verify retained RSS/JSON text, route both labels, enqueue small reads only. Starts no jobs."""
        return await bounded(service.ingest_paper_queue, snapshot, expected_sha256)

    @server.tool(annotations=external, structured_output=True)
    async def advance_paper(
        routing_id: str,
        candidate_id: str,
        policy_id: str,
        assessment_profile: str,
        implementation_profile: str | None = None,
    ) -> dict[str, Any]:
        """Resume an admitted assessment and optionally propose code. May use a model. Never activates code."""
        return await bounded(
            service.advance_paper,
            routing_id,
            candidate_id,
            policy_id,
            assessment_profile,
            implementation_profile,
        )

    @server.tool(annotations=read, structured_output=True)
    async def paper_work_report(routing_id: str) -> dict[str, Any]:
        """Return per-paper attempts, usage, verdicts and linked experiment measurements for one snapshot."""
        return await bounded(service.paper_work_report, routing_id)

    @server.tool(annotations=write, structured_output=True)
    def enqueue_candidate(candidate: dict) -> dict[str, Any]:
        """Deduplicate a paper or ecosystem event by its source and exact revision."""
        return service.enqueue_candidate(candidate)

    @server.tool(annotations=read, structured_output=True)
    def list_candidates(
        queue: Literal["papers", "ecosystem"] | None = None,
    ) -> dict[str, Any]:
        """List discovery records; a queue entry is not a supported workflow."""
        return service.list_candidates(queue)

    @server.tool(annotations=external, structured_output=True)
    def start_candidate_assessment(
        candidate_id: str, profile_id: str, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        """Run an optional installed agent backend to assess a source; this may use an LLM."""
        return service.start_candidate_assessment(
            candidate_id, profile_id, idempotency_key
        )

    @server.tool(annotations=external, structured_output=True)
    def start_workflow_implementation(
        candidate_id: str,
        assessment_job_id: str,
        profile_id: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Ask an installed coding agent for an inactive adapter proposal in a pinned worktree."""
        return service.start_workflow_implementation(
            candidate_id, assessment_job_id, profile_id, idempotency_key
        )

    @server.tool(annotations=read, structured_output=True)
    def get_job(job_id: str) -> dict[str, Any]:
        """Poll durable execution status and retrieve a completed result."""
        return service.get_job(job_id)

    @server.tool(annotations=write, structured_output=True)
    def cancel_job(job_id: str) -> dict[str, Any]:
        """Request cancellation of a bounded worker and its command process group."""
        return service.cancel_job(job_id)

    @server.tool(annotations=read, structured_output=True)
    def get_evidence(record_id: str) -> dict[str, Any]:
        """Read content-addressed records or verify a completed job's artifact hashes."""
        return service.get_evidence(record_id)

    @server.resource("smallreads://evidence/{record_id}")
    def evidence(record_id: str) -> str:
        """Read the same verified evidence available through get_evidence."""
        return json.dumps(service.get_evidence(record_id), indent=2, allow_nan=False)

    return server
