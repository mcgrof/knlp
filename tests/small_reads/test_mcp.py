# SPDX-License-Identifier: MIT
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import AnyUrl
from helpers import operator, profile

from research.small_reads.__main__ import TOOLS
from research.small_reads.common import ROOT
from research.small_reads.service import Service


class MCPTests(unittest.TestCase):
    def test_background_job_survives_stdio_disconnect(self):
        async def exercise(directory):
            config = operator(directory, [profile(timeout=15)])
            params = StdioServerParameters(
                command=sys.executable,
                args=[
                    "-m",
                    "research.small_reads",
                    "--state-root",
                    str(Path(directory) / "state"),
                    "--operator-config",
                    str(config),
                    "serve",
                ],
                cwd=ROOT,
                env={"PYTHONPATH": str(ROOT)},
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    result = await client.call_tool(
                        "start_experiment",
                        {
                            "workflow_id": "synthetic",
                            "profile_id": "demo",
                            "idempotency_key": "disconnect-fixture",
                        },
                    )
                    self.assertFalse(result.isError, result)
                    job_id = result.structuredContent["job_id"]
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    for _ in range(100):
                        result = await client.call_tool("get_job", {"job_id": job_id})
                        if result.structuredContent["state"] not in (
                            "QUEUED",
                            "RUNNING",
                        ):
                            break
                        await asyncio.sleep(0.05)
                    self.assertEqual(
                        result.structuredContent["state"], "COMPLETED", result
                    )
                    evidence = await client.call_tool(
                        "get_evidence", {"record_id": job_id}
                    )
                    self.assertFalse(evidence.isError)

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(directory))

    def test_stdio_discovery_execution_resource_and_restart(self):
        async def exercise(directory):
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "research.small_reads", "--state-root", directory, "serve"],
                cwd=ROOT,
                env={"PYTHONPATH": str(ROOT)},
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    tools = await client.list_tools()
                    self.assertEqual({t.name for t in tools.tools}, set(TOOLS))
                    snapshot = json.dumps(
                        {
                            "public": [
                                {
                                    "arxiv_id": "2601.00001",
                                    "arxiv_id_versioned": "2601.00001v1",
                                    "title": "GNN",
                                    "research": {
                                        "version": "v1",
                                        "labels": ["small random reads"],
                                        "evidence": {
                                            "small random reads": [
                                                "Check neighbor sampling."
                                            ]
                                        },
                                    },
                                }
                            ]
                        }
                    )
                    routed = await client.call_tool(
                        "ingest_paper_queue",
                        {
                            "snapshot": snapshot,
                            "expected_sha256": hashlib.sha256(
                                snapshot.encode()
                            ).hexdigest(),
                        },
                    )
                    self.assertFalse(routed.isError, routed)
                    self.assertEqual(
                        routed.structuredContent["counts"]["small random reads"], 1
                    )
                    report = await client.call_tool(
                        "paper_work_report",
                        {"routing_id": routed.structuredContent["routing_id"]},
                    )
                    self.assertEqual(report.structuredContent["attempts_by_stage"], {})
                    response = await client.call_tool(
                        "calculate_amplification",
                        {"intent_bytes": 64, "device_bytes": 4096},
                    )
                    self.assertEqual(response.structuredContent["amplification"], 64)
                    invalid = await client.call_tool(
                        "calculate_amplification",
                        {"intent_bytes": True, "device_bytes": 4096},
                    )
                    self.assertTrue(invalid.isError)
                    demo = await client.call_tool(
                        "run_cpu_demo", {"parameters": {"policy": "batch_reuse"}}
                    )
                    self.assertFalse(demo.isError)
                    capture_id = demo.structuredContent["capture_id"]
                    record = await client.call_tool(
                        "get_evidence", {"record_id": capture_id}
                    )
                    resource = await client.read_resource(
                        AnyUrl("smallreads://evidence/" + capture_id)
                    )
                    self.assertEqual(
                        json.loads(resource.contents[0].text), record.structuredContent
                    )
                    self.assertEqual(
                        Service(directory).analyze_capture(capture_id)["ratios"],
                        demo.structuredContent["analysis"]["ratios"],
                    )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    result = await client.call_tool(
                        "get_evidence", {"record_id": capture_id}
                    )
                    self.assertEqual(result.structuredContent, record.structuredContent)

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(directory))


if __name__ == "__main__":
    unittest.main()
