# SPDX-License-Identifier: GPL-2.0
"""Exercise a real MCP subprocess, including persisted evidence readback."""

import asyncio
import json
from pathlib import Path
import subprocess
import sys

import pytest

from routing.prefix_integrity.cartridge_view import _resolve, load_identity
from routing.prefix_integrity.fixtures import create_synthetic_fixture

ROOT = Path(__file__).resolve().parents[2]


def test_metadata_fixture_needs_no_fake_checkpoint(tmp_path):
    create_synthetic_fixture(tmp_path, "smoke")
    identity = load_identity(str(tmp_path / "smoke"), block_size=4)
    assert identity.num_blocks == 16
    assert not list((tmp_path / "smoke").glob("*.pt"))
    with pytest.raises(FileNotFoundError):
        _resolve(str(tmp_path / "smoke"))
    with pytest.raises(FileExistsError):
        create_synthetic_fixture(tmp_path, "smoke")
    with pytest.raises(ValueError):
        create_synthetic_fixture(tmp_path, "../outside")


def test_cli_scientific_failure_is_successful_execution(tmp_path):
    fixtures, artifacts = tmp_path / "fixtures", tmp_path / "runs"
    create_synthetic_fixture(fixtures)
    command = [
        sys.executable,
        "-m",
        "routing.prefix_integrity.service_cli",
        "--fixtures-root",
        str(fixtures),
        "--artifacts-root",
        str(artifacts),
        "test",
        "--algorithm",
        "query_aware",
        "--fixture",
        "smoke",
        "--budget",
        "8",
    ]
    proc = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, timeout=30)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["execution_status"] == "COMPLETED"
    assert result["result"]["status"] == "FAIL"


def test_stdio_tools_and_restart_readback(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from pydantic import AnyUrl
    from routing.prefix_integrity.harness import run_validate
    from routing.prefix_integrity.registry import AlgorithmRegistry

    fixtures, artifacts = tmp_path / "fixtures", tmp_path / "runs"
    create_synthetic_fixture(fixtures)
    extension = AlgorithmRegistry().describe("full")
    extension["id"] = "extension_full"
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"schema_version": 1, "algorithms": [extension]}))
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "routing.prefix_integrity.mcp_server",
            "--fixtures-root",
            str(fixtures),
            "--artifacts-root",
            str(artifacts),
            "--registry",
            str(registry),
        ],
        cwd=ROOT,
    )

    async def first_session():
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                listing = await session.list_tools()
                expected = {
                    "list_algorithms",
                    "describe_algorithm",
                    "list_fixtures",
                    "run_compression",
                    "test_prefix_integrity",
                    "compare_algorithms",
                    "get_evidence",
                    "get_lmcache_policy",
                }
                assert {tool.name for tool in listing.tools} == expected
                for tool in listing.tools:
                    assert tool.inputSchema["type"] == "object"
                    assert tool.outputSchema
                methods = await session.call_tool("list_algorithms")
                assert not methods.isError
                assert any(
                    x["id"] == "full" for x in methods.structuredContent["algorithms"]
                )
                assert any(
                    x["id"] == "extension_full"
                    for x in methods.structuredContent["algorithms"]
                )
                described = await session.call_tool(
                    "describe_algorithm", {"algorithm_id": "snapkv"}
                )
                assert (
                    described.structuredContent["evidence_kind"] == "design_emulation"
                )
                listed_fixtures = await session.call_tool("list_fixtures")
                assert not listed_fixtures.isError
                arguments = {
                    "algorithm_id": "extension_full",
                    "fixture_id": "smoke",
                    "budget_k": 16,
                }
                compressed = await session.call_tool("run_compression", arguments)
                assert not compressed.isError
                assert compressed.structuredContent["execution_status"] == "COMPLETED"
                tested = await session.call_tool("test_prefix_integrity", arguments)
                assert not tested.isError
                report = tested.structuredContent
                assert report["execution_status"] == "COMPLETED"
                assert report["result"]["status"] == "PASS"
                exported = await session.call_tool(
                    "get_lmcache_policy",
                    {"model": "test-model", "run_ids": [report["run_id"]]},
                )
                assert not exported.isError
                policy = exported.structuredContent
                assert policy["schema"] == "lmcache.pia.v1"
                assert policy["rules"][0]["algorithm"] == "extension_full"
                assert policy["rules"][0]["run_id"] == report["run_id"]
                compared = await session.call_tool(
                    "compare_algorithms",
                    {
                        "algorithm_ids": ["full", "query_aware"],
                        "fixture_id": "smoke",
                        "budgets": [8],
                    },
                )
                assert not compared.isError
                assert len(compared.structuredContent["runs"]) == 2
                invalid = await session.call_tool(
                    "describe_algorithm", {"algorithm_id": "os:system"}
                )
                assert invalid.isError
                invalid_budget = await session.call_tool(
                    "test_prefix_integrity", {**arguments, "budget_k": True}
                )
                assert invalid_budget.isError
                readback = await session.call_tool(
                    "get_evidence", {"run_id": report["run_id"]}
                )
                assert not readback.isError
                assert readback.structuredContent == report
                for artifact in report["artifacts"]:
                    resource = await session.read_resource(AnyUrl(artifact["uri"]))
                    assert resource.contents
                    observed = json.loads(resource.contents[0].text)
                    if artifact["name"] == "result.json":
                        direct = run_validate(
                            cartridge=str(fixtures / "smoke"),
                            adapter_spec=extension["factory"],
                            adapter_config=extension["default_config"],
                            queries=[
                                json.loads(line)
                                for line in (fixtures / "smoke" / "queries.jsonl")
                                .read_text()
                                .splitlines()
                            ],
                            budget_k=16,
                            block_size=4,
                            repeats=3,
                        )
                        assert observed == json.loads(json.dumps(direct))
                return report

    async def second_session(report):
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                saved = await session.call_tool(
                    "get_evidence", {"run_id": report["run_id"]}
                )
                assert not saved.isError
                assert saved.structuredContent == report

    async def exercise():
        report = await first_session()
        await second_session(report)

    asyncio.run(asyncio.wait_for(exercise(), timeout=60))
