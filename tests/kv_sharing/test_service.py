# SPDX-License-Identifier: MIT
"""Transport, packaging, admission, diagnostics and held-out aggregation."""

import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import time

import pytest

from research.kv_sharing import build, service, evidence
from research.kv_sharing.adapters import archives, legacy
from research.kv_sharing.catalog import CATALOG, HERE, ROOT, SCHEMA, TESTS
from research.kv_sharing.evidence import analyze, board, read, write, digest
from research.kv_sharing.service import Service, TOOLS, validate_profile


def profile():
    return {
        "algorithm_id": "knlp_rotation",
        "knlp_commit": "c" * 40,
        "scope": "held_out",
        "timeout_s": 45,
        "comparison": {
            "source": "a/one@123",
            "target": "a/two@456",
            "protocol": "branch-v1",
            "workload_sha256": "a" * 64,
        },
        "params": {
            "sender": "/models/private",
            "receiver": "/models/receiver",
            "bank": "/bank",
            "bank_sha256": "a" * 64,
        },
    }


def result():
    return {
        "rows": [
            dict(
                task="continuation",
                metric="f1",
                unit="fraction",
                n=2,
                higher_is_better=True,
                native=0.5,
                candidate=0.25,
                pairs=[[0, 0], [1, 0.5]],
            )
        ],
        "diagnostics": {
            "prefix_integrity": {
                "status": "pass",
                "branches": 4,
                "prefixes": 2,
                "mutated": False,
                "max_logit_error": 0.0,
                "scope": "held_out",
                "bank_sha256": "a" * 64,
            },
            "native_restore": {"status": "pass"},
            "sensitive": "/local/data",
        },
    }


def persisted(state):
    p = profile()
    ident = digest([SCHEMA, "pair", p])[:32]
    root = state / "runs" / ident
    raw = result()
    write(root / "profile.json", p)
    write(root / "result.json", raw)
    write(root / "device.json", {"device": "cuda"})
    run = {
        "run_id": ident,
        "profile_id": "pair",
        "algorithm_id": p["algorithm_id"],
        "device": "cuda",
        "profile_sha256": digest(p),
        "knlp_commit": p["knlp_commit"],
        "status": "completed",
        **analyze(raw, p, "cuda"),
    }
    write(root / "run.json", run)
    return run, root


def test_registry_and_subsets(tmp_path):
    assert set(build.selected(ROOT / "defconfigs/kv-sharing")) == set(CATALOG)
    assert build.selected(ROOT / "defconfigs/kv-sharing-cache-bridge") == [
        "cache_bridge"
    ]
    conf = (HERE / "Kconfig").read_text()
    server = Service(tmp_path)
    for key, spec in CATALOG.items():
        assert key == spec["algorithm_id"]
        assert "config KV_SHARING_" + key.upper() + "\n" in conf
        assert set(server.list_tests(key)["tests"]) == set(TESTS)
        assert server.verify_algorithm(key)["gpu_tested"] is False
        out = tmp_path / key
        manifest = build.build([key], out)
        assert manifest["algorithms"] == [key]
        assert manifest["paper_ids"] == {key: spec["paper_id"]}
        assert read(out / "manifest.json") == manifest
        for file, sha in manifest["files"].items():
            assert hashlib.sha256((out / file).read_bytes()).hexdigest() == sha
        bundle = read(out / "research/kv_sharing/catalog.json")
        assert list(bundle) == [key]
        assert (
            out / "research/kv_sharing/adapters" / (spec["adapter"] + ".py")
        ).is_file()
        done = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "research.kv_sharing",
                "call",
                "verify_algorithm",
                json.dumps({"algorithm_id": key}),
            ],
            cwd=out,
            capture_output=True,
            env={"HOME": str(tmp_path), "PATH": os.defpath},
            text=True,
        )
        assert done.returncode == 0, done.stderr
    assert not (tmp_path / "cache_bridge/research/kv_translate/swat.py").exists()
    assert not (tmp_path / "swat/research/kv_sharing/adapters/mapping.py").exists()
    assert len(build.build(list(CATALOG), tmp_path / "all")["files"]) > len(
        manifest["files"]
    )
    with pytest.raises(ValueError):
        build.build(["mot"], tmp_path / "cache_bridge")


def test_kconfig_missing_and_empty(tmp_path):
    cfg = tmp_path / "config"
    for text in (
        "",
        "CONFIG_KNLP_KV_SHARING=y\n",
        "CONFIG_KNLP_KV_SHARING=y\nCONFIG_KV_SHARING_NEW=y\n",
    ):
        cfg.write_text(text)
        with pytest.raises(ValueError):
            build.selected(cfg)


def test_admission(tmp_path):
    path = tmp_path / "operator.json"
    p = profile()
    write(path, {"schema": SCHEMA, "profiles": {"pair": p}})
    s = Service(tmp_path, path)
    assert "/models/" not in json.dumps(s.list_profiles())
    assert s.evaluate("swat", "none") == {
        "status": "profile_required",
        "gpus_required": 2,
    }
    with pytest.raises(ValueError):
        s.evaluate("swat", "pair")
    with pytest.raises(ValueError):
        s.get_run("../../log")
    with (tmp_path / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert s.evaluate("knlp_rotation", "pair")["status"] == "busy"
    for key, value in [
        ("timeout_s", True),
        ("timeout_s", 0),
        ("scope", "test"),
        ("knlp_commit", "main"),
        ("command", "sh"),
        ("params", dict(p["params"], bank_sha256="b" * 64)),
    ]:
        with pytest.raises(ValueError):
            validate_profile({**p, key: value})
    proposal = s.propose_experiment(
        "knlp_rotation", "nearby layers align", "one-layer shift", "lower F1"
    )
    assert proposal["status"] == "proposal_only" and not (tmp_path / "runs").exists()


def test_heldout_only(tmp_path):
    p = profile()
    raw = result()
    for scope in ("smoke", "development"):
        assert not analyze(raw, dict(p, scope=scope), "cuda")["eligible"]
    assert not analyze(raw, p, "cpu")["eligible"]
    raw["diagnostics"]["prefix_integrity"]["scope"] = "smoke"
    assert analyze(raw, p, "rocm")["integrity"] == "unmeasured"
    raw["diagnostics"]["native_restore"]["status"] = "fail"
    assert not analyze(raw, p, "cuda")["eligible"]
    raw["diagnostics"]["scope"] = "oracle"
    assert not analyze(raw, p, "cuda")["eligible"]
    with pytest.raises(ValueError):
        evidence.export({"status": "gpu_required"}, tmp_path)


def test_cohorts_and_public_receipt(tmp_path):
    run, root = persisted(tmp_path)
    s = Service(tmp_path)
    assert s.get_run(run["run_id"]) == run
    assert s.leaderboard() == board([run])
    row = s.leaderboard()["rows"][0]
    assert row["delta"] == -0.25 and row["paired_delta_ci95"] == [-0.5, 0]
    assert row["integrity"] == "pass" and row["unit"] == "fraction"
    saved = evidence.export(run, tmp_path)
    receipt = Path(saved["path"])
    assert hashlib.sha256(receipt.read_bytes()).hexdigest() == row["evidence_sha256"]
    assert (
        "/local/data" not in receipt.read_text()
        and "/models" not in receipt.read_text()
    )
    for key in profile()["comparison"]:
        change = profile()
        change["comparison"][key] = "different"
        assert analyze(result(), change, "cuda")["rows"][0]["cohort"] != row["cohort"]
    run["rows"][0]["native"] = 0.01
    write(root / "run.json", run)
    with pytest.raises(ValueError, match="integrity"):
        s.leaderboard()


@pytest.mark.parametrize(
    "key,value",
    [
        ("candidate", float("nan")),
        ("native", True),
        ("n", 0),
        ("pairs", [[0, 0]]),
        ("native", 0.25),
        ("metric", "bad\nmetric"),
        ("higher_is_better", 1),
    ],
)
def test_bad_scores(key, value):
    raw = result()
    raw["rows"][0][key] = value
    with pytest.raises(ValueError):
        analyze(raw, profile(), "cuda")


@pytest.mark.parametrize(
    "key,value",
    [("mutated", True), ("max_logit_error", 0.1), ("branches", 3), ("prefixes", False)],
)
def test_bad_integrity(key, value):
    raw = result()
    raw["diagnostics"]["prefix_integrity"][key] = value
    with pytest.raises(ValueError):
        analyze(raw, profile(), "cuda")


def test_gpu_absent_and_lost_reply(tmp_path, monkeypatch):
    # Use the real supervisor and child with all accelerators hidden.
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(service, "verify_source", lambda _: None)
    p = profile()
    server = Service(tmp_path)
    server.profiles["tiny"] = p
    first = server.evaluate("knlp_rotation", "tiny")
    assert first["run_id"] == server.evaluate("knlp_rotation", "tiny")["run_id"]
    stop = time.monotonic() + 55
    while time.monotonic() < stop:
        status = server.get_run(first["run_id"])
        if status["status"] not in ("starting", "running"):
            break
        time.sleep(0.1)
    assert status["status"] == "gpu_required"
    assert server.leaderboard()["rows"] == []


def test_legacy_controls():
    data = [
        dict(context=0, arm=arm, kl=0.1, nll=2.0, delta_nll=0.0, argmax_flip=0.1)
        for arm in ("target_native", "weighted")
    ]
    assert len(legacy.paired(data, "weighted")) == 4
    with pytest.raises(ValueError):
        legacy.paired(data + data, "weighted")
    with pytest.raises(ValueError):
        legacy.validate(
            "knlp_affine", {"source": "a", "target": "b", "executable": "sh"}
        )


def test_query_sweep(tmp_path):
    metrics = {"tokens": 10, "delta_nll_sum": 3.5, "kl_sum": 2.0}
    case = {"cases": {kind: {"metrics": metrics} for kind in ("K", "joint")}}
    for index in range(3):
        write(
            tmp_path / f"Q--{index}.json",
            dict(rows=[case] * 24, domain="test", step=index),
        )
    with pytest.raises(ValueError):
        archives.query_scores(tmp_path)
    write(tmp_path / "Q_COMPLETE.json", {})
    rows = archives.query_scores(tmp_path)
    assert len(rows) == 12 and rows[0]["candidate"] == 0.35


def test_real_stdio(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    bundle = tmp_path / "one"
    build.build(["cache_bridge"], bundle)

    async def exercise():
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "research.kv_sharing"], cwd=bundle
        )
        async with stdio_client(params) as streams:
            async with ClientSession(*streams) as session:
                await session.initialize()
                assert {t.name for t in (await session.list_tools()).tools} == set(
                    TOOLS
                )
                reply = await session.call_tool("list_algorithms", {})
                assert [
                    s["algorithm_id"] for s in reply.structuredContent["algorithms"]
                ] == ["cache_bridge"]
                denied = await session.call_tool(
                    "verify_algorithm", {"algorithm_id": "swat"}
                )
                assert denied.isError
                missing = await session.call_tool(
                    "evaluate",
                    {"algorithm_id": "cache_bridge", "profile_id": "missing"},
                )
                assert missing.structuredContent["status"] == "profile_required"

    asyncio.run(exercise())


def test_static_publication(tmp_path):
    from research.kv_sharing.render import render, START, END

    run, _ = persisted(tmp_path)
    base = tmp_path / "reviewed"
    evidence.export(run, base)
    docs = tmp_path / "docs"
    docs.mkdir()
    quality = docs / "kv-sharing-leaderboard.html"
    pia = docs / "prefix-integrity-leaderboard.html"
    for page in (quality, pia):
        page.write_text("header" + START + END + "footer")
    render(base, docs)
    before = quality.read_bytes()
    render(base, docs)
    assert quality.read_bytes() == before and b"knlp_rotation" in before
    assert "local shared prefix" in pia.read_text()
    assert b"/local/data" not in before
    next(base.iterdir()).write_text("{}")
    with pytest.raises((ValueError, KeyError)):
        render(base, docs)


def test_bidirectional_scores_do_not_inherit_one_direction_check():
    p = profile()
    p.update(algorithm_id="kv_lingo", params={"prefix_bank_sha256": "a" * 64})
    raw = result()
    raw["rows"][0]["task"] = "coqa_4B_alternating"
    raw["rows"].append(dict(raw["rows"][0], task="coqa_8B_alternating"))
    rows = analyze(raw, p, "cuda")["rows"]
    assert rows[0]["integrity"] == "pass" and rows[1]["integrity"] == "unmeasured"
    assert rows[0]["integrity_branches"] == 4
