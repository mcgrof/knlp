# SPDX-License-Identifier: MIT
"""Validate the public comparison boundary without a browser or a GPU."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from research.kv_sharing.evidence import analyze, board

DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_leaderboards_separate_existing_studies_from_new_exports():
    for name, view in (
        ("kv-sharing-leaderboard", "quality"),
        ("prefix-integrity-leaderboard", "integrity"),
    ):
        html = (DOCS / (name + ".html")).read_text()
        assert f'data-runs="{view}"' in html
        assert '<meta name="kv-sharing-feed" content="">' in html
        assert html.index("<!-- kv-summary:start -->") < html.index(
            "<!-- kv-summary:end -->"
        )
        assert "No new GPU runs" in html
        assert 'href="kv-sharing-mcp.html"' in html
        assert "Swarm Telepathy" in html and "DroidSpeak" in html
        assert 'href="' + name + ".html" in (DOCS / "auto-research.html").read_text()
    assert "13.07–16.35" in (DOCS / "knlp-hybrid.html").read_text()
    assert "2.68 F1 points" in (DOCS / "knlp-modified-mot.html").read_text()
    for method in ("knlp_ridge", "knlp_rotation"):
        assert method in (DOCS / "knlp-cache-maps.html").read_text()


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is optional")
def test_page_accepts_gpu_export_and_splits_unmatched_results():
    # Construct an in-memory example via the real exporter. Never publish fixtures.
    comparison = {
        "source": "sender",
        "target": "receiver",
        "protocol": "frozen",
        "workload_sha256": "0" * 64,
    }
    profile = {
        "scope": "held_out",
        "comparison": comparison,
        "params": {"bank_sha256": "0" * 64},
    }
    runs = []
    for i, algorithm in enumerate(("knlp_ridge", "knlp_rotation")):
        row = dict(
            task="continuation",
            n=2,
            unit="nats/token",
            metric="kl",
            higher_is_better=False,
            native=0,
            candidate=2 - i,
            pairs=[[0, 2 - i], [0, 2 - i]],
        )
        profile["algorithm_id"] = algorithm
        payload = {
            "diagnostics": {
                "native_restore": {"status": "pass", "max_logit_error": 0},
                "prefix_integrity": {
                    "scope": "held_out",
                    "status": "pass",
                    "prefixes": 2,
                    "branches": 4,
                    "mutated": False,
                    "rebuilt_tensor_mismatch": False,
                    "max_logit_error": 0,
                    "bank_sha256": "0" * 64,
                },
            },
            "rows": [row],
        }
        result = analyze(payload, profile, "cuda")
        runs.append(
            dict(
                result,
                status="completed",
                algorithm_id=algorithm,
                device="cuda",
                run_id=str(i) * 32,
                profile_sha256=str(i) * 64,
                knlp_commit="f" * 40,
            )
        )
    example = board(runs)
    script = """
    const {matchedGroups, integrityRuns, feedURL} = require("./kv-leaderboard.js");
    const assert = require("node:assert/strict");
    const data = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
    const [first, second] = data.rows.reverse();
    assert.deepEqual(matchedGroups(data), [[second, first]]);
    const measured = {...first, algorithm_id: "kv_lingo", task: "coqa_4B_same_transcript",
                      integrity_scope: "first 4B to 8B switch"};
    const reverse = {...measured, task: "coqa_8B_same_transcript", integrity_scope: undefined,
                     integrity: "unmeasured"};
    const unique = integrityRuns([[measured], [{...measured, task: "coqa_4B_alternating"}], [reverse]]);
    assert.equal(unique.length, 2);
    assert.equal(measured.integrity_branches, 4);
    assert.throws(() => integrityRuns([[first, {...first, integrity: "fail"}]]));
    for (const patch of [{cohort: "c".repeat(64)}, {metric: "nll"}, {task: "qa"},
                         {protocol: "alternate"}, {device: "rocm"}, {native: 1}]) {
      const changed = {...data, rows: [first, {...second, ...patch}]};
      assert.equal(matchedGroups(changed).length, 2);
    }
    for (const patch of [{n: 0}, {device: "cpu"}, {integrity: "ok"},
                         {integrity_bank_sha256: "bad"}, {integrity_prefixes: -1}, {paired_delta_ci95: [1, -1]}]) {
      assert.throws(() => matchedGroups({...data, rows: [{...first, ...patch}]}));
    }
    const origin = "https://knlp.io";
    assert.equal(feedURL("", origin), null);
    assert.equal(feedURL("/published/kv-sharing/live.json", origin).origin, origin);
    assert.throws(() => feedURL("//other.example/results.json", origin));
    assert.throws(() => feedURL("file:///tmp/foo", origin));
    """
    subprocess.run(
        ["node", "-e", script],
        cwd=DOCS / "assets",
        input=json.dumps(example),
        text=True,
        check=True,
    )
