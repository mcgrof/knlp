# SPDX-License-Identifier: MIT
"""Offline worker accounting and provider receipt fixtures."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

from helpers import candidate, finished, operator, profile
from research.small_reads.common import file_digest, read_json
from research.small_reads.job_metrics import proposal_metrics, provider_usage
from research.small_reads.service import Service


class JobMetricsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_completed_and_failed_jobs_retain_metrics(self):
        config = operator(
            self.root,
            [profile(), profile("failure", [sys.executable, "-c", "exit(9)"])],
        )
        service = Service(self.root / "state", config)
        for name, expected in (("demo", "COMPLETED"), ("failure", "FAILED")):
            job = service.start_experiment("synthetic", name, idempotency_key=name)
            receipt = finished(service, job)
            self.assertEqual(receipt["state"], expected)
            self.assertEqual(receipt["workflow_id"], "synthetic")
            self.assertIsNone(receipt["candidate_id"])
            metrics = receipt["metrics"]
            self.assertGreater(metrics["elapsed_ms"], 0)
            self.assertGreater(metrics["cpu_ms"], 0)
            self.assertGreaterEqual(metrics["queue_ms"], 0)
            self.assertIsNone(metrics["input_tokens"])
            self.assertIsNone(metrics["cost_usd"])
            self.assertIsNone(metrics["test_report_bytes"])
            path = service.jobs.path(job["job_id"]) / "metrics.json"
            self.assertEqual(read_json(path), metrics)
            duplicate = service.start_experiment(
                "synthetic", name, idempotency_key=name
            )
            self.assertEqual(duplicate["metrics"], metrics)
            service.get_evidence(job["job_id"])
            if expected == "COMPLETED":
                raw = path.parent / "output/capture.json"
                original = raw.read_bytes()
                raw.write_text("{}")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    service.get_evidence(job["job_id"])
                raw.write_bytes(original)
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                service.get_evidence(job["job_id"])

    def test_actual_adapter_protocols_with_fixture_receipts(self):
        # The response contains real provider field names and a made-up
        # cost in model text. Only the top-level result may supply cost.
        answer = {
            "schema_version": 1,
            "verdict": "needs_evidence",
            "reason": "total_cost_usd=999",
            "source_revision": "v1",
            "intent_boundary": None,
            "storage_path": None,
            "cpu_screen": None,
            "missing_evidence": ["source code"],
            "recipe_ids": [],
            "source_citations": ["https://example.org/paper"],
        }
        binary = self.root / "fixture-provider"
        binary.write_text(
            "#!" + sys.executable + "\n"
            "import json,os,pathlib,sys\n"
            "reply={'result_json':" + repr(json.dumps(answer)) + "}\n"
            "if 'exec' in sys.argv:\n"
            " assert '--json' in sys.argv\n"
            " out=pathlib.Path(os.environ['SMALL_READS_OUTPUT'])\n"
            " (out/'agent-envelope.json').write_text(json.dumps(reply))\n"
            " print(json.dumps({'type':'turn.started'}))\n"
            " print(json.dumps({'type':'turn.completed','usage':{'input_tokens':42,"
            "'cached_input_tokens':8,'output_tokens':11}}))\n"
            "else:\n"
            " print(json.dumps({'type':'result','structured_output':reply,"
            "'usage':{'input_tokens':3,'output_tokens':11,"
            "'cache_read_input_tokens':8,'cache_creation_input_tokens':0},"
            "'total_cost_usd':0.125}))\n"
        )
        binary.chmod(0o700)
        profiles = [
            profile(
                backend,
                [
                    sys.executable,
                    "-m",
                    "research.small_reads.agent_cli",
                    backend,
                    "--binary",
                    str(binary),
                ],
                "assessment",
            )
            for backend in ("claude", "codex")
        ]
        service = Service(self.root / "state", operator(self.root, profiles))
        candidate_id = service.enqueue_candidate(candidate())["candidate_id"]
        for backend in ("claude", "codex"):
            job = service.start_candidate_assessment(candidate_id, backend)
            receipt = finished(service, job)
            self.assertEqual(receipt["state"], "COMPLETED", receipt)
            self.assertEqual(receipt["candidate_id"], candidate_id)
            metrics = receipt["metrics"]
            self.assertEqual(metrics["provider"], backend)
            self.assertEqual(metrics["output_tokens"], 11)
            self.assertEqual(metrics["cache_read_tokens"], 8)
            if backend == "codex":
                self.assertEqual(metrics["input_tokens"], 42)
                self.assertIsNone(metrics["cache_creation_tokens"])
                self.assertIsNone(metrics["cost_usd"])
            else:
                self.assertEqual(metrics["input_tokens"], 3)
                self.assertEqual(metrics["cache_creation_tokens"], 0)
                self.assertEqual(metrics["cost_usd"], 0.125)

    def test_malformed_or_ambiguous_usage_is_unknown(self):
        path = self.root / "agent-response.json"
        provider = ["python", "-m", "research.small_reads.agent_cli"]
        path.write_text(
            '{"type":"result","total_cost_usd":-1,"usage":{"input_tokens":true}}'
        )
        self.assertEqual(
            provider_usage(provider + ["claude"], self.root), {"provider": "claude"}
        )
        path.write_text('{"type":"turn.completed","usage":{"input_tokens":42}}\n' * 2)
        self.assertEqual(
            provider_usage(provider + ["codex"], self.root), {"provider": "codex"}
        )
        path.write_text('{"type":"turn.completed"')
        self.assertEqual(
            provider_usage(provider + ["codex"], self.root), {"provider": "codex"}
        )
        self.assertEqual(provider_usage(["some-wrapper"], self.root), {})

    def test_proposal_counts_use_patch_and_preserve_test_evidence(self):
        patch = self.root / "adapter.patch"
        patch.write_text(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n-old\n+new\n+++literal\n"
        )
        report = self.root / "results.txt"
        report.write_text("not independently checked\n")
        files = [{"name": p.name, "sha256": file_digest(p)} for p in (patch, report)]
        metrics = proposal_metrics(self.root, files)
        self.assertEqual(metrics["files_changed"], 1)
        self.assertEqual(metrics["lines_added"], 2)
        self.assertEqual(metrics["lines_deleted"], 1)
        self.assertEqual(metrics["patch_bytes"], patch.stat().st_size)
        self.assertEqual(metrics["test_report_bytes"], report.stat().st_size)
        self.assertEqual(metrics["test_report_sha256"], file_digest(report))
        patch.write_text("non-diff candidate")
        self.assertNotIn("files_changed", proposal_metrics(self.root, files))
