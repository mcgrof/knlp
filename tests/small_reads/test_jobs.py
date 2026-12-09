# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from helpers import candidate, finished, operator, profile
from research.small_reads.service import Service


class JobTests(unittest.TestCase):
    def test_background_restart_idempotency_and_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            config = operator(directory, [profile()])
            service = Service(Path(directory) / "state", config)
            job = service.start_experiment("synthetic", "demo", {}, "same-assignment")
            duplicate = service.start_experiment(
                "synthetic", "demo", {}, "same-assignment"
            )
            self.assertEqual(job["job_id"], duplicate["job_id"])
            restarted = Service(Path(directory) / "state", config)
            result = finished(restarted, job)
            self.assertEqual(result["state"], "COMPLETED", result)
            self.assertEqual(result["result"]["workflow_id"], "synthetic")
            self.assertEqual(
                restarted.get_evidence(job["job_id"])["result_id"], result["result_id"]
            )
            with self.assertRaises(ValueError):
                restarted.start_experiment(
                    "synthetic", "demo", {"records": 128}, "same-assignment"
                )

    def test_timeout_and_active_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            config = operator(
                directory,
                [
                    profile(
                        command=[sys.executable, "-c", "import time; time.sleep(30)"],
                        timeout=1,
                    )
                ],
            )
            service = Service(Path(directory) / "state", config)
            job = service.start_experiment("synthetic", "demo")
            with self.assertRaises(ValueError):
                service.start_experiment("synthetic", "demo")
            self.assertEqual(finished(service, job)["state"], "TIMED_OUT")

    def test_cancellation(self):
        with tempfile.TemporaryDirectory() as directory:
            config = operator(
                directory,
                [
                    profile(
                        command=[sys.executable, "-c", "import time; time.sleep(30)"],
                        timeout=10,
                    )
                ],
            )
            service = Service(Path(directory) / "state", config)
            job = service.start_experiment("synthetic", "demo")
            service.cancel_job(job["job_id"])
            self.assertEqual(finished(service, job)["state"], "CANCELLED")

    def test_failed_and_malformed_output(self):
        with tempfile.TemporaryDirectory() as directory:
            for code in ("raise SystemExit(7)", "print('no capture')"):
                config = operator(
                    directory, [profile(command=[sys.executable, "-c", code])]
                )
                service = Service(Path(directory) / "state", config)
                result = finished(
                    service, service.start_experiment("synthetic", "demo")
                )
                self.assertEqual(result["state"], "FAILED")
                self.assertIsNone(result["result_id"])

    def test_log_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            p = profile(
                command=[
                    sys.executable,
                    "-c",
                    "import sys,time; sys.stdout.write('x'*100000); sys.stdout.flush(); time.sleep(2)",
                ]
            )
            p["max_log_bytes"] = 1024
            config = operator(directory, [p])
            service = Service(Path(directory) / "state", config)
            result = finished(service, service.start_experiment("synthetic", "demo"))
            self.assertEqual(result["state"], "FAILED")
            self.assertLessEqual(
                (service.jobs.path(result["job_id"]) / "stdout.log").stat().st_size,
                1024,
            )

    def test_agent_assessment_is_labeled_and_does_not_activate(self):
        with tempfile.TemporaryDirectory() as directory:
            result = {
                "schema_version": 1,
                "verdict": "candidate",
                "reason": "Fixture assessment",
                "source_revision": "v1",
                "intent_boundary": "record lookup",
                "storage_path": "buffered read",
                "cpu_screen": "trace replay",
                "missing_evidence": [],
                "recipe_ids": ["batch_page_reuse"],
                "source_citations": ["https://example.org/paper#method"],
            }
            code = (
                "import json,os,pathlib; pathlib.Path(os.environ['SMALL_READS_OUTPUT'],'result.json').write_text("
                + repr(json.dumps(result))
                + ")"
            )
            config = operator(
                directory,
                [
                    profile(
                        name="fixture-agent",
                        command=[sys.executable, "-c", code],
                        kind="assessment",
                    )
                ],
            )
            service = Service(Path(directory) / "state", config)
            candidate_id = service.enqueue_candidate(candidate())["candidate_id"]
            done = finished(
                service,
                service.start_candidate_assessment(candidate_id, "fixture-agent"),
            )
            self.assertEqual(done["state"], "COMPLETED", done)
            self.assertFalse(done["result"]["independently_validated"])
            self.assertEqual(done["result"]["evidence_kind"], "agent_assessment")
            self.assertEqual(len(service.list_workflows()["workflows"]), 5)
            with self.assertRaises(ValueError):
                service.start_workflow_implementation(
                    candidate_id, done["job_id"], "fixture-agent"
                )


if __name__ == "__main__":
    unittest.main()
