# SPDX-License-Identifier: MIT
"""Exercise CLI protocol adapters without contacting a model provider."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from helpers import candidate, finished, operator, profile
from research.small_reads.agent_cli import command
from research.small_reads.catalog import Catalog
from research.small_reads.common import ROOT
from research.small_reads.service import Service
from research.small_reads.worker import substitute_options


class AgentTests(unittest.TestCase):
    def test_cli_protocols_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "result.schema.json").write_text('{"type":"object"}')
            binary = root / "fake-agent"
            binary.write_text(
                "#!" + sys.executable + "\n"
                "import json,os,pathlib,sys\n"
                'assert "inspect" in sys.stdin.read()\n'
                'out=pathlib.Path(os.environ["SMALL_READS_OUTPUT"])\n'
                'if "exec" in sys.argv:\n'
                ' assert "--output-schema" in sys.argv\n'
                ' (out/"agent-envelope.json").write_text(json.dumps({"result_json":json.dumps({"verdict":"fixture"})}))\n'
                "else:\n"
                ' assert "--json-schema" in sys.argv\n'
                ' print(json.dumps({"structured_output":{"result_json":json.dumps({"verdict":"fixture"})}}))\n'
            )
            binary.chmod(0o700)
            env = {**os.environ, "SMALL_READS_OUTPUT": directory}
            for backend in ("codex", "claude"):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "research.small_reads.agent_cli",
                        backend,
                        "--binary",
                        str(binary),
                    ],
                    input="inspect the source",
                    text=True,
                    capture_output=True,
                    env=env,
                    cwd=ROOT,
                    timeout=5,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    json.loads((root / "result.json").read_text()),
                    {"verdict": "fixture"},
                )
            binary.write_text(
                "#!" + sys.executable + "\nprint('{\"is_error\":true}')\n"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "research.small_reads.agent_cli",
                    "claude",
                    "--binary",
                    str(binary),
                ],
                input="inspect",
                text=True,
                capture_output=True,
                env=env,
                cwd=ROOT,
                timeout=5,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "--add-dir", command("codex", "codex", "implementation", root)
            )

    def test_proposal_is_pinned_inactive_and_artifacts_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "source"
            repo.mkdir()

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", str(repo), *args],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()

            git("init")
            (repo / "README").write_text("fixture\n")
            git("add", "README")
            git(
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.org",
                "commit",
                "-m",
                "fixture",
            )
            revision = git("rev-parse", "HEAD")
            assessment = {
                "schema_version": 1,
                "verdict": "candidate",
                "reason": "fixture",
                "source_revision": "v1",
                "intent_boundary": "record lookup",
                "storage_path": "pread",
                "cpu_screen": "fixture",
                "missing_evidence": [],
                "recipe_ids": [],
                "source_citations": ["https://example.org/paper"],
            }
            proposal = {
                "schema_version": 1,
                "workflow": Catalog().workflow("muvera"),
                "patch_file": "adapter.patch",
                "test_report_file": "test-report.txt",
                "instrumentation_contract": "fixture only",
                "limitations": ["No model run"],
            }

            def writer(value, extra=""):
                return [
                    sys.executable,
                    "-c",
                    "import json,os,pathlib; out=pathlib.Path(os.environ['SMALL_READS_OUTPUT']); (out/'result.json').write_text("
                    + repr(json.dumps(value))
                    + ");"
                    + extra,
                ]

            assessor = profile("assessor", writer(assessment), "assessment")
            implementer = profile(
                "implementer",
                writer(
                    proposal,
                    "(out/'adapter.patch').write_text('fixture patch'); (out/'test-report.txt').write_text('fixture only'); pathlib.Path('local-change').write_text('isolated');",
                ),
                "implementation",
            )
            implementer.update(
                repository=str(repo), revision=revision, working_directory="{repo}"
            )
            service = Service(root / "state", operator(root, [assessor, implementer]))
            candidate_id = service.enqueue_candidate(candidate())["candidate_id"]
            first = finished(
                service, service.start_candidate_assessment(candidate_id, "assessor")
            )
            second = finished(
                service,
                service.start_workflow_implementation(
                    candidate_id, first["job_id"], "implementer"
                ),
            )
            self.assertEqual(second["state"], "COMPLETED", second)
            self.assertFalse(second["result"]["activated"])
            self.assertFalse((repo / "local-change").exists())
            self.assertEqual(git("rev-parse", "HEAD"), revision)
            service.get_evidence(second["job_id"])
            # Exercise the scheduled path with a separate versioned paper.
            from test_papers import deliver, paper

            receipt = deliver(service, {"memory": [paper()]})
            cid = receipt["routes"]["small random reads"][0]["candidate_id"]
            args = (receipt["routing_id"], cid, "review-v1", "assessor", "implementer")
            step = service.advance_paper(*args)
            finished(service, service.get_job(step["assessment_job_id"]))
            step = service.advance_paper(*args)
            finished(service, service.get_job(step["implementation_job_id"]))
            done = service.advance_paper(*args)
            self.assertEqual(
                done["qualification"], "REQUIRES_INDEPENDENT_QUALIFICATION"
            )
            self.assertEqual(service.advance_paper(*args), done)
            report = service.paper_work_report(receipt["routing_id"])
            self.assertEqual(
                report["attempts_by_stage"], {"assessment": 1, "implementation": 1}
            )
            self.assertEqual(
                report["papers"][0]["jobs"][-1]["metrics"]["patch_bytes"], 13
            )
            (service.jobs.path(second["job_id"]) / "output/adapter.patch").write_text(
                "tampered"
            )
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                service.get_evidence(second["job_id"])
            # Exercise the scheduled path with a separate versioned paper.
            from test_papers import deliver, paper

            receipt = deliver(service, {"memory": [paper()]})
            cid = receipt["routes"]["small random reads"][0]["candidate_id"]
            args = (receipt["routing_id"], cid, "review-v1", "assessor", "implementer")
            step = service.advance_paper(*args)
            finished(service, service.get_job(step["assessment_job_id"]))
            step = service.advance_paper(*args)
            finished(service, service.get_job(step["implementation_job_id"]))
            done = service.advance_paper(*args)
            self.assertEqual(
                done["qualification"], "REQUIRES_INDEPENDENT_QUALIFICATION"
            )
            self.assertEqual(service.advance_paper(*args), done)
            report = service.paper_work_report(receipt["routing_id"])
            self.assertEqual(
                report["attempts_by_stage"], {"assessment": 1, "implementation": 1}
            )
            self.assertEqual(
                report["papers"][0]["jobs"][-1]["metrics"]["patch_bytes"], 13
            )

    def test_typed_output_options(self):
        self.assertEqual(
            substitute_options(
                {"pass_index": "{param.pass_index}", "layout": "{param.layout}"},
                {"param.pass_index": 0, "param.layout": "bfs"},
            ),
            {"pass_index": 0, "layout": "bfs"},
        )
        with self.assertRaises(ValueError):
            substitute_options("{unknown}", {})
