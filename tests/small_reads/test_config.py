# SPDX-License-Identifier: MIT
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from research.small_reads.common import ROOT
from research.small_reads.service import Service


class ConfigTests(unittest.TestCase):
    def test_kumo_parameters_resolve_and_reach_make(self):
        with tempfile.TemporaryDirectory() as directory:
            service = Service(directory)
            result = service.resolve_config("kumo", {"seeds": 128, "queue_depth": 8})
            text = service.get_evidence(result["configuration_id"])[
                "configuration_text"
            ]
            self.assertIn("CONFIG_KNLP_DISKGRAPH_SEEDS=128", text)
            self.assertIn("CONFIG_KNLP_DISKGRAPH_QD=8", text)
            config = Path(directory) / "resolved.config"
            config.write_text(text)
            command = subprocess.check_output(
                ["make", "-n", f"CONFIG_FILE={config}", "diskgraph-run"],
                cwd=ROOT,
                text=True,
            )
            self.assertIn('--seeds "128"', command)
            self.assertIn('--qd "8"', command)

    def test_dgraphfin_smoke_seconds_are_independent_of_training_range(self):
        with tempfile.TemporaryDirectory() as directory:
            service = Service(directory)
            result = service.resolve_config("dgraphfin")
            self.assertEqual(result["runner_parameters"]["seconds"], 12)
            self.assertEqual(
                result["mapped_values"]["GNN_FRAUD_SSD_LAYOUTS"], "natural"
            )
            self.assertNotIn("GNN_FRAUD_TIME_LIMIT", result["mapped_values"])

    def test_invalid_enum_range_bool_and_unknown_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            service = Service(directory)
            for parameters in (
                {"seeds": 0},
                {"seeds": True},
                {"dataset": "invented"},
                {"shell": "anything"},
                {"queue_depth": 999},
            ):
                with self.assertRaises(ValueError):
                    service.resolve_config("kumo", parameters)

    def test_config_does_not_change_cwd_or_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            service = Service(directory)
            cwd, tree = Path.cwd(), os.environ.get("srctree")
            result = service.get_config_contract("dgraphfin")
            self.assertEqual(result["missing_symbols"], [])
            self.assertEqual(Path.cwd(), cwd)
            self.assertEqual(os.environ.get("srctree"), tree)

    def test_candidate_workflows_do_not_claim_runner_qualification(self):
        with tempfile.TemporaryDirectory() as directory:
            service = Service(directory)
            for name in ("muvera", "memorilla"):
                self.assertEqual(
                    service.describe_workflow(name)["readiness"], "candidate"
                )
                with self.assertRaises(ValueError):
                    service.start_experiment(name, "uninstalled")


if __name__ == "__main__":
    unittest.main()
