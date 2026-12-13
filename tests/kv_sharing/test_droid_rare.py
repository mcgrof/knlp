# SPDX-License-Identifier: GPL-2.0
"""Adapter contracts. No models, network, or GPU execution."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.droidspeak import run_baseline
from research.kv_sharing.adapters import droidspeak, rarecache


class DroidSpeakTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.params = {
            "dataset": str(self.work / "qa.jsonl"),
            "sender_revision": "1" * 40,
            "receiver_revision": "2" * 40,
            "eval_samples": 2,
        }

    def test_validation(self):
        droidspeak.validate("droidspeak", self.params)
        for bad in (
            {"device": "cpu"},
            {"sender_revision": "main"},
            {"sender_adapter": "example/tuned"},
            {"profile_samples": True},
            {"dataset": "relative/path"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                droidspeak.validate("droidspeak", {**self.params, **bad})
        self.assertEqual(run_baseline.resolve_revision("unused", "1" * 40), "1" * 40)

    def test_pairing_and_cli(self):
        arms = (
            "receiver_full_prefill",
            "droidspeak_selected",
            "direct_full_reuse",
            "sender_full_prefill",
        )
        records = [
            {
                "phase": "held_out",
                "strategy": k,
                "sample_id": i,
                "f1": float(i == j),
                "ttft_s": 1 + j,
            }
            for j, k in enumerate(arms)
            for i in ([1, 0] if j % 2 else [0, 1])
        ]

        def pretend(argv):
            args = run_baseline.parse_args(argv)
            self.assertEqual(args.device, "cuda")
            self.assertEqual(args.eval_samples, 2)
            self.assertEqual(args.sender_revision, self.params["sender_revision"])
            args.output.mkdir()
            (args.output / "full_recompute_audit.json").write_text(
                json.dumps({"max_key_abs_error": 0, "max_value_abs_error": 0})
            )
            (args.output / "summary.json").write_text(
                json.dumps(
                    {
                        "selected_interval": {"start": 0, "end": 2},
                        "held_out_selected_meets_quality_budget": True,
                    }
                )
            )
            (args.output / "eval_samples.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in records)
            )

        with patch.object(run_baseline, "main", pretend), patch.object(
            droidspeak, "sha256", return_value=droidspeak._HOTPOTQA
        ):
            result = droidspeak.run("droidspeak", self.params, self.work)
        f1, time = result["rows"]
        self.assertEqual(f1["pairs"], [[1, 0], [0, 1]])
        self.assertEqual(time["pairs"], [[1, 2], [1, 2]])
        self.assertFalse(time["higher_is_better"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            droidspeak._results(self.work / "droidspeak", 3)
        with (self.work / "droidspeak" / "eval_samples.jsonl").open("a") as f:
            f.write(json.dumps(records[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            droidspeak._results(self.work / "droidspeak", 2)


class RaReCacheTest(unittest.TestCase):
    def test_no_unpinned_source(self):
        params = dict.fromkeys(
            ("checkout", "campaign", "reference", "mapper"), "/abs/path"
        )
        rarecache.validate("rarecache", params)
        with self.assertRaises(ValueError):
            rarecache.validate("rarecache", {**params, "command": "other"})
        with patch.object(
            rarecache.subprocess, "check_output", return_value="wrong-sha"
        ):
            with self.assertRaisesRegex(ValueError, "clean, pinned"):
                rarecache.run("rarecache", params, Path("/unused"))

    def test_v2_scores_and_exposed_cohort(self):
        n = rarecache._ITEMS
        arms = {
            "native": [1] * n,
            "rank50": [0] * n,
            "rank30": [0] * n,
            "uniform50": [0] * n,
        }
        summary = {
            "schema": "rarecache_fixed50_summary_v1",
            "primary_scorer": "explicit_final_v2",
            "items": n,
            "comparisons": {},
            "gates": {"rank50_three_point_quality_margin": False},
            "by_arm": {k: {"correct": {"v2": sum(v)}} for k, v in arms.items()},
        }
        vectors = {
            "schema": "rarecache_fixed50_score_vectors_v1",
            "items": n,
            "vectors": {"v2": arms},
        }
        result = rarecache._results(summary, vectors)
        self.assertIn("exposed", result["diagnostics"]["scope"])
        self.assertEqual(result["rows"][0]["pairs"], [[1, 0]] * n)
        arms["rank50"][0] = 1
        with self.assertRaisesRegex(ValueError, "disagrees"):
            rarecache._results(summary, vectors)
