# SPDX-License-Identifier: MIT
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import tempfile
import unittest

from helpers import capture, candidate
from research.small_reads.analysis import analyze, compare
from research.small_reads.common import atomic_json, loads
from research.small_reads.service import Service


class AnalysisTests(unittest.TestCase):
    def test_layers_and_warm_zero(self):
        value = capture()
        result = analyze(value)
        self.assertEqual(result["ratios"]["file_over_intent"], 128)
        self.assertEqual(result["ratios"]["nvme_over_intent"], 64)
        value["counts"]["nvme_read_bytes"] = 0
        self.assertEqual(analyze(value)["ratios"]["nvme_over_intent"], 0)
        value["counts"]["nvme_read_bytes"] = None
        self.assertIsNone(analyze(value)["ratios"]["nvme_over_intent"])

    def test_bad_device_evidence_is_withheld(self):
        for key, bad in [
            ("device_capture_complete", False),
            ("dropped_events", 1),
            ("read_errors", 1),
            ("unpaired_reads", 1),
            ("attribution_valid", False),
        ]:
            with self.subTest(key=key):
                value = capture()
                value["checks"][key] = bad
                self.assertIsNone(analyze(value)["ratios"]["nvme_over_intent"])
                self.assertEqual(analyze(value)["device_evidence"], "unavailable")

    def test_zero_or_incomplete_intent_is_not_divided(self):
        for changes in [
            ("counts", "intent_bytes", 0),
            ("checks", "intent_complete", False),
        ]:
            value = capture()
            value[changes[0]][changes[1]] = changes[2]
            if changes[1] == "intent_bytes":
                value["counts"]["unique_intent_bytes"] = 0
            self.assertIsNone(analyze(value)["ratios"]["file_over_intent"])

    def test_file_savings_are_not_device_savings(self):
        baseline = capture()
        variant = deepcopy(baseline)
        variant["counts"]["file_submitted_bytes"] = 4096
        result = compare(baseline, variant)
        self.assertEqual(result["decision"], "NO_PRIMARY_IMPROVEMENT")
        self.assertEqual(result["deltas"]["nvme_read_bytes"]["absolute"], 0)

    def test_comparison_controls_and_output_identity(self):
        for category, key, value in [
            ("controls", "memory_limit_bytes", 2 << 20),
            ("controls", "query_id", None),
            ("checks", "output_digest", "b" * 64),
            ("counts", "intent_bytes", 128),
        ]:
            left = capture()
            right = deepcopy(left)
            right[category][key] = value
            right["counts"]["nvme_read_bytes"] = 2048
            self.assertEqual(compare(left, right)["decision"], "INCONCLUSIVE")

    def test_benefit_with_cpu_regression_is_a_tradeoff(self):
        left = capture()
        right = deepcopy(left)
        right["counts"]["nvme_read_bytes"] = 2048
        self.assertEqual(
            compare(left, right)["decision"], "PROMISING_NEEDS_PAIRED_REPEATS"
        )
        right["timing"]["cpu_seconds"] = 1
        self.assertEqual(compare(left, right)["decision"], "TRADEOFF_REQUIRES_REVIEW")

    def test_estimate_cannot_win_a_device_comparison(self):
        left, right = capture(), capture()
        left["evidence_kind"] = right["evidence_kind"] = "modeled"
        right["counts"]["nvme_read_bytes"] = 1
        self.assertEqual(compare(left, right)["decision"], "INCONCLUSIVE")

    def test_json_and_count_types_are_strict(self):
        for value in ['{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}']:
            with self.assertRaises(ValueError):
                loads(value)
        value = capture()
        value["counts"]["intent_bytes"] = True
        with self.assertRaises(ValueError):
            analyze(value)

    def test_cpu_demo_preserves_records_and_withholds_nvme(self):
        with tempfile.TemporaryDirectory() as directory:
            service = Service(directory)
            a = service.run_cpu_demo({"policy": "baseline"})
            b = service.run_cpu_demo({"policy": "batch_reuse"})
            self.assertEqual(
                a["analysis"]["checks"]["output_digest"],
                b["analysis"]["checks"]["output_digest"],
            )
            self.assertLess(
                b["analysis"]["counts"]["file_submitted_bytes"],
                a["analysis"]["counts"]["file_submitted_bytes"],
            )
            self.assertIsNone(b["analysis"]["counts"]["nvme_read_bytes"])
            self.assertEqual(
                Service(directory).get_evidence(a["capture_id"])["variant"], "baseline"
            )

    def test_evidence_tampering_and_path_escape_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            service = Service(directory)
            record_id = service.store.capture(capture())
            changed = capture()
            changed["counts"]["nvme_read_bytes"] = 0
            atomic_json(service.store.root / "capture" / (record_id + ".json"), changed)
            with self.assertRaises(ValueError):
                service.get_evidence(record_id)
            with self.assertRaises(ValueError):
                service.get_evidence("../../private")

    def test_recipe_requires_evidence_not_name_matching(self):
        with tempfile.TemporaryDirectory() as directory:
            service = Service(directory)
            value = capture()
            value["features"] = {}
            record_id = service.store.capture(value)
            plans = service.recommend_recipes(record_id)["recommendations"]
            self.assertTrue(all(p["status"] == "NEEDS_EVIDENCE" for p in plans))

    def test_two_queues_and_concurrent_deduplication(self):
        with tempfile.TemporaryDirectory() as directory:
            service = Service(directory)
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(
                    pool.map(lambda _: service.enqueue_candidate(candidate()), range(8))
                )
            self.assertEqual(len({r["candidate_id"] for r in results}), 1)
            service.enqueue_candidate(candidate("ecosystem"))
            self.assertEqual(len(service.list_candidates("papers")["candidates"]), 1)
            self.assertEqual(len(service.list_candidates("ecosystem")["candidates"]), 1)
            with self.assertRaises(ValueError):
                service.start_candidate_assessment(
                    results[0]["candidate_id"], "uninstalled"
                )


if __name__ == "__main__":
    unittest.main()
