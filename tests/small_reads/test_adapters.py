# SPDX-License-Identifier: MIT
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from helpers import nvme_events, write_jsonl
from research.small_reads.adapters import load_input, nvme_window
from research.small_reads.analysis import analyze
from research.small_reads.common import file_digest


class AdapterTests(unittest.TestCase):
    def test_device_completion_can_follow_phase_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nvme.jsonl"
            write_jsonl(path, nvme_events())
            result = nvme_window(path, 10, 100)
            self.assertEqual(result["bytes"], 4096)
            self.assertEqual(result["checks"]["unpaired_reads"], 0)

    def test_missing_completion_is_not_a_zero_device_read(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nvme.jsonl"
            rows = nvme_events()
            del rows[3]
            write_jsonl(path, rows)
            self.assertEqual(nvme_window(path, 10, 100)["checks"]["unpaired_reads"], 1)

    def test_device_loss_metadata_and_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nvme.jsonl"
            cases = [
                nvme_events()[:-1],
                nvme_events()[1:],
                nvme_events() + [nvme_events()[2]],
            ]
            reused = nvme_events()
            reused.insert(3, reused[2])
            cases.append(reused)
            for rows in cases:
                write_jsonl(path, rows)
                with self.assertRaises(ValueError):
                    nvme_window(path, 10, 100)

    def test_dgraph_namespace_requires_isolation_and_reconciliation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "trace.phase.txt").write_text(
                "PHASE_START access=neighbor layout=natural feat_bytes=64 mono_ns=10\nPHASE_END mono_ns=100 signal_bytes=64 store_bytes=4096 store_pages=1 read_ops=1\n"
            )
            write_jsonl(root / "trace.jsonl", nvme_events())
            entry = {
                "workflow_id": "dgraphfin",
                "format": "dgraphfin-trace-v1",
                "path": directory,
            }
            result = analyze(load_input(entry))
            self.assertIsNone(result["ratios"]["nvme_over_intent"])
            entry["options"] = {"namespace_exclusive": True}
            result = analyze(load_input(entry))
            self.assertEqual(result["ratios"]["nvme_over_intent"], 64)
            events = nvme_events(8192)
            write_jsonl(root / "trace.jsonl", events)
            self.assertIsNone(analyze(load_input(entry))["ratios"]["nvme_over_intent"])

    def test_kumo_raw_repeated_and_unique_intent_and_warm_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(
                root / "intent.jsonl",
                [
                    {"event": "meta", "version": 1, "clock": "CLOCK_MONOTONIC"},
                    {"event": "file", "file": 1, "size": 4096},
                    {
                        "event": "demand",
                        "file": 1,
                        "at_ns": 20,
                        "ranges": [[0, 64], [0, 64]],
                    },
                    {
                        "event": "read_batch",
                        "at_ns": 25,
                        "qd": 2,
                        "lane": 1,
                        "reads": [[1, 0, 4096], [1, 0, 4096]],
                    },
                    {"event": "end"},
                ],
            )
            (root / "live.json").write_text(
                json.dumps(
                    {
                        "dataset": "fixture",
                        "backend": "buffered",
                        "seeds_per_pass": 1,
                        "runtime": "fixture-revision",
                        "passes": [
                            {
                                "start_ns": 10,
                                "end_ns": 100,
                                "wall_s": 1,
                                "cpu_s": 0.5,
                                "feature_digest": "a" * 64,
                            }
                        ],
                    }
                )
            )
            (root / "fiemap.txt").write_text(
                "File size of /fixture/edges.bin is 4096\n 0: 0.. 7: 8.. 15: 8:\n"
            )
            (root / "partition-start-sectors").write_text("0\n")
            write_jsonl(root / "nvme.jsonl", nvme_events())
            entry = {
                "workflow_id": "kumo",
                "format": "kumo-directory-v1",
                "path": directory,
            }
            capture = load_input(entry)
            result = analyze(capture)
            self.assertEqual(result["ratios"]["nvme_over_intent"], 32)
            self.assertEqual(result["ratios"]["nvme_over_unique_intent"], 64)
            self.assertIsNone(capture["counts"]["file_completed_bytes"])
            write_jsonl(
                root / "nvme.jsonl",
                [nvme_events()[0], nvme_events()[1], nvme_events()[-1]],
            )
            self.assertEqual(
                analyze(load_input(entry))["ratios"]["nvme_over_intent"], 0
            )

    def test_registered_input_pin_and_workflow_identity(self):
        from helpers import capture

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"
            path.write_text(json.dumps(capture()))
            entry = {
                "workflow_id": "kumo",
                "format": "normalized-v1",
                "path": str(path),
                "sha256": {path.name: file_digest(path)},
            }
            load_input(entry)
            path.write_text(json.dumps({**capture(), "variant": "changed"}))
            with self.assertRaises(ValueError):
                load_input(entry)
            entry.pop("sha256")
            entry["workflow_id"] = "dgraphfin"
            with self.assertRaises(ValueError):
                load_input(entry)

    def test_marker_escape_and_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                load_input(
                    {
                        "workflow_id": "dgraphfin",
                        "format": "dgraphfin-trace-v1",
                        "path": directory,
                        "options": {"markers": "../outside"},
                    }
                )


if __name__ == "__main__":
    unittest.main()
