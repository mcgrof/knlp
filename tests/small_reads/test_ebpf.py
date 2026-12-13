# SPDX-License-Identifier: MIT
"""The monitor fixtures exercise parsing and rejection, never hardware claims."""

from copy import deepcopy
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from helpers import operator, write_jsonl, finished, profile
from research.small_reads.adapters import load_input
from research.small_reads.analysis import analyze
from research.small_reads.common import atomic_json, file_digest
from research.small_reads.ebpf import _application, main
from research.small_reads.feature_replay import replay
from research.small_reads.service import Service

DISK = "nvme0n1"
PIN = "e" * 64


def events(sizes):
    result = [
        dict(
            event_type="capture_meta",
            emitter="nvme_tp_monitor",
            disk_filter=True,
            lba_source="sysfs",
            lba_bytes=512,
            disk=DISK,
            schema_version=1,
        ),
        dict(event_type="clock_anchor", monotonic_ns=1, realtime_ns=2),
    ]
    commands = (
        [(10, 4096)]
        + [(40 + i * 10, size) for i, size in enumerate(sizes)]
        + [(90, 4096)]
    )
    for kseq, (ts, size) in enumerate(commands):
        match = dict(hwq=1, cid=1, nsid=1, kseq=kseq, disk=DISK)
        result.append(
            dict(
                event_type="nvme_cmd",
                ts=ts,
                nvme_opcode=2,
                op_name="read",
                geom="range",
                bytes=size,
                nlb=size // 512,
                data_len=size,
                **match,
            )
        )
        result.append(
            dict(
                event_type="nvme_cmp", ts=ts + 2, retries=0, lat_ns=2, status=0, **match
            )
        )
    result.append(
        dict(
            event_type="drops", dropped=0, inflight_fail=0, commands_seen=len(commands)
        )
    )
    return result


class EbpfTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.entry = dict(
            id="test",
            format="ebpf-window-v1",
            workflow_id="dgraphfin",
            path=root.name,
            options=dict(
                monitor_sha256=PIN,
                disk=DISK,
                namespace_exclusive=True,
                controls=dict(cache_state="warm"),
            ),
        )
        self.meta = dict(
            schema_version=1,
            monitor_sha256=PIN,
            calibration=False,
            disk=DISK,
            lba_bytes=512,
            nsid=1,
            store_bytes=16384,
            before=[5, 15],
            after=[85, 95],
        )
        self.app = [
            dict(
                event="start",
                clock="CLOCK_MONOTONIC",
                workflow_id="dgraphfin",
                variant="fixture",
                intent_definition="Measured record requests",
                at_ns=20,
                synthetic=True,
            ),
            dict(event="intent", offset=0, size=64),
            dict(event="intent", offset=64, size=4096),
            dict(event="intent", offset=8192, size=128),
            dict(event="read", submitted=512, completed=512),
            dict(event="read", submitted=4096, completed=4096),
            dict(
                event="end",
                intent_requests=3,
                file_requests=2,
                output_digest="a" * 64,
                at_ns=80,
            ),
        ]
        atomic_json(self.root / "run.json", self.meta)
        write_jsonl(self.root / "reads.jsonl", self.app)
        write_jsonl(self.root / "nvme.jsonl", events([512, 4096]))

    def test_import_separates_subpage_counts_and_excludes_controls(self):
        service = Service(self.root / "state", operator(self.root, [], [self.entry]))
        result = service.import_capture("test")
        value = result["analysis"]
        self.assertEqual(value["evidence_kind"], "synthetic_workload")
        self.assertEqual(value["counts"]["intent_bytes"], 4288)
        self.assertEqual(value["counts"]["nvme_read_bytes"], 4608)
        self.assertEqual(
            value["features"],
            dict(
                intent_requests=3,
                intent_under_4096=2,
                intent_noncontiguous=1,
                submission_under_4096=1,
                nvme_under_4096=1,
            ),
        )
        self.assertEqual(
            len(service.get_evidence(result["capture_id"])["provenance"]["sources"]), 3
        )

    def test_supervised_trace_replay_links_job_and_checks_retained_raw_data(self):
        from test_papers import deliver, paper

        runner = profile(
            "trace",
            [
                sys.executable,
                "-c",
                "import os,sys,shutil; [shutil.copy(p,os.environ['SMALL_READS_OUTPUT']) for p in sys.argv[1:]]",
                *(
                    str(self.root / p)
                    for p in ("run.json", "reads.jsonl", "nvme.jsonl")
                ),
            ],
        )
        runner.update(
            workflow_ids=["dgraphfin"],
            output={
                "format": "ebpf-window-v1",
                "path": "{output}",
                "options": self.entry["options"],
            },
        )
        svc = Service(self.root / "state", operator(self.root, [runner]))
        route = deliver(svc, {"monitor": [paper()]})
        cid = route["routes"]["small random reads"][0]["candidate_id"]
        job = finished(
            svc, svc.start_experiment("dgraphfin", "trace", candidate_id=cid)
        )
        self.assertEqual(job["state"], "COMPLETED", job)
        row = svc.paper_work_report(route["routing_id"])["papers"][0]["jobs"][0]
        self.assertEqual(row["measurement"]["features"]["intent_under_4096"], 2)
        self.assertEqual(row["measurement"]["evidence_kind"], "synthetic_workload")
        (svc.jobs.path(job["job_id"]) / "output" / "nvme.jsonl").write_text("broken")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            svc.paper_work_report(route["routing_id"])

    def test_warm_zero_needs_both_controls_and_namespace_isolation(self):
        write_jsonl(self.root / "nvme.jsonl", events([]))
        self.assertEqual(
            analyze(load_input(self.entry))["ratios"]["nvme_over_intent"], 0
        )
        for option in (
            {"namespace_exclusive": False},
            {"controls": {"cache_state": "direct"}},
            {"controls": {}},
        ):
            entry = deepcopy(self.entry)
            entry["options"].update(option)
            result = analyze(load_input(entry))
            self.assertIsNone(result["counts"]["nvme_read_bytes"])
            self.assertIsNone(result["ratios"]["nvme_over_intent"])
            self.assertNotIn("nvme_under_4096", result["features"])

    def test_dropped_inflight_or_wrong_device_and_bad_controls(self):
        for index, update in [
            (0, dict(lba_source="argument")),
            (0, dict(lba_bytes=4096)),
            (1, dict(monotonic_ns=21)),
            (2, dict(ts=2)),
            (2, dict(disk="nvme1n1")),
            (4, dict(nlb=100)),
            (4, dict(kseq=0)),
            (5, dict(kseq=0)),
            (5, dict(retries=1)),
            (5, dict(status=1)),
            (5, dict(lat_ns=9)),
            (-1, dict(dropped=1)),
            (-1, dict(inflight_fail=1)),
            (-1, dict(commands_seen=4)),
        ]:
            rows = events([4096])
            rows[index].update(update)
            write_jsonl(self.root / "nvme.jsonl", rows)
            with self.subTest(update=update), self.assertRaises(ValueError):
                load_input(self.entry)
        for rows in (
            events([])[:-1],
            events([]) + events([]),
            events([])[:2] + events([])[4:],
        ):
            write_jsonl(self.root / "nvme.jsonl", rows)
            with self.assertRaises(ValueError):
                load_input(self.entry)

    def test_reader_rejects_incomplete_or_overridden_evidence(self):
        for change in (
            dict(monitor_sha256="a" * 64),
            dict(disk="nvme2n1"),
            dict(features=dict(nvme_under_4096=20)),
        ):
            entry = deepcopy(self.entry)
            entry["options"].update(change)
            with self.assertRaises(ValueError):
                load_input(entry)
        for index, update in [
            (0, dict(clock="wall")),
            (1, dict(size=0)),
            (2, dict(offset=16384)),
            (4, dict(completed=64)),
            (-1, dict(intent_requests=2)),
            (-1, dict(at_ns=120)),
        ]:
            app = deepcopy(self.app)
            app[index].update(update)
            write_jsonl(self.root / "reads.jsonl", app)
            with self.assertRaises(ValueError):
                load_input(self.entry)
        write_jsonl(self.root / "reads.jsonl", self.app[:-1])
        with self.assertRaises(ValueError):
            load_input(self.entry)

    def test_calibration_is_synthetic_and_checks_page_reads(self):
        self.meta["calibration"] = True
        atomic_json(self.root / "run.json", self.meta)
        self.entry["workflow_id"] = "synthetic"
        self.entry["options"]["controls"] = {"cache_state": "direct"}
        self.app[0]["workflow_id"] = "synthetic"
        self.app[2]["size"] = 64
        self.app[4].update(submitted=4096, completed=4096)
        self.app[-1]["intent_requests"] = 2
        del self.app[3]
        write_jsonl(self.root / "reads.jsonl", self.app)
        with self.assertRaises(ValueError):
            load_input(self.entry)
        write_jsonl(self.root / "nvme.jsonl", events([4096, 4096]))
        result = analyze(load_input(self.entry))
        self.assertEqual(result["evidence_kind"], "synthetic_workload")
        self.assertEqual(result["ratios"]["nvme_over_intent"], 64)
        self.entry["sha256"] = {
            name: file_digest(self.root / name)
            for name in ("run.json", "reads.jsonl", "nvme.jsonl")
        }
        load_input(self.entry)
        write_jsonl(self.root / "nvme.jsonl", events([]))
        with self.assertRaisesRegex(ValueError, "digest changed"):
            load_input(self.entry)

    def test_operator_starts_and_stops_only_the_installed_monitor(self):
        # Fake the monitor, sysfs lookup and direct controls. Exercise the
        # actual subprocess interface and a regular buffered file read.
        monitor = self.root / "monitor"
        after = 10**18
        fixture = events([])
        fixture[-3]["ts"] = after + 2
        fixture[-2]["ts"] = after + 4
        monitor.write_text(
            f"#!{sys.executable}\n"
            "import json, signal, sys\n"
            "assert sys.argv[1:] == ['--disk', 'nvme0n1']\n"
            f"rows = {fixture!r}\n"
            "def finish(*args):\n"
            "    for row in rows[2:]: print(json.dumps(row))\n"
            "    sys.exit(0)\n"
            "signal.signal(signal.SIGTERM, finish)\n"
            "for row in rows[:2]: print(json.dumps(row), flush=True)\n"
            "signal.pause()\n"
        )
        monitor.chmod(0o700)
        sha = file_digest(monitor)
        store = self.root / "store"
        store.write_bytes(bytes(16384))
        output = self.root / "window"
        manifest = self.root / "payload.json"
        atomic_json(
            manifest,
            dict(
                batches=[[1]],
                nodes=240,
                synthetic=True,
                output_sha256=hashlib.sha256(bytes(68)).hexdigest(),
            ),
        )
        argv = [
            "ebpf",
            "--monitor",
            str(monitor),
            "--sha256",
            sha,
            "--disk",
            DISK,
            "--store",
            str(store),
            "--output",
            str(output),
            "--",
            sys.executable,
            "-m",
            "research.small_reads.feature_replay",
            "--manifest",
            str(manifest),
            "--policy",
            "baseline",
        ]
        with (
            patch.dict(os.environ),
            patch.object(sys, "argv", argv),
            patch("research.small_reads.ebpf.os.geteuid", return_value=1000),
            patch("research.small_reads.ebpf._geometry", return_value=self.meta),
            patch(
                "research.small_reads.ebpf._probe",
                side_effect=[[5, 15], [after, after + 10]],
            ),
        ):
            main()
        # The process fixture supplies simulated controls, no NVMe data.
        self.assertTrue((output / "run.json").exists())
        self.assertIn('"event_type": "drops"', (output / "nvme.jsonl").read_text())
        self.entry["path"] = str(output)
        self.entry["options"]["monitor_sha256"] = sha
        capture = load_input(self.entry)
        self.assertEqual(capture["evidence_kind"], "synthetic_workload")
        self.assertEqual(capture["counts"]["intent_bytes"], 68)
        self.assertEqual(capture["counts"]["file_completed_bytes"], 4096)

    def test_buffered_feature_replay_preserves_cross_page_rows_and_repeats(self):
        store = self.root / "store"
        store.write_bytes(bytes(range(256)) * 64)
        batches = [[60, 60, 0, 150], [65, 0]]
        payload = store.read_bytes()
        expected = hashlib.sha256(
            b"".join(payload[i * 68 : i * 68 + 68] for batch in batches for i in batch)
        ).hexdigest()
        manifest = dict(
            batches=batches, nodes=240, output_sha256=expected, synthetic=True
        )
        results = []
        for policy in ("baseline", "batch_reuse"):
            root = self.root / policy
            root.mkdir()
            with patch.dict(os.environ, SMALL_READS_OUTPUT=str(root)):
                replay(store, manifest, policy, False)
            capture, _, _ = _application(root / "reads.jsonl", self.meta)
            self.assertEqual(capture["checks"]["output_digest"], expected)
            self.assertEqual(capture["features"]["intent_under_4096"], 6)
            self.assertEqual(capture["counts"]["intent_bytes"], 408)
            results.append(capture["counts"]["file_completed_bytes"])
        self.assertEqual(results, [8 * 4096, 5 * 4096])


if __name__ == "__main__":
    unittest.main()
