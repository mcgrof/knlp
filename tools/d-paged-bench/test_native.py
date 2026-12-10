"""Correctness and accounting checks for the CPU/POSIX replay."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory(prefix="d-paged-native-test-")
        cls.binary = Path(cls.build.name) / "native"
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-O2",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(Path(__file__).with_name("native.cpp")),
                "-o",
                str(cls.binary),
            ],
            check=True,
        )

        # The io_uring build needs liburing; its tests skip without it.
        cls.uring_binary = Path(cls.build.name) / "native-uring"
        built = subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-O2",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DDPB_URING",
                str(Path(__file__).with_name("native.cpp")),
                "-o",
                str(cls.uring_binary),
                "-luring",
            ],
            capture_output=True,
        )
        if built.returncode != 0:
            cls.uring_binary = None

    @classmethod
    def tearDownClass(cls):
        cls.build.cleanup()

    def run_cell(self, *args, binary=None, directory=None):
        with tempfile.TemporaryDirectory(
            prefix="d-paged-data-test-", dir=directory
        ) as directory:
            result = subprocess.run(
                [
                    str(binary or self.binary),
                    "--bytes",
                    "1048576",
                    "--iterations",
                    "2",
                    "--directory",
                    directory,
                    *map(str, args),
                ],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
            data = json.loads(result.stdout)
            self.assertFalse(data["gpu_measured"])
            self.assertEqual(data["correctness"], "all_selected_bytes_verified")
            checksums = {
                sample["checksum"]
                for row in data["results"]
                for sample in row["samples"]
            }
            if data["read_protocol"] != "fresh_blocks":
                self.assertEqual(len(checksums), 1)
            self.assertEqual(len(data["results"]), 3)
            return data

    def test_dense_file_reads_identical_bytes(self):
        data = self.run_cell()
        self.assertEqual(data["cache_mode"], "buffered_warm")
        self.assertEqual(data["selected_fragments"], 256)
        for row in data["results"]:
            self.assertEqual(row["source_bytes"], data["useful_bytes"])
            self.assertEqual(row["read_amplification"], 1)
            for sample in row["samples"]:
                self.assertEqual(sample["read_bytes"], 1048576)
                self.assertEqual(sample["syscalls"], 1)
        self.assertEqual(data["results"][0]["samples"][0]["descriptors"], 256)
        self.assertEqual(data["results"][1]["samples"][0]["memcpy_calls"], 256)

    def test_sparse_read_amplification_depends_on_locality(self):
        random = self.run_cell("--active-fraction", "0.0625", "--selection", "random")
        clustered = self.run_cell(
            "--active-fraction", "0.0625", "--selection", "clustered"
        )
        for data in [random, clustered]:
            self.assertEqual(data["selected_fragments"], 16)
            for row in data["results"][:2]:
                self.assertEqual(row["source_bytes"], 65536)
                self.assertEqual(row["read_amplification"], 1)
            for row in data["results"]:
                for sample in row["samples"]:
                    self.assertEqual(sample["read_bytes"], row["source_bytes"])
        self.assertGreater(
            random["results"][2]["source_bytes"],
            clustered["results"][2]["source_bytes"],
        )

    def test_final_block_is_clipped_at_file_end(self):
        data = self.run_cell("--bytes", 20480, "--active-fraction", "0.2")
        self.assertEqual(data["useful_bytes"], 4096)
        coarse = data["results"][2]
        self.assertEqual(coarse["source_bytes"], 20480)
        self.assertEqual(coarse["read_amplification"], 5)
        self.assertEqual(coarse["samples"][0]["read_bytes"], 20480)

    def test_memory_mode_has_no_file_calls(self):
        data = self.run_cell("--memory", "--active-fraction", "0.25")
        self.assertEqual(data["measurement_kind"], "cpu_memory_replay")
        for row in data["results"]:
            for sample in row["samples"]:
                self.assertEqual(sample["syscalls"], 0)
                self.assertEqual(sample["read_bytes"], 0)
        staged = data["results"][1]["samples"][0]
        self.assertEqual(staged["memcpy_bytes"], 2 * data["useful_bytes"])

    def test_empty_selection_is_valid(self):
        data = self.run_cell("--active-fraction", 0)
        self.assertEqual(data["useful_bytes"], 0)
        for row in data["results"]:
            self.assertIsNone(row["read_amplification"])
            self.assertEqual(row["source_bytes"], 0)
            self.assertTrue(all(s["syscalls"] == 0 for s in row["samples"]))

    def test_each_sample_records_its_position_and_predecessor(self):
        names = ["descriptor_batch", "staged_scatter", "block_contiguous"]
        rotate = self.run_cell("--order", "rotate", "--iterations", 3)
        self.assertEqual(rotate["order"], "rotate")
        rows = {row["path"]: row["samples"] for row in rotate["results"]}
        self.assertEqual([s["position"] for s in rows[names[0]]], [0, 2, 1])
        self.assertEqual([s["position"] for s in rows[names[1]]], [1, 0, 2])
        self.assertEqual(
            [s["after"] for s in rows[names[0]]], [names[2], names[2], names[2]]
        )
        with tempfile.TemporaryDirectory(prefix="d-paged-stat-test-") as stats:
            stat = Path(stats) / "stat"
            stat.write_text("       7        0     4096        1\n")
            counted = self.run_cell("--blockdev-stat", stat)
            self.assertEqual(counted["results"][0]["samples"][0]["device_reads"], 0)
            self.assertEqual(counted["results"][0]["samples"][0]["device_bytes"], 0)
        random = self.run_cell("--iterations", 6, "--seed", 3, "--idle-ms", 1)
        self.assertNotIn("device_reads", random["results"][0]["samples"][0])
        self.assertEqual(random["order"], "random")
        self.assertEqual(random["config"]["idle_ms"], 1)
        self.assertEqual(random["read_protocol"], "reused_blocks")
        for repetition in range(6):
            positions = sorted(
                row["samples"][repetition]["position"] for row in random["results"]
            )
            self.assertEqual(positions, [0, 1, 2])
        again = self.run_cell("--iterations", 6, "--seed", 3)
        for first, second in zip(random["results"], again["results"]):
            self.assertEqual(
                [s["position"] for s in first["samples"]],
                [s["position"] for s in second["samples"]],
            )

    def test_reads_in_flight_keep_bytes_and_counts(self):
        if self.uring_binary is None:
            self.skipTest("no liburing")
        data = self.run_cell(
            "--io", "uring", "--queue-depth", 4, binary=self.uring_binary
        )
        self.assertEqual(data["io"], "uring")
        self.assertEqual(data["queue_depth"], 4)
        for row in data["results"]:
            for sample in row["samples"]:
                self.assertEqual(sample["read_bytes"], 1048576)
                self.assertEqual(sample["submissions"], 1)
        self.assertEqual(data["results"][0]["samples"][0]["descriptors"], 256)
        self.assertEqual(data["results"][1]["samples"][0]["memcpy_calls"], 256)
        self.assertEqual(data["results"][1]["staging_bytes"], 1048576)
        sparse = self.run_cell(
            "--io",
            "uring",
            "--queue-depth",
            8,
            "--active-fraction",
            "0.25",
            binary=self.uring_binary,
        )
        fine, staged, coarse = (row["samples"][0] for row in sparse["results"])
        self.assertEqual(fine["read_bytes"], 262144)
        self.assertEqual(fine["submissions"], staged["submissions"])
        self.assertGreater(coarse["read_bytes"], fine["read_bytes"])
        # Without a vectored read every piece of the destination is one read.
        single = self.run_cell(
            "--io",
            "uring",
            "--queue-depth",
            8,
            "--descriptor-reads",
            "single",
            binary=self.uring_binary,
        )
        fine, staged, coarse = (row["samples"][0] for row in single["results"])
        self.assertEqual(staged["submissions"], 1)
        self.assertGreater(fine["submissions"], 200)
        self.assertEqual(fine["submissions"], fine["descriptors"])
        self.assertEqual(fine["read_bytes"], 1048576)

    def test_direct_reads_use_fresh_blocks(self):
        # Direct I/O needs a storage-backed directory; name one to run this.
        directory = os.environ.get("DPAGED_TEST_DIR")
        if not directory:
            self.skipTest("set DPAGED_TEST_DIR to a storage-backed directory")
        data = self.run_cell(
            "--direct",
            "--active-fraction",
            "0.0625",
            "--iterations",
            4,
            "--spoil-bytes",
            1048576,
            directory=directory,
        )
        self.assertEqual(data["read_protocol"], "fresh_blocks")
        self.assertEqual(data["config"]["file_regions"], 3)
        self.assertEqual(data["config"]["spoil_bytes"], 1048576)
        self.assertEqual(len(data["repeat_control"]["repeated_wall_ms"]), 3)
        by_repetition = [
            {row["samples"][i]["checksum"] for row in data["results"]} for i in range(4)
        ]
        # One selection per repetition, the same for the three paths.
        self.assertTrue(all(len(values) == 1 for values in by_repetition))
        self.assertGreater(len(set.union(*by_repetition)), 1)
        reused = self.run_cell(
            "--direct",
            "--reuse-blocks",
            "--active-fraction",
            "0.0625",
            directory=directory,
        )
        self.assertEqual(reused["read_protocol"], "reused_blocks")
        self.assertEqual(reused["config"]["file_regions"], 1)
        self.assertNotIn("repeat_control", reused)

    def test_paced_stream_reports_offered_and_achieved_rates(self):
        with tempfile.TemporaryDirectory(prefix="d-paged-data-test-") as directory:
            result = subprocess.run(
                [
                    str(self.binary),
                    "--bytes",
                    "1048576",
                    "--active-fraction",
                    "0.25",
                    "--directory",
                    directory,
                    "--pace-gib-s",
                    "0.0625",
                    "--pace-seconds",
                    "1",
                    "--pace-path",
                    "block",
                    "--pace-regions",
                    "4",
                ],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
        data = json.loads(result.stdout)
        self.assertEqual(data["measurement_kind"], "paced_replay")
        self.assertEqual(data["path"], "block_contiguous")
        self.assertEqual(data["correctness"], "first_and_last_restore_verified")
        self.assertEqual(data["useful_bytes_per_restore"], 262144)
        paced = data["paced"]
        # 0.0625 GiB/s of 256 KiB restores: one every 3.90625 ms for 1 s.
        self.assertEqual(paced["restores_due"], 256)
        self.assertEqual(paced["restores_served"], 256)
        self.assertEqual(len(data["restores"]), 256)
        self.assertLessEqual(paced["achieved_gib_s"], 0.0625)
        self.assertGreater(paced["achieved_gib_s"], 0.05)
        self.assertGreaterEqual(paced["time_from_due_ms"]["p50"], 0)

    def test_source_file_is_created_once_and_then_only_read(self):
        with tempfile.TemporaryDirectory(prefix="d-paged-source-test-") as directory:
            source = Path(directory) / "source.bin"
            args = [
                str(self.binary),
                "--bytes",
                "1048576",
                "--iterations",
                "2",
                "--source-file",
                str(source),
            ]
            first = subprocess.run(args, text=True, capture_output=True, check=True)
            self.assertEqual(source.stat().st_size, 1048576)
            before = (source.read_bytes(), source.stat().st_mtime_ns)
            second = subprocess.run(args, text=True, capture_output=True, check=True)
            self.assertEqual(before, (source.read_bytes(), source.stat().st_mtime_ns))
            a, b = json.loads(first.stdout), json.loads(second.stdout)
            self.assertEqual(
                a["results"][0]["samples"][0]["checksum"],
                b["results"][0]["samples"][0]["checksum"],
            )
            # Another geometry does not fit the file, and a wrong byte is found.
            other = subprocess.run(
                args[:2] + ["2097152"] + args[3:], text=True, capture_output=True
            )
            self.assertNotEqual(other.returncode, 0)
            self.assertIn("exists and is not a regular file", other.stderr)
            data = bytearray(source.read_bytes())
            data[4096] ^= 1
            source.write_bytes(data)
            wrong = subprocess.run(args, text=True, capture_output=True)
            self.assertNotEqual(wrong.returncode, 0)
            self.assertIn("byte validation failed", wrong.stderr)

    def test_invalid_options_fail_without_fallback(self):
        for args in [
            ["--source-file", "/nonexistent-directory/x", "--bytes", "4096"],
            ["--source-file", "x", "--memory"],
            ["--pace-gib-s", "1"],
            ["--pace-seconds", "2"],
            ["--pace-gib-s", "1", "--pace-seconds", "2", "--memory"],
            ["--pace-gib-s", "1", "--pace-seconds", "2", "--pace-path", "all"],
            ["--queue-depth", "4"],
            ["--io", "uring", "--memory"],
            ["--dest", "dmabuf-heap"],
            ["--dest", "dmabuf-heap", "--io", "uring"],
            ["--dest", "gpu-via-host"],
            ["--dest", "gpu"],
            ["--reuse-blocks"],
            ["--order", "sorted"],
            ["--descriptor-reads", "single"],
            ["--bytes", "0"],
            ["--active-fraction", "nan"],
            ["--active-fraction", "1.1"],
            ["--direct", "--memory"],
            ["--direct", "--fragment-bytes", "64"],
            ["--bytes", "2147483649"],
            ["--fragment-bytes", "4096", "--max-read-bytes", "1024"],
            # This build has no GPU memory provider.
            ["--gpu-keepalive-us", "200"],
        ]:
            with self.subTest(args=args):
                result = subprocess.run(
                    [str(self.binary), *args], text=True, capture_output=True
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")


class HostStagedGpuTests(unittest.TestCase):
    """The route through host staging, with a stand-in for GPU memory."""

    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory(prefix="d-paged-native-test-")
        here = Path(__file__).parent
        provider = here / "test_stand_in_gpu.h"
        cls.binaries = {}
        for name, extra in (("sync", []), ("uring", ["-DDPB_URING"])):
            binary = Path(cls.build.name) / f"native-{name}"
            built = subprocess.run(
                [
                    os.environ.get("CXX", "g++"),
                    "-O2",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f'-DDPB_GPU_PROVIDER="{provider}"',
                    "-pthread",
                    *extra,
                    str(here / "native.cpp"),
                    "-o",
                    str(binary),
                    *(["-luring"] if extra else []),
                ],
                capture_output=True,
                text=True,
            )
            if built.returncode == 0:
                cls.binaries[name] = binary
            elif name == "sync":
                raise RuntimeError(built.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.build.cleanup()

    def run_cell(self, binary, *args):
        with tempfile.TemporaryDirectory(prefix="d-paged-data-test-") as directory:
            result = subprocess.run(
                [
                    str(binary),
                    "--bytes",
                    "1048576",
                    "--iterations",
                    "2",
                    "--directory",
                    directory,
                    "--dest",
                    "gpu-via-host",
                    *map(str, args),
                ],
                text=True,
                capture_output=True,
                check=True,
            )
            return json.loads(result.stdout)

    def check_uploads(self, data, selected, order="after"):
        self.assertEqual(data["measurement_kind"], "gpu_host_staged_replay")
        self.assertTrue(data["gpu_measured"])
        self.assertEqual(data["gpu_provider"], "host_memory_stand_in")
        self.assertEqual(data["destination"], "gpu-via-host")
        self.assertEqual(data["correctness"], "all_selected_bytes_verified")
        self.assertEqual(data["upload_order"], order)
        # The first note names this route and its copy order, not the
        # CPU-only replay.
        phrase = {
            "after": "driver copies move them to GPU memory after the last read",
            "pipelined": "when its read completes",
        }[order]
        self.assertIn(phrase, data["notes"][0])
        for row in data["results"]:
            for sample in row["samples"]:
                # The wait for the driver is a part of the copy time.
                self.assertGreaterEqual(sample["upload_wait_ms"], 0)
                self.assertLessEqual(sample["upload_wait_ms"], sample["upload_ms"])
        descriptor, staged, block = data["results"]
        for row in (descriptor, staged):
            for sample in row["samples"]:
                # One driver copy for each fragment that the path read.
                self.assertEqual(sample["upload_calls"], selected)
                self.assertEqual(sample["upload_bytes"], selected * 4096)
        for sample in block["samples"]:
            # Whole blocks: every byte that was read goes to the GPU.
            self.assertEqual(sample["upload_bytes"], block["source_bytes"])
            self.assertLessEqual(sample["upload_calls"], selected)
            self.assertGreaterEqual(sample["upload_calls"], 1)
        checksums = {s["checksum"] for row in data["results"] for s in row["samples"]}
        self.assertEqual(len(checksums), 1)

    def test_every_path_uploads_the_bytes_it_read(self):
        data = self.run_cell(self.binaries["sync"])
        self.check_uploads(data, 256)
        # 16 blocks of 65536 bytes in one read: one copy for that read.
        self.assertEqual(data["results"][2]["samples"][0]["upload_calls"], 1)

    def test_a_sparse_selection_uploads_only_what_was_read(self):
        data = self.run_cell(
            self.binaries["sync"],
            "--active-fraction",
            "0.0625",
            "--selection",
            "random",
        )
        self.check_uploads(data, 16)
        self.assertGreater(data["results"][2]["source_bytes"], 65536)

    def test_reads_in_flight_end_before_the_uploads(self):
        if "uring" not in self.binaries:
            self.skipTest("no io_uring build")
        try:
            data = self.run_cell(
                self.binaries["uring"],
                "--io",
                "uring",
                "--queue-depth",
                "8",
                "--max-read-bytes",
                "65536",
            )
        except subprocess.CalledProcessError as error:
            if "io_uring" in error.stderr:
                self.skipTest("io_uring is not available here")
            raise
        self.check_uploads(data, 256)
        # 16 reads of one block each: one copy for each of them.
        self.assertEqual(data["results"][2]["samples"][0]["upload_calls"], 16)

    def test_pipelined_copies_move_the_same_bytes(self):
        data = self.run_cell(self.binaries["sync"], "--upload-order", "pipelined")
        self.check_uploads(data, 256, order="pipelined")
        self.assertEqual(data["results"][2]["samples"][0]["upload_calls"], 1)

    def test_pipelined_copies_follow_each_read_in_flight(self):
        if "uring" not in self.binaries:
            self.skipTest("no io_uring build")
        for extra in ([], ["--descriptor-reads", "single"]):
            with self.subTest(extra=extra):
                try:
                    data = self.run_cell(
                        self.binaries["uring"],
                        "--io",
                        "uring",
                        "--queue-depth",
                        "8",
                        "--max-read-bytes",
                        "65536",
                        "--active-fraction",
                        "0.25",
                        "--upload-order",
                        "pipelined",
                        *extra,
                    )
                except subprocess.CalledProcessError as error:
                    if "io_uring" in error.stderr:
                        self.skipTest("io_uring is not available here")
                    raise
                # One copy for each selected fragment, also when adjacent
                # slots share a read.
                self.check_uploads(data, 64, order="pipelined")

    def test_the_pipelined_order_needs_the_host_staged_route(self):
        with tempfile.TemporaryDirectory(prefix="d-paged-data-test-") as directory:
            result = subprocess.run(
                [
                    str(self.binaries["sync"]),
                    "--directory",
                    directory,
                    "--dest",
                    "host",
                    "--upload-order",
                    "pipelined",
                ],
                text=True,
                capture_output=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("gpu-via-host", result.stderr)

    def test_a_keepalive_thread_runs_beside_the_cell(self):
        data = self.run_cell(self.binaries["sync"], "--gpu-keepalive-us", "200")
        self.check_uploads(data, 256)
        alive = data["gpu_keepalive"]
        self.assertEqual(alive["period_us"], 200)
        # The first fill ends before the first run; more follow at the period.
        self.assertGreaterEqual(alive["fills"], 2)
        self.assertGreater(alive["longest_gap_ms"], 0)
        self.assertGreater(alive["seconds"], 0)
        self.assertTrue(any("keepalive" in note for note in data["notes"]))
        # A cell without the option reports no keepalive.
        self.assertNotIn("gpu_keepalive", self.run_cell(self.binaries["sync"]))

    def test_the_keepalive_period_has_limits(self):
        for args in (
            ["--gpu-keepalive-us", "10"],
            ["--gpu-keepalive-us", "2000000"],
            [
                "--gpu-keepalive-us",
                "200",
                "--pace-gib-s",
                "0.02",
                "--pace-seconds",
                "1",
            ],
        ):
            with self.subTest(args=args):
                with tempfile.TemporaryDirectory(
                    prefix="d-paged-data-test-"
                ) as directory:
                    result = subprocess.run(
                        [str(self.binaries["sync"]), "--directory", directory, *args],
                        text=True,
                        capture_output=True,
                    )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("keepalive", result.stderr)

    def test_a_paced_stream_reports_the_upload_time(self):
        data = self.run_cell(
            self.binaries["sync"],
            "--pace-gib-s",
            "0.02",
            "--pace-seconds",
            "1",
            "--pace-path",
            "block",
            "--pace-regions",
            "2",
        )
        self.assertEqual(data["measurement_kind"], "paced_replay")
        self.assertTrue(data["gpu_measured"])
        self.assertEqual(data["correctness"], "first_and_last_restore_verified")
        self.assertGreater(data["paced"]["restores_served"], 0)
        self.assertGreaterEqual(data["paced"]["upload_ms"]["p50"], 0)
        self.assertEqual(data["upload_order"], "after")
        self.assertLessEqual(
            data["paced"]["upload_wait_ms"]["max"], data["paced"]["upload_ms"]["max"]
        )


if __name__ == "__main__":
    unittest.main()
