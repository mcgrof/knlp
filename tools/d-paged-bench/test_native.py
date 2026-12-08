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

    @classmethod
    def tearDownClass(cls):
        cls.build.cleanup()

    def run_cell(self, *args):
        with tempfile.TemporaryDirectory(prefix="d-paged-data-test-") as directory:
            result = subprocess.run(
                [
                    str(self.binary),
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

    def test_invalid_options_fail_without_fallback(self):
        for args in [
            ["--bytes", "0"],
            ["--active-fraction", "nan"],
            ["--active-fraction", "1.1"],
            ["--direct", "--memory"],
            ["--direct", "--fragment-bytes", "64"],
            ["--bytes", "2147483649"],
            ["--fragment-bytes", "4096", "--max-read-bytes", "1024"],
        ]:
            with self.subTest(args=args):
                result = subprocess.run(
                    [str(self.binary), *args], text=True, capture_output=True
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
