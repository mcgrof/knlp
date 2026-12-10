# SPDX-License-Identifier: MIT
"""Checks of the overlap client, table and curve against a stand-in server.

No model, GPU or drive is used. The stand-in server either keeps its
background tokens at their pace during a restore or holds them, so the
checks know which answer the table must give.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import overlap_side_native  # noqa: E402
import overlap_tab  # noqa: E402
from overlap_client import mark_inside, merge_intervals  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MarkTests(unittest.TestCase):
    def test_intervals_merge_and_marks_follow_them(self):
        merged = merge_intervals([(10, 20), (15, 30), (40, 50)])
        self.assertEqual(merged, [[10, 30], [40, 50]])
        self.assertEqual(
            mark_inside([5, 10, 25, 30, 35, 45, 51], merged), [0, 1, 1, 1, 0, 1, 0]
        )
        self.assertEqual(mark_inside([1, 2], []), [0, 0])


class TabTests(unittest.TestCase):
    def test_request_cut_off_by_the_window_end_is_not_a_miss(self):
        second = 10**9
        win = {
            "t_window": 10 * second,
            "t_window_end": 30 * second,
            "ttft_target_s": 1.0,
            "itl_target_s": 0.1,
        }
        # 100 tokens, 10 ms apart, all inside the window.
        full = {
            "t_send": 12 * second,
            "t_first": 12 * second + 20_000_000,
            "stamps_us": [20_000 + 10_000 * i for i in range(100)],
        }
        # Sent 10 ms before the end of the window and stopped there.
        cut = {"t_send": 30 * second - 10_000_000, "t_first": None, "stamps_us": []}
        # Sent 2 s before the end with no token: a miss of the target.
        late = {"t_send": 28 * second, "t_first": None, "stamps_us": []}
        reqs = overlap_tab.inference_requests(win, [full, cut, late])
        self.assertEqual([r["met"] for r in reqs], [True, False])
        self.assertEqual([r["tokens"] for r in reqs], [100, 0])

    def host_row(self, other_cores):
        """A window of 20 s on a host with a set load outside the test."""
        second = 10**9
        win = {
            "label": "w",
            "load": "decode",
            "level": 4,
            "window_s": 20.0,
            "t_window": 10 * second,
            "t_window_end": 30 * second,
            "ttft_target_s": 1.0,
            "itl_target_s": 0.1,
            "intervals": [],
            "restores_per_s": 0.0,
        }
        samples = []
        for t in (10, 30):
            # The engine uses 1.2 cores, the harness 0.3 cores.
            for name, cores in (("engine", 1.2), ("harness", 0.3)):
                samples.append(
                    {
                        "mono_ns": t * second,
                        "src": "cpu",
                        "name": name,
                        "cpu_s": 100.0 + cores * t,
                    }
                )
            samples.append(
                {
                    "mono_ns": t * second,
                    "src": "host",
                    "busy_s": 5000.0 + (1.5 + other_cores) * t,
                    "iowait_s": 7.0,
                    "mem_used_gib": 17.5,
                    "cpus": 32,
                }
            )
            # One GPU sample, so that the use line is printed.
            samples.append(
                {"mono_ns": 20 * second, "src": "gpu", "util": 99, "mem_util": 50}
            )
        return overlap_tab.window_table(win, [], [], [], samples, None)

    def test_a_quiet_host_gets_no_mark(self):
        row = self.host_row(0.05)
        use = row["use"]
        self.assertAlmostEqual(use["host_cpu_cores"], 1.55, places=6)
        self.assertAlmostEqual(use["host_other_cores"], 0.05, places=6)
        self.assertEqual(use["host_mem_used_gib"], 17.5)
        text = overlap_tab.text_row(row)
        self.assertIn("host: 1.55 cores busy, 0.05 by other processes", text)
        self.assertNotIn("OTHER LOAD", text)

    def test_a_workload_outside_the_test_marks_the_window(self):
        row = self.host_row(2.0)
        self.assertAlmostEqual(row["use"]["host_other_cores"], 2.0, places=6)
        self.assertIn("OTHER LOAD on the host", overlap_tab.text_row(row))

    def test_samples_without_host_lines_still_make_a_table(self):
        row = self.host_row(0.0)
        second = 10**9
        win = {
            "label": "w",
            "load": "decode",
            "level": 4,
            "window_s": 20.0,
            "t_window": 10 * second,
            "t_window_end": 30 * second,
            "ttft_target_s": 1.0,
            "itl_target_s": 0.1,
            "intervals": [],
            "restores_per_s": 0.0,
        }
        old = [{"mono_ns": 20 * second, "src": "gpu", "util": 99, "mem_util": 50}]
        row = overlap_tab.window_table(win, [], [], [], old, None)
        self.assertNotIn("host_cpu_cores", row["use"])
        self.assertNotIn("host:", overlap_tab.text_row(row))


class SideNativeTests(unittest.TestCase):
    def test_paced_result_becomes_restore_lines_and_a_summary(self):
        doc = {
            "useful_bytes_per_restore": 1000,
            "path": "block_contiguous",
            "destination": "gpu-via-host",
            "queue_depth": 16,
            "paced": {
                "start_monotonic_ns": 5_000_000_000,
                "restores_served": 2,
                "restores_due": 3,
                "read_bytes": 2400,
                "cpu_s": 0.25,
                "elapsed_s": 2.0,
                "reads_submitted": 8,
                "service_ms": {"p50": 100.0, "p90": 110.0, "max": 120.0},
                "upload_ms": {"p50": 50.0, "p90": 55.0, "max": 60.0},
            },
            # due time in s, time from due in ms, service time in ms
            "restores": [[0.0, 100.0, 100.0], [1.0, 150.0, 120.0]],
        }
        lines = overlap_side_native.to_lines(doc, "route", 2.0, 2.0)
        first, second, summary = lines
        self.assertEqual(first["scheduled_ns"], 5_000_000_000)
        self.assertEqual(first["end_ns"] - first["start_ns"], 100_000_000)
        self.assertEqual(second["scheduled_ns"], 6_000_000_000)
        self.assertEqual(second["end_ns"], 6_150_000_000)
        self.assertEqual(second["start_ns"], 6_030_000_000)
        self.assertEqual(first["bytes"], 1200)
        self.assertEqual(summary["kind"], "summary")
        self.assertEqual(summary["dropped"], 1)
        self.assertEqual(summary["cpu_s"], 0.25)
        self.assertEqual(summary["reads_submitted"], 8)
        self.assertEqual(summary["upload_ms"]["p50"], 50.0)


class Bench:
    """One stand-in server and the commands that drive it."""

    def __init__(self, case, mode):
        self.case = case
        self.tmp = tempfile.TemporaryDirectory(prefix="overlap-test-")
        case.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.out = self.dir / "requests.jsonl"
        self.spans = self.dir / "spans.jsonl"
        port = free_port()
        server = subprocess.Popen(
            [
                sys.executable,
                str(HERE / "overlap_mock_server.py"),
                "--port",
                str(port),
                "--mode",
                mode,
                "--rate",
                "200",
                "--restore-delay",
                "0.3",
                "--spans",
                str(self.spans),
            ]
        )
        case.addCleanup(server.kill)
        self.base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                requests.get(f"{self.base}/v1/models", timeout=1)
                break
            except requests.RequestException:
                time.sleep(0.05)

    def client(self, label, *args, level="3", load="decode"):
        cmd = [sys.executable, str(HERE / "overlap_client.py")]
        cmd += ["--base", self.base, "--model", "mock", "--out", str(self.out)]
        cmd += ["--large-sessions", "4", "--large-words", "40", "--bg-tokens", "150"]
        cmd += ["--prefill-words", "50", "--label", label]
        cmd += ["--load", load, "--level", level, *args]
        return subprocess.run(cmd, capture_output=True, text=True)

    def table(self, *args):
        path = self.dir / "table.json"
        cmd = [sys.executable, str(HERE / "overlap_tab.py"), str(self.out)]
        cmd += ["--spans", str(self.spans), "--json", str(path), *args]
        done = subprocess.run(cmd, capture_output=True, text=True)
        rows = {r["label"]: r for r in json.loads(path.read_text())}
        return done, rows, path


RUN = ["run", "--lead-in", "0.5", "--drain", "1", "--window", "2"]
RUN += ["--restore-tokens", "49"]


class ClientTests(unittest.TestCase):
    def test_overlap_mode_keeps_tokens_inside_restores(self):
        b = Bench(self, "overlap")
        self.assertEqual(b.client("fill", "fill").returncode, 0)
        tags = ["--tag", "method=lmcache", "--tag", "tier=host"]
        for offered, rate in (("0", "0"), ("1", "2")):
            done = b.client(
                f"both-{offered}",
                *RUN,
                "--restores-per-s",
                rate,
                *tags,
                "--tag",
                f"offered={offered}",
            )
            self.assertEqual(done.returncode, 0, done.stderr)
        done = b.client(
            "fresh", *RUN, *tags, "--tag", "offered=0", load="prefill", level="5"
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        done, rows, path = b.table()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("fill: 4/4 correct", done.stdout)
        both = rows["both-1"]
        self.assertEqual(both["restores_scheduled"], 4)
        self.assertEqual(both["restores_correct"], 4)
        self.assertEqual(both["restores_late"], 0)
        self.assertEqual(both["ready_achieved"], 3)
        # A restore takes 0.3 s in the stand-in server.
        self.assertGreater(both["ttft_median_s"], 0.28)
        self.assertLess(both["ttft_median_s"], 0.45)
        self.assertEqual(both["cached_share"], 1.0)
        self.assertGreater(both["restore_achieved_gib_s"], 0)
        self.assertEqual(both["restore_achieved_gib_s"], both["restore_on_time_gib_s"])
        self.assertEqual(both["restores_with_no_inference_token"], 0)
        self.assertEqual(both["attainment"], 1.0)
        self.assertGreater(both["goodput_tok_s"], 400)
        self.assertEqual(both["goodput_tok_s"], both["inference_tok_s"])
        copy = both["spans"]["mock.copy"]
        self.assertEqual(copy["n"], 4)
        self.assertEqual(copy["with_token"], 4)
        alone = rows["both-0"]
        self.assertEqual(alone["restores"], 0)
        self.assertEqual(alone["itl_in_n"], 0)
        fresh = rows["fresh"]
        self.assertGreaterEqual(fresh["inference_requests"], 9)
        self.assertEqual(fresh["attainment"], 1.0)
        # A new prompt counts its prompt tokens: about 70 words and 16 tokens.
        self.assertGreater(fresh["inference_tok_s"], 300)

        # The curve from these windows, and the refusal to write in the tree.
        out_dir = b.dir / "curve"
        cmd = [sys.executable, str(HERE / "overlap_curve.py"), str(path)]
        done = subprocess.run(
            cmd + ["--out-dir", str(out_dir)], capture_output=True, text=True
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        curve = json.loads((out_dir / "curve.json").read_text())
        points = {
            (p["load"], p["offered_gib_s"]): p
            for p in curve["points"]
            if p["method"] == "lmcache"
        }
        self.assertEqual(points[("decode", 1.0)]["at_level"], 3)
        self.assertGreater(points[("decode", 1.0)]["max_sustained_tok_s"], 400)
        self.assertEqual(points[("decode", 1.0)]["restores_scheduled"], 4)
        self.assertIn(("prefill", 0.0), points)
        self.assertTrue((out_dir / "curve.svg").read_text().startswith("<svg"))
        self.assertTrue((out_dir / "curve.csv").read_text().startswith("method"))
        done = subprocess.run(
            cmd + ["--out-dir", str(HERE / "no-such-dir")],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse((HERE / "no-such-dir").exists())

    def test_serialized_mode_misses_the_gap_target(self):
        b = Bench(self, "serialized")
        self.assertEqual(b.client("fill", "fill").returncode, 0)
        for label, rate in (("held", "1.5"), ("held-more", "3")):
            done = b.client(label, *RUN, "--restores-per-s", rate)
            self.assertEqual(done.returncode, 0, done.stderr)
        _, rows, _ = b.table()
        held = rows["held"]
        self.assertEqual(held["restores_correct"], held["restores"])
        # No background token leaves while a restore is pending.
        self.assertEqual(held["spans"]["mock.copy"]["with_token"], 0)
        self.assertGreater(held["stall_median_s"], 0.25)
        self.assertLess(held["rate_ratio_median"], 0.3)
        self.assertEqual(held["rate_ratio_slower_inside"], held["rate_ratio_streams"])
        # Gaps of 0.3 s on more than 5% of the tokens break the 0.1 s target.
        # A stream that ends before the first hold of its window can still
        # meet it, so the bound is not zero.
        more = rows["held-more"]
        self.assertLessEqual(more["attainment"], 0.34)
        self.assertGreater(more["inference_tok_s"], 0.0)
        self.assertLess(more["goodput_tok_s"], 0.5 * more["inference_tok_s"])
        # The table names the cause: the holds are shorter than the
        # first-token target, so every miss is a gap above its target.
        missed = more["inference_requests"] - more["inference_met"]
        self.assertEqual(more["inference_slow_gap"], missed)
        self.assertEqual(more["inference_late_first_token"], 0)
        # With the first-token target alone every request counts.
        self.assertEqual(more["first_token_met"], more["inference_requests"])
        self.assertAlmostEqual(
            more["first_token_goodput_tok_s"], more["inference_tok_s"], places=6
        )

    def test_side_load_fills_the_restore_columns(self):
        b = Bench(self, "overlap")
        env = dict(os.environ)
        env.update(
            SIDE_RATE_GIB_S="12",
            SIDE_DURATION_S="2.5",
            SIDE_RESTORE_BYTES=str(2**30),
            SIDE_DEADLINE_S="1",
            SIDE_OUT=str(b.dir / "side-beside.jsonl"),
        )
        side = subprocess.Popen(
            [sys.executable, str(HERE / "overlap_side_load_stub.py")], env=env
        )
        done = b.client("beside", *RUN, "--tag", "method=side-host")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(side.wait(timeout=20), 0)
        _, rows, _ = b.table("--side-dir", str(b.dir))
        row = rows["beside"]
        self.assertEqual(row["restore_source"], "side_load")
        self.assertEqual(row["restore_offered_gib_s"], 12.0)
        # The stand-in moves 8 GiB/s, so 12 GiB/s overloads it.
        self.assertLess(row["restore_achieved_gib_s"], 11.0)
        self.assertGreater(row["restores_unfinished"], 0)
        self.assertIn("side.restore", row["spans"])
        self.assertEqual(row["attainment"], 1.0)


class PromptTests(unittest.TestCase):
    """New prompts of the prefill load must not repeat in a run."""

    def test_windows_with_their_own_number_share_no_prompt(self):
        bench = Bench(self, "overlap")
        for epoch in ("1", "2"):
            done = bench.client(
                f"own-{epoch}", *RUN, "--prompt-epoch", epoch, level="4", load="prefill"
            )
            self.assertEqual(done.returncode, 0, done.stderr)
        done, rows, _ = bench.table()
        self.assertEqual(done.returncode, 0, done.stderr)
        for label in ("own-1", "own-2"):
            self.assertGreater(rows[label]["inference_requests"], 0)
            self.assertEqual(rows[label]["prefill_cached_share"], 0)
        self.assertNotIn("REUSED PROMPTS", done.stdout)

    def test_a_window_that_repeats_prompts_gets_the_mark(self):
        bench = Bench(self, "overlap")
        for label in ("first", "again"):
            done = bench.client(
                label, *RUN, "--prompt-epoch", "7", level="4", load="prefill"
            )
            self.assertEqual(done.returncode, 0, done.stderr)
        done, rows, _ = bench.table()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(rows["first"]["prefill_cached_share"], 0)
        self.assertEqual(rows["again"]["prefill_cached_share"], 1)
        self.assertEqual(done.stdout.count("REUSED PROMPTS"), 1)

    def test_the_workload_script_gives_each_window_new_prompts(self):
        # Two levels and two rates: the window of the higher level
        # follows the one of the lower level, whose prompts the server
        # still holds. With shared prompt numbers half of its prompts
        # would come from the cache.
        bench = Bench(self, "overlap")
        env = dict(
            os.environ,
            PKV_CLIENT_PY=sys.executable,
            PKV_BASE=bench.base,
            PKV_MODEL_NAME="mock",
            PKV_SERVER_PID=str(os.getpid()),
            PKV_METRICS_URLS="",
            OVL_METHOD="mock",
            OVL_LOADS="prefill",
            OVL_LEVELS_PREFILL="2 4",
            OVL_RATES="0 0.2",
            OVL_PRIME="cell",
            OVL_WINDOWS="2",
            OVL_WINDOW_S="2",
            OVL_LEAD_S="1",
            OVL_SESSIONS="5",
            OVL_SIZE="small",
            OVL_IDLE="0",
        )
        done = subprocess.run(
            ["bash", str(HERE / "overlap_workload.sh"), str(bench.dir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        status = (bench.dir / "workload-status.txt").read_text()
        self.assertEqual(done.returncode, 0, done.stderr + status)
        table = json.loads((bench.dir / "overlap.json").read_text())
        # One prime window before each of the two cells with returns.
        primes = [r["label"] for r in table if r["tags"].get("prime") == "1"]
        self.assertEqual(
            primes,
            ["mock-host-prefill-l2-r0.2-prime", "mock-host-prefill-l4-r0.2-prime"],
        )
        rows = [r for r in table if r["load"] == "prefill" and r["level"]]
        self.assertEqual(len(rows), 8)
        # A run with the engine's own flags carries no tag for them.
        self.assertNotIn("engine_args", rows[0]["tags"])
        epochs = [r["prompt_epoch"] for r in rows]
        self.assertEqual(len(set(epochs)), 8, epochs)
        for r in rows:
            self.assertGreater(r["inference_requests"], 0, r["label"])
            self.assertEqual(r["prefill_cached_share"], 0, r["label"])
        self.assertNotIn("REUSED PROMPTS", (bench.dir / "overlap.txt").read_text())


class WorkloadTests(unittest.TestCase):
    def test_the_workload_script_runs_small_conversations(self):
        bench = Bench(self, "overlap")
        env = dict(
            os.environ,
            PKV_CLIENT_PY=sys.executable,
            PKV_BASE=bench.base,
            PKV_MODEL_NAME="mock",
            PKV_SERVER_PID=str(os.getpid()),
            PKV_METRICS_URLS="",
            OVL_METHOD="mock",
            OVL_LOADS="decode",
            OVL_LEVELS_DECODE="2",
            OVL_RATES="0 0.2",
            OVL_WINDOW_S="2",
            OVL_LEAD_S="1",
            OVL_SESSIONS="5",
            OVL_SIZE="small",
            OVL_IDLE="0",
            OVL_ENGINE_ARGS="--chunked-prefill-size 2048",
        )
        done = subprocess.run(
            ["bash", str(HERE / "overlap_workload.sh"), str(bench.dir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        status = (bench.dir / "workload-status.txt").read_text()
        self.assertEqual(done.returncode, 0, done.stderr + status)
        rows = {
            r["label"]: r for r in json.loads((bench.dir / "overlap.json").read_text())
        }
        cell = rows["mock-host-decode-l2-r0.2-w0"]
        self.assertEqual(cell["tags"]["size"], "small")
        self.assertEqual(cell["tags"]["sessions"], "5")
        # The engine flags of the run stay with every window, the
        # prime window too.
        for r in rows.values():
            self.assertEqual(r["tags"]["engine_args"], "--chunked-prefill-size 2048")
        self.assertGreater(cell["restores"], 0)
        self.assertEqual(cell["restores_correct"], cell["restores"])
        # A small conversation is about a fifth of a large one.
        tokens = int(status.split("restore_tokens=")[1].split()[0])
        self.assertLess(tokens, 4000)
        self.assertIn("mock-host-decode-prime", rows)
        # The sampler records the whole host, and the harness is a named
        # process tree, so that other processes show in every window.
        use = cell["use"]
        self.assertIn("harness", use["process_cpu_cores"])
        self.assertGreater(use["host_cpu_cores"], 0)
        self.assertGreater(use["host_mem_used_gib"], 0)
        self.assertIn("host:", (bench.dir / "overlap.txt").read_text())


if __name__ == "__main__":
    unittest.main()
