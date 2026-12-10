"""Independent invariants for layout arithmetic, queueing and cache lifetime."""

import copy
import math
import unittest

import report
from model import (
    MAX_EXPANDED_OBJECTS,
    _LRU,
    bytes_per_token,
    default_config,
    make_trace,
    plan_transfer,
    resolve_config,
    simulate,
)


def tiny_config():
    cfg = default_config()
    cfg["geometry"].update(layers=1, kv_bytes_per_token=1024)
    cfg["layout"].update(
        page_tokens=1, contiguous_block_tokens=1, storage_object_tokens=1
    )
    cfg["cost"].update(
        cpu_descriptor_us=0,
        cpu_call_us=0,
        kernel_launch_us=0,
        link_gbps=1e9,
        kernel_gbps=1e9,
        gpu_local_gbps=1e9,
        nvme_max_command_kib=1,
        nvme_alignment_bytes=1,
        nvme_latency_us=0,
        nvme_qd=1,
        nvme_gbps=1e-6,
    )
    cfg["cache"].update(staging_bytes=1024**3, max_inflight_restores=16)
    cfg["workload"].update(
        sessions=1,
        turns=1,
        initial_context_tokens=1,
        output_tokens_per_turn=0,
        tool_result_tokens_per_turn=0,
        tool_wait_p50_s=0,
        tool_wait_p95_s=0,
        active_time_s=0,
    )
    return cfg


def event(i, arrival=0, context=1, session=None, epoch=0, wait=0):
    return {
        "event_id": i,
        "arrival_s": arrival,
        "context_tokens": context,
        "session_id": str(i) if session is None else session,
        "epoch": epoch,
        "tool_wait_s": wait,
    }


def one_result(cfg, events, paradigm="batch", **kwargs):
    return next(
        r
        for r in simulate(cfg, events, **kwargs)["results"]
        if r["paradigm"] == paradigm
    )


class GeometryTests(unittest.TestCase):
    def test_exact_gqa_kv_geometry_and_asymmetric_dtype(self):
        cfg = default_config()
        self.assertEqual(bytes_per_token(cfg), 147456)
        cfg["geometry"]["tensor_parallel"] = 8
        self.assertEqual(bytes_per_token(cfg), 18432)
        cfg["geometry"].update(tensor_parallel=1, value_bytes=1)
        self.assertEqual(bytes_per_token(cfg), 110592)
        cfg["geometry"]["tensor_parallel"] = 3
        with self.assertRaises(ValueError):
            bytes_per_token(cfg)
        cfg["geometry"]["kv_bytes_per_token"] = 890
        self.assertEqual(bytes_per_token(cfg), 890)

    def test_same_full_payload_and_expected_descriptor_counts(self):
        cfg = default_config()
        plans = {
            p: plan_transfer(cfg, 1024, paradigm=p)
            for p in ("batch", "gather", "contiguous")
        }
        expected = 1024 * 147456
        for p in plans.values():
            self.assertEqual(p["useful_bytes"], expected)
            self.assertEqual(p["read_bytes"], expected)
            self.assertEqual(p["link_bytes"], expected)
        self.assertEqual(plans["batch"]["descriptors"], 64 * 36)
        self.assertEqual(plans["batch"]["driver_calls"], 1)
        self.assertEqual(plans["gather"]["descriptors"], 0)
        self.assertEqual(plans["gather"]["page_table_entries"], 64 * 36)
        self.assertEqual(plans["gather"]["kernel_launches"], 1)
        self.assertEqual(plans["contiguous"]["descriptors"], 8)
        self.assertEqual(plans["contiguous"]["driver_calls"], 8)

    def test_small_segments_use_a_kernel_unless_the_floor_is_off(self):
        cfg = default_config()
        cfg["geometry"]["kv_bytes_per_token"] = 2048
        # 16 tokens x 2048 bytes over 36 layers: 910 bytes per segment.
        plan = plan_transfer(cfg, 1024, paradigm="batch")
        self.assertLess(plan["segment_bytes"], 32768)
        self.assertEqual(plan["copy_mechanism"], "kernel")
        self.assertEqual(plan["descriptors"], 0)
        self.assertEqual(plan["kernel_launches"], 1)
        gather = plan_transfer(cfg, 1024, paradigm="gather")
        self.assertAlmostEqual(plan["copy_service_s"], gather["copy_service_s"])
        # A time per segment overlaps the transfer by the same norm as the
        # submission of driver copies, and comes before the launch time.
        launch = 5e-6
        moved = gather["copy_service_s"] - launch
        work = 64 * 36 * 0.1e-6
        cfg["cost"]["kernel_segment_us"] = 0.1
        slow = plan_transfer(cfg, 1024, paradigm="gather")
        self.assertAlmostEqual(
            slow["copy_service_s"], (moved**3 + work**3) ** (1 / 3) + launch
        )
        cfg["cost"]["submit_overlap_norm"] = 1
        added = plan_transfer(cfg, 1024, paradigm="gather")
        self.assertAlmostEqual(added["copy_service_s"], moved + work + launch)
        cfg["cost"]["submit_overlap_norm"] = 3
        # Unset, the kernel of the batched path is the same kernel.
        same = plan_transfer(cfg, 1024, paradigm="batch")
        self.assertAlmostEqual(same["copy_service_s"], slow["copy_service_s"])
        # Set, it changes the batched path only.
        cfg["cost"]["floor_kernel_segment_us"] = 0
        fast = plan_transfer(cfg, 1024, paradigm="batch")
        self.assertAlmostEqual(fast["copy_service_s"], gather["copy_service_s"])
        again = plan_transfer(cfg, 1024, paradigm="gather")
        self.assertAlmostEqual(again["copy_service_s"], slow["copy_service_s"])
        cfg["cost"]["floor_kernel_segment_us"] = -1
        with self.assertRaises(ValueError):
            resolve_config(cfg)
        cfg["cost"]["floor_kernel_segment_us"] = None
        cfg["layout"]["batch_min_segment_bytes"] = 0
        plan = plan_transfer(cfg, 1024, paradigm="batch")
        self.assertEqual(plan["copy_mechanism"], "batched_descriptors")
        self.assertEqual(plan["descriptors"], 64 * 36)
        self.assertEqual(plan["kernel_launches"], 0)
        # The default geometry has 64 KiB segments and keeps driver copies.
        plan = plan_transfer(default_config(), 1024, paradigm="batch")
        self.assertEqual(plan["segment_bytes"], 65536)
        self.assertEqual(plan["copy_mechanism"], "batched_descriptors")
        block = plan_transfer(default_config(), 1024, paradigm="contiguous")
        self.assertEqual(block["copy_mechanism"], "contiguous_copies")
        self.assertEqual(block["segment_bytes"], 128 * 147456)

    def test_submission_overlaps_the_transfer_by_the_configured_norm(self):
        cfg = default_config()
        cfg["layout"]["batch_min_segment_bytes"] = 0
        cfg["geometry"]["kv_bytes_per_token"] = 2048
        cfg["cost"]["cpu_call_us"] = 0
        tokens = 16384
        link = tokens * 2048 / 26e9
        submit = (tokens // 16) * 36 * 0.25e-6
        cfg["cost"]["submit_overlap_norm"] = 1
        plan = plan_transfer(cfg, tokens, paradigm="batch")
        self.assertAlmostEqual(plan["submit_cpu_s"], submit)
        self.assertAlmostEqual(plan["copy_service_s"], link + submit)
        self.assertEqual(plan["cpu_service_s"], 0)
        cfg["cost"]["submit_overlap_norm"] = 200
        plan = plan_transfer(cfg, tokens, paradigm="batch")
        self.assertAlmostEqual(plan["copy_service_s"], max(link, submit), places=5)
        cfg["cost"]["submit_overlap_norm"] = 3
        plan = plan_transfer(cfg, tokens, paradigm="batch")
        self.assertAlmostEqual(
            plan["copy_service_s"], (link**3 + submit**3) ** (1 / 3), places=9
        )
        self.assertLess(plan["copy_service_s"], link + submit)
        self.assertGreater(plan["copy_service_s"], max(link, submit))
        cfg["cost"]["submit_overlap_norm"] = 0.5
        with self.assertRaises(ValueError):
            resolve_config(cfg)

    def test_tail_waste_and_fixed_state_are_not_sparse_reduction(self):
        cfg = default_config()
        cfg["geometry"]["bounded_state_bytes"] = 4096
        batch = plan_transfer(cfg, 17)
        coarse = plan_transfer(cfg, 17, paradigm="contiguous")
        self.assertEqual(batch["allocation_tail_bytes"], 15 * 147456)
        self.assertEqual(coarse["allocation_tail_bytes"], 111 * 147456)
        empty = plan_transfer(cfg, 17, active_fraction=0)
        self.assertEqual(empty["useful_bytes"], 4096)
        self.assertEqual(empty["link_bytes"], 4096)
        self.assertEqual(empty["allocated_kv_bytes"], batch["allocated_kv_bytes"])

    def test_sparse_selection_is_identical_and_locality_changes_overfetch(self):
        cfg = default_config()
        cfg["layout"]["storage_object_tokens"] = 16
        random_plan = plan_transfer(
            cfg,
            4096,
            active_fraction=1 / 16,
            selection="random",
            seed=7,
            paradigm="contiguous",
        )
        cluster_plan = plan_transfer(
            cfg,
            4096,
            active_fraction=1 / 16,
            selection="clustered",
            seed=7,
            paradigm="contiguous",
        )
        small = plan_transfer(
            cfg, 4096, active_fraction=1 / 16, selection="random", seed=7
        )
        self.assertEqual(
            random_plan["selected_page_intervals"], small["selected_page_intervals"]
        )
        self.assertEqual(random_plan["useful_bytes"], cluster_plan["useful_bytes"])
        self.assertGreater(random_plan["read_bytes"], cluster_plan["read_bytes"])
        self.assertGreater(random_plan["read_bytes"], small["read_bytes"])
        self.assertEqual(
            random_plan["allocated_kv_bytes"],
            plan_transfer(cfg, 4096, paradigm="contiguous")["allocated_kv_bytes"],
        )

    def test_storage_objects_are_independent_in_normalized_mode(self):
        cfg = default_config()
        cfg["layout"]["storage_object_tokens"] = 256
        a = plan_transfer(cfg, 4096, active_fraction=0.0625)
        b = plan_transfer(cfg, 4096, active_fraction=0.0625, paradigm="contiguous")
        self.assertEqual(a["read_bytes"], b["read_bytes"])
        cfg["layout"]["storage_mode"] = "coupled"
        a = plan_transfer(cfg, 4096, active_fraction=0.0625)
        b = plan_transfer(cfg, 4096, active_fraction=0.0625, paradigm="contiguous")
        self.assertGreater(b["read_bytes"], a["read_bytes"])

    def test_padding_and_command_split(self):
        cfg = tiny_config()
        cfg["geometry"]["kv_bytes_per_token"] = 890
        cfg["cost"].update(nvme_alignment_bytes=4096, nvme_max_command_kib=4)
        cfg["layout"]["storage_object_tokens"] = 16
        p = plan_transfer(cfg, 17)
        # Two 16-token objects, each 14,240 bytes -> 16,384 padded.
        self.assertEqual(p["read_bytes"], 32768)
        self.assertEqual(p["nvme_commands"], 8)

    def test_single_command_latency_cannot_be_divided_by_queue_depth(self):
        cfg = tiny_config()
        cfg["cost"].update(nvme_gbps=1e9, nvme_latency_us=20, nvme_qd=64)
        self.assertAlmostEqual(plan_transfer(cfg, 1)["storage_service_s"], 20e-6)
        self.assertAlmostEqual(plan_transfer(cfg, 65)["storage_service_s"], 40e-6)

    def test_invalid_config_and_trace_are_rejected(self):
        for bad in (
            {"wat": {}},
            {"workload": {"active_fraction": 1.1}},
            {"cost": {"nvme_gbps": 0}},
            {"cache": {"staging_bytes": -1}},
            {"geometry": {"layers": True}},
            {"layout": {"contiguous_block_tokens": 17}},
            {
                "workload": {
                    "wait_distribution": "lognormal",
                    "tool_wait_p50_s": 0,
                    "tool_wait_p95_s": 1,
                }
            },
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_config(bad)
        cfg = tiny_config()
        with self.assertRaises(ValueError):
            simulate(cfg, [event(1), event(1)])
        with self.assertRaises(ValueError):
            simulate(cfg, [event(1, arrival=-1)])


class QueueTests(unittest.TestCase):
    def test_shared_bandwidth_queues_two_simultaneous_restores(self):
        cfg = tiny_config()
        r = one_result(cfg, [event(0), event(1)])
        self.assertAlmostEqual(r["samples"][0]["latency_s"], 1.024, places=9)
        self.assertAlmostEqual(r["samples"][1]["latency_s"], 2.048, places=9)
        self.assertAlmostEqual(r["samples"][1]["queue_s"], 1.024, places=9)
        self.assertEqual(r["staging_peak_bytes"], 2048)

    def test_staging_backpressure_and_oversize_rejection(self):
        cfg = tiny_config()
        cfg["cache"]["staging_bytes"] = 1024
        r = one_result(cfg, [event(0), event(1)])
        self.assertEqual(r["staging_peak_bytes"], 1024)
        self.assertGreaterEqual(r["samples"][1]["admitted_s"], 1.024)
        cfg["cache"]["staging_bytes"] = 1023
        r = one_result(cfg, [event(0), event(1)])
        self.assertEqual(r["completed"], 0)
        self.assertEqual(r["rejected"], 2)
        self.assertIsNone(r["latency_s"]["p50"])
        self.assertEqual(r["total_failure_fraction"], 1)

    def test_inflight_limit_causes_admission_wait(self):
        cfg = tiny_config()
        cfg["cache"]["max_inflight_restores"] = 1
        r = one_result(cfg, [event(0), event(1)])
        self.assertAlmostEqual(r["samples"][1]["admitted_s"], 1.024, places=9)
        self.assertEqual(r["staging_peak_bytes"], 1024)

    def test_no_implicit_prefetch_from_long_tool_gap(self):
        cfg = tiny_config()
        e = [event(0, arrival=100, wait=100)]
        r = one_result(cfg, e)
        self.assertAlmostEqual(r["latency_s"]["p50"], 1.024, places=9)
        self.assertEqual(r["prefetch_notice_events"], 0)
        cfg["workload"]["prefetch_notice_s"] = 100
        r = one_result(cfg, e)
        self.assertEqual(r["latency_s"]["p50"], 0)
        self.assertEqual(r["prefetch_notice_events"], 1)
        e = [event(0, arrival=100, wait=0.25)]
        r = one_result(cfg, e)
        self.assertAlmostEqual(r["latency_s"]["p50"], 1.024 - 0.25, places=9)

    def test_no_cache_fast_path_matches_empty_unusable_cache(self):
        cfg = tiny_config()
        events = [event(0, context=3), event(1, context=2)]
        a = one_result(cfg, events)
        cfg["cache"]["host_cache_bytes"] = 1
        b = one_result(cfg, events)
        for k in (
            "read_bytes",
            "nvme_commands",
            "latency_s",
            "queue_s",
            "useful_bytes",
        ):
            self.assertEqual(a[k], b[k])

    def test_no_cache_fast_path_counts_large_sparse_free_trace(self):
        cfg = tiny_config()
        # More logical storage objects than the LRU expansion limit, but no
        # object list should be built in the no-cache case.
        cfg["geometry"]["kv_bytes_per_token"] = 1
        cfg["layout"].update(
            page_tokens=16, contiguous_block_tokens=128, storage_object_tokens=1
        )
        cfg["cost"].update(nvme_gbps=1e9)
        cfg["cache"]["staging_bytes"] = 2**30
        events = [event(i, context=1_000_000) for i in range(6)]
        r = one_result(cfg, events, include_samples=False)
        self.assertGreater(r["read_object_count"], MAX_EXPANDED_OBJECTS)
        self.assertEqual(r["completed"], 6)
        self.assertEqual(r["samples"], [])


class CacheTests(unittest.TestCase):
    def test_cache_populates_on_completion_not_arrival(self):
        cfg = tiny_config()
        cfg["cache"]["host_cache_bytes"] = 1024 * 8
        events = [
            event(0, session="a"),
            event(1, arrival=0.5, session="a"),
            event(2, arrival=3, session="a"),
        ]
        r = one_result(cfg, events)
        self.assertEqual([s["read_bytes"] for s in r["samples"]], [1024, 1024, 0])

    def test_append_reuses_full_prefix_and_invalidates_changed_tail(self):
        cfg = tiny_config()
        cfg["cache"]["host_cache_bytes"] = 1024 * 64
        cfg["layout"]["storage_object_tokens"] = 2
        events = [
            event(0, context=3, session="a"),
            event(1, arrival=10, context=4, session="a"),
        ]
        r = one_result(cfg, events)
        self.assertEqual([s["read_bytes"] for s in r["samples"]], [4096, 2048])
        self.assertEqual(r["samples"][1]["host_cache_hit_bytes"], 2048)
        self.assertEqual(r["read_object_count"], 3)

    def test_mutation_changes_epoch_and_misses_prefix(self):
        cfg = tiny_config()
        cfg["cache"]["host_cache_bytes"] = 1024 * 64
        events = [
            event(0, context=2, session="a"),
            event(1, arrival=10, context=2, session="a", epoch=1),
        ]
        r = one_result(cfg, events)
        self.assertEqual([s["read_bytes"] for s in r["samples"]], [2048, 2048])

    def test_pinning_prevents_eviction_and_invalidation_waits_for_unpin(self):
        lru = _LRU(1024)
        key = ("a", 0, 0, 1, 1)
        lru.insert(key, 1024)
        lru.pin(key)
        lru.insert(("b", 0, 0, 1, 1), 1024)
        self.assertTrue(lru.present(key))
        self.assertEqual(lru.bytes, 1024)
        lru.invalidate("a", 1, 1)
        self.assertFalse(lru.present(key))
        self.assertEqual(lru.bytes, 1024)
        lru.unpin(key)
        self.assertEqual(lru.bytes, 0)
        self.assertEqual(dict(lru.by_session), {})

    def test_old_inflight_epoch_does_not_repopulate_cache(self):
        cfg = tiny_config()
        cfg["cache"]["host_cache_bytes"] = 1024 * 8
        events = [
            event(0, session="a"),
            event(1, arrival=0.5, session="a", epoch=1),
            event(2, arrival=3, session="a", epoch=1),
        ]
        r = one_result(cfg, events)
        self.assertEqual([s["read_bytes"] for s in r["samples"]], [1024, 1024, 0])
        self.assertEqual(r["host_cache_peak_bytes"], 1024)

    def test_mutable_bounded_state_is_never_a_prefix_hit(self):
        cfg = tiny_config()
        cfg["geometry"]["bounded_state_bytes"] = 1024
        cfg["cache"]["host_cache_bytes"] = 1024 * 8
        r = one_result(cfg, [event(0, session="a"), event(1, arrival=10, session="a")])
        self.assertEqual([s["read_bytes"] for s in r["samples"]], [2048, 1024])


class TraceTests(unittest.TestCase):
    def test_trace_is_seeded_and_grows_output_and_tool_inputs_separately(self):
        cfg = tiny_config()
        cfg["workload"].update(
            sessions=2,
            turns=3,
            initial_context_tokens=100,
            output_tokens_per_turn=5,
            tool_result_tokens_per_turn=10,
            wait_distribution="lognormal",
            tool_wait_p50_s=1,
            tool_wait_p95_s=5,
            user_wait_p50_s=10,
            user_wait_p95_s=50,
        )
        a, b = make_trace(cfg), make_trace(cfg)
        self.assertEqual(a, b)
        self.assertEqual(
            [e["context_tokens"] for e in a if e["session_id"] == "0"], [100, 115, 130]
        )
        self.assertTrue(
            all(e["idle_wait_s"] == e["tool_wait_s"] + e["user_wait_s"] for e in a)
        )
        s = simulate(cfg)["trace_summary"]
        self.assertEqual(s["output_tokens_generated"], 30)
        self.assertEqual(s["new_tool_tokens"], 60)
        self.assertEqual(s["repeated_prompt_tokens"], 690)

    def test_compaction_reduces_context_and_changes_generation(self):
        cfg = tiny_config()
        cfg["workload"].update(
            turns=4,
            initial_context_tokens=100,
            output_tokens_per_turn=10,
            tool_result_tokens_per_turn=10,
            compact_every_turns=2,
            context_retention_fraction=0.5,
        )
        t = make_trace(cfg)
        self.assertEqual([e["context_tokens"] for e in t], [100, 120, 70, 90])
        self.assertEqual([e["epoch"] for e in t], [0, 0, 1, 1])

    def test_summary_only_matches_full_output(self):
        cfg = tiny_config()
        a = simulate(cfg)
        b = simulate(cfg, include_samples=False)
        for result in a["results"]:
            result["samples"] = []
        self.assertEqual(a, b)


class ReportTests(unittest.TestCase):
    def test_sweep_table_shows_numbers_and_named_settings(self):
        cell = {"ms": 1.5, "lo": 1.4, "hi": 1.6, "reads": 4, "bytes": 1048576}
        row = {name: dict(cell) for name in report.NATIVE_POLICIES}
        sweep = {
            "title": "Destinations",
            "x_label": "Destination",
            "rows": [{"x": "GPU memory", **row}, {"x": 16, **row}],
        }
        one_seed = dict(cell, ms=2.5, lo=2.5, hi=2.5)
        sweep["rows"].append({"x": "One seed", **{n: one_seed for n in row}})
        table = report._sweep_table(sweep)
        self.assertIn("1.5 (1.4 to 1.6)", table)
        # A cell of one seed has no range.
        self.assertIn("<strong>2.5</strong></td>", table.replace("<td>", ""))
        self.assertNotIn("2.5 to 2.5", table)
        self.assertIn('<th scope="row">GPU memory</th>', table)
        self.assertIn('<th scope="row">16</th>', table)
        section = report._sweep_section([{**sweep, "note": "Same job."}])
        self.assertEqual(section.count("Same job."), 1)
        # Names give no positions on a logarithmic axis: no line chart.
        self.assertEqual(report._sweep_chart({**sweep, "rows": sweep["rows"][:1]}), "")

    def test_host_staged_runs_show_their_copy_order(self):
        sample = {
            "wall_ms": 100.0,
            "cpu_ms": 9.0,
            "read_bytes": 1048576,
            "syscalls": 4,
            "submissions": 4,
            "descriptors": 0,
            "memcpy_calls": 0,
            "memcpy_bytes": 0,
            "kernel_launches": 0,
            "upload_calls": 4,
            "upload_bytes": 1048576,
            "upload_ms": 2.5,
            "upload_wait_ms": 0.75,
        }
        run = {
            "measurement_kind": "gpu_host_staged_replay",
            "gpu_measured": True,
            "cache_mode": "direct",
            "io": "uring",
            "queue_depth": 16,
            "destination": "gpu-via-host",
            "correctness": "all_selected_bytes_verified",
            "config": {"bytes": 1048576, "fragment_bytes": 4096, "block_bytes": 65536},
            "results": [
                {
                    "path": path,
                    "source_bytes": 1048576,
                    "read_amplification": 1,
                    "median_wall_ms": 100.0,
                    "median_cpu_ms": 9.0,
                    "min_wall_ms": 99.0,
                    "max_wall_ms": 101.0,
                    "samples": [sample],
                }
                for path in report.NATIVE_POLICIES
            ],
        }
        after = report._native_section([{**run, "upload_order": "after"}])
        self.assertIn("GPU memory through host staging</span>", after)
        self.assertIn("Time of those copies (median)", after)
        self.assertIn("Wait for the driver after the last copy call", after)
        self.assertIn("0.75 ms", after)
        self.assertNotIn("copies beside the reads", after)
        beside = report._native_section([{**run, "upload_order": "pipelined"}])
        self.assertIn(
            "GPU memory through host staging, copies beside the reads", beside
        )
        self.assertIn("Time in the copy calls and the last wait (median)", beside)
        self.assertIn("as each read completes", beside)
        # A result from before the option has no order and no wait.
        old = dict(run)
        for row in old["results"]:
            row["samples"] = [
                {k: v for k, v in sample.items() if k != "upload_wait_ms"}
            ]
        self.assertIn("Time of those copies (median)", report._native_section([old]))

    def test_tables_from_outside_become_sections_with_links(self):
        table = {
            "id": "Copy Calibration!",
            "link": "Calibration",
            "title": "Copy step",
            "text": "Columns are defined here.",
            "columns": ["Mechanism", "Rate", "Error"],
            "rows": [["Driver <copies>", 25.4, "10.1%"], []],
            "note": "One host.",
        }
        page = report.render_report(
            {"cases": [], "summary": {"text": "Lead."}, "tables": [table, "x"]}
        )
        self.assertIn('<section id="copycalibration">', page)
        self.assertIn('<a href="#copycalibration">Calibration</a>', page)
        self.assertIn('<th scope="row">Driver &lt;copies&gt;</th>', page)
        self.assertIn("<td>25.4</td><td>10.1%</td>", page)
        self.assertEqual(page.count("One host."), 1)
        with self.assertRaises(ValueError):
            report.render_report({"cases": [], "tables": {}})


if __name__ == "__main__":
    unittest.main()
