# SPDX-License-Identifier: MIT
"""Run with python3 -m unittest discover -s scripts/emo_ifp -p test_hierarchy.py."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from hierarchy import (
    EXPERT_BYTES,
    LAYERS,
    ROUTED,
    digest,
    plan,
    ranked_pool,
    read_plan,
    union,
)
from hierarchy_check import check
from hierarchy_probe import EXPECTED, probe, serve
from hierarchy_vllm import RouteTable
from hierarchy_worker import masks_for, original_masks

try:
    import torch
except ImportError:
    torch = None


def inputs():
    pools = {
        n: [list(range(j * 4, j * 4 + 32)) for _ in range(LAYERS)]
        for j, n in enumerate("abcde")
    }
    rows = [
        dict(i=i, id=i, domain=n, pool="b" if n == "a" else n, prompt_tokens=i + 1)
        for i, n in enumerate(pools)
    ]
    trace = dict(
        args={"assign": "selector"},
        rows=rows,
        requests=5,
        prompt_tokens=15,
        union_routed_per_layer=[48] * LAYERS,
        union_routed=48 * LAYERS,
        full_weight_bytes=ROUTED * LAYERS * EXPERT_BYTES,
        union_weight_bytes=48 * LAYERS * EXPERT_BYTES,
    )
    return pools, trace


class Planning(unittest.TestCase):
    def test_partitions(self):
        pools, trace = inputs()
        p = plan(pools, trace)
        self.assertEqual(len(p["splits"]), 15)
        self.assertEqual(
            len({tuple(s["workers"]["a"]["pools"]) for s in p["splits"]}), 15
        )
        self.assertEqual(p["pool_matches"], 4)
        self.assertEqual(plan(pools, trace, assignment="oracle")["pool_matches"], 5)
        self.assertEqual(p["chosen"]["max_routed"], 40 * 16)
        self.assertEqual(plan(pools, trace, ["a"])["rows"][0]["worker"], "b")
        self.assertEqual(p["chosen"]["worker_matches"], 5)
        for split in p["splits"]:
            a, b = split["workers"].values()
            self.assertEqual(a["prompt_tokens"] + b["prompt_tokens"], 15)
            self.assertFalse(set(a["pools"]) & set(b["pools"]))

    def test_reject_bad_input(self):
        pools, trace = inputs()
        for bad in ([], ["z"], list(pools)):
            with self.assertRaises(ValueError):
                plan(pools, trace, bad)
        for key, value in [
            ("union_weight_bytes", 3),
            ("requests", 8),
            ("prompt_tokens", 19),
        ]:
            with self.assertRaises(ValueError):
                plan(pools, {**trace, key: value})
        trace["rows"][0]["pool"] = "unknown"
        with self.assertRaises(ValueError):
            plan(pools, trace)

    def test_rank_and_shared(self):
        layer = dict(shared=[127], routed=list(range(32)), avg_probs=list(range(128)))
        obj = {"layers": {str(i): layer for i in range(16)}}
        self.assertEqual(ranked_pool(obj)[0][:3], [31, 30, 29])
        for bad in ([0] * 32, list(range(31)) + [127]):
            layer["routed"] = bad
            with self.assertRaises(ValueError):
                ranked_pool(obj)

    def test_plan_integrity(self):
        p = plan(*inputs())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plan"
            p["digest"] = digest(p)
            path.write_text(json.dumps(p))
            self.assertEqual(read_plan(path)[1], p["digest"])
            p["rows"][0]["pool"] = "a"
            path.write_text(json.dumps(p))
            with self.assertRaises(ValueError):
                read_plan(path)

    def test_parity_and_omissions(self):
        p = plan(*inputs())
        reports = []
        for side, spec in p["chosen"]["workers"].items():
            for layout in ("split", "mirror"):
                rows = [
                    dict(i=r["i"], prompt="in", mask="ids", tokens=[1])
                    for r in p["rows"]
                    if r["worker"] == side
                ]
                reports.append(
                    dict(
                        layout=layout,
                        worker=side,
                        plan="id",
                        model_revision="model",
                        batch=1,
                        mode="fixed",
                        decode=1,
                        configs_sha256="table",
                        runtime=dict(
                            device_name=side,
                            torch="v",
                            code_rev="rev",
                            hip=None,
                            cuda="v",
                        ),
                        routed_bytes=(
                            spec["weight_bytes"]
                            if layout == "split"
                            else p["union_bytes"]
                        ),
                        rows=rows,
                    )
                )
        self.assertEqual(check(p, "id", reports)["verified_rows"], 5)
        for key in ("prompt", "mask", "tokens"):
            broken = deepcopy(reports)
            broken[0]["rows"][0][key] = [2]
            self.assertEqual(len(check(p, "id", broken)["mismatches"][key]), 1)
        for bad in (reports[:-1], reports + [reports[0]]):
            with self.assertRaises(ValueError):
                check(p, "id", bad)
        reports[1]["rows"].pop()
        with self.assertRaises(ValueError):
            check(p, "id", reports)


class Routing(unittest.TestCase):
    def setUp(self):
        self.pools, _ = inputs()
        self.table = RouteTable(
            {"x": union(self.pools, ["a", "b"]), "y": union(self.pools, ["b", "c"])},
            {"a": ["x", "y"], "b": ["x", "y"]},
            "revision",
            "fixed",
        )

    def test_sticky_packing(self):
        a = self.table.admit("a", "a", self.pools["a"], {"x": 1, "y": 0})
        b = self.table.admit("b", "b", self.pools["b"], {"x": 1, "y": 2})
        self.assertEqual(a.worker, "x")
        self.assertEqual(
            self.table.packed("x", [("b", 2), ("a", 1)], 0),
            [b.columns[0]] * 2 + [a.columns[0]],
        )
        self.assertEqual(
            self.table.packed("x", [("a", 1), ("b", 1)], 0),
            [a.columns[0], b.columns[0]],
        )
        with self.assertRaises(ValueError):
            self.table.packed("y", [("a", 1)], 0)
        with self.assertRaises(ValueError):
            self.table.admit("a", "a", self.pools["a"], {"x": 1})
        self.table.finish(a)
        with self.assertRaises(ValueError):
            self.table.packed("x", [("a", 1)], 0)
        self.table.admit("a", "a", self.pools["a"], {"x": 1})
        with self.assertRaises(ValueError):
            self.table.finish(a)

    def test_cache_and_overflow(self):
        with self.assertRaises(ValueError):
            self.table.admit("r", "a", self.pools["a"], {"y": 0})
        a = self.table.admit("a", "b", self.pools["b"], {"x": 1})
        b = self.table.admit("b", "b", self.pools["b"], {"x": 3, "y": 0})
        self.assertNotEqual(a.columns, b.columns)
        self.assertEqual(a.fields("tenant"), b.fields("tenant"))
        self.assertNotEqual(
            a.fields("tenant")["cache_salt"], a.fields("other")["cache_salt"]
        )
        c = self.table.admit("c", "b", self.pools["c"], {"y": 0})
        self.assertNotEqual(
            b.fields("tenant")["cache_salt"], c.fields("tenant")["cache_salt"]
        )

    def test_missing_layer_and_unknown_request(self):
        with self.assertRaises(ValueError):
            self.table.admit("r", "b", self.pools["b"][:-1], {"x": 1})
        with self.assertRaises(ValueError):
            self.table.packed("x", [("r", 1)], 0)

    def test_probe_recipe(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("install PyYAML to inspect the recipe")
        import re

        cfg = yaml.safe_load(Path(__file__).with_name("hierarchy_vsr.yaml").read_text())
        recipe = cfg["recipes"][0]
        by_name = {
            m["name"]: m["backend_refs"][0]["endpoint"]
            for m in cfg["providers"]["models"]
        }
        self.assertEqual(
            by_name, {"emo-a": "127.0.0.1:18081", "emo-b": "127.0.0.1:18082"}
        )
        keyword = recipe["signals"]["keywords"][0]
        second, fallback = sorted(recipe["decisions"], key=lambda d: -d["priority"])
        self.assertEqual(second["rules"]["conditions"][0]["name"], keyword["name"])
        self.assertFalse(fallback["rules"]["conditions"])
        for topic, alias in EXPECTED.items():
            match = re.fullmatch(keyword["keywords"][0], "fixture-" + topic)
            decision = second if match else fallback
            self.assertEqual(decision["modelRefs"][0]["model"], alias)

    def test_echo(self):
        # Exercise the real HTTP probe against loopback echo backends, without a router.
        for alias in ("emo-a", "emo-b"):
            with serve(0, alias) as port:
                for topic, want in EXPECTED.items():
                    if want == alias:
                        self.assertEqual(
                            probe(port, topic, alias, model=alias)[0], alias
                        )
                with self.assertRaises(ValueError):
                    probe(port, "arc", alias, model="wrong")


@unittest.skipUnless(torch is not None, "install torch for tensor checks")
class TensorChecks(unittest.TestCase):
    def replay(self, physical, mode="prompt"):
        logical = [list(range(2, 42))]
        pools = {"a": [list(range(2, 34))], "b": [list(range(10, 42))]}
        block = torch.nn.Sequential(torch.nn.Identity())
        block.gate = torch.nn.Linear(43, len(physical) + 1, bias=False)
        block.gate.weight.data.copy_(torch.eye(43)[physical + [42]])
        block.row_mask = block.config_experts = None
        layers = [SimpleNamespace(mlp=block)]
        x = torch.zeros(2, 3, 43)
        x[0, :2, 33] = 80  # padding cannot win
        x[0, 2, 41] = 70  # genuine prompt token
        x[1, :, 0] = 90  # present only in the mirror
        x[1, :, 3] = 40
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with masks_for(
                layers, [physical], logical, pools, ["a", "b"], [1, 3], mode
            ):
                block(x)
                before = original_masks(layers, [physical])
                block(torch.randn(2, 1, 43))
                self.assertEqual(before, original_masks(layers, [physical]))
                raise RuntimeError("abort")
        self.assertIsNone(block.row_mask)
        self.assertIsNone(block.config_experts)
        self.assertFalse(block._forward_pre_hooks)
        return before

    def test_prompt_and_padding(self):
        a = self.replay(list(range(2, 42)))
        self.assertEqual(a, self.replay(list(range(42))))
        self.assertIn(41, a[0][0])
        self.assertNotIn(33, a[0][0])
        self.assertIn(3, a[1][0])
        self.assertNotIn(0, a[1][0])

    def test_fixed(self):
        self.assertEqual(
            self.replay(list(range(2, 42)), "fixed")[0][0], list(range(2, 34))
        )


if __name__ == "__main__":
    unittest.main()
