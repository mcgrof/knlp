"""CPU checks for the paired protocol and trainer/evaluator file conventions."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import batch_pair as pair

CONFIGS = pair.HERE.parents[1] / "defconfigs"


class BatchPairTest(unittest.TestCase):
    def spec(self, profile="short", **env):
        with patch.dict(os.environ, env, clear=True):
            return pair.plan(pair.parse(CONFIGS / ("cas-batch-" + profile)))

    def test_profiles(self):
        short = self.spec()
        full = self.spec("80", SEED="43")
        self.assertEqual([a["batch"] for a in full["arms"]], [32, 128])
        for spec in (short, full):
            for arm in spec["arms"]:
                batch = arm["batch"]
                self.assertEqual(arm["warmup"] * batch, 25600)
                self.assertEqual(arm["horizon"] * batch, 640000)
                self.assertEqual(arm["save_every"] * batch, 15360)
                if spec is short:
                    self.assertEqual(arm["steps"] * batch, 46080)
                else:
                    self.assertEqual((arm["steps"], spec["epochs"]), (-1, 80))
        with self.assertRaises(SystemExit):
            self.spec(TARGET="1.1")

    def test_two_checks(self):
        def confirm(values):
            rows = [dict(seconds=i, accuracy=v) for i, v in enumerate(values, 1)]
            return pair.confirmation_time(rows, 0.75)

        self.assertIsNone(confirm([0.80, 0.7, 0.9]))
        self.assertEqual(confirm([0.8, 0.7, 0.75, 0.80]), 4)
        self.assertEqual(confirm([0.75, 0.75, 0.70]), 2)

    def test_both_arms(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            trainer, evaluator = root / "train.py", root / "eval.py"
            trainer.write_text("""
import os
from pathlib import Path
env = os.environ
path = Path(env["OUT_DIR"]) / "runs" / env["NAME"]
path.mkdir(parents=True)
interval = int(env["SAVE_EVERY"])
for step in range(interval, int(env["STEPS"]) + 1, interval):
    (path / f"cache-step{step}.pt").touch()
    print(f"SAVE_CSV,{step}")
""")
            evaluator.write_text("""
import json, os, sys
from pathlib import Path
assert sys.argv[1] == "panel" and Path(os.environ["CART"]).exists()
counts = [{"correct": 15, "total": 20}] * int(os.environ["RUNS"])
Path(os.environ["OUT_JSON"]).write_text(json.dumps({"summary":{"per_run_counts":counts}}))
""")
            spec = self.spec()
            with patch.object(pair, "TRAIN", trainer), patch.object(pair, "EVAL", evaluator):
                for arm in spec["arms"]:
                    r = pair.arm_run(spec, arm, root, root, {})
                    rows = r["checkpoints"]
                    self.assertEqual([v["packs"] for v in rows], [15360, 30720, 46080])
                    self.assertEqual(r["confirmed_seconds"], rows[1]["seconds"])
                    self.assertEqual(r["final_accuracy"], 0.75)


if __name__ == "__main__":
    unittest.main()
