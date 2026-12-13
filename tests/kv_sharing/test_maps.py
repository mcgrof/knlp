# SPDX-License-Identifier: MIT
"""Offline mechanics only. Random tiny models do not measure transfer quality."""

import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from research.kv_sharing.adapters import integrity, maps

BANK = Path(maps.__file__).parents[1] / "examples/maps-bank.json"
PARAMS = {
    "sender": "/models/sender",
    "receiver": "/models/receiver",
    "bank": str(BANK),
    "bank_sha256": "08570f26d93a8347fcc8a58be869f02112e0ab4c976cb3191bc084a6ced98668",
}


class Bytes:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())


PREFIX_PARAMS = {
    "prefix_bank": PARAMS["bank"],
    "prefix_bank_sha256": PARAMS["bank_sha256"],
}


class TestBank(unittest.TestCase):
    def test_optional_probe(self):
        self.assertEqual(integrity.check(None, None, None, {}), {})
        for key in PREFIX_PARAMS:
            with self.assertRaises(ValueError):
                integrity.validate({key: PREFIX_PARAMS[key]})
        with self.assertRaises(ValueError):
            integrity.Audit("smoke", "0" * 64).report()

    def test_operator_inputs(self):
        maps.validate("knlp_rotation", PARAMS)
        maps.validate("knlp_ridge", {**PARAMS, "alpha": 0.01})
        for key, value in (
            ("sender", "repo/id"),
            ("receiver", PARAMS["sender"]),
            ("bank_sha256", "unverified"),
            ("seed", True),
            ("dtype", "fp8"),
            ("alpha", float("nan")),
            ("extra_flag", "--bad"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                maps.validate("knlp_ridge", {**PARAMS, key: value})
        with self.assertRaises(ValueError):
            maps.validate("knlp_rotation", {**PARAMS, "alpha": 0.1})
        with self.assertRaisesRegex(ValueError, "digest"):
            integrity.read_bank(BANK, "0" * 64)

    def test_bank_and_alignment(self):
        bank = integrity.read_bank(BANK, PARAMS["bank_sha256"])
        self.assertEqual(bank["scope"], "smoke")
        tokenizers = [Bytes(), Bytes()]
        _, tests = integrity.prepare(bank, tokenizers, 512)
        self.assertEqual(len(tests), 2)
        with self.assertRaises(ValueError):
            integrity.prepare(bank, tokenizers, 5)
        with patch.object(tokenizers[1], "encode", return_value=[0]), self.assertRaises(
            ValueError
        ):
            integrity.prepare(bank, tokenizers, 512)
        bank["test"][0]["prefix"] = bank["calibration"][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            integrity.prepare(bank, tokenizers, 512)

    def test_distinct_branches(self):
        bank = integrity.read_bank(BANK, PARAMS["bank_sha256"])
        branches = bank["test"][0]["branches"]
        branches[1]["query"] = branches[0]["query"]
        with self.assertRaisesRegex(ValueError, "distinct queries"):
            integrity.prepare(bank, [Bytes(), Bytes()], 512)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class TestSolves(unittest.TestCase):
    def test_rectangular_solutions(self):
        import torch

        x = torch.tensor([[0, 1], [0, -1], [1, 0], [-1, 0]], dtype=torch.float32)
        y = torch.cat((3 * x.flip(-1), torch.zeros((4, 1))), dim=1) + 4
        for a, b in ((x, y), (y, x)):
            for alpha in (None, 1e-4):
                w, bias = maps._solve(a, b, alpha)
                torch.testing.assert_close(a @ w + bias, b)
        with self.assertRaisesRegex(ValueError, "degenerate"):
            maps._solve(torch.ones_like(x), y, None)


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "transformers", "safetensors")),
    "model dependencies are optional",
)
class TestTinyModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import transformers

        if int(transformers.__version__.split(".")[0]) < 5:
            raise unittest.SkipTest("requires Transformers 5")
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.threads)

    def tiny_models(self, family):
        import torch
        import transformers as hf

        model = getattr(hf, family + "ForCausalLM")
        config = getattr(hf, family + "Config")

        def tiny(heads, layers):
            cfg = config(
                hidden_size=16,
                num_attention_heads=2,
                head_dim=8,
                intermediate_size=32,
                num_hidden_layers=layers,
                num_key_value_heads=heads,
                vocab_size=256,
                max_position_embeddings=512,
            )
            return model(cfg).eval().bfloat16()

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            return tiny(2, 2), tiny(1, 3)

    def test_real_cache_roundtrip(self):
        for family in ("Qwen2", "Qwen3", "Llama"):
            models = self.tiny_models(family)
            for method in ("knlp_rotation", "knlp_ridge"):
                with self.subTest(family=family, method=method):
                    result = maps._measure(
                        method,
                        PARAMS,
                        integrity.read_bank(BANK, PARAMS["bank_sha256"]),
                        models,
                        [Bytes(), Bytes()],
                    )
                    json.dumps(result, allow_nan=False)
                    self.assertEqual(result["rows"], [])
                    diag = result["diagnostics"]
                    self.assertEqual(diag["native_restore"]["status"], "pass")
                    self.assertEqual(diag["prefix_integrity"]["status"], "pass")
                    self.assertEqual(diag["prefix_integrity"]["branches"], 4)
                    self.assertEqual(
                        set(diag["controls"]), {"k_only", "v_only", "shuffled"}
                    )
                    metrics = {row["metric"]: row for row in diag["smoke"]}
                    self.assertEqual(metrics["kl"]["native"], 0)
                    self.assertGreater(metrics["kl"]["candidate"], 0)
                    self.assertEqual(len(metrics["nll"]["pairs"]), 2)

    def test_published_prefix_scorers(self):
        from research.kv_translate.published.scoring import PrefixScorer
        import torch

        sender, receiver = self.tiny_models("Qwen3")
        # Fixture map weights test installation and branch reuse only.
        for algorithm, width in (("full_head_mapping", 16), ("cache_bridge", 8)):
            if algorithm == "cache_bridge":
                sender = self.tiny_models("Qwen3")[1]
                # Give the two checkpoints distinct tensors at the same geometry.
                with torch.no_grad():
                    sender.model.layers[0].self_attn.v_proj.weight.mul_(2)
            mapper = {
                "method": algorithm,
                "W": torch.eye(width, 8).repeat(3, 2, 1, 1, 1),
                "b": torch.zeros(3, 2, 1, 8),
                "selected": [[0], [1], [1]],
            }
            scorer = PrefixScorer(
                receiver,
                algorithm.replace("_mapping", ""),
                source=sender,
                mapper=mapper,
            )
            report = integrity.check(
                receiver, [Bytes(), Bytes()], scorer._prefix, PREFIX_PARAMS
            )
            self.assertEqual(report["prefix_integrity"]["status"], "pass")
            self.assertEqual(report["native_restore"]["status"], "pass")

    def test_retained_first_switch(self):
        import torch
        import transformers
        from research.kv_sharing.adapters import lingo
        from research.kv_translate.published.kv_lingo_coqa_runner import RetainedPair
        from research.kv_translate.published.kv_lingo import LinearTranslator, geometry

        sender = self.tiny_models("Qwen3")[0].float()
        receiver = self.tiny_models("Qwen3")[0].float()
        with torch.no_grad():
            receiver.model.layers[0].self_attn.k_proj.weight.mul_(-1)
        translator = LinearTranslator(geometry(sender), geometry(receiver))
        pair = RetainedPair(
            Bytes(), {"4b": sender, "8b": receiver}, {"4b-to-8b": translator}
        )
        # The published path calls synchronize for timing. This test checks
        # CPU cache mechanics and never asserts a GPU timing.
        with patch.object(torch.cuda, "synchronize"), patch.object(
            transformers.AutoTokenizer, "from_pretrained", return_value=Bytes()
        ):
            report = lingo._prefix_checks(pair, PREFIX_PARAMS)
        self.assertEqual(report["prefix_integrity"]["status"], "pass")
        self.assertEqual(report["prefix_integrity"]["direction"], "4b-to-8b")
        self.assertEqual(report["native_restore"]["status"], "pass")

    def test_integrity_catches_mutation_and_drift(self):
        models = self.tiny_models("Qwen2")
        original = integrity.suffix
        called = 0

        def faulty(model, pairs, *args):
            nonlocal called
            called += 1
            logits = original(model, pairs, *args)
            # First branch, after native and restored references.
            if called == 3:
                pairs[0][0].zero_()
                logits[0, 0] += 1
            return logits

        with patch.object(integrity, "suffix", faulty):
            result = maps._measure(
                "knlp_rotation",
                PARAMS,
                integrity.read_bank(BANK, PARAMS["bank_sha256"]),
                models,
                [Bytes(), Bytes()],
            )
        check = result["diagnostics"]["prefix_integrity"]
        self.assertEqual(check["status"], "fail")
        self.assertTrue(check["mutated"])
        self.assertGreaterEqual(check["max_logit_error"], 0.99)


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "transformers", "safetensors")),
    "model dependencies are optional",
)
class TestDroidSpeakProbe(unittest.TestCase):
    def test_selected_interval_and_full_recompute(self):
        import torch
        import transformers as hf
        from research.droidspeak.qwen2_backend import Qwen2DroidSpeak
        from research.droidspeak.profile import RecomputeInterval
        from research.kv_sharing.adapters import droidspeak

        if hf.__version__ != "4.57.1":
            self.skipTest("use DroidSpeak's pinned Transformers release")
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        config = hf.Qwen2Config(
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=3,
            intermediate_size=32,
            vocab_size=256,
            max_position_embeddings=512,
            eos_token_id=0,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            sender, receiver = [hf.Qwen2ForCausalLM(config) for _ in range(2)]
        tokenizer = Bytes()
        tokenizer.eos_token_id = 0
        pair = Qwen2DroidSpeak(sender, receiver, tokenizer, device="cpu")
        cfg = {
            **PREFIX_PARAMS,
            "sender_model": "tiny/sender",
            "sender_revision": "a" * 40,
        }
        with patch.object(hf.AutoTokenizer, "from_pretrained", return_value=tokenizer):
            for start, end, expected in ((1, 2, "pass"), (0, 3, "inconclusive")):
                checks = droidspeak._prefix_checks(
                    pair, RecomputeInterval(start, end), cfg
                )
                self.assertEqual(checks["prefix_integrity"]["status"], expected)
                self.assertEqual(
                    checks["prefix_integrity"]["sender_layers"], 3 - (end - start)
                )
                self.assertEqual(checks["native_restore"]["status"], "pass")
