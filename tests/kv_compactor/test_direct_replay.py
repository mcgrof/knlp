# SPDX-License-Identifier: MIT
"""A fitted direct prefix saved to disk and read back by separate
readers, on a tiny random Qwen3: answers, scores, logits and log odds
survive, the same process twice does not count as two readers, and a
changed payload or first row is caught."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")

from research.kv_compactor import direct as DR
from research.kv_compactor import kvpath as K
from research.kv_compactor import replay as RP


def _model():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        rope_theta=10000.0,
    )
    m = transformers.Qwen3ForCausalLM(cfg).eval()
    m.requires_grad_(False)
    return m


class _Tok:
    chat_template = "toy"

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[3 + ord(c) % 90 for c in text])

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + i % 26) for i in ids)


def _toy_loss(model, arm):
    src = K.full_prefix(model, list(range(3, 33)))
    logits, _ = K.forward(model, arm(src), [40, 41, 42])
    return logits.float().pow(2).mean(), 3, None


def _fit_and_save(tmp, monkeypatch):
    tok = _Tok()
    ids = lambda text: tok(text).input_ids
    monkeypatch.setattr(DR, "system_block", lambda t, record: ids(record))
    monkeypatch.setattr(DR, "chat", lambda t, record, q: ids(record) + ids(q))
    monkeypatch.setattr(RP, "_question_ids", lambda t, q: ids(q))
    for mod in (DR, RP):
        monkeypatch.setattr(mod, "load_reader", lambda *a: (tok, _model(), {1}))
    monkeypatch.setattr(
        DR, "kl_loss", lambda model, arm, t, rec, q, r: _toy_loss(model, arm)
    )
    pids = iter(range(100, 200))
    monkeypatch.setattr(DR.os, "getpid", lambda: next(pids))

    def probes(gold, other):
        return [
            {
                "probe_id": f"f0:p{j}",
                "question": f"question {j}?",
                "kind": "lookup",
                "gold": gold + str(j),
                "distractors": [other + str(j)],
            }
            for j in range(2)
        ]

    fam = {
        "family_id": "f0",
        "versions": [
            {"record": "first record " * 7, "probes": probes("ab", "ac")},
            {"record": "other record " * 7, "probes": probes("ac", "ab")},
        ],
    }
    (tmp / "m.json").write_text(json.dumps({"digest": "d", "splits": {"train": [fam]}}))
    (tmp / "replies.jsonl").write_text(
        "".join(
            json.dumps(
                {"family": "f0", "version": v, "probe": f"f0:p{j}", "reply_ids": [5, 6]}
            )
            + "\n"
            for v in range(2)
            for j in range(2)
        )
    )
    argv = ["direct", "--manifest", str(tmp / "m.json"), "--device", "cpu"]
    argv += ["--replies", str(tmp / "replies.jsonl"), "--families", "f0"]
    argv += ["--updates", "3", "--out", str(tmp / "fit.json")]
    argv += ["--save", str(tmp / "art"), "--model", "m", "--revision", "r"]
    monkeypatch.setattr(sys, "argv", argv)
    DR.main()
    return tmp / "art"


def _consume(art, out):
    RP.cmd_consume(
        SimpleNamespace(model="m", revision="r", device="cpu", artifacts=art, out=out)
    )
    return out


def _verdict(tmp, art, consumers):
    RP.cmd_compare(
        SimpleNamespace(
            producer=art,
            consumers=consumers,
            out=tmp / "v.json",
            strict=False,
            tolerance=0.0,
        )
    )
    return json.loads((tmp / "v.json").read_text())


def test_saved_direct_prefix_replays(tmp_path, monkeypatch):
    art = _fit_and_save(tmp_path, monkeypatch)
    fit = json.loads((tmp_path / "fit.json").read_text())
    assert all(s["sink_kept"] and len(s["first_row"]) == 4 for s in fit["sources"])
    assert fit["pairs"] == 2 and fit["questions_same_in_both_versions"]
    meta = json.loads((art / "f0_v0" / "manifest.json").read_text())
    assert meta["rows"] == 64 and meta["positions"][0] == 0
    assert meta["start"] == meta["source_tokens"] == len("first record " * 7)
    assert meta["layout"]["shape"] == [2, 64, 16]
    assert "record" not in json.dumps(meta["questions"])
    assert {q["other_gold"] for q in meta["questions"]} == {"ac0", "ac1"}
    a = _consume(art, tmp_path / "a")
    b = _consume(art, tmp_path / "b")
    v = _verdict(tmp_path, art, [a, b])
    assert v["pass"], v
    assert v["producer"] == {"answers": fit["answers"], "pairs_correct": 0, "pairs": 2}
    for c in v["consumers"]:
        assert c["answers"] == c["token_identical"] == 4
        assert c["correct_same_as_producer"] == 4 and c["pairs"] == 2
        assert c["logits_compared"] == c["logits_bit_identical"] == 4
        assert c["logits_argmax_same"] == 4
        assert c["logits_max_abs_difference"] == 0.0
        assert c["log_odds_compared"] == 4
        assert c["log_odds_max_abs_difference"] == 0.0
    rec = json.loads((a / "consumer.json").read_text())
    assert rec["first_row_exact"] == {"f0_v0": True, "f0_v1": True}
    # the same process twice is not two fresh readers
    assert not _verdict(tmp_path, art, [a, a])["pass"]


def test_changed_payload_is_refused_and_a_changed_first_row_is_seen(
    tmp_path, monkeypatch
):
    from safetensors.torch import load_file, save_file

    art = _fit_and_save(tmp_path, monkeypatch)
    good = _consume(art, tmp_path / "good")
    d = art / "f0_v1"
    t = load_file(str(d / "payload.safetensors"))
    t["value.1"][:, 0, 0] += 1.0
    save_file(t, str(d / "payload.safetensors"))
    with pytest.raises(RuntimeError, match="payload digest"):
        _consume(art, tmp_path / "bad")
    meta = json.loads((d / "manifest.json").read_text())
    meta["payload_sha256"] = RP._digest(d / "payload.safetensors")
    (d / "manifest.json").write_text(json.dumps(meta))
    bad = _consume(art, tmp_path / "bad")
    rec = json.loads((bad / "consumer.json").read_text())
    assert rec["first_row_exact"] == {"f0_v0": True, "f0_v1": False}
    v = _verdict(tmp_path, art, [good, bad])
    assert not v["pass"]
    assert any("changed first row" in p for p in v["problems"])
