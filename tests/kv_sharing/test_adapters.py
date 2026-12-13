# SPDX-License-Identifier: GPL-2.0
"""Offline evidence checks. Synthetic scores here are never leaderboard data."""

import json
from types import SimpleNamespace

import pytest

from research.kv_sharing.adapters import common, hybrid, lingo, mapping, mot, swat


def test_untrusted_parameters_and_invalid_scores():
    with pytest.raises(ValueError):
        swat.validate(
            "swat",
            {"sender": "/a", "receiver": "/b", "upstream": "/c", "command": "bad"},
        )
    for invalid in (True, -0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            common.row("qa", "f1", [[0.25, invalid]])
    with pytest.raises(ValueError):
        common.row("qa", "f1", [])
    for path in ("", "~/file", "../tmp", 42, "/tmp/x\0"):
        with pytest.raises(ValueError):
            common.path(path)


def test_score_pairs_follow_item_ids():
    native = {"1": 1, "2": 0}
    direct = {"1": 0, "2": 0}
    mapped = {"2": 1, "1": 0}
    result, diagnostics = mapping._paired("task", "acc", native, direct, mapped)
    assert result["pairs"] == [[1, 0], [0, 1]]
    assert diagnostics["direct_vs_native_disagreements"] == 1
    with pytest.raises(ValueError):
        mapping._paired("task", "acc", native, direct, {"1": 1, "3": 1})


def test_mot_author_export_is_strict(tmp_path):
    f = tmp_path / "eval.log"
    lines = []
    for task, key in mot._TASKS.items():
        metric = mot._metric(key)
        lines.extend(
            [
                f"INFO ===== {task} =====",
                f"edge | cosine=0.1 | {metric}=0.5 | native_{metric}=0.6 | count=100",
            ]
        )
    f.write_text("\n".join(lines))
    rows = mot._author_rows(f)
    assert len(rows) == 5
    assert all(
        r["n"] == 100 and r["native"] == 0.6 and r["candidate"] == 0.5 for r in rows
    )
    for malformed in (lines[:-1], lines + lines[:2]):
        f.write_text("\n".join(malformed))
        with pytest.raises(ValueError):
            mot._author_rows(f)


def test_modified_mot_matches_sha_and_requires_complete_cohorts(tmp_path):
    tasks = list(mot._TASKS.values())
    records = [
        {
            "task": task,
            "item_id": f"{task}-{i}",
            "native": {"score": 1},
            "candidate": {"score": 0},
        }
        for task in tasks
        for i in range(100)
    ]
    f = tmp_path / "PAIRED_RECORDS.jsonl"
    f.write_text("\n".join(map(json.dumps, records)))
    summary = {
        "operational_complete": True,
        "aggregates": {
            task: {"operational_complete": True, "paired_bootstrap_95_ci": [-1, -1]}
            for task in tasks
        },
        "raw_records_sha256": common.sha256(f),
    }
    result = mot._modified(summary, tmp_path, False)
    assert len(result["rows"]) == 5
    assert all("pairs" not in r and r["candidate"] == 0 for r in result["rows"])
    summary["aggregates"][tasks[0]]["operational_complete"] = False
    with pytest.raises(ValueError, match="incomplete"):
        mot._modified(summary, tmp_path, False)
    f.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        mot._modified(summary, tmp_path, False)


def test_swat_keeps_the_author_example_key(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"eval": {"output_dir": str(tmp_path)}})
    )
    (tmp_path / "paired.json").write_text(json.dumps({"squad": {"examples": 2}}))

    def save(arm, scores):
        items = [
            {"index": key, "id": "same", "grade_result": {"f1": value}}
            for key, value in scores
        ]
        (tmp_path / f"squad_{arm}.json").write_text(json.dumps({"rows": items}))

    save("vanilla", [(0, 0.6), (1, 0.7)])
    save("renderer", [(1, 0.3), (0, 0.9)])
    rows = swat._read(tmp_path, ["squad"], {"squad": ("", "f1")})
    assert rows[0]["pairs"] == [[0.6, 0.9], [0.7, 0.3]]
    save("renderer", [(1, 0.3), (1, 0.9)])
    with pytest.raises(ValueError, match="duplicate"):
        swat._read(tmp_path, ["squad"], {"squad": ("", "f1")})


def test_retained_matches_both_start_orders_and_both_native_references():
    raw = [
        {
            "conversation_id": key,
            "starting_model": start,
            "turn": turn,
            "translated_f1": (turn - 1) * 0.5,
            "same_transcript_native_f1": 1.0,
        }
        for key in ("a", "b")
        for start in ("4B", "8B")
        for turn in range(1, 3)
    ]
    native = [dict(record, native_trajectory_f1=0.75) for record in reversed(raw)]
    rows = lingo._cohort(raw, native, ["a", "b"], 2)
    assert len(rows) == 4
    assert rows[0]["n"] == 2
    assert rows[0]["native"] == 1 and rows[1]["native"] == 0.75
    assert all(r["candidate"] == 0.25 for r in rows)
    for invalid in (raw[:-1], raw + [raw[0]]):
        with pytest.raises(ValueError):
            lingo._cohort(invalid, native, ["a", "b"], 2)


def test_hybrid_splices_only_requested_layers_and_counts_conversations():
    keys = [SimpleNamespace(shape=(1,), value=0) for _ in range(4)]
    values = list(keys)
    exact = [(SimpleNamespace(shape=(1,), value=1), keys[0]) for _ in keys]
    k, v = hybrid._replace((keys, values), exact, 2)
    assert [item.value for item in k] == [1, 1, 0, 0]
    assert all(item.value == 0 for item in v)
    with pytest.raises(ValueError):
        hybrid._replace((keys, values), exact, 4)
    records = [
        {
            "conversation_id": i,
            "turn": t,
            "native": 0.75,
            "translated": 0.25,
            "hybrid": 0.5,
        }
        for i in (1, 2)
        for t in (1, 5, 10)
    ]
    rows = hybrid._rows(records, "4b-to-8b")
    assert [r["candidate"] for r in rows] == [0.25, 0.5]
    assert all(r["n"] == 2 for r in rows)


@pytest.mark.parametrize("algorithm", ["full_head_mapping", "cache_bridge"])
def test_real_tiny_mapping_fit_and_prefix_scoring_on_cpu(
    tmp_path, monkeypatch, algorithm
):
    # The adapter still requests CUDA. Redirect only the test loaders, device
    # and task input so the fitted model and cache paths run without a GPU.
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    from research.kv_translate.published import run_pair, fit_pair
    from research.kv_translate.published.scoring import PrefixScorer

    cfg = hf.Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    torch.manual_seed(314)
    models = {
        k: hf.Qwen3ForCausalLM(cfg).eval() for k in ("tiny/source", "tiny/target")
    }
    vocab = {str(i): i for i in range(128)}
    monkeypatch.setattr(
        hf.AutoTokenizer,
        "from_pretrained",
        lambda *a, **k: SimpleNamespace(get_vocab=lambda: vocab),
    )
    monkeypatch.setattr(run_pair, "device_of", lambda cfg: "cpu")
    monkeypatch.setattr(
        run_pair, "load_model", lambda name, revision, device: models[name]
    )

    def tiny_task(cfg, work, task, mode, models):
        options = {}
        if mode not in ("native", "direct"):
            options = {
                "source": models["source"],
                "mapper": fit_pair.load_mapper(
                    work / f"mapper_{algorithm}.safetensors"
                ),
            }
        scorer = PrefixScorer(models["target"], mode, **options)
        scores = scorer.score([3, 5, 12, 8], [[9], [1]])
        is_correct = int(scores[0][0] > scores[1][0])
        (work / "outcomes").mkdir(exist_ok=True)
        (work / "outcomes" / f"{task}.{mode}.json").write_text(
            json.dumps({task: {"0": is_correct}})
        )
        return {"task": task, "mode": mode, "score": is_correct, "examples": 1}

    monkeypatch.setattr(run_pair, "stage_eval", tiny_task)
    tokens = tmp_path / "tokens.npy"
    np.save(
        tokens, np.random.default_rng(12).integers(1, 128, size=(8, 48), dtype=np.int64)
    )
    params = {
        "source": "tiny/source",
        "target": "tiny/target",
        "source_revision": "a" * 40,
        "target_revision": "b" * 40,
        "tokens": str(tokens),
        "tasks": ["hellaswag"],
        "k": 2,
    }
    output = mapping.run(algorithm, params, tmp_path)
    assert output["rows"][0]["n"] == 1
    assert output["diagnostics"]["fit"]["feature_width"] == (
        16 if algorithm == "cache_bridge" else 32
    )
    assert [file.stem for file in (tmp_path / "mapping").glob("*.safetensors")] == [
        f"mapper_{algorithm}"
    ]
    json.dumps(output, allow_nan=False)


def test_examples_parse_as_profiles():
    import re
    from pathlib import Path

    text = (Path(mapping.__file__).parents[1] / "ADAPTERS.md").read_text()
    examples = [
        json.loads(blob) for blob in re.findall(r"```json\n(.*?)\n```", text, re.S)
    ]
    maps, retained, oracle, probes, author, modified, transfer = examples
    for algorithm in ("full_head_mapping", "cache_bridge"):
        mapping.validate(algorithm, {**maps, **probes})
    lingo.validate("kv_lingo", {**retained, **probes})
    hybrid.validate("knlp_hybrid", oracle)
    mot.validate("mot", author)
    mot.validate("knlp_modified_mot", modified)
    swat.validate("swat", transfer)


def test_lingo_audits_after_scoring_only(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    from research.kv_translate.published import kv_lingo_coqa_runner as runner

    work = tmp_path / "work"
    conversations = tmp_path / "cohort.json"
    conversations.write_text("[]")
    pair = object()
    callbacks = []
    monkeypatch.setattr(hf.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(runner, "load_models", lambda device: {})
    monkeypatch.setattr(runner, "load_translator", lambda *a: (None, "fixture"))
    monkeypatch.setattr(runner, "RetainedPair", lambda *a: pair)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)

    def audit(resident):
        assert (work / "RESULT.json").is_file()
        callbacks.append(resident)

    argv = [
        "--conversations",
        str(conversations),
        "--out",
        str(work),
        "--forward",
        "forward.pt",
        "--reverse",
        "reverse.pt",
    ]
    assert runner.main(argv, after_evaluation=audit) == 0
    assert runner.main(argv) == 0
    assert callbacks == [pair]
