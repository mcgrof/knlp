# SPDX-License-Identifier: GPL-2.0
"""Single-map fit with published selection, Attn-Repair and evaluation."""

import json
import re

from .common import check, integer, path, row, sha256

_MODES = {"full_head_mapping": "full_head", "cache_bridge": "cache_bridge"}


def validate(algorithm_id, params):
    if algorithm_id not in _MODES:
        raise ValueError("unknown mapper")
    check(
        algorithm_id,
        algorithm_id,
        params,
        ("source", "target", "source_revision", "target_revision", "tokens", "tasks"),
        (
            "k",
            "stride",
            "capture_batch",
            "eval_examples",
            "prefix_bank",
            "prefix_bank_sha256",
        ),
    )
    if "prefix_bank" in params or "prefix_bank_sha256" in params:
        from . import integrity

        integrity.validate(params)
    path(params["tokens"])
    for side in ("source", "target"):
        if not re.fullmatch(
            r"[\w-]+/[\w-][\w.-]*", str(params[side])
        ) or not re.fullmatch(r"[0-9a-f]{40}", str(params[side + "_revision"])):
            raise ValueError("use model identifiers and immutable Hub revisions")
    if (
        params["source"] == params["target"]
        and params["source_revision"] == params["target_revision"]
    ):
        raise ValueError("need two distinct checkpoints")
    tasks = params["tasks"]
    if (
        not isinstance(tasks, list)
        or not tasks
        or any(
            t not in ("hellaswag", "arc_challenge", "winogrande", "mmlu") for t in tasks
        )
        or len(tasks) != len(set(tasks))
    ):
        raise ValueError("expected distinct lm-eval tasks")
    for key, maximum in (
        ("k", 32),
        ("stride", 16),
        ("capture_batch", 64),
        ("eval_examples", 10000),
    ):
        integer(params.get(key, 1), 1, maximum)


def _prepare(algorithm_id, params, out, vocab, config):
    import numpy as np

    tokens = np.load(params["tokens"], allow_pickle=False, mmap_mode="r")
    if (
        tokens.dtype != np.int64
        or tokens.ndim != 2
        or not 1 <= tokens.shape[0] <= 4096
        or not 32 <= tokens.shape[1] <= 8192
        or not set(map(int, np.unique(tokens))).issubset(vocab.values())
    ):
        raise ValueError("expected int64 calibration rows on the shared token grid")
    n, length = tokens.shape
    cfg = {
        **config,
        **params,
        "calibration_dataset": "local_token_ids",
        "calibration_config": sha256(path(params["tokens"])),
        "sequences": n,
        "sequence_length": length,
        "boundaries": [12, length - 1, 32],
        "device": "cuda",
        "modes": ["native", "direct", _MODES[algorithm_id]],
    }
    del cfg["tokens"]
    cfg.pop("prefix_bank", None)
    np.save(out / "calibration_tokens.npy", tokens)
    (out / "RUN_CONFIG.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def _paired(task, metric, native, direct, mapped):
    if native.keys() != mapped.keys() or native.keys() != direct.keys():
        raise ValueError("different evaluation examples across cache paths")
    keys = sorted(native)
    result = row(task, metric, [(native[i], mapped[i]) for i in keys])
    control = row(task, metric, [(native[i], direct[i]) for i in keys])
    return result, {
        "direct": control["candidate"],
        "direct_vs_native_disagreements": sum(a != b for a, b in control["pairs"]),
    }


def run(algorithm_id, params, out):
    validate(algorithm_id, params)
    from transformers import AutoTokenizer
    from research.kv_translate.published import paired, run_pair as runner

    work = out / "mapping"
    work.mkdir()
    tokenizers = [
        AutoTokenizer.from_pretrained(
            params[s], revision=params[s + "_revision"], local_files_only=True
        )
        for s in ("source", "target")
    ]
    vocab = [tokenizer.get_vocab() for tokenizer in tokenizers]
    if vocab[0] != vocab[1]:
        raise ValueError("source and receiver vocabularies differ")
    cfg = _prepare(algorithm_id, params, work, vocab[0], runner.default_config())
    stages = runner.Stages(work, runner.identity(cfg))
    for side in ("source", "target"):
        stages.run(f"capture_{side}", lambda: runner.stage_capture(cfg, work, side))
    source = stages.done("capture_source")["detail"]["geometry"]
    if cfg["k"] > source["layers"]:
        raise ValueError("k exceeds the source layer count")
    stages.run("select", lambda: runner.stage_select(cfg, work))
    stages.run("fit", lambda: runner.stage_fit(cfg, work, algorithm_id))
    fit = stages.done("fit")["detail"]
    if (
        algorithm_id == "cache_bridge"
        and fit["repair_maps_degenerated_to_unweighted"] == fit["repair_maps"]
    ):
        raise ValueError(
            "all Attn-Repair weights degenerated; supply more calibration rows"
        )
    models = {
        s: runner.load_model(cfg[s], cfg[s + "_revision"], "cuda")
        for s in ("source", "target")
    }
    runner.record_loads(work)
    rows, controls = [], {}
    for task in cfg["tasks"]:
        outcomes = []
        for mode in cfg["modes"]:
            stages.run(
                f"eval_{task}_{mode}",
                lambda: runner.stage_eval(cfg, work, task, mode, models),
                ident=runner.eval_identity(cfg),
            )
            outcomes.append(paired.load_outcomes(work, task, mode))
        result, controls[task] = _paired(task, runner.METRIC[task], *outcomes)
        rows.append(result)
    summary = runner.summarise(work)
    prefix_checks = {}
    if "prefix_bank" in params:
        from . import integrity
        from research.kv_translate.published import fit_pair
        from research.kv_translate.published.scoring import PrefixScorer

        scorer = PrefixScorer(
            models["target"],
            _MODES[algorithm_id],
            source=models["source"],
            mapper=fit_pair.load_mapper(work / f"mapper_{algorithm_id}.safetensors"),
        )
        prefix_checks = integrity.check(
            models["target"], tokenizers, scorer._prefix, params
        )
    return {
        "rows": rows,
        "diagnostics": {
            **prefix_checks,
            "calibration_sha256": cfg["calibration_config"],
            "fit": fit,
            "controls": controls,
            "stage_seconds": summary["stage_seconds"],
            "stage_peak_gpu_gib": summary["stage_peak_gpu_gib"],
        },
    }
