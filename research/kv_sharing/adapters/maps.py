# SPDX-License-Identifier: MIT
"""Fit fixed-depth content maps and test full-prefix injection on held-out branches."""

from pathlib import Path
from statistics import fmean

from . import integrity

_METRICS = {
    "nll": ("nats/token", False),
    "kl": ("nats/token", False),
    "token_accuracy": ("fraction", True),
    "exact_answer": ("fraction", True),
}


def validate(algorithm_id, params):
    required = {"sender", "receiver", "bank", "bank_sha256"}
    optional = {"seed", "dtype"}
    if algorithm_id == "knlp_ridge":
        optional.add("alpha")
    elif algorithm_id != "knlp_rotation":
        raise ValueError("unsupported content map")
    if (
        not isinstance(params, dict)
        or not required <= params.keys() <= required | optional
    ):
        raise ValueError("invalid content map parameters")
    for field in ("sender", "receiver"):
        name = params[field]
        if not isinstance(name, str) or "\x00" in name or not Path(name).is_absolute():
            raise ValueError("absolute local paths required")
    if params["sender"] == params["receiver"]:
        raise ValueError("choose two distinct model snapshots")
    integrity.validate(
        {"prefix_bank": params["bank"], "prefix_bank_sha256": params["bank_sha256"]}
    )
    if params.get("dtype", "bfloat16") not in ("bfloat16", "float32"):
        raise ValueError("invalid model dtype")
    seed, alpha = params.get("seed", 17), params.get("alpha", 1e-4)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("invalid shuffle seed")
    if type(alpha) not in (int, float) or not 0 < alpha <= 1e6:
        raise ValueError("invalid ridge penalty")


def _solve(x, y, alpha):
    """A rectangular partial isometry or an affine ridge with matched output spread."""
    import torch

    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    cross = x.T @ y
    if alpha is None:
        u, _, vh = torch.linalg.svd(cross, full_matrices=False)
        w = u @ vh
    else:
        gram = x.T @ x
        gram.diagonal().add_(alpha * len(x))
        w = torch.linalg.solve(gram, cross)
    pred = x @ w
    energy = pred.square().sum()
    if not torch.isfinite(energy) or energy <= 0:
        raise ValueError("degenerate calibration")
    scale = (
        (pred * y).sum() / energy
        if alpha is None
        else (y.square().sum() / energy).sqrt()
    )
    w = w * scale
    return w.float(), (my - mx @ w).float()


def _depth(i, src, dst):
    return round(i * (src - 1) / max(1, dst - 1))


def _fit(algorithm_id, params, calibration, sender, receiver):
    import torch

    alpha = params.get("alpha", 1e-4) if algorithm_id == "knlp_ridge" else None
    device = sender.device

    # Stage on the host, then solve one tensor at a time on the accelerator.
    def capture(model):
        traces = []
        for ids in calibration:
            content, _ = _capture(model, ids)
            traces.append([(k.cpu(), v.cpu()) for k, v in content])
        return [[torch.cat(items) for items in zip(*layer)] for layer in zip(*traces)]

    x, y = capture(sender), capture(receiver)
    rows = len(x[0][0])
    gen = torch.Generator().manual_seed(params.get("seed", 17))
    order = torch.randperm(rows, generator=gen)
    if torch.equal(order, torch.arange(rows)):
        order = order.roll(1)
    maps, shuffled = [], []
    for i, target in enumerate(y):
        source = x[_depth(i, len(x), len(y))]
        actual, control = [], []
        for a, b in zip(source, target):
            a, b = a.to(device), b.to(device)
            actual.append(_solve(a, b, alpha))
            control.append(_solve(a, b[order], alpha))
        maps.append(actual)
        shuffled.append(control)
    return maps, shuffled, rows


def _rotate(model, keys):
    import torch

    # Apply the receiver's own rotary implementation, including any fixed scaling.
    pos = torch.arange(keys.size(2), device=keys.device)[None]
    cos, sin = model.model.rotary_emb(keys, pos)
    a, b = keys.chunk(2, dim=-1)
    return keys * cos[:, None] + torch.cat((-b, a), -1) * sin[:, None]


def _capture(model, tokens):
    """Tap content keys after normalization and before rotary, including projection bias."""
    import torch

    keys, handles = {}, []
    for i, block in enumerate(model.model.layers):
        attn = block.self_attn
        hook = getattr(attn, "k_norm", None) or attn.k_proj

        def save(module, inputs, output, index=i):
            keys[index] = output.reshape(len(tokens), -1)

        handles.append(hook.register_forward_hook(save))
    try:
        cache = model.model(
            input_ids=integrity.ids_for(model, tokens), use_cache=True
        ).past_key_values
    finally:
        for h in handles:
            h.remove()
    native, content = [], []
    for i, layer in enumerate(cache.layers):
        k, v = layer.keys, layer.values
        if k.shape != v.shape or k.size(2) != len(tokens):
            raise ValueError("expected full, uncompressed KV heads")
        raw = keys[i].view(1, len(tokens), k.size(1), k.size(-1)).transpose(1, 2)
        if not torch.equal(_rotate(model, raw), k):
            raise ValueError("rotary reconstruction failed")
        native.append((k, v))
        content.append((keys[i], v.transpose(1, 2).reshape(len(tokens), -1)))
    return content, native


def _translate(source, maps, receiver):
    pairs = []
    heads = receiver.config.num_key_value_heads
    for i, layer in enumerate(maps):
        src = source[_depth(i, len(source), len(maps))]
        k, v = [
            (x.float() @ w + b)
            .to(receiver.dtype)
            .view(1, len(x), heads, -1)
            .transpose(1, 2)
            for x, (w, b) in zip(src, layer)
        ]
        pairs.append((_rotate(receiver, k), v))
    return pairs


def _score(reference, logits, answer):
    import torch

    truth = torch.tensor(answer, device=logits.device)
    logp = reference.double().log_softmax(-1)
    logq = logits.double().log_softmax(-1)
    correct = logits.argmax(-1) == truth
    return {
        "nll": -logq.gather(1, truth[:, None]).mean().item(),
        "kl": (logp.exp() * (logp - logq)).sum(-1).mean().item(),
        "token_accuracy": correct.float().mean().item(),
        "exact_answer": float(correct.all().item()),
    }


def _evaluate(sender, receiver, tests, maps, shuffled, audit):

    rows = {key: [] for key in _METRICS}
    controls = {name: [] for name in ("shuffled", "k_only", "v_only")}

    def regenerate(tokens):
        fresh, _ = _capture(sender, tokens)
        return _translate(fresh, maps, receiver)

    for prefix, branches in tests:
        _, native = _capture(receiver, prefix)
        source, _ = _capture(sender, prefix)
        shared = _translate(source, maps, receiver)
        alternatives = {
            "shuffled": _translate(source, shuffled, receiver),
            "k_only": [(k, v) for (k, _), (_, v) in zip(shared, native)],
            "v_only": [(k, v) for (k, _), (_, v) in zip(native, shared)],
        }
        scores = []
        branch_controls = {name: [] for name in alternatives}
        for query, answer, ref, candidate in audit.compare(
            receiver, prefix, branches, native, shared, regenerate
        ):
            scores.append((_score(ref, ref, answer), _score(ref, candidate, answer)))
            for key, pairs in alternatives.items():
                logits = integrity.suffix(receiver, pairs, len(prefix), query, answer)
                branch_controls[key].append(_score(ref, logits, answer))
        # Queries share a prefix. Bootstrap at the prefix level.
        for name, values in branch_controls.items():
            controls[name].append({k: fmean(v[k] for v in values) for k in rows})
        for key in rows:
            rows[key].append([fmean(pair[i][key] for pair in scores) for i in (0, 1)])
    diagnostics = {
        **audit.report(),
        "controls": {
            name: {k: fmean(s[k] for s in items) for k in rows}
            for name, items in controls.items()
        },
    }
    results = []
    for key, pairs in rows.items():
        unit, higher = _METRICS[key]
        results.append(
            {
                "task": "continuation",
                "metric": key,
                "unit": unit,
                "higher_is_better": higher,
                "n": len(pairs),
                "native": fmean(a for a, _ in pairs),
                "candidate": fmean(b for _, b in pairs),
                "pairs": pairs,
            }
        )
    return results, diagnostics


def run(algorithm_id, params, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    validate(algorithm_id, params)
    if not torch.cuda.is_available():
        raise RuntimeError("content-map evaluation requires a GPU")
    bank = integrity.read_bank(params["bank"], params["bank_sha256"])
    paths = [Path(params[key]).resolve(strict=True) for key in ("sender", "receiver")]
    if paths[0] == paths[1] or not all(p.is_dir() for p in paths):
        raise ValueError("expected distinct local snapshots")
    tokenizers = [
        AutoTokenizer.from_pretrained(p, local_files_only=True, trust_remote_code=False)
        for p in paths
    ]
    models = []
    for path in paths:
        model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=getattr(torch, params.get("dtype", "bfloat16")),
                attn_implementation="sdpa",
            )
            .eval()
            .to("cuda")
        )
        cfg = model.config
        if cfg.model_type not in ("qwen2", "qwen3", "llama") or any(
            kind != "full_attention"
            for kind in (getattr(cfg, "layer_types", None) or [])
        ):
            raise ValueError("requires full-attention Qwen2, Qwen3 or Llama")
        models.append(model)
    return _measure(algorithm_id, params, bank, models, tokenizers)


def _measure(algorithm_id, params, bank, models, tokenizers):
    import torch

    calibration, tests = integrity.prepare(
        bank, tokenizers, min(m.config.max_position_embeddings for m in models)
    )
    with torch.inference_mode():
        maps, shuffled, count = _fit(algorithm_id, params, calibration, *models)
        audit = integrity.Audit(bank["scope"], params["bank_sha256"])
        rows, diagnostics = _evaluate(*models, tests, maps, shuffled, audit)
    diagnostics.update(
        scope=bank["scope"],
        calibration_rows=count,
        bank_sha256=params["bank_sha256"],
        dtype=params.get("dtype", "bfloat16"),
        seed=params.get("seed", 17),
        source_layers=len(models[0].model.layers),
        target_layers=len(models[1].model.layers),
    )
    if algorithm_id == "knlp_ridge":
        diagnostics["alpha"] = params.get("alpha", 1e-4)
    if bank["scope"] == "smoke":
        diagnostics["smoke"] = rows
        rows = []
    return {"rows": rows, "diagnostics": diagnostics}
