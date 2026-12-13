# SPDX-License-Identifier: MIT
"""Shared-prefix isolation for full KV transfer on aligned token IDs."""

import hashlib
import json
from pathlib import Path
import re


def validate(params):
    if "prefix_bank" not in params and "prefix_bank_sha256" not in params:
        return
    name = params.get("prefix_bank")
    digest = params.get("prefix_bank_sha256")
    if not isinstance(name, str) or "\x00" in name or not Path(name).is_absolute():
        raise ValueError("expected an absolute path to the prefix bank")
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("a SHA-256 bank digest is required")


def read_bank(name, digest):
    data = Path(name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("bank digest mismatch")
    bank = json.loads(data)
    if set(bank) != {"scope", "calibration", "test"} or bank["scope"] not in (
        "smoke",
        "held_out",
    ):
        raise ValueError("bank needs scope, calibration and test")
    return bank


def prepare(bank, tokenizers, limit):
    def encode(text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected non-empty text")
        left, right = [tok.encode(text, add_special_tokens=False) for tok in tokenizers]
        if not left or left != right or len(left) > limit:
            raise ValueError("token alignment or context length check failed")
        return tuple(left)

    if not isinstance(bank["calibration"], list) or not isinstance(bank["test"], list):
        raise ValueError("expected lists for both splits")
    calibration = [encode(doc) for doc in bank["calibration"]]
    seen = set(calibration)
    if len(calibration) != len(seen) or len(seen) < 2 or not bank["test"]:
        raise ValueError("use distinct calibration documents and a nonempty test split")
    tests = []
    for row in bank["test"]:
        text = row["prefix"]
        prefix = encode(text)
        if prefix in seen or not isinstance(row["branches"], list):
            raise ValueError("duplicate or invalid evaluation prefix")
        seen.add(prefix)
        branches = []
        for branch in row["branches"]:
            q, a = branch["query"], branch["answer"]
            query, answer = encode(q), encode(a)
            if (
                encode(text + q) != prefix + query
                or encode(text + q + a) != prefix + query + answer
            ):
                raise ValueError("tokenizer merges across a frozen boundary")
            branches.append((query, answer))
        if len(branches) < 2 or len(set(q for q, _ in branches)) != len(branches):
            raise ValueError("each prefix needs at least two distinct queries")
        tests.append((prefix, branches))
    return calibration, tests


def ids_for(model, tokens):
    import torch

    return torch.tensor([tokens], dtype=torch.long, device=model.device)


def _restore(pairs):
    from safetensors.torch import load, save

    tensors = {str(i): t.contiguous() for i, t in enumerate(_tensors(pairs))}
    restored = load(save(tensors))
    return [
        (
            restored[str(i)].to(tensors[str(i)].device),
            restored[str(i + 1)].to(tensors[str(i + 1)].device),
        )
        for i in range(0, len(tensors), 2)
    ]


def _tensors(pairs):
    return [t for pair in pairs for t in pair]


def suffix(model, pairs, prefix_length, query, answer):
    import torch
    from transformers import DynamicCache

    # Each request owns the DynamicCache wrapper. Its prefix tensors are shared.
    if len(pairs) != model.config.num_hidden_layers:
        raise ValueError("invalid injected layer count")
    cache = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        if k.size(2) != prefix_length or k.shape != v.shape:
            raise ValueError("invalid injected prefix")
        cache.update(k, v, i)
    suffix = ids_for(model, query + answer[:-1])
    pos = torch.arange(
        prefix_length, prefix_length + suffix.size(1), device=model.device
    )[None]
    hidden = model.model(
        input_ids=suffix, position_ids=pos, past_key_values=cache, use_cache=True
    )
    if hidden.past_key_values.get_seq_length() != prefix_length + suffix.size(1):
        raise ValueError("decoder consumed an unexpected number of tokens")
    logits = model.lm_head(hidden.last_hidden_state[:, -len(answer) :])[0].float()
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite answer logits")
    return logits


class Audit:
    """Accumulate exact comparisons. Keep quality separate from replay correctness."""

    def __init__(self, scope, sha):
        self.prefixes = self.branches = 0
        self.mutated = self.mismatch = self.rebuild_mismatch = False
        self.restore_max = self.branch_max = 0.0
        self.scope, self.sha = scope, sha

    def compare(self, model, prefix, branches, native, shared, regenerate):
        import torch

        if len(set(q for q, _ in branches)) < 2:
            raise ValueError("insufficient branch evidence")
        self.prefixes += 1
        restored = _restore(native)
        self.mismatch |= any(
            not torch.equal(a, b)
            for a, b in zip(_tensors(native), _tensors(restored), strict=True)
        )
        frozen = [t.clone() for t in _tensors(shared)]
        for query, answer in branches:

            def replay(pairs):
                return suffix(model, pairs, len(prefix), query, answer)

            ref = replay(native)
            self.restore_max = max(
                self.restore_max, (ref - replay(restored)).abs().max().item()
            )
            candidate = replay(shared)
            regenerated = regenerate(list(prefix))
            self.rebuild_mismatch |= any(
                not torch.equal(a, b)
                for a, b in zip(frozen, _tensors(regenerated), strict=True)
            )
            isolated = replay(regenerated)
            del regenerated
            self.branch_max = max(
                self.branch_max, (candidate - isolated).abs().max().item()
            )
            self.mutated |= any(
                not torch.equal(a, b)
                for a, b in zip(frozen, _tensors(shared), strict=True)
            )
            self.branches += 1
            yield query, answer, ref, candidate

    def report(self):
        if not self.prefixes or self.branches < 2 * self.prefixes:
            raise ValueError("incomplete branch evidence")
        return {
            "native_restore": {
                "status": (
                    "pass" if not self.mismatch and self.restore_max == 0 else "fail"
                ),
                "tensor_mismatch": self.mismatch,
                "max_logit_error": self.restore_max,
            },
            "prefix_integrity": {
                "status": (
                    "pass"
                    if not self.mutated
                    and not self.rebuild_mismatch
                    and self.branch_max == 0
                    else "fail"
                ),
                "scope": self.scope,
                "bank_sha256": self.sha,
                "prefixes": self.prefixes,
                "branches": self.branches,
                "mutated": self.mutated,
                "rebuilt_tensor_mismatch": self.rebuild_mismatch,
                "max_logit_error": self.branch_max,
            },
        }


def check(model, tokenizers, prefix_function, params):
    """Run an optional paired branch bank through an existing transfer function."""
    validate(params)
    if "prefix_bank" not in params:
        return {}
    import torch

    sha = params["prefix_bank_sha256"]
    bank = read_bank(params["prefix_bank"], sha)
    _, tests = prepare(bank, tokenizers, model.config.max_position_embeddings)
    audit = Audit(bank["scope"], sha)
    with torch.inference_mode():
        for prefix, branches in tests:
            cache = model.model(
                input_ids=ids_for(model, prefix), use_cache=True
            ).past_key_values
            native = [(layer.keys, layer.values) for layer in cache.layers]
            shared = prefix_function(list(prefix))
            for _ in audit.compare(
                model, prefix, branches, native, shared, prefix_function
            ):
                pass
    return audit.report()
