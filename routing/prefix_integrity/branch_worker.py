# SPDX-License-Identifier: GPL-2.0
"""Isolated tensor worker for branch_replay. Read one local job from stdin."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
import transformers


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _build_model(model_dir, device, seed):
    from transformers import AutoConfig, LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    if model_dir:
        config = AutoConfig.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False
        )
        if config.model_type != "llama" or config.vocab_size < 128:
            raise ValueError("expected a local Llama checkpoint with >=128 tokens")
        return (
            LlamaForCausalLM.from_pretrained(
                model_dir,
                local_files_only=True,
                use_safetensors=True,
                attn_implementation="eager",
                dtype="auto",
            )
            .to(device)
            .eval()
        )
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = LlamaForCausalLM(config)
    model.set_attn_implementation("eager")
    return model.to(device).eval()


def _sdk_tensor(cache):
    """Convert Llama [batch, head, token, dim] layers to [2, L, T, H*D]."""

    return torch.stack(
        [
            torch.stack(
                [
                    getattr(layer, name)[0].transpose(0, 1).flatten(1)
                    for layer in cache.layers
                ]
            )
            for name in ("keys", "values")
        ]
    ).contiguous()


def _decode(model, packed, logical_length, query_id):
    from transformers import DynamicCache

    cache = DynamicCache()
    heads = model.config.num_key_value_heads
    for layer in range(packed.shape[1]):
        rows = packed[:, layer].reshape(2, packed.shape[2], heads, -1)
        k, v = rows.transpose(1, 2).unbind()
        cache.update(k.unsqueeze(0), v.unsqueeze(0), layer)
    # Teacher-force two suffix tokens. Keep logical RoPE positions, even
    # though the attention window is physically shorter after selection.
    output = model(
        input_ids=torch.tensor([[query_id, 99]], device=packed.device),
        position_ids=torch.tensor(
            [[logical_length, logical_length + 1]], device=packed.device
        ),
        cache=cache,
        use_cache=True,
    )
    continuation = _sdk_tensor(output.cache)[:, :, -2:]
    return output.logits.float(), continuation


def _max_delta(a, b):
    return (a.float() - b.float()).abs().max().item()


def _run_model(directory, model, positions, backend, policy_path, model_name):

    device = next(model.parameters()).device
    prefix = torch.arange(64, device=device).unsqueeze(0)

    def prefill():
        return _sdk_tensor(model(input_ids=prefix, use_cache=True).cache)

    dense = prefill()
    layers, tokens = dense.shape[1:3]
    heads = model.config.num_key_value_heads
    path = directory / "dense.kv"
    if backend == "lmcache":
        from lmcache.integration.vllm.experimental.prefix_cow import (
            DenseSnapshot,
            copy_selected_pages,
            select_private_kv,
        )
        from lmcache.integration.vllm.experimental.prefix_integrity import PIAReport
        from lmcache.integration.vllm.experimental.prefix_policy import (
            PrefixRoute,
            prefix_route,
        )

        # Pin only this throwaway, local trial. No serving config is installed.
        policy = PIAReport.load(policy_path, model_name, _sha(policy_path))
        request = {
            "lmcache.token_drop": {
                "algorithm": "query_aware",
                "config": {"budget_k": 8},
            }
        }
        if prefix_route(policy, request) is not PrefixRoute.RESTORE_ONLY:
            raise RuntimeError("consumer did not admit the exact read-only experiment")
        if (
            prefix_route(PIAReport.load(policy_path, model_name), request)
            is not PrefixRoute.PRIVATE
        ):
            raise RuntimeError("unapproved selector was admitted")
        snapshot = DenseSnapshot.publish(path, dense.cpu())
        fork = snapshot.fork

        def select(branch, indices):
            pos = indices[None, :, None].expand(layers, -1, heads)
            selected = select_private_kv(branch.to(device), pos)
            if selected.logical_length != tokens or not torch.equal(
                selected.positions, pos
            ):
                raise RuntimeError("logical position loss")
            # Compare the SDK gather with the disjoint paged-worker copy.
            # The first 16 physical blocks hold the original 64 rows.
            size = 4
            width = selected.kv.shape[-1] // heads
            slots = torch.arange(tokens, device=device)
            private = torch.arange(indices.numel(), device=device) + tokens
            for layer in range(layers):
                cache = torch.zeros(
                    ((tokens + indices.numel()) // size, 2, size, heads, width),
                    device=device,
                    dtype=dense.dtype,
                )
                cache[: tokens // size].copy_(
                    branch[:, layer].reshape(2, -1, size, heads, width).transpose(0, 1)
                )
                copy_selected_pages(cache, slots, private, pos[layer])
                restored = cache.transpose(0, 1).reshape(2, -1, width * heads)
                if not torch.equal(
                    restored[:, :tokens], dense[:, layer]
                ) or not torch.equal(restored[:, tokens:], selected.kv[:, layer]):
                    raise RuntimeError(
                        "paged copy diverged from dense source or SDK gather"
                    )
            return selected.kv

    else:
        with path.open("xb") as stream:
            stream.write(memoryview(dense.cpu().view(torch.uint8).numpy()).cast("B"))

        def fork():
            # MAP_PRIVATE. The tensor remains writable without file writeback.
            return torch.from_file(
                str(path), shared=False, size=dense.numel(), dtype=dense.dtype
            ).view_as(dense)

        def select(branch, indices):
            return branch.to(device).index_select(2, indices)

    original = _sha(path)
    indices = [torch.tensor(x, device=device) for x in positions]
    directions = []
    for first, second in [(0, 1), (1, 0)]:
        a, b = fork(), fork()
        stale = select(a, indices[first])
        _decode(model, stale, tokens, 80 + first)
        # Destructive compaction or scratch writes must never reach B.
        a.zero_()
        fresh_dense = prefill()
        fresh = fresh_dense.index_select(2, indices[second])
        current = select(b, indices[second])
        reopened = select(fork(), indices[second])
        query = 80 + second
        reference, expected_kv = _decode(model, fresh, tokens, query)
        restored, actual_kv = _decode(model, current, tokens, query)
        contaminated, stale_kv = _decode(model, stale, tokens, query)
        full, _ = _decode(model, fresh_dense, tokens, query)
        directions.append(
            {
                "order": "A then B" if first == 0 else "B then A",
                "selected_kv_equal": torch.equal(fresh, current)
                and torch.equal(reopened, fresh),
                "fresh_logit_max_abs": _max_delta(restored, reference),
                "fresh_continuation_max_abs": _max_delta(actual_kv, expected_kv),
                "stale_logit_max_abs": _max_delta(contaminated, reference),
                "stale_continuation_max_abs": _max_delta(stale_kv, expected_kv),
                "dense_vs_selected_logit_max_abs": _max_delta(full, reference),
            }
        )
    intact = _sha(path) == original and torch.equal(fork(), dense.cpu())
    passed = intact and all(
        d["selected_kv_equal"]
        and d["fresh_logit_max_abs"] == 0
        and d["fresh_continuation_max_abs"] == 0
        and d["stale_logit_max_abs"] > 0
        for d in directions
    )
    return {
        "status": "PASS" if passed else "CHECK",
        "directions": directions,
        "base_sha256": original,
        "base_unchanged": intact,
        "paged_copy_checked": backend == "lmcache",
        "prefix_tokens": tokens,
        "kept_tokens": len(positions[0]),
        "positions": positions,
        "shape": list(dense.shape),
        "dtype": str(dense.dtype),
    }


def main():
    job = json.load(sys.stdin)
    directory = Path.cwd()
    policy_path = directory / "pia.json"
    device, seed = job["device"], job["seed"]
    model_dir, backend = job["model_dir"], job["backend"]
    positions, name = job["positions"], job["name"]
    with torch.inference_mode():
        model = _build_model(model_dir, device, seed)
        result = _run_model(directory, model, positions, backend, policy_path, name)
    result.update(
        {
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "policy_sha256": _sha(policy_path),
        }
    )
    (directory / "tensor.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
