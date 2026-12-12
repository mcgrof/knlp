# SPDX-License-Identifier: GPL-2.0
"""Compare a real KnormPress GPU reference with a restored, privately gathered branch."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from kvpress import KnormPress
from kvpress.utils import compute_n_kept
from transformers import AutoModelForCausalLM, DynamicCache
from lmcache.integration.vllm.experimental.prefix_cow import (
    DenseSnapshot,
    select_private_kv,
    copy_selected_pages,
)


def digest(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def pack_cache(cache):
    return torch.stack(
        [
            torch.stack(
                [
                    getattr(layer, field)[0].transpose(0, 1).flatten(1)
                    for layer in cache.layers
                ]
            )
            for field in ("keys", "values")
        ]
    ).contiguous()


def as_cache(packed, heads):
    cache = DynamicCache()
    for layer in range(packed.shape[1]):
        k, v = packed[:, layer].reshape(2, packed.shape[2], heads, -1).transpose(1, 2)
        cache.update(k.unsqueeze(0), v.unsqueeze(0), layer)
    return cache


def gather_pages(dense, positions):
    """Copy all layers into disjoint NHD pages and wait for the issuing stream."""
    length = dense.shape[2]
    keep, heads = positions.shape[1:]
    staged = []
    size = 16
    source_blocks = (length + size - 1) // size
    private_blocks = (keep + size - 1) // size
    source = torch.arange(length, device=dense.device)
    destination = torch.arange(keep, device=dense.device) + source_blocks * size
    for layer in range(dense.shape[1]):
        rows = dense[:, layer].reshape(2, length, heads, -1).transpose(0, 1)
        pages = torch.zeros(
            source_blocks + private_blocks,
            2,
            size,
            heads,
            rows.shape[-1],
            dtype=dense.dtype,
            device=dense.device,
        )
        pages[source // size, :, source % size] = rows
        copy_selected_pages(pages, source, destination, positions[layer])
        assert torch.equal(pages[source // size, :, source % size], rows)
        staged.append(pages[destination // size, :, destination % size].transpose(0, 1))
    fence = torch.cuda.Event()
    fence.record()
    fence.synchronize()
    from_pages = torch.stack(staged, dim=1)
    return from_pages


@torch.inference_mode()
def run(model_path, dtype_name="float32"):
    if not __debug__:
        raise RuntimeError("Run the validation with Python assertions enabled")
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=getattr(torch, dtype_name),
            attn_implementation="eager",
        )
        .to("cuda")
        .eval()
    )
    heads = model.config.num_key_value_heads
    prefix = torch.arange(32, 160, device="cuda").unsqueeze(0)
    suffix = torch.tensor([[80, 99]], device="cuda")
    results = []
    selected_sets = {}

    def prefill():
        return model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values

    def query(cache, ids):
        return model(
            input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1
        ).past_key_values

    def decode(cache, length):
        positions = torch.arange(
            length, length + suffix.shape[1], device="cuda"
        ).unsqueeze(0)
        result = model(
            input_ids=suffix,
            past_key_values=cache,
            position_ids=positions,
            use_cache=True,
        )
        return result.logits, pack_cache(result.past_key_values)[:, :, -2:]

    with TemporaryDirectory() as tmp:
        snapshot = DenseSnapshot.publish(
            Path(tmp) / "dense", pack_cache(prefill()).cpu()
        )
        for ratio in (0.0, 0.5):
            press = KnormPress(compression_ratio=ratio)
            for label in ("A", "B", "B", "A"):
                ids = (
                    torch.arange(
                        160 if label == "A" else 224, 176 if label == "A" else 240
                    )
                    .cuda()
                    .unsqueeze(0)
                )
                fresh = query(prefill(), ids)
                restored = query(as_cache(snapshot.fork().cuda(), heads), ids)
                dense = pack_cache(restored)
                length = dense.shape[2]
                keep = compute_n_kept(length, ratio)
                reference = DynamicCache()
                all_indices = []
                for i, layer in enumerate(fresh.layers):
                    attn = model.model.layers[i].self_attn
                    ref_k, ref_v = press.compress(
                        attn, None, layer.keys, layer.values, None, {}
                    )
                    reference.update(ref_k, ref_v, i)
                    candidate = restored.layers[i]
                    if ratio:
                        scores = press.score(
                            attn, None, candidate.keys, candidate.values, None, {}
                        )
                        indices = scores.topk(keep, dim=-1).indices[0].T
                    else:
                        indices = torch.arange(keep, device="cuda")[:, None].expand(
                            -1, heads
                        )
                    all_indices.append(indices)
                ordered = torch.stack(all_indices)
                positions, order = ordered.sort(dim=1)
                selected_sets[(ratio, label)] = positions.clone()
                private = select_private_kv(dense, positions)
                gathered = private.kv.reshape(2, len(all_indices), keep, heads, -1)
                from_pages = gather_pages(dense, positions)
                assert torch.equal(from_pages, gathered)
                gathered = from_pages
                inverse = order.argsort(dim=1)[None, ..., None].expand_as(gathered)
                packed = gathered.gather(2, inverse).flatten(-2)
                selected_equal = torch.equal(packed, pack_cache(reference))
                ref_scores, ref_kv = decode(reference, length)
                scores, kv = decode(as_cache(packed, heads), length)
                row = dict(
                    query=label,
                    drop_fraction=ratio,
                    kept=keep,
                    selection_sha256=digest(ordered),
                    selected_kv_equal=selected_equal,
                    continuation_max_abs=(ref_kv - kv).abs().max().item(),
                    logits_max_abs=(ref_scores - scores).abs().max().item(),
                )
                assert (
                    selected_equal
                    and row["logits_max_abs"] == row["continuation_max_abs"] == 0
                ), row
                results.append(row)
        assert digest(snapshot.fork()) == snapshot.sha256
    for ratio in (0.0, 0.5):
        subset = [r for r in results if r["drop_fraction"] == ratio]
        assert subset[0] == subset[3] and subset[1] == subset[2]
    a, b = (selected_sets[(0.5, k)] for k in ("A", "B"))
    changed = sum(
        not torch.equal(a[layer, :, head], b[layer, :, head])
        for layer in range(a.shape[0])
        for head in range(a.shape[2])
    )
    assert changed > 0
    return dict(
        changed_layer_head_sets=changed,
        total_layer_head_sets=a.shape[0] * a.shape[2],
        selector_sources={
            fn.__qualname__: hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
            for fn in (KnormPress.score, KnormPress.compress, compute_n_kept)
        },
        model_revision=model_path.name,
        model_type=model.config.model_type,
        dtype=dtype_name,
        packages={
            k: importlib.metadata.version(k)
            for k in ("kvpress", "torch", "transformers")
        },
        shared_prefix_id_range_inclusive=[32, 159],
        base_sha256=snapshot.sha256,
        unchanged=True,
        results=results,
        gpu=torch.cuda.get_device_name(),
        paged_copy_layers=model.config.num_hidden_layers,
        scope="Offline GPU comparison using the installed selector and real model weights. Explicit logical decode positions. No vLLM worker activation.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.dtype), indent=2))
