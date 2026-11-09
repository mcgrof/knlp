# SPDX-License-Identifier: MIT
"""Row statistics of compact prefixes on actual records.

For every source record of the named families this measures, per
reader layer and head:

- the compactor's first routing step: the mean largest attention weight
  of a latent row over the source rows, the mean entropy of that
  attention (also as a fraction of log(rows)), and the mean distance in
  positions between a latent row and the source row it attends most;
- the root-mean-square size of each arm's non-sink output keys and
  values over the size of the non-sink source keys and values;
- for a trained compactor, the size of its output's difference from the
  untrained compactor's output on the same source, over the size of the
  untrained output.

Each statistic is stored as its mean, minimum and maximum over the
sources, as [layers][heads] arrays.

usage: python -m research.kv_compactor.rowstats --manifest m.json
           --split dev --families dev-0000,dev-0001
           --builtin recent,uniform,untrained_v2,untrained_v2_nonorm
           [--arm name=checkpoint ...] --out rowstats.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from . import kvpath as K
from .qualify import system_block
from .train import build_arm, load_reader


def _rms(x):
    """Root mean square over rows and dimensions: [1, H, R, d] -> [H]."""
    return x[0].float().pow(2).mean((-1, -2)).sqrt()


def size_ratios(out: K.Prefix, source: K.Prefix):
    """Non-sink output size over non-sink source size, [layers][heads]
    for keys and for values. A rotation keeps a key row's size."""
    keys, values = [], []
    for (k, v), (sk, sv) in zip(out.layers, source.layers):
        keys.append((_rms(k[:, :, 1:]) / _rms(sk[:, :, 1:])).tolist())
        values.append((_rms(v[:, :, 1:]) / _rms(sv[:, :, 1:])).tolist())
    return keys, values


def relative_change(out: K.Prefix, base: K.Prefix):
    """|out - base| / |base| over the non-sink rows, [layers][heads]."""

    def one(a, b):
        a, b = a[0, :, 1:].float(), b[0, :, 1:].float()
        return ((a - b).pow(2).sum((-1, -2)) / b.pow(2).sum((-1, -2))).sqrt().tolist()

    keys = [one(k, bk) for (k, _), (bk, _) in zip(out.layers, base.layers)]
    values = [one(v, bv) for (_, v), (_, bv) in zip(out.layers, base.layers)]
    return keys, values


@torch.no_grad()
def routing(compactor: K.Compactor, source: K.Prefix):
    """The first routing step on one source: per layer and head, the
    mean peak weight, mean entropy and mean peak distance."""
    still = compactor._still
    n = source.rows
    pos = torch.arange(1, n, device=source.layers[0][0].device)
    peak, entropy, offset = [], [], []
    for layer, (k, v) in zip(compactor.layers, source.layers):
        dtype = next(layer.parameters()).dtype
        k_src = still.apply_rope(
            k[0, :, 1:].to(dtype), pos, compactor.theta, inverse=True
        )
        a = layer.first_cross_attn(k_src, v[0, :, 1:].to(dtype), pos)
        lat = torch.linspace(float(pos[0]), float(pos[-1]), layer.t, device=a.device)
        top = a.max(-1)
        peak.append(top.values.mean(-1).tolist())
        entropy.append((-(a * a.clamp_min(1e-30).log()).sum(-1)).mean(-1).tolist())
        offset.append((pos[top.indices].float() - lat).abs().mean(-1).tolist())
    return peak, entropy, offset


def spread(samples):
    """Mean, minimum and maximum over sources of [layers][heads] lists."""
    t = torch.tensor(samples, dtype=torch.float64)
    return {
        "mean": t.mean(0).tolist(),
        "min": t.amin(0).tolist(),
        "max": t.amax(0).tolist(),
        "overall_mean": float(t.mean()),
        "overall_min": float(t.min()),
        "overall_max": float(t.max()),
        "layer_mean": t.mean((0, 2)).tolist(),
    }


@torch.no_grad()
def measure(model, tok, fams, arms):
    """``arms`` maps a name to a module; the untrained compactor, when
    present under "untrained_v2", is the reference for trained ones."""
    base_arm = arms.get("untrained_v2")
    acc = {name: {} for name in arms}
    rows = []
    for fam in fams:
        for version in fam["versions"]:
            source = K.full_prefix(model, system_block(tok, version["record"]))
            rows.append(source.rows)
            base = base_arm(source) if base_arm is not None else None
            for name, arm in arms.items():
                out = arm(source)
                stats = acc[name]
                keys, values = size_ratios(out, source)
                stats.setdefault("key_size_over_source", []).append(keys)
                stats.setdefault("value_size_over_source", []).append(values)
                inner = arm.compactor if isinstance(arm, K.WithoutFinalNorm) else arm
                if isinstance(inner, K.Compactor):
                    peak, entropy, offset = routing(inner, source)
                    scale = math.log(source.rows - 1)
                    stats.setdefault("routing_peak", []).append(peak)
                    stats.setdefault("routing_entropy", []).append(entropy)
                    stats.setdefault("routing_entropy_over_log_rows", []).append(
                        [[e / scale for e in layer] for layer in entropy]
                    )
                    stats.setdefault("routing_peak_distance", []).append(offset)
                if base is not None and isinstance(arm, K.Compactor):
                    if arm is not base_arm:
                        keys, values = relative_change(out, base)
                        stats.setdefault("key_change_from_untrained", []).append(keys)
                        stats.setdefault("value_change_from_untrained", []).append(
                            values
                        )
    return rows, {
        name: {k: spread(v) for k, v in stats.items()} for name, stats in acc.items()
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--families", required=True)
    ap.add_argument("--builtin", default=",".join(K.BUILTIN))
    ap.add_argument("--arm", action="append", default=[], help="name=checkpoint")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, _ = load_reader(args.model, args.revision, args.device)
    keep = args.families.split(",")
    fams = [f for f in manifest["splits"][args.split] if f["family_id"] in set(keep)]
    assert [f["family_id"] for f in fams] == keep, "families not in split order"
    arms = K.builtin_arms(
        model.config, args.slots, args.device, args.builtin.split(",")
    )
    for spec in args.arm:
        name, path = spec.split("=", 1)
        state = torch.load(path, map_location="cpu")
        arm = build_arm(
            state["arm"],
            model,
            tok,
            manifest,
            args.slots,
            args.device,
            state.get("init_version", "v1"),
        )
        arm.load_state_dict(state["state"])
        arms[name] = arm.eval()
    t0 = time.time()
    rows, stats = measure(model, tok, fams, arms)
    result = {
        "manifest_digest": manifest["digest"],
        "split": args.split,
        "families": keep,
        "sources": len(rows),
        "source_rows": rows,
        "layout": "[layers][heads]; mean, min and max are over the sources",
        "seconds": time.time() - t0,
        "arms": stats,
    }
    Path(args.out).write_text(json.dumps(result))
    for name, s in stats.items():
        print(name, json.dumps({k: round(v["overall_mean"], 4) for k, v in s.items()}))


if __name__ == "__main__":
    main()
