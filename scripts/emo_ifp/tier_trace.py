#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Record expert routing traces for a three-tier expert store.

A mixture-of-experts model can keep its routed experts in three places:
GPU memory, pinned host memory and a drive. tier_sim.py replays a
routing trace against such a store and counts, per token, the experts
served from each tier. This script produces the trace, and scores the
serving mode that never reads the drive inside a token.

Per request the text is the prompt, the correct answer and then the
start of another request (``same``: same domain, ``shift``: the next
domain), as in prompt_reselect.py, so every arm scores the same tokens.

Recorded for every request and continuation:

  full     the routed experts of the unrestricted model for every
           token of the prompt and the continuation (exact routing: a
           store that fetches every missed expert reproduces it)
  top-N    the router restricted to the N experts per layer that a
           usage profile ranks highest, nothing picked
  bound-N  the router restricted to those N experts plus R experts
           picked for the request from outside the N, chosen again
           every P tokens with the KV cache kept. This is the bounded
           mode: experts outside GPU and host memory enter only at a
           window boundary, so a demand miss costs at most a
           host-memory copy. The recorded weights are the router
           probabilities before the model rounds them.

The profile of a request is a pool file calibrated without the domain
of the request (calibrate_pool.py). The measure of the restricted arms
is the negative log-likelihood per token minus the full model's.

Usage:
    tier_trace.py MODEL_DIR OUT_DIR --configs TUNED.json \
        --domain NAME ITEMS.json --resident NAME POOL.json \
        [--allowed 32 --allowed 48 ...] [--r 8] [--period 16]
"""

import argparse
import json
import os
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_model, runtime_identity, write_json  # noqa: E402
from prompt_reselect import mean_ci  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--domain", nargs=2, action="append", required=True)
    ap.add_argument("--resident", nargs=2, action="append", required=True)
    ap.add_argument("--allowed", type=int, action="append")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--period", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--requests", type=int, default=32, help="per domain")
    args = ap.parse_args()
    allowed_n = args.allowed or [24, 32, 48, 64, 88, 96]
    os.makedirs(args.out_dir, exist_ok=True)

    from fused_moe import ConfigTable, install_fused

    model, tok = load_model(args.model_dir)
    layers = model.model.layers
    nl = len(layers)
    res = {"runtime": runtime_identity(), "args": vars(args)}
    res["fused_configs"] = install_fused(model, ConfigTable(args.configs)).source
    n_routed = layers[0].mlp.num_routed
    k = layers[0].mlp.top_k - layers[0].mlp.num_shared
    R, T, P = args.r, args.tokens, args.period
    assert min(allowed_n) >= k
    res.update(n_routed=n_routed, routed_per_token=k, layers=nl)

    # Profile order per domain: experts by falling mean router
    # probability on calibration text without that domain.
    order, prob = {}, {}
    for name, path in args.resident:
        with open(path) as fh:
            pool = json.load(fh)
        o = torch.zeros(nl, n_routed, dtype=torch.long)
        pr = torch.zeros(nl, n_routed)
        for li in range(nl):
            p = pool["layers"][str(li)]["avg_probs"][:n_routed]
            o[li] = torch.tensor(sorted(range(n_routed), key=lambda e: (-p[e], e)))
            pr[li] = torch.tensor(p)
        order[name], prob[name] = o, pr

    def top_mask(name, n):
        m = torch.zeros(nl, n_routed, dtype=torch.bool)
        m.scatter_(1, order[name][:, :n], True)
        return m.cuda()

    items = {}
    for name, path in args.domain:
        with open(path) as fh:
            items[name] = json.load(fh)["items"][: args.requests + 1]
        assert len(items[name]) == args.requests + 1, name
    doms = list(items)

    def ids_of(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    def question_start(context, ids):
        cut = context.rfind("Question:")
        q = len(ids_of(context[:cut])) if cut > 0 else 0
        return min(max(q, 1), len(ids) - 1)

    live = {"on": False, "raw": [None] * nl}

    def gate_hook(li):
        def hook(mod, inp, out):
            if live["on"]:
                live["raw"][li] = out[:, :n_routed].float()

        return hook

    for li, layer in enumerate(layers):
        layer.mlp.gate.register_forward_hook(gate_hook(li))

    def set_mask(mask):
        for li, layer in enumerate(layers):
            layer.mlp.row_mask = None if mask is None else mask[li][None]
            layer.mlp.config_experts = None if mask is None else int(mask[li].sum())

    @torch.no_grad()
    def step(ids, mask, past=None):
        """Run ids. Return logits, unmasked router probs [layers, n, E],
        the routed ids and weights [layers, n, k] under mask, the cache."""
        set_mask(mask)
        live["on"] = True
        out = model(
            input_ids=torch.tensor([ids], device="cuda"),
            past_key_values=past,
            use_cache=True,
        )
        live["on"] = False
        raw = torch.stack(live["raw"])
        st = torch.softmax(raw, dim=-1)
        if mask is not None:
            raw = raw.masked_fill(~mask[:, None, :], float("-inf"))
        w, ids_r = torch.softmax(raw, dim=-1).topk(k, dim=-1)
        return out.logits[0].float(), st, ids_r, w, out.past_key_values

    def add(base, stat):
        top = stat.masked_fill(base, -1.0).topk(R, dim=-1).indices
        return base.clone().scatter_(1, top, True)

    def nll(logits, target):
        lp = torch.log_softmax(logits, dim=-1)
        return (-lp[torch.arange(len(target)), torch.tensor(target).cuda()]).tolist()

    def u8(t):
        return t.to(torch.uint8).cpu().numpy()

    def run_bound(prompt, q, cont, base):
        """NLL of cont; routed ids of the decode steps; picks per window."""
        _, st, _, _, _ = step(prompt, base)
        mask = add(base, st[:, q:].mean(1))
        logits, _, pid, _, past = step(prompt, mask)
        out = nll(logits[-1:], cont[:1])
        ids_all, picks = [], [u8((mask & ~base).nonzero()[:, 1].view(nl, R))]
        for a in range(0, T - 1, P):
            win = cont[a : min(a + P, T - 1)]
            if a:
                mask = add(base, st.mean(1))
                picks.append(u8((mask & ~base).nonzero()[:, 1].view(nl, R)))
            logits, st, ids_r, _, past = step(win, mask, past)
            ids_all.append(ids_r)
            out += nll(logits, cont[a + 1 : a + 1 + len(win)])
        assert len(out) == T
        return out, u8(pid), u8(torch.cat(ids_all, dim=1)), np.stack(picks)

    arrays, rows = {}, []
    for name in doms:
        arrays[f"profile/{name}/order"] = u8(order[name])
        arrays[f"profile/{name}/prob"] = prob[name].numpy().astype(np.float32)
    for di, d in enumerate(doms):
        nxt = doms[(di + 1) % len(doms)]
        masks = {n: top_mask(d, n) for n in allowed_n}
        for kk in range(args.requests):
            it = items[d][kk]
            prompt = ids_of(it["context"])
            q = question_start(it["context"], prompt)
            for c in ("same", "shift"):
                other = items[d][kk + 1] if c == "same" else items[nxt][kk]
                text = it["choices"][it["gold"]] + "\n\n" + other["context"]
                cont = ids_of(text)[:T]
                assert len(cont) == T, (d, kk, c, len(cont))
                key = f"r{len(rows)}"
                seq = prompt + cont[:-1]
                tgt = slice(len(prompt) - 1, len(seq))
                logits, _, ids_r, w, _ = step(seq, None)
                ref = nll(logits[tgt], cont)
                arrays[f"{key}/full_ids"] = u8(ids_r)
                arrays[f"{key}/full_w"] = w.cpu().numpy().astype(np.float16)
                row = {
                    "key": key,
                    "domain": d,
                    "cont": c,
                    "id": it["id"],
                    "prompt_tokens": len(prompt),
                    "question_start": q,
                    "full_nll": statistics.mean(ref),
                    "excess": {},
                }
                for n, m in masks.items():
                    logits, _, ids_r, _, _ = step(seq, m)
                    v = nll(logits[tgt], cont)
                    row["excess"][f"top-{n}"] = statistics.mean(
                        x - y for x, y in zip(v, ref)
                    )
                    arrays[f"{key}/top-{n}_ids"] = u8(ids_r)
                    v, pid, did, picks = run_bound(prompt, q, cont, m)
                    row["excess"][f"bound-{n}"] = statistics.mean(
                        x - y for x, y in zip(v, ref)
                    )
                    arrays[f"{key}/bound-{n}_prompt_ids"] = pid
                    arrays[f"{key}/bound-{n}_ids"] = did
                    arrays[f"{key}/bound-{n}_picks"] = picks
                rows.append(row)
        print(f"{d}: {args.requests} requests done", flush=True)
    set_mask(None)

    summary = {}
    for c in ("same", "shift"):
        sel = [r for r in rows if r["cont"] == c]
        s = {"full_nll": statistics.mean(r["full_nll"] for r in sel)}
        print(f"{c}: full model {s['full_nll']:.3f} nats per token", flush=True)
        for arm in rows[0]["excess"]:
            m, h = mean_ci([r["excess"][arm] for r in sel])
            s[arm] = {"excess": m, "ci95": h}
            print(f"  {arm}: excess {m:+.4f} +- {h:.4f}", flush=True)
        summary[c] = s
    res.update(summary=summary, rows=rows, allowed=allowed_n)
    np.savez_compressed(os.path.join(args.out_dir, "tier-trace.npz"), **arrays)
    out = os.path.join(args.out_dir, "tier-trace.json")
    write_json(out, res)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
