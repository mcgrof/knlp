#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reselect the routed experts during generation, with the KV cache kept.

prompt_experts.py chooses, per request, R experts per layer beside an
always-resident set of S, once, from the prompt. A long answer can move
away from the prompt. This script tests whether choosing again every P
tokens helps, when the attention cache of the earlier tokens is kept
and not recomputed under the new set.

Every expert stays resident and a mask per layer restricts the router,
as in prompt_experts.py. The text after the prompt is fixed, so every
arm scores the same tokens: the correct answer of the request and then
the start of another request's prompt (questions with their answers),
cut to --tokens tokens. Two continuations per request:

  same   text from another request of the same domain
  shift  text from a request of the next domain

The measure is the negative log-likelihood of each continuation token,
minus that of the full model on the same token (nats per token).

Arms (S resident experts per layer in all but ``full``):

  full       the full model
  resident   S experts, nothing picked
  fixed      S + R, the R picked once from the prompt question by one
             pass on the resident set (the ``one-shot`` source)
  every-P    as fixed, then every P tokens the R experts are replaced
             by the R with the highest mean router probability over
             the last P tokens, outside the resident set. The
             statistics come from the pass that produced those tokens,
             so reselection adds no pass.
  ahead-P    a diagnostic: the R experts for the next P tokens are
             ranked by the full model's router on those same tokens
  random-P   a control: every P tokens, R random experts
  fixed-all  as fixed, with the R picked from the whole prompt, a
             control for picks that fit the last question only
  sticky-P   as every-P, ranked by the mean over the prompt question
             and every token since, so the set changes less

Outputs per arm and continuation: the mean excess, by token position,
and the experts that enter per reselection (the read it would need).

Usage:
    prompt_reselect.py MODEL_DIR OUT_DIR --configs TUNED.json \
        --domain NAME ITEMS.json --resident NAME POOL.json \
        [--s 24] [--r 8] [--period 8 --period 16 --period 32]
"""

import argparse
import json
import math
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_model, runtime_identity, write_json  # noqa: E402


def mean_ci(v):
    """Mean and half-width of a 95% interval (normal) of a list."""
    m = statistics.mean(v)
    se = statistics.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
    return m, 1.96 * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--domain", nargs=2, action="append", required=True)
    ap.add_argument("--resident", nargs=2, action="append", required=True)
    ap.add_argument("--s", type=int, default=24)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--period", type=int, action="append")
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--requests", type=int, default=32, help="per domain")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    periods = args.period or [8, 16, 32]
    os.makedirs(args.out_dir, exist_ok=True)

    from fused_moe import ConfigTable, install_fused

    model, tok = load_model(args.model_dir)
    layers = model.model.layers
    nl = len(layers)
    res = {"runtime": runtime_identity(), "args": vars(args)}
    res["fused_configs"] = install_fused(model, ConfigTable(args.configs)).source
    n_routed = layers[0].mlp.num_routed
    S, R, T = args.s, args.r, args.tokens
    assert layers[0].mlp.top_k - layers[0].mlp.num_shared <= S

    resident = {}
    for name, path in args.resident:
        with open(path) as fh:
            pool = json.load(fh)
        m = torch.zeros(nl, n_routed, dtype=torch.bool)
        for li in range(nl):
            lay = pool["layers"][str(li)]
            p = lay["avg_probs"][:n_routed]
            order = sorted(range(n_routed), key=lambda e: (-p[e], e))
            keep = set(lay["routed"])
            head = [e for e in order if e in keep]
            m[li, (head + [e for e in order if e not in keep])[:S]] = True
        resident[name] = m.cuda()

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

    live = {"on": False, "stat": [None] * nl}

    def gate_hook(li):
        def hook(mod, inp, out):
            if live["on"]:
                live["stat"][li] = torch.softmax(out[:, :n_routed].float(), dim=-1)

        return hook

    for li, layer in enumerate(layers):
        layer.mlp.gate.register_forward_hook(gate_hook(li))

    def set_mask(mask):
        for li, layer in enumerate(layers):
            layer.mlp.row_mask = None if mask is None else mask[li][None]
            layer.mlp.config_experts = None if mask is None else S + R

    @torch.no_grad()
    def step(ids, mask, past=None):
        """Run ids; return logits [n, V], router probs [layers, n, E], cache."""
        set_mask(mask)
        live["on"] = True
        out = model(
            input_ids=torch.tensor([ids], device="cuda"),
            past_key_values=past,
            use_cache=True,
        )
        live["on"] = False
        return out.logits[0].float(), torch.stack(live["stat"]), out.past_key_values

    def add(base, stat):
        """base plus the R best experts of stat [layers, E] outside it."""
        top = stat.masked_fill(base, -1.0).topk(R, dim=-1).indices
        return base.clone().scatter_(1, top, True)

    gen = torch.Generator().manual_seed(args.seed)

    def random_mask(base):
        return add(base, torch.rand(nl, n_routed, generator=gen).cuda())

    def nll(logits, target):
        lp = torch.log_softmax(logits, dim=-1)
        return (-lp[torch.arange(len(target)), torch.tensor(target).cuda()]).tolist()

    def run(prompt, q, cont, base, arm, full_stat):
        """Per-token NLL of cont and the experts entering per reselection.

        full_stat: the full model's router probs over cont, [layers, T, E].
        """
        kind, _, p = arm.partition("-")
        P = int(p) if p.isdigit() else T
        if kind == "full":
            mask = None
        elif kind == "resident":
            mask = base
        else:
            _, st, _ = step(prompt, base)
            mask = add(base, st[:, 0 if p == "all" else q :].mean(1))
            tot, cnt = st[:, q:].sum(1), st.size(1) - q
            if kind == "ahead":
                mask = add(base, full_stat[:, :P].mean(1))
            elif kind == "random":
                mask = random_mask(base)
        logits, _, past = step(prompt, mask)
        out = nll(logits[-1:], cont[:1])
        enter = []
        for a in range(0, T - 1, P):
            win = cont[a : min(a + P, T - 1)]
            if a and kind in ("every", "sticky", "ahead", "random"):
                if kind == "every":
                    new = add(base, st.mean(1))
                elif kind == "sticky":
                    new = add(base, tot / cnt)
                elif kind == "ahead":
                    new = add(base, full_stat[:, a : a + P].mean(1))
                else:
                    new = random_mask(base)
                enter.append(int((new & ~mask).sum()))
                mask = new
            logits, st, past = step(win, mask, past)
            if kind == "sticky":
                tot, cnt = tot + st.sum(1), cnt + st.size(1)
            out += nll(logits, cont[a + 1 : a + 1 + len(win)])
        assert len(out) == T
        return out, enter

    arms = ["full", "resident", "fixed"]
    for kind in ("every", "ahead", "random", "sticky"):
        arms += [f"{kind}-{p}" for p in periods]
    arms.append("fixed-all")
    conts = ("same", "shift")
    rows = []
    for di, d in enumerate(doms):
        nxt = doms[(di + 1) % len(doms)]
        base = resident[d]
        for k in range(args.requests):
            it = items[d][k]
            prompt = ids_of(it["context"])
            q = question_start(it["context"], prompt)
            row = {"domain": d, "id": it["id"], "prompt_tokens": len(prompt)}
            for c in conts:
                other = items[d][k + 1] if c == "same" else items[nxt][k]
                text = it["choices"][it["gold"]] + "\n\n" + other["context"]
                cont = ids_of(text)[:T]
                assert len(cont) == T, (d, k, c, len(cont))
                _, fs, _ = step(prompt + cont, None)
                fs = fs[:, len(prompt) :]
                per = {}
                for arm in arms:
                    per[arm], ent = run(prompt, q, cont, base, arm, fs)
                    if ent:
                        row.setdefault("enter", {})[f"{c}:{arm}"] = ent
                ref = per["full"]
                row[c] = {
                    a: [x - y for x, y in zip(v, ref)]
                    for a, v in per.items()
                    if a != "full"
                }
                row[c]["full_nll"] = ref
            rows.append(row)
        print(f"{d}: {args.requests} requests done", flush=True)
    set_mask(None)

    # Position ranges: all tokens, and the tokens after the first period
    # of each schedule, where a reselecting arm can differ from ``fixed``.
    def excess(c, arm, lo):
        return [statistics.mean(r[c][arm][lo:]) for r in rows]

    summary = {}
    for c in conts:
        s = {
            "full_nll": statistics.mean(statistics.mean(r[c]["full_nll"]) for r in rows)
        }
        for arm in arms[1:]:
            m, h = mean_ci(excess(c, arm, 0))
            s[arm] = {"excess": m, "ci95": h}
            ent = [x for r in rows for x in r.get("enter", {}).get(f"{c}:{arm}", [])]
            if ent:
                s[arm]["entering_per_reselection"] = statistics.mean(ent)
        for arm in arms[3:]:
            P = arm.split("-")[1]
            lo = int(P) + 1 if P.isdigit() else 17
            d = [a - b for a, b in zip(excess(c, "fixed", lo), excess(c, arm, lo))]
            m, h = mean_ci(d)
            s[arm]["gain_over_fixed"] = m
            s[arm]["gain_ci95"] = h
            s[arm]["fixed_excess_same_tokens"] = statistics.mean(excess(c, "fixed", lo))
            s[arm]["requests_better"] = sum(x > 0 for x in d)
        summary[c] = s
        print(f"{c}: full model {s['full_nll']:.3f} nats per token", flush=True)
        for arm in arms[1:]:
            v = s[arm]
            line = f"  {arm}: excess {v['excess']:+.4f} +- {v['ci95']:.4f}"
            if "gain_over_fixed" in v:
                line += (
                    f", gain over fixed {v['gain_over_fixed']:+.4f} +- "
                    f"{v['gain_ci95']:.4f} (fixed {v['fixed_excess_same_tokens']:+.4f}"
                    f" on the same tokens), better on {v['requests_better']}/"
                    f"{len(rows)}, {v.get('entering_per_reselection', 0):.1f} "
                    "experts enter per reselection"
                )
            print(line, flush=True)
    res.update(summary=summary, arms=arms, rows=rows)
    out = os.path.join(args.out_dir, "prompt-reselect.json")
    write_json(out, res)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
