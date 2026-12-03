#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Expert sets chosen per prompt: an always-resident set plus a few routed.

An expert pool is one fixed set of routed experts per layer, calibrated
for a domain. When the pools of every domain do not fit on the GPU
together, the server must choose which experts to hold for each request.
This script tests the quality side of one answer, the design Apple
describes for its on-device model: a set of experts that is always
resident and a small set chosen for each prompt (the routed set), read
from storage only when a request needs it.

The released checkpoint is not trained for this. The script emulates the
design: all experts stay resident, and each request gets a mask over
them, so its router chooses only among its resident and routed sets.
The outputs are the answer scores of every arm and the sets themselves.
Read counts, waits and memory come from a replay of the saved sets.

A server is one ranked list of routed experts per layer, read from a pool
file written by calibrate_pool.py (its ``avg_probs``). The first S
experts of the list are the always-resident set. A family maps each
domain to the server whose calibration left that domain out, so a
request is scored on a list that never saw its domain.

An arm is VIEW:S+R[:SOURCE[:TEXT]] or the word ``menu``.

  VIEW    a server name (one list for every request) or a family name
  S       always-resident experts per layer
  R       experts chosen per request, per layer, outside the resident set
  SOURCE  how the R experts are chosen (required when R > 0)
  TEXT    the prompt positions the choice reads (default ``question``)

Sources:

  layerwise      each layer ranks by its own router statistics, in a pass
                 over the prompt alone, with the earlier layers already
                 restricted to their chosen sets
  one-shot       every layer ranks by the statistics of one pass that
                 uses the resident set only (one read for all layers)
  full-stats     statistics of the full model, a diagnostic: a server
                 with a memory limit cannot compute them
  donor-subject  the layerwise set of another request with the same
                 few-shot demonstrations
  donor-domain   the layerwise set of a request of the same domain with
                 other demonstrations
  donor-other    the layerwise set of a request of another domain
  stale-runs     the layerwise set of the previous request of a stream
  stale-mixed    with domain runs of mean length 16, or interleaved
  random         R random experts outside the resident set

Texts: ``prompt`` (every position after the first), ``question`` (the
last question only), ``demos`` (the demonstrations before it) and
``last-token``.

A choice never sees an answer. It runs on the prompt alone, before the
answer choices are scored, and one set serves all choices of a request.

``menu`` is a control built from whole pools: a request takes the pool of
another domain, picked by the mean input embedding of its question
against centroids fitted on the --fit items of the other domains.

Three more controls run first: the full model, each domain's own pool
(--pool) and each --fixed pool. With --matrix their answers and choice
scores are compared item by item with stored rows (pool_matrix.py), and
the run stops when more than --gate-answers answers differ.

Outputs in OUT_DIR: prompt-experts.json (per arm the per-character score
of every choice, in the layout paired_stats.py reads), the masks of
every arm in prompt-expert-sets.npz, and router statistics in
prompt-stats.pt.

  prompt_experts.py MODEL_DIR OUT_DIR --configs TILES.json \\
      --domain arc arc/train.json --domain health health/train.json \\
      --fit arc arc/calibration.json --fit health health/calibration.json \\
      --pool arc pool-arc.json --pool health pool-health.json \\
      --server no-arc pool-no-arc.json --server no-health pool-no-health.json \\
      --heldout held arc no-arc --heldout held health no-health \\
      --arm held:32+0 --arm held:24+8:layerwise --arm menu \\
      --pair held:24+8:layerwise=held:32+0
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paired_stats as ps  # noqa: E402
from common import (  # noqa: E402
    load_model,
    make_stream,
    runtime_identity,
    write_json,
)
from domain_selector import EmbedCentroid, question  # noqa: E402

TEXTS = ("prompt", "question", "demos", "last-token")
PICKED = (
    "layerwise",
    "donor-subject",
    "donor-domain",
    "donor-other",
    "stale-runs",
    "stale-mixed",
)
SOURCES = PICKED + ("one-shot", "full-stats", "random")


def parse_arm(spec):
    """VIEW:S+R[:SOURCE[:TEXT]] or ``menu`` as a dict."""
    if spec == "menu":
        return {"name": spec, "view": None}
    part = spec.split(":")
    assert 2 <= len(part) <= 4, spec
    s, r = (int(x) for x in part[1].split("+"))
    arm = {
        "name": spec,
        "view": part[0],
        "s": s,
        "r": r,
        "source": part[2] if len(part) > 2 else None,
        "text": part[3] if len(part) > 3 else "question",
    }
    assert arm["text"] in TEXTS, spec
    assert (r == 0) == (arm["source"] is None), spec
    assert arm["source"] is None or arm["source"] in SOURCES, spec
    return arm


def answer(v):
    """Index of the best choice; the first one wins a tie."""
    return max(range(len(v)), key=v.__getitem__)


def margin(v, g):
    """Score of the gold choice minus the best wrong choice."""
    return v[g] - max(x for j, x in enumerate(v) if j != g)


def plain(obj):
    """obj with numpy and torch scalars turned into Python numbers."""
    return json.loads(json.dumps(obj, default=lambda x: x.item()))


def load_items(pairs, limit=None):
    out = {}
    for name, path in pairs:
        with open(path) as f:
            out[name] = json.load(f)["items"][:limit]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--configs", required=True)
    ap.add_argument(
        "--domain",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "ITEMS"),
        help="items to score",
    )
    ap.add_argument(
        "--fit",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "ITEMS"),
        help="items that fit the centroids of the menu control",
    )
    ap.add_argument(
        "--server",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "POOL"),
        help="a ranked resident list: a pool file with avg_probs",
    )
    ap.add_argument(
        "--heldout",
        nargs=3,
        action="append",
        default=[],
        metavar=("FAMILY", "DOMAIN", "SERVER"),
        help="in FAMILY, requests of DOMAIN use SERVER",
    )
    ap.add_argument("--pool", nargs=2, action="append", default=[])
    ap.add_argument("--fixed", nargs=2, action="append", default=[])
    ap.add_argument(
        "--matrix",
        action="append",
        default=[],
        help="stored quality matrix to check controls; the first one wins",
    )
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--pair", action="append", default=[], help="A=B, test A over B")
    ap.add_argument("--controls-only", action="store_true")
    ap.add_argument(
        "--gate-answers",
        type=int,
        default=3,
        help="answers of a control that may differ from the stored rows",
    )
    ap.add_argument("--limit", type=int, help="first N items per domain (smoke)")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--score-items", type=int, default=8)
    ap.add_argument("--pick-items", type=int, default=32)
    ap.add_argument(
        "--score-tokens",
        type=int,
        default=20000,
        help="padded tokens per batch at most",
    )
    ap.add_argument(
        "--save-hidden",
        type=int,
        nargs="*",
        default=[0, 1, 2, 4],
        help="layers whose mean router input is saved for each text",
    )
    ap.add_argument("--label", default="development")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "prompt-experts.json")

    from fused_moe import ConfigTable, install_fused

    arms = [parse_arm(a) for a in args.arm]
    assert len({a["name"] for a in arms}) == len(arms), "an arm is listed twice"
    items = load_items(args.domain, args.limit)
    fit = load_items(args.fit)
    domains = list(items)
    for d in fit:
        assert d in items, f"--fit {d}: no such domain"
        ids = {it["id"] for it in fit[d]}
        assert not any(it["id"] in ids for it in items[d]), f"{d}: fit items scored"
    servers = dict(args.server)
    assert len(servers) == len(args.server), "a server is named twice"
    family = {}
    for f, d, s in args.heldout:
        family.setdefault(f, {})[d] = s
    for f, per in family.items():
        assert f not in servers, f"{f} names a server and a family"
        assert set(per) == set(domains), f"family {f}: one server per domain"
        assert all(s in servers for s in per.values()), f"family {f}: unknown server"
    own = [name for name, _ in args.pool]
    fixed = [name for name, _ in args.fixed]
    assert not set(own) & set(fixed), "a --fixed pool has a domain's name"
    pools = {}
    for name, path in args.pool + args.fixed:
        with open(path) as fh:
            pools[name] = json.load(fh)
    if own:
        assert set(own) == set(domains), "--pool: one pool per domain"
    for arm in arms:
        if arm["view"] is None:
            assert own and set(fit) == set(domains), "menu needs --pool and --fit"
        else:
            assert arm["view"] in servers or arm["view"] in family, arm["name"]
    stored = {}
    for path in args.matrix:
        with open(path) as fh:
            M = json.load(fh)["models"]
        for m in M:
            stored.setdefault(
                m, {d: {r["id"]: r for r in M[m][d]["rows"]} for d in M[m]}
            )

    res = {
        "runtime": runtime_identity(),
        "args": vars(args),
        "label": args.label,
        "domains": domains,
    }
    model, tok = load_model(args.model_dir)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    layers = model.model.layers
    nl = len(layers)
    res["fused_configs"] = install_fused(model, ConfigTable(args.configs)).source
    n_routed = layers[0].mlp.num_routed
    n_shared = layers[0].mlp.num_shared
    top_free = layers[0].mlp.top_k - n_shared
    expert_bytes = layers[0].mlp.w13[0].nbytes + layers[0].mlp.w2[0].nbytes
    res["routed_experts"] = n_routed
    res["expert_bytes"] = expert_bytes
    for arm in arms:
        if arm["view"] is None:
            continue
        # A token routes to top_free routed experts; a mask must leave them.
        assert top_free <= arm["s"] + arm["r"] <= n_routed, arm["name"]
        if arm["source"] == "one-shot":
            assert arm["s"] >= top_free, arm["name"]

    # The ranked list of every server: the file's kept experts by their
    # average router probability, then the others.
    rank, note = {}, {}
    for name, path in servers.items():
        with open(path) as fh:
            pool = json.load(fh)
        rows, exact = [], True
        for li in range(nl):
            lay = pool["layers"][str(li)]
            assert "avg_probs" in lay, f"{path}: no avg_probs"
            p = lay["avg_probs"][:n_routed]
            order = sorted(range(n_routed), key=lambda e: (-p[e], e))
            keep = set(lay["routed"])
            head = [e for e in order if e in keep]
            exact = exact and head == order[: len(head)]
            rows.append(head + [e for e in order if e not in keep])
        rank[name] = torch.tensor(rows)
        note[name] = {
            "file": path,
            "calibrated_routed": pool.get("routed_per_layer"),
            "list_follows_avg_probs": exact,
        }
        if not exact:
            print(f"{name}: kept experts are not the top of avg_probs", flush=True)
    res["servers"] = note
    res["families"] = family

    def resident(server, s):
        """[layers, experts]: the first s experts of a server's list."""
        m = torch.zeros(nl, n_routed, dtype=torch.bool)
        if s:
            m.scatter_(1, rank[server][:, :s], True)
        return m

    def encode(context):
        """Token ids and the index of the first token of the last question."""
        enc = tok(context, add_special_tokens=False, return_offsets_mapping=tok.is_fast)
        ids = enc["input_ids"]
        cut = context.rfind("Question:")
        q = 0
        if cut > 0 and tok.is_fast:
            q = next(
                (j for j, (a, _) in enumerate(enc["offset_mapping"]) if a >= cut), 0
            )
        elif cut > 0:
            q = len(tok(context[:cut], add_special_tokens=False)["input_ids"])
        assert len(ids) >= 2, "a prompt needs two tokens"
        return ids, min(max(q, 1), len(ids) - 1)

    reqs = [(d, k) for d in domains for k in range(len(items[d]))]
    n = len(reqs)
    enc = [encode(items[d][k]["context"]) for d, k in reqs]
    ids_of, q_of = [e[0] for e in enc], [e[1] for e in enc]
    dom_of = [d for d, _ in reqs]
    gold = [items[d][k]["gold"] for d, k in reqs]
    choice_ids = [
        [
            (tok(ch, add_special_tokens=False)["input_ids"], len(ch))
            for ch in items[d][k]["choices"]
        ]
        for d, k in reqs
    ]
    # Requests with the same few-shot demonstrations form one group.
    group_of = []
    for d, k in reqs:
        c = items[d][k]["context"]
        head = c[: max(c.rfind("Question:"), 0)]
        group_of.append(hashlib.sha256(head.encode()).hexdigest()[:12])
    rows = [
        {
            "i": i,
            "domain": d,
            "id": items[d][k]["id"],
            "gold": gold[i],
            "group": group_of[i],
            "tokens": len(ids_of[i]),
            "question_tokens": len(ids_of[i]) - q_of[i],
            "n_chars": [nc for _, nc in choice_ids[i]],
            "n_tokens": [len(c) for c, _ in choice_ids[i]],
        }
        for i, (d, k) in enumerate(reqs)
    ]
    res["requests"] = n
    res["rows"] = rows
    res["tokens"] = {
        d: {
            "requests": sum(1 for x in dom_of if x == d),
            "prompt": sum(r["tokens"] for r in rows if r["domain"] == d),
            "question": sum(r["question_tokens"] for r in rows if r["domain"] == d),
            "groups": len({r["group"] for r in rows if r["domain"] == d}),
        }
        for d in domains
    }

    def server_of(view):
        """The server of every request under a view."""
        if view in servers:
            return [view] * n
        return [family[view][d] for d in dom_of]

    def view_S(view, s):
        """[requests, layers, experts]: the resident set of every request."""
        srv = server_of(view)
        per = {x: resident(x, s) for x in set(srv)}
        return torch.stack([per[x] for x in srv])

    def donor_list(kind):
        """For every request, the request whose set it takes."""
        rng = random.Random(f"{args.seed}:{kind}")
        out, fallback = [], 0
        for i in range(n):
            same = [j for j in range(n) if j != i and group_of[j] == group_of[i]]
            if kind == "donor-subject":
                cand = same
            elif kind == "donor-domain":
                cand = [
                    j
                    for j in range(n)
                    if dom_of[j] == dom_of[i] and group_of[j] != group_of[i]
                ]
                if not cand:  # a domain with one group
                    fallback += 1
                    cand = same
            else:
                cand = [j for j in range(n) if dom_of[j] != dom_of[i]]
            if not cand:
                fallback += kind != "donor-domain"
                cand = [i]
            out.append(rng.choice(cand))
        return out, fallback

    def stream(mean_run):
        """A request order, and for every request the one before it."""
        order = [
            reqs.index(x)
            for x in make_stream(
                domains, {d: len(items[d]) for d in domains}, mean_run, args.seed
            )
        ]
        prev = list(range(n))  # the first request keeps its own set
        for a, b in zip(order, order[1:]):
            prev[b] = a
        return prev, order

    streams = {"stale-runs": stream(16), "stale-mixed": stream(1)}
    donors, donor_fallback = {}, {}
    for kind in ("donor-subject", "donor-domain", "donor-other"):
        donors[kind], donor_fallback[kind] = donor_list(kind)
    for kind, (prev, _) in streams.items():
        donors[kind] = prev
    res["donor_fallbacks"] = donor_fallback
    res["stream_order"] = {k: v[1] for k, v in streams.items()}

    def pad_batch(seqs):
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, : len(s)] = torch.tensor(s)
            att[r, : len(s)] = 1
        return ids.cuda(), att.cuda()

    def token_groups(lengths, rows_of, max_items):
        """Batches of indices under the item and padded-token limits."""
        groups, cur, nrow, longest = [], [], 0, 0
        for i, ln in enumerate(lengths):
            big = (nrow + rows_of[i]) * max(longest, ln) > args.score_tokens
            if cur and (len(cur) >= max_items or big):
                groups.append(cur)
                cur, nrow, longest = [], 0, 0
            cur.append(i)
            nrow += rows_of[i]
            longest = max(longest, ln)
        if cur:
            groups.append(cur)
        return groups

    def text_weights(text, lens, qs, L):
        """[rows, L] weights of the positions a statistic averages over."""
        pos = torch.arange(L, device="cuda")[None, :]
        lens, qs = lens[:, None], qs[:, None]
        if text == "prompt":
            w = (pos >= 1) & (pos < lens)
        elif text == "question":
            w = (pos >= qs) & (pos < lens)
        elif text == "demos":
            w = (pos >= 1) & (pos < qs)
        else:
            w = pos == lens - 1
        w = w.float()
        return w / w.sum(1, keepdim=True).clamp(min=1)

    # The hooks read this state. Mode "stats" records the router
    # statistics of a pass; mode "layerwise" makes every layer choose its
    # routed experts from its own statistics before it runs.
    live = {"mode": None}

    def gate_hook(li):
        def hook(mod, inp, out):
            if live["mode"] != "stats":
                return
            b, L = live["shape"]
            p = torch.softmax(out[:, :n_routed].float(), dim=-1)
            p = p.reshape(b, L, n_routed)
            for t in TEXTS:
                live["stat"][t][li] = torch.einsum("bln,bl->bn", p, live["w"][t]).cpu()
            if li in live["hid"]:
                x = inp[0].reshape(b, L, -1).float()
                live["hid"][li] = {
                    t: torch.einsum("blh,bl->bh", x, live["w"][t]).half().cpu()
                    for t in TEXTS
                }

        return hook

    def mlp_pre_hook(li):
        def hook(mod, inp):
            if live["mode"] != "layerwise":
                return
            hs = inp[0]
            b, L, h = hs.shape
            logits = mod.gate(hs.reshape(-1, h))[:, :n_routed]
            p = torch.softmax(logits.float(), dim=-1).reshape(b, L, n_routed)
            stat = torch.einsum("bln,bl->bn", p, live["w1"])
            S = live["S"][li]
            top = stat.masked_fill(S, -1.0).topk(live["r"], dim=-1).indices
            mask = S.clone()
            mask.scatter_(1, top, True)
            mod.row_mask = mask
            live["mask"][li] = mask

        return hook

    for li, layer in enumerate(layers):
        layer.mlp.gate.register_forward_hook(gate_hook(li))
        layer.mlp.register_forward_pre_hook(mlp_pre_hook(li))

    def set_masks(masks, budget):
        """masks: [rows, layers, routed experts] on the CPU, or None."""
        for li, layer in enumerate(layers):
            layer.mlp.row_mask = None if masks is None else masks[:, li].cuda()
            layer.mlp.config_experts = budget

    @torch.no_grad()
    def stats_pass(masks=None, budget=None, hidden=()):
        """Router statistics of every prompt, [prompts, layers, experts]."""
        out = {t: torch.zeros(n, nl, n_routed) for t in TEXTS}
        hid = {li: {t: [None] * n for t in TEXTS} for li in hidden}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for g in token_groups([len(x) for x in ids_of], [1] * n, args.pick_items):
            ids, att = pad_batch([ids_of[i] for i in g])
            lens = torch.tensor([len(ids_of[i]) for i in g], device="cuda")
            qs = torch.tensor([q_of[i] for i in g], device="cuda")
            live.update(
                mode="stats",
                shape=tuple(ids.shape),
                w={t: text_weights(t, lens, qs, ids.size(1)) for t in TEXTS},
                stat={t: [None] * nl for t in TEXTS},
                hid={li: None for li in hidden},
            )
            set_masks(None if masks is None else masks[g], budget)
            model.model(input_ids=ids, attention_mask=att, use_cache=False)
            live["mode"] = None
            for t in TEXTS:
                out[t][g] = torch.stack(live["stat"][t], 1)
            for li in hidden:
                for t in TEXTS:
                    for j, i in enumerate(g):
                        hid[li][t][i] = live["hid"][li][t][j]
        torch.cuda.synchronize()
        set_masks(None, None)
        hid = {
            li: {t: torch.stack(v) for t, v in per.items()} for li, per in hid.items()
        }
        return out, hid, time.perf_counter() - t0

    @torch.no_grad()
    def pick_pass(idx, S, r, text):
        """Sets chosen layer by layer in a pass over the prompts alone."""
        out = torch.zeros(len(idx), nl, n_routed, dtype=torch.bool)
        budget = int(S[0].sum()) + r
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lengths = [len(ids_of[i]) for i in idx]
        for g in token_groups(lengths, [1] * len(idx), args.pick_items):
            who = [idx[j] for j in g]
            ids, att = pad_batch([ids_of[i] for i in who])
            lens = torch.tensor([len(ids_of[i]) for i in who], device="cuda")
            qs = torch.tensor([q_of[i] for i in who], device="cuda")
            set_masks(None, budget)
            live.update(
                mode="layerwise",
                w1=text_weights(text, lens, qs, ids.size(1)),
                S=[S[li].cuda()[None].repeat(len(who), 1) for li in range(nl)],
                r=r,
                mask=[None] * nl,
            )
            model.model(input_ids=ids, attention_mask=att, use_cache=False)
            live["mode"] = None
            out[g] = torch.stack(live["mask"], 1).cpu()
        torch.cuda.synchronize()
        set_masks(None, None)
        return out, time.perf_counter() - t0

    score_groups = token_groups(
        [len(x) + max(len(c) for c, _ in ch) for x, ch in zip(ids_of, choice_ids)],
        [len(ch) for ch in choice_ids],
        args.score_items,
    )

    @torch.no_grad()
    def score(masks=None, budget=None):
        """Summed log-probability of every choice of every request.

        masks: [requests, layers, experts], one fixed mask per request
        for all of its choices, or None for the full model.
        """
        sums = [[] for _ in range(n)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for g in score_groups:
            seqs, meta, owner = [], [], []
            for i in g:
                for c, _ in choice_ids[i]:
                    meta.append((i, len(ids_of[i]), c))
                    seqs.append(ids_of[i] + c)
                    owner.append(i)
            ids, att = pad_batch(seqs)
            set_masks(None if masks is None else masks[owner], budget)
            hid = model.model(input_ids=ids, attention_mask=att, use_cache=False)[0]
            for r, (i, nctx, c) in enumerate(meta):
                h = hid[r, nctx - 1 : nctx - 1 + len(c)]
                logp = F.log_softmax(model.lm_head(h).float(), dim=-1)
                pos = torch.arange(len(c), device="cuda")
                lp = logp[pos, torch.tensor(c, device="cuda")]
                sums[i].append(float(lp.sum()))
        torch.cuda.synchronize()
        set_masks(None, None)
        return sums, time.perf_counter() - t0

    results, sets = {}, {}

    def record(name, sums, seconds, mask=None, extra=None):
        scores = [
            [v / nc for v, (_, nc) in zip(sums[i], choice_ids[i])] for i in range(n)
        ]
        correct = [int(answer(v) == g) for v, g in zip(scores, gold)]
        per = {d: 0 for d in domains}
        for i, c in enumerate(correct):
            per[dom_of[i]] += c
        out = {
            "correct": sum(correct),
            "domains": per,
            "mean_margin": sum(margin(v, g) for v, g in zip(scores, gold)) / n,
            "seconds": seconds,
            "items": correct,
            "scores": scores,
            "sum_logprob": sums,
        }
        if mask is not None:
            sets[name] = np.packbits(mask.numpy().reshape(n, -1), axis=1)
            out["experts_per_layer"] = float(mask.sum(-1).float().mean())
        out.update(extra or {})
        results[name] = out
        cells = " ".join(f"{d} {per[d]}" for d in domains)
        print(
            f"{name}: {out['correct']}/{n} ({cells}) "
            f"margin {out['mean_margin']:+.4f} {seconds:.0f} s",
            flush=True,
        )
        write_json(out_path, plain(dict(res, arms=results)))

    gate_failed = []

    def check(name, model_of):
        """Compare a control with the stored rows, item by item."""
        for i, (d, k) in enumerate(reqs):
            if items[d][k]["id"] not in stored.get(model_of(d), {}).get(d, {}):
                return
        a = results[name]
        ref = differ = flips = lengths = 0
        dsum, dmar = [], []
        for i, (d, k) in enumerate(reqs):
            row = stored[model_of(d)][d][items[d][k]["id"]]
            sv = [c["sum_logprob"] / c["n_chars"] for c in row["choices"]]
            ref += bool(row["correct_per_char"])
            differ += int(row["pred_per_char"] != answer(a["scores"][i]))
            flips += int(bool(row["correct_per_char"]) != bool(a["items"][i]))
            lengths += int(row["context_tokens"] != len(ids_of[i]))
            dsum.append(
                max(
                    abs(c["sum_logprob"] - x)
                    for c, x in zip(row["choices"], a["sum_logprob"][i])
                )
            )
            dmar.append(abs(margin(sv, gold[i]) - margin(a["scores"][i], gold[i])))
        a["stored"] = {
            "correct": ref,
            "answers_differ": differ,
            "right_wrong_differ": flips,
            "context_lengths_differ": lengths,
            "max_abs_sum_logprob_diff": max(dsum),
            "mean_abs_sum_logprob_diff": sum(dsum) / n,
            "max_abs_margin_diff": max(dmar),
            "mean_abs_margin_diff": sum(dmar) / n,
            "identical_margins": sum(1 for x in dmar if x == 0),
        }
        if differ > args.gate_answers or lengths:
            gate_failed.append(name)
        print(
            f"{name}: stored {ref}, answers that differ {differ}, "
            f"largest score difference {max(dsum):.4f}, "
            f"largest margin difference {max(dmar):.4f}",
            flush=True,
        )

    pool_masks = {}

    def pool_mask(name):
        if name not in pool_masks:
            m = torch.zeros(nl, n_routed, dtype=torch.bool)
            for li in range(nl):
                m[li, pools[name]["layers"][str(li)]["routed"]] = True
            pool_masks[name] = m
        return pool_masks[name]

    full_stats, full_hidden, oneshot = None, {}, {}
    pick_cache, pick_cost = {}, {}

    def finish(tests=()):
        res.update(arms=results, tests=list(tests))
        write_json(out_path, plain(res))
        clean = lambda k: k.replace(":", "_").replace("+", "p")  # noqa: E731
        packed = {clean(k): v for k, v in sets.items()}
        for (srv, s, r, text), (m, have) in pick_cache.items():
            key = clean(f"sets:{srv}:{s}+{r}:{text}")
            packed[key] = np.packbits(m.numpy().reshape(n, -1), axis=1)
            packed[key + "_rows"] = have.numpy()
        np.savez_compressed(
            os.path.join(args.out_dir, "prompt-expert-sets.npz"),
            shape=np.array([n, nl, n_routed]),
            **packed,
        )
        torch.save(
            {
                "domains": domains,
                "ids": [r["id"] for r in rows],
                "full": {"stat": full_stats, "hidden": full_hidden},
                "one_shot": {f"{v}:{s}": st for (v, s), (st, _) in oneshot.items()},
                "rank": rank,
                "donors": donors,
            },
            os.path.join(args.out_dir, "prompt-stats.pt"),
        )
        print(f"wrote {out_path}", flush=True)

    # Controls.
    sums, sec = score()
    record("full", sums, sec)
    check("full", lambda d: "full")
    if own:
        m = torch.stack([pool_mask(d) for d in dom_of])
        sums, sec = score(m, int(m[0, 0].sum()))
        record("pool", sums, sec, m)
        check("pool", lambda d: d)
    for name in fixed:
        m = pool_mask(name)[None].expand(n, -1, -1).contiguous()
        sums, sec = score(m, int(m[0, 0].sum()))
        record(f"fixed:{name}", sums, sec, m)
        check(f"fixed:{name}", lambda d, name=name: name)
    res["gate_failed"] = gate_failed
    if gate_failed:
        finish()
        print(f"controls differ from the stored rows: {gate_failed}", flush=True)
        sys.exit(2)
    if args.controls_only:
        finish()
        return

    full_stats, full_hidden, sec = stats_pass(hidden=args.save_hidden)
    res["full_stats_seconds"] = sec
    print(f"full-model statistics: {sec:.0f} s", flush=True)

    def picks(server, s, r, text, idx):
        """Layerwise sets under a server; the rows of idx are filled in."""
        key = (server, s, r, text)
        if key not in pick_cache:
            pick_cache[key] = (
                torch.zeros(n, nl, n_routed, dtype=torch.bool),
                torch.zeros(n, dtype=torch.bool),
            )
            pick_cost[key] = [0.0, 0]
        m, have = pick_cache[key]
        need = [i for i in sorted(set(idx)) if not bool(have[i])]
        if need:
            got, sec = pick_pass(need, resident(server, s), r, text)
            m[need] = got
            have[need] = True
            pick_cost[key][0] += sec
            pick_cost[key][1] += len(need)
            print(
                f"sets {server} {s}+{r} {text}: {len(need)} prompts, {sec:.0f} s",
                flush=True,
            )
        return m

    def picked(view, s, r, text, source):
        """Row i: the set of request source[i] under the server of i."""
        srv = server_of(view)
        out = torch.zeros(n, nl, n_routed, dtype=torch.bool)
        for x in sorted(set(srv)):
            mine = [i for i in range(n) if srv[i] == x]
            take = [source[i] for i in mine]
            out[mine] = picks(x, s, r, text, take)[take]
        return out

    def pick_seconds(view, s, r, text):
        """Mean selection time per prompt of the passes behind an arm."""
        cost = [pick_cost[x, s, r, text] for x in set(server_of(view))]
        return sum(c[0] for c in cost) / max(sum(c[1] for c in cost), 1)

    def add_routed(S, stat, r):
        """The resident masks plus the r best experts of stat outside them."""
        top = stat.masked_fill(S, -1.0).topk(r, dim=-1).indices
        return S.clone().scatter_(-1, top, True)

    def overlap(a, b, S, r):
        """Share of the routed experts of a that b also holds, per layer."""
        both = (a & b & ~S).sum(-1).float() / r
        return {
            "mean": float(both.mean()),
            "layers": [round(float(x), 4) for x in both.mean(0)],
        }

    def stream_reads(m, S):
        """New routed experts per layer against the request before."""
        R = m & ~S
        out = {"distinct_routed_per_layer": float(R.any(0).sum(-1).float().mean())}
        for kind, (_, order) in streams.items():
            new = [
                float((R[b] & ~R[a]).sum(-1).float().mean())
                for a, b in zip(order, order[1:])
            ]
            out[f"new_per_layer_{kind[6:]}"] = sum(new) / max(len(new), 1)
        return out

    def menu_masks():
        """For every request, the pool of the nearest other domain."""
        emb = model.get_input_embeddings().weight.detach().float().cpu()

        def doc(context):
            ids = tok(question(context), add_special_tokens=False)["input_ids"]
            return ids or tok(context, add_special_tokens=False)["input_ids"]

        docs = {d: [doc(it["context"]) for it in fit[d]] for d in domains}
        cents = {
            d: EmbedCentroid(emb, {x: docs[x] for x in domains if x != d})
            for d in domains
        }
        chosen = {d: {x: 0 for x in domains if x != d} for d in domains}
        out = []
        for d, k in reqs:
            sc = cents[d].scores(doc(items[d][k]["context"]))
            best = max(sorted(sc), key=sc.__getitem__)
            chosen[d][best] += 1
            out.append(pool_mask(best))
        return torch.stack(out), chosen

    gen = torch.Generator().manual_seed(args.seed)
    everyone = list(range(n))
    for arm in arms:
        name, extra = arm["name"], {"arm": arm}
        if arm["view"] is None:
            m, extra["menu_picks"] = menu_masks()
            budget = int(m[0, 0].sum())
        else:
            view, s, r, src, text = (
                arm[k] for k in ("view", "s", "r", "source", "text")
            )
            budget = s + r
            S = view_S(view, s)
            if src is None:
                m = S
            else:
                # The layerwise sets are the reference for every source.
                mine = picked(view, s, r, text, everyone)
                if src == "layerwise":
                    m = mine
                elif src in PICKED:
                    m = picked(view, s, r, text, donors[src])
                    extra["own_set"] = sum(1 for i in range(n) if donors[src][i] == i)
                elif src == "one-shot":
                    if (view, s) not in oneshot:
                        st, _, sec = stats_pass(S, s)
                        oneshot[view, s] = (st, sec)
                        print(f"resident-set pass {view} {s}: {sec:.0f} s", flush=True)
                    m = add_routed(S, oneshot[view, s][0][text], r)
                    extra["selection_seconds_per_request"] = oneshot[view, s][1] / n
                elif src == "full-stats":
                    m = add_routed(S, full_stats[text], r)
                else:
                    m = add_routed(S, torch.rand(n, nl, n_routed, generator=gen), r)
                if src in PICKED:
                    extra["selection_seconds_per_request"] = pick_seconds(
                        view, s, r, text
                    )
                if src != "layerwise":
                    extra["routed_shared_with_layerwise"] = overlap(m, mine, S, r)
                if view in servers:
                    extra["stream"] = stream_reads(m, S)
        assert bool((m.sum(-1) == budget).all()), name
        sums, sec = score(m, budget)
        record(name, sums, sec, m, extra)

    tests = []
    view = {"rows": rows, "arms": results}
    for spec in args.pair:
        a, b = spec.split("=")
        if a not in results or b not in results:
            print(f"pair {spec}: an arm is missing", flush=True)
            continue
        try:
            c = ps.from_result(view, a, b)
            v = ps.verdict(c)
            tests.append({"a": a, "b": b, "stats": c, "verdict": v})
            print(ps.line(a, b, c, v), flush=True)
        except Exception as e:  # a tiny smoke set can break a statistic
            tests.append({"a": a, "b": b, "error": repr(e)})
            print(f"pair {spec}: {e!r}", flush=True)
    finish(tests)


if __name__ == "__main__":
    main()
