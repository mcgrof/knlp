#!/usr/bin/env python3
"""Serve a mixed-domain request stream with prompt-selected pools (GPU).

A server that keeps one expert pool in GPU memory must pick each
request's pool from its prompt and switch pools when the pick changes.
This script runs that whole path on a stream of multiple-choice
requests from several domains and measures what it costs against a
reference with every pool resident.

Requests. Each request is one test item: its prompt (demonstrations,
question and "Answer:") is prefilled and --decode tokens are generated
greedily, batch one. The selector picks the request's pool from the
question text alone: the cosine-nearest class centroid of the mean input
embedding, with centroids from the first --n-train training questions
of each pooled domain in the features file (selector_features.py). The
live embedding is computed as in selector_features.py, and every live
pick must equal the pick from the features file.

Streams. For each mean run length R in --run-lengths, a seeded stream
orders all test items. Requests come in runs of one domain; a run's
length is geometric with mean R and the next run's domain is drawn,
weighted by the items left, from the other domains. R = 1 instead draws
every request's domain independently, weighted by the items left. Items
of a domain keep their test order.

Passes, for each stream:

    resident    all pools stay in GPU memory; a request runs on its
                pool with no I/O (the reference)
    MODE-QJ     one pool is resident. Before each request the scheduler
                looks at that request and the next J; if no load is in
                flight and one of them needs another pool, it starts
                loading the first such pool through the fastsafetensors
                io_uring DMA-BUF copier, from a background thread, two
                files in flight. A request whose pool is still loading
                waits, layer by layer, for each file. When it finishes,
                its pool becomes the resident one and the previous pool
                is released.

Load modes (--modes):

    full        read the new pool's packed per-layer files
    slots       keep, per layer, one GPU buffer of expert slots registered
                once (slot_store.py), with room for the resident pool and
                the largest switch; read only the experts the new pool
                lacks from the single-copy layer files (--single-dir,
                pack_single_copy.py) straight into free slots, and run
                the layer through a slot map. Nothing is copied on the
                GPU and nothing is allocated per switch. Pools only.
    delta       read only the routed experts of the new pool that the
                resident pool lacks, from per-pair delta files
                (--delta-root/FROM-to-TO/layerL.safetensors, packed from
                delta_pool.py); as each layer arrives the loader thread
                builds the new pool's stacked weights on the GPU from
                the resident pool's copies and the loaded experts. The
                delta buffers are released once the switch is done.

The first pool of every switch pass is read in full before timing.

The stream is saturated: requests run back to back, so a request J
positions ahead is visible J requests early.

Checks, per request of every switch pass: the generated tokens and the
first-token logits equal the resident pass bitwise. Per load: every
layer's loaded bytes equal the resident copy and no layer fell back to
another reader. Device bytes read are recorded per pass.

Measures: per request, the time to first token (TTFT) and total time,
paired with the resident pass; per pass, the wall time of the stream,
the number of pool switches and, for switched requests, the lead time
and the TTFT excess. Three steps exist only for the test and are timed
but left out of the wall time: the byte check of each load, the page
cache eviction of the files about to be read (it guarantees a cold
read) and a Python garbage-collection pass after each switch. With
--gc none a switch pass makes no collection call, so the released
pool must be freed when its last reference drops; Python's automatic
collections still run, inside the wall time, and are timed. Every
switch pass reads the GPU memory allocated right after each switch
(left out of the wall time), which shows whether the released pool
was freed. The
reference pools wait in pinned host memory during switch passes, so
those passes run with the GPU memory of a one-pool server; the byte
check copies each reference layer to the GPU to compare. The
other steps between requests are timed one by one: starting a load,
joining the loader thread and closing the released pool's loads. Served quality is
read from the pool-by-domain matrix (pool_matrix.py) for the pool each
request ran on; it is the same in every pass because the outputs are.

Policies (--policies) set which pool each request runs on, and every
policy gets its own resident and switch passes:

    selector    the selector's pick
    debounce    the resident pool, unless this request and the next one
                both pick the same other pool; then that pool. This
                needs one more request of visibility than the lookahead.
    oracle      each request's own pool; requests from a domain without
                a pool go to --unpooled-pool. A bound, not a policy a
                server could run.
    full        every request on the "full" pool: a server that keeps
                the full model resident and never switches.

Full-model fallback. A pool named "full" (full_pool.py, every expert)
is the full model as one more target. With --abstain-domain D the
selector gets one more centroid, from D's training questions, and a
request nearest to it is sent to "full" (abstain_eval.py's known-other
rule). A delta switch into "full" releases each layer's delta buffers
as soon as the layer is built, so the resident pool, the full model
being built and two layers in flight fit in GPU memory. A switch out of
"full" reads nothing: every pool is a subset of the full model, so a
background thread gathers the new pool from the resident weights. The
resident pass cannot hold the four pools and the full model at once;
it runs in two parts, the pools' requests with the pools resident and
the full model's requests with it resident, and its wall time is the
sum.

The offline record of every stream holds all three sequences' switch
counts and served quality.

Selectors (--selector). emb-centroid is the selector above. emb-logreg
is logistic regression on the same mean input embedding (selector_eval's
LogReg, lam by four-fold cross-validation on the training questions).
router-logreg reads the routers of the first --selector-depth layers,
which run on whichever pool is loaded, so its pick depends on that pool.
It is fitted once per pool, on the training questions' router features
computed with that pool loaded (selector_features.py --resident; the
features file must hold them). Its pick for request j is made just
before request j - V is served, with V = max(--lookahead) + 1 (the
visibility the debounce policy needs), on the pool that served request
j - V - 1; picks for the first V + 1 requests are made before the stream
on the first pool. This fixes every pass's pool sequence in advance. In
every pass, resident and switch alike, the server runs that pick live
at that point: the question tokens through the loaded pool's first
layers, stopped at layer depth - 1's router, then the pool's logistic
regression. Its time counts in the wall time and is reported, and each
live pick must equal the precomputed one. For the emb selectors the
live pick is computed once, at setup, as for emb-centroid.

Random arrivals (--arrival-loads). The passes above are saturated: all
requests wait from the start, so the lookahead always sees Q requests
ahead and the first pool is read before the clock. With --arrival-loads
RHO..., each stream is also served with requests arriving at random
(exponential gaps, mean s / RHO, where s is the mean request time of the
saturated resident pass of the first policy), so RHO is the offered load
as a fraction of the resident server's capacity. The server then:

    starts with the first pool loaded at start-up (its load time is
    recorded, outside the request timeline), so the first request pays
    a switch if it needs another pool;
    sees only requests that have arrived; it computes each one's pick
    live when it first sees it (the embedding selector's gather and
    head, timed) and checks it against the precomputed pick;
    decides each request's pool when the request starts, by the debounce
    rule on the picks it can see: it switches to another pool if the
    next request also picks it, or if no next request has arrived yet;
    prefetches, between requests, the first pool other than the loaded
    one that this rule predicts for the visible requests up to Q ahead;
    a prefetch for a pool the request then does not need is completed
    and dropped (its slots stay free);
    with --arrival-rule hold, switches instead only when two picks in a
    row agree on the new pool: this request's and the next visible
    one's, or this request's and the previous one's. A request whose
    pick has no such support runs on the loaded pool, and the server
    starts prefetching its picked pool for the requests that follow;
    with --arrival-rule confident, as hold, except that a pick whose
    selector confidence (the logistic regression's largest class
    probability) is at least a threshold switches at once. The threshold
    is the smallest confidence at which the selector's out-of-fold picks
    on the training questions (the folds and penalty of its own fit) are
    right at least --confident-precision of the time;
    with --arrival-rule queue, the switch rule's debounce when the next
    request is visible (switch only if it agrees), and the confident
    rule when it is not (switch if the previous request agrees or the
    pick is confident; otherwise run on the loaded pool and prefetch);
    waits, when no request has arrived, until the next one does; a load
    in flight continues meanwhile;
    with --resident-pools K (default 1), keeps the K most recently used
    pools in the slot store. A request whose pool is one of them runs on
    it at once, with no read and no switch rule; the rule decides only
    switches to a pool that is not resident, and such a switch frees the
    least recently used resident pool once its reads are done.

Arrival passes use slot switches only and make no per-switch byte check
or collection call; correctness is checked bitwise against a resident
pass that serves the same arrivals with every pool resident and the
same per-request pools. Measures, per request: queueing (start minus
arrival), time to first token, first-token latency (their sum); per
pass: their median, p90 and p99, overall and for switched requests,
switches, served quality and pick time.

Usage:
    mixed_stream.py MODEL_DIR FEATURES.pt POOL_MATRIX.json OUT_DIR \\
        --configs TUNED.json \\
        --pool arc POOL.json PACKED_DIR --pool health ... \\
        --domain arc TEST.json --domain health TEST.json ... \\
        [--run-lengths 1 4 16] [--lookahead 0 2] [--decode 16] \\
        [--modes full delta --delta-root DIR] \\
        [--policies selector debounce oracle] \\
        [--pool full FULL.json DIR --abstain-domain politics \\
         --unpooled-pool full]
        [--selector emb-centroid|emb-logreg|router-logreg]
"""

import argparse
import gc
import json
import os
import random
import statistics
import sys
import time

import torch
import torch.nn.functional as TF

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    apply_pool,
    load_model,
    mem_snapshot,
    runtime_identity,
    stacked_name,
    write_json,
)
from domain_selector import question  # noqa: E402
from selector_eval import LogReg, _fit_lr  # noqa: E402
from layer_offload import block_device_of, evict, sectors_read  # noqa: E402
from slot_store import (  # noqa: E402
    SlotLoader,
    SlotStore,
    clear_slots,
    set_slot_layer,
    slot_wait_hooks,
)
from pool_switch import (  # noqa: E402
    GatherLoader,
    Pool,
    PoolLoader,
    run_request,
    set_layer,
    set_pool,
    wait_hooks,
)

KEY = "correct_per_char"
FULL = "full"
# PyTorch allocator counters read after each request.
ALLOC_KEYS = ("num_device_alloc", "num_device_free", "num_alloc_retries")


def allocator_counters():
    s = torch.cuda.memory_stats()
    return {k: s.get(k, 0) for k in ALLOC_KEYS}


# Steps that exist only for the test; left out of the wall time.
HARNESS = ("check", "evict", "gc", "mem")


def make_stream(domains, n_items, mean_run, seed):
    """Order (domain, index) pairs into domain runs of mean length mean_run."""
    rng = random.Random(seed)
    left = {d: list(range(n_items[d])) for d in domains}
    out, prev = [], None
    while any(left.values()):
        cand = [d for d in domains if left[d] and (mean_run == 1 or d != prev)]
        if not cand:  # only the previous domain has items left
            cand = [prev]
        d = rng.choices(cand, weights=[len(left[c]) for c in cand])[0]
        run = 1
        if mean_run > 1:
            while rng.random() > 1.0 / mean_run:
                run += 1
        for _ in range(min(run, len(left[d]))):
            out.append((d, left[d].pop(0)))
        prev = d
    return out


def debounce(picks, start):
    """Keep the resident pool unless two consecutive requests pick another."""
    cur, out = start, []
    for i, p in enumerate(picks):
        if p != cur and i + 1 < len(picks) and picks[i + 1] == p:
            cur = p
        out.append(cur)
    return out


def switches(seq):
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("features")
    ap.add_argument("matrix")
    ap.add_argument("out_dir")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--pool", nargs=3, action="append", required=True)
    ap.add_argument("--domain", nargs=2, action="append", required=True)
    ap.add_argument("--n-train", type=int, default=128)
    ap.add_argument("--run-lengths", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--lookahead", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument("--inflight", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--unpooled-pool", default="history")
    ap.add_argument(
        "--abstain-domain",
        help="unpooled domain whose centroid sends requests to the 'full' pool",
    )
    ap.add_argument(
        "--policies",
        nargs="+",
        default=["selector", "debounce"],
        choices=["selector", "debounce", "oracle", "full"],
    )
    ap.add_argument(
        "--modes", nargs="+", default=["full"], choices=["full", "delta", "slots"]
    )
    ap.add_argument("--delta-root")
    ap.add_argument("--single-dir", help="single-copy layout for --modes slots")
    ap.add_argument(
        "--host-tier",
        action="store_true",
        help="slots mode: hold the single-copy store in pinned host memory "
        "and fill slots from there, not from the drive",
    )
    ap.add_argument(
        "--gc",
        nargs="+",
        default=["collect"],
        choices=["collect", "none"],
        help="per-switch garbage collection: a full pass, or none",
    )
    ap.add_argument("--limit", type=int, help="first N requests per stream (smoke)")
    ap.add_argument(
        "--selector",
        default="emb-centroid",
        choices=["emb-centroid", "emb-logreg", "router-logreg"],
    )
    ap.add_argument("--selector-depth", type=int, default=4)
    ap.add_argument(
        "--arrival-loads",
        type=float,
        nargs="+",
        default=[],
        help="offered loads (fraction of resident capacity) for random arrivals",
    )
    ap.add_argument("--arrival-seed", type=int, default=20261120)
    ap.add_argument(
        "--arrival-rule",
        choices=["switch", "hold", "confident", "queue"],
        default="switch",
    )
    ap.add_argument("--confident-precision", type=float, default=0.95)
    ap.add_argument(
        "--resident-pools",
        type=int,
        default=1,
        help="pools the arrival passes keep resident in the slot store",
    )
    ap.add_argument(
        "--lams", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    )
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if os.environ.get("FASTSAFETENSORS_DMABUF_STRICT") != "1":
        sys.exit("set FASTSAFETENSORS_DMABUF_STRICT=1")

    from safetensors.torch import load_file

    from fused_moe import ConfigTable, install_fused

    if "delta" in args.modes and not args.delta_root:
        sys.exit("--modes delta needs --delta-root")
    if "slots" in args.modes and not args.single_dir:
        sys.exit("--modes slots needs --single-dir")
    out_path = os.path.join(args.out_dir, "mixed-stream.json")
    pools = {name: (pj, pdir) for name, pj, pdir in args.pool}
    classes = list(pools)
    items = {}
    for name, path in args.domain:
        with open(path) as f:
            items[name] = json.load(f)["items"]
    domains = list(items)
    F = torch.load(args.features, weights_only=False)
    with open(args.matrix) as f:
        M = json.load(f)["models"]
    ok = {
        m: {d: {r["id"]: r[KEY] for r in M[m][d]["rows"]} for d in domains} for m in M
    }

    # Selector: cosine-nearest centroid of the mean input embedding. The
    # full model, if it is a target, is picked only through the centroid of
    # --abstain-domain.
    if FULL in classes:
        assert args.abstain_domain, "pool 'full' needs --abstain-domain"
    if "full" in args.policies:
        assert FULL in classes, "policy 'full' needs a pool named 'full'"
    labels = [c for c in classes if c != FULL]
    cdoms = list(labels)
    if args.abstain_domain:
        assert FULL in classes, "--abstain-domain needs a pool named 'full'"
        labels.append(FULL)
        cdoms.append(args.abstain_domain)
    C = []
    for c in cdoms:
        X = F["domains"][c]["train"]["emb"][: args.n_train].double()
        assert len(X) == args.n_train, (c, len(X))
        X = X / X.norm(dim=1, keepdim=True)
        m = X.mean(0)
        C.append(m / m.norm())
    C = torch.stack(C)
    router_sel = args.selector == "router-logreg"
    if args.selector != "emb-centroid":
        assert not args.abstain_domain, "--abstain-domain needs emb-centroid"
        assert FULL not in classes, "a 'full' target needs emb-centroid"
    sel_info = {"name": args.selector}

    def train_set(get):
        Xs, ys = [], []
        for ci, c in enumerate(labels):
            x = get(c)[: args.n_train]
            assert len(x) == args.n_train, (c, len(x))
            Xs.append(x)
            ys += [ci] * len(x)
        return torch.cat(Xs), torch.tensor(ys)

    depth = args.selector_depth

    def router_vec(r):
        return r[..., :depth, :].reshape(*r.shape[:-2], -1).double()

    if args.selector == "emb-logreg":
        X, y = train_set(lambda c: F["domains"][c]["train"]["emb"].double())
        emb_lr = LogReg(X, y, labels, args.lams)
        sel_info.update(lam=emb_lr.lam, cv=emb_lr.cv)
        # Out-of-fold confidence on the training questions, for the
        # confident switch rule: the same folds and penalty as the fit.
        nc = len(labels)
        fold = torch.zeros(len(y), dtype=torch.long)
        for c in range(nc):
            idx = (y == c).nonzero().flatten()
            fold[idx] = torch.arange(len(idx)) % 4
        oof = []
        for f in range(4):
            tr, te = fold != f, fold == f
            mu, sd = X[tr].mean(0), X[tr].std(0).clamp_min(1e-6)
            W, b = _fit_lr((X[tr] - mu) / sd, y[tr], nc, emb_lr.lam)
            pr = torch.softmax(((X[te] - mu) / sd) @ W + b, -1)
            conf, arg = pr.max(-1)
            oof += list(zip(conf.tolist(), (arg == y[te]).tolist()))
        oof.sort(reverse=True)
        tau, right = float("inf"), 0
        for k, (cf, ok_) in enumerate(oof, 1):
            right += ok_
            if right / k >= args.confident_precision:
                tau = cf
        sel_info["confident"] = {
            "precision_target": args.confident_precision,
            "threshold": tau,
            "train_coverage": sum(cf >= tau for cf, _ in oof) / len(oof),
            "train_oof_accuracy": sum(ok_ for _, ok_ in oof) / len(oof),
        }
    router_lr = {}
    if router_sel:
        for R in labels:
            X, y = train_set(
                lambda c, R=R: router_vec(
                    F["resident"][R]["domains"][c]["train"]["router"]
                )
            )
            router_lr[R] = LogReg(X, y, labels, args.lams)
        sel_info.update(
            depth=depth,
            lam={R: m.lam for R, m in router_lr.items()},
            first_pool=labels[0],
        )

    def conf_of(emb):
        """The embedding logistic regression's largest class probability."""
        z = (emb.double() - emb_lr.mu) / emb_lr.sd
        return float(torch.softmax(z @ emb_lr.W + emb_lr.b, -1).max())

    def pick_of(emb):
        e = emb.double()
        if args.selector == "emb-logreg":
            return labels[emb_lr.predict(e)]
        return labels[int((C @ (e / e.norm())).argmax())]

    def router_pick(r, R):
        return labels[router_lr[R].predict(router_vec(r))]

    offline, offline_r = {}, {R: {} for R in router_lr}
    for d in domains:
        fd = F["domains"][d]["test"]
        assert fd["ids"] == [it["id"] for it in items[d]], d
        offline[d] = [pick_of(e) for e in fd["emb"]]
        for R in router_lr:
            rr = F["resident"][R]["domains"][d]["test"]["router"]
            offline_r[R][d] = [router_pick(r, R) for r in rr]

    res = {
        "runtime": runtime_identity(),
        "args": vars(args),
        "selector": sel_info,
        "classes": classes,
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith("FASTSAFETENSORS_") or k.startswith("TORCH_ROCM")
        },
    }

    model, tok = load_model(args.model_dir)
    nl = len(model.model.layers)
    full_gate = [x.mlp.gate.weight.data.clone() for x in model.model.layers]
    with open(pools[classes[0]][0]) as f:
        apply_pool(model, json.load(f))
    res["fused_configs"] = install_fused(model, ConfigTable(args.configs)).source
    gc.collect()
    torch.cuda.empty_cache()
    # The pruned model's weights are scattered over the allocator segments
    # of the full model's load, which then stay reserved (about 27 GB).
    # A round trip through host memory packs them into new segments.
    res["reserved_before_compact"] = torch.cuda.memory_reserved()
    model.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    model.to("cuda")
    torch.cuda.synchronize()
    res["reserved_after_compact"] = torch.cuda.memory_reserved()
    emb_w = model.model.embed_tokens.weight
    names = [(stacked_name(li, "w13"), stacked_name(li, "w2")) for li in range(nl)]
    files, refs, pjs, host = {}, {}, {}, {}
    for c in classes:
        with open(pools[c][0]) as f:
            pj = json.load(f)
        pjs[c] = pj
        keep = [
            pj["layers"][str(li)]["routed"] + pj["layers"][str(li)]["shared"]
            for li in range(nl)
        ]
        files[c] = [
            os.path.join(pools[c][1], f"layer{li}.safetensors") for li in range(nl)
        ]
        w13, w2 = [], []
        for li, p in enumerate(files[c]):
            t = load_file(p, device="cuda")
            w13.append(t[names[li][0]])
            w2.append(t[names[li][1]])
        gates = [full_gate[li][keep[li], :].contiguous() for li in range(nl)]
        if c == classes[0]:
            # The applied first pool must equal its packed copy.
            for li, layer in enumerate(model.model.layers):
                assert torch.equal(layer.mlp.w13.data, w13[li]), li
                assert torch.equal(layer.mlp.w2.data, w2[li]), li
                assert torch.equal(layer.mlp.gate.weight.data, gates[li]), li
        # The reference pools wait in host memory (pinned, except the full
        # model's, which is only read by the excluded byte check). They move
        # to the GPU only for the resident passes, so switch passes run with
        # the memory a one-pool server would have. Router rows are small and
        # stay on the GPU.
        pin = (lambda x: x.pin_memory()) if c != FULL else (lambda x: x)
        host[c] = Pool(gates, [pin(x.cpu()) for x in w13], [pin(x.cpu()) for x in w2])
        del w13, w2, t, gates
        torch.cuda.empty_cache()
    # The live router pick computes the full router's logits, as the
    # features do, for the first layers.
    pick_gate = [full_gate[li] for li in range(depth)] if router_sel else []
    del full_gate
    refs.update(host)

    class StopPick(Exception):
        pass

    pick_on, pcap = [False], {}

    def make_pick_hook(li):
        def pre(mod, inp):
            if pick_on[0]:
                pcap[li] = TF.linear(inp[0].reshape(-1, inp[0].size(-1)), pick_gate[li])
                if li == depth - 1:
                    raise StopPick()

        return pre

    for li in range(len(pick_gate)):
        model.model.layers[li].mlp.register_forward_pre_hook(make_pick_hook(li))
    routed_n = F["routed"]

    @torch.no_grad()
    def live_router_pick(q, R):
        pcap.clear()
        pick_on[0] = True
        try:
            model(input_ids=torch.tensor([q], device="cuda"), use_cache=False)
        except StopPick:
            pass
        finally:
            pick_on[0] = False
        r = torch.stack(
            [
                torch.softmax(pcap[li][1:, :routed_n].float(), dim=-1).mean(0)
                for li in range(depth)
            ]
        ).cpu()
        return router_pick(r, R)

    def refs_to_gpu(group=None):
        for c in group or classes:
            h = host[c]
            refs[c] = Pool(
                h.gate,
                [t.to("cuda") for t in h.w13],
                [t.to("cuda") for t in h.w2],
            )
        torch.cuda.synchronize()

    def refs_to_host():
        # The model points at host tensors until a pass sets its pool; any
        # stray use fails on the device check instead of reading freed memory.
        for c in classes:
            refs[c] = host[c]
        set_pool(model, host[classes[0]])
        gc.collect()
        torch.cuda.empty_cache()

    refs_to_host()
    res["memory_after_setup"] = mem_snapshot()
    res["free_after_setup"] = torch.cuda.mem_get_info()[0]
    dev = block_device_of(files[classes[0]][0])
    eos = tok.eos_token_id

    # Delta files and index maps for every ordered pair of pools.
    dfiles, didx = {}, {}
    if "delta" in args.modes:
        for x in classes:
            for y in classes:
                if x == y:
                    continue
                if x != FULL:  # out of the full model nothing is read
                    dfiles[x, y] = [
                        os.path.join(
                            args.delta_root, f"{x}-to-{y}", f"layer{li}.safetensors"
                        )
                        for li in range(nl)
                    ]
                maps = []
                for li in range(nl):
                    rx = pjs[x]["layers"][str(li)]["routed"]
                    ry = pjs[y]["layers"][str(li)]["routed"]
                    pos_x = {e: k for k, e in enumerate(rx)}
                    ov = [k for k, e in enumerate(ry) if e in pos_x]
                    dl = [k for k, e in enumerate(ry) if e not in pos_x]
                    dev_i = lambda v: torch.tensor(v, device="cuda")  # noqa: E731
                    maps.append(
                        (
                            dev_i(ov),
                            dev_i([pos_x[ry[k]] for k in ov]),
                            dev_i(dl),
                            len(dl),
                        )
                    )
                didx[x, y] = maps
        res["delta_file_bytes"] = {
            f"{x}-to-{y}": sum(os.path.getsize(p) for p in v)
            for (x, y), v in dfiles.items()
        }

    def assembler(x, y, src):
        """Loader post-step: pool y's layer from pool x's tensors and a delta."""

        def post(li, ts):
            ov_y, ov_x, dl, n = didx[x, y][li]
            n13, n2 = names[li]
            hy = host[y]
            w13 = torch.empty(hy.w13[li].shape, dtype=hy.w13[li].dtype, device="cuda")
            w2 = torch.empty(hy.w2[li].shape, dtype=hy.w2[li].dtype, device="cuda")
            w13[ov_y] = src[li][n13][ov_x]
            w2[ov_y] = src[li][n2][ov_x]
            if ts is None:  # a gather: the new pool is a subset of the old
                assert n == 0, (x, y, li)
            else:
                d13, d2 = ts[n13], ts[n2]
                assert d13.shape[0] == n and d2.shape[0] == n, (x, y, li)
                w13[dl] = d13
                w2[dl] = d2
            return {n13: w13, n2: w2}

        return post

    # Requests and live picks.
    reqs = {}
    pick_mismatch = []
    for d in domains:
        reqs[d] = []
        for k, it in enumerate(items[d]):
            ids = tok(it["context"], add_special_tokens=False)["input_ids"]
            q = tok(question(it["context"]), add_special_tokens=False)["input_ids"]
            with torch.no_grad():
                e = emb_w[torch.tensor(q, device="cuda")].float().mean(0).cpu()
            p = pick_of(e)
            if p != offline[d][k]:
                pick_mismatch.append((d, it["id"]))
            if router_sel:
                # Checked live in the passes, on the pool then loaded.
                p = offline_r[labels[0]][d][k]
            reqs[d].append({"id": it["id"], "ids": ids, "q": q, "pick": p})
    res["live_pick_mismatches"] = pick_mismatch
    if pick_mismatch:
        write_json(out_path, res)
        sys.exit(f"live picks differ from the features file: {pick_mismatch[:5]}")

    V = max(args.lookahead) + 1

    def router_seqs(stream):
        """Picks, pool sequence and pick-time pool for each policy."""
        n = len(stream)

        def pk(j, R):
            d, k = stream[j]
            return offline_r[R][d][k]

        out = {}
        for pol in ("selector", "debounce"):
            picks, assign, on = [None] * n, [None] * n, [None] * n
            for j in range(min(V + 1, n)):
                picks[j], on[j] = pk(j, labels[0]), labels[0]
            cur = None
            for i in range(n):
                if i >= 1 and i + V < n:
                    picks[i + V] = pk(i + V, assign[i - 1])
                    on[i + V] = assign[i - 1]
                if pol == "selector":
                    assign[i] = picks[i]
                    continue
                if i == 0:
                    cur = picks[0]
                p = picks[i]
                if p != cur and i + 1 < n and picks[i + 1] == p:
                    cur = p
                assign[i] = cur
            out[pol] = {"picks": picks, "assign": assign, "on": on}
        return out

    def quality(stream, assign):
        """Served correct answers per domain for one pool assignment."""
        out = {}
        for d in domains:
            idx = [i for i, (dd, _) in enumerate(stream) if dd == d]
            iid = [reqs[d][stream[i][1]]["id"] for i in idx]
            got = [ok[assign[i]][d][x] for i, x in zip(idx, iid)]
            full = [ok["full"][d][x] for x in iid]

            def net(base):
                lost = sum(b and not g for b, g in zip(base, got))
                return lost - sum(g and not b for b, g in zip(base, got))

            o = {"correct": sum(got), "full_correct": sum(full), "n": len(idx)}
            o["net_losses_vs_full"] = net(full)
            if d in classes:
                o["net_losses_vs_oracle"] = net([ok[d][d][x] for x in iid])
            out[d] = o
        return out

    def run_pass(
        stream,
        assign,
        look,
        ref,
        mode="full",
        gc_mode="collect",
        only=None,
        picks=None,
    ):
        """look None = resident pass. ref: resident records, for checks.

        only: for a resident pass, run only the requests assigned to these
        pools (the others are left out of the records). picks: the router
        selector's precomputed picks; before request i the pass makes the
        live pick of request i + V on the loaded pool and checks it.
        """
        recs, loads = [], []
        clear_slots(model)
        evicted_before = sectors_read(dev)[0]
        cur_name = assign[0]
        if only is not None:
            cur_name = next(a for a in assign if a in only)
        cur_loader = None
        store = None
        if look is not None and mode == "slots":
            # The slot buffers are allocated and registered once per pass,
            # before the clock, as a server would at start-up.
            assert FULL not in classes, "slots mode serves pools only"
            h0 = host[classes[0]]
            store = SlotStore(
                args.single_dir,
                {c: pjs[c] for c in classes},
                tuple(h0.w13[0].shape[1:]),
                tuple(h0.w2[0].shape[1:]),
                host_tier=args.host_tier,
            )
            res["slot_store"] = {
                "slots": store.slots(),
                "bytes": store.bytes,
                "host_tier_bytes": store.host_bytes,
                "host_tier_fill_s": store.host_fill_s,
                "host_tier_read": store.host_modes,
            }
            mem_point(f"slot store ready, first target {cur_name}")
            cur_loader = SlotLoader(store, cur_name)
            cur_loader.start()
            cur_loader.join()
            for li in range(nl):
                set_slot_layer(
                    model, store, li, refs[cur_name].gate[li], cur_loader.maps[li]
                )
            store.commit(cur_name, cur_loader.plan)
        elif look is not None:
            mem_point(f"switch pass start, first target {cur_name}")
            for p in files[cur_name]:
                evict(p)
            cur_loader = PoolLoader(files[cur_name], args.inflight)
            cur_loader.start()
            cur_loader.join()
            for li in range(nl):
                ts = cur_loader.tensors[li]
                set_layer(
                    model,
                    li,
                    refs[cur_name].gate[li],
                    ts[names[li][0]],
                    ts[names[li][1]],
                )
        else:
            set_pool(model, refs[cur_name])
        torch.cuda.synchronize()
        s0 = sectors_read(dev)[0]
        inflight = None  # (name, loader)
        steps = dict.fromkeys(
            ("check", "evict", "gc", "mem", "start", "join", "close", "record"),
            0.0,
        )
        steps["pick"] = 0.0
        pick_bad, n_picks = [], [0]
        clock = time.perf_counter
        free_min = [torch.cuda.mem_get_info()[0]]
        alloc_after, other_after = [], []
        dev_ctr = [allocator_counters()]

        def count_device_calls():
            # Device allocations, frees and allocator retries during the
            # request just served; only nonzero changes are recorded.
            now = allocator_counters()
            for k, v in now.items():
                if v != dev_ctr[0][k]:
                    rec.setdefault("allocator", {})[k] = v - dev_ctr[0][k]
            dev_ctr[0] = now

        # Python's automatic collections, timed per generation.
        auto = {"n": [0, 0, 0], "s": [0.0, 0.0, 0.0], "t": None, "on": False}

        def gc_cb(phase, info):
            if not auto["on"]:
                return
            if phase == "start":
                auto["t"] = clock()
            elif auto["t"] is not None:
                g = info["generation"]
                auto["n"][g] += 1
                auto["s"][g] += clock() - auto["t"]
                auto["t"] = None

        def timed(key, fn, *a):
            # Automatic collections inside a test step are not counted:
            # that step is left out of the wall time already.
            on = auto["on"]
            if key in HARNESS:
                auto["on"] = False
            t = clock()
            try:
                return fn(*a)
            finally:
                dt = clock() - t
                auto["on"] = on
                steps[key] += dt
                rec.setdefault("steps", {})[key] = (
                    rec.get("steps", {}).get(key, 0.0) + dt
                )

        gc.callbacks.append(gc_cb)
        auto["on"] = True
        t_pass0 = clock()
        for i, (d, k) in enumerate(stream):
            if only is not None and assign[i] not in only:
                continue
            rq = reqs[d][k]
            want = assign[i]
            rec = {"i": i, "domain": d, "id": rq["id"], "pool": want}
            rec["switched"] = i > 0 and want != assign[i - 1]
            if picks is not None and i >= 1 and i + V < len(stream):
                dj, kj = stream[i + V]
                got = timed("pick", live_router_pick, reqs[dj][kj]["q"], assign[i - 1])
                n_picks[0] += 1
                if got != picks[i + V]:
                    pick_bad.append(i + V)
            if look is None:
                set_pool(model, refs[want])
                r, lg = run_request(model, rq["ids"], args.decode, eos)
            else:
                if inflight is None:
                    for j in range(i, min(i + look + 1, len(stream))):
                        nxt = assign[j]
                        if nxt != cur_name:
                            gather = mode == "delta" and cur_name == FULL
                            if mode == "slots":
                                # O_DIRECT reads of the single copy; no
                                # page cache to evict.
                                fl, post = [], None
                            elif gather:
                                fl = []
                                post = assembler(cur_name, nxt, cur_loader.tensors)
                            elif mode == "delta":
                                fl = dfiles[cur_name, nxt]
                                post = assembler(cur_name, nxt, cur_loader.tensors)
                            else:
                                fl, post = files[nxt], None

                            def evict_all(fl=fl):
                                for p in fl:
                                    evict(p)

                            def start(fl=fl, post=post, gather=gather, nxt=nxt):
                                if mode == "slots":
                                    ld = SlotLoader(store, nxt)
                                    ld.start()
                                    return ld
                                if gather:
                                    ld = GatherLoader(nl, post)
                                else:
                                    # Into the full model, free each delta
                                    # layer once built (GPU memory).
                                    ld = PoolLoader(
                                        fl,
                                        args.inflight,
                                        post,
                                        release_after_post=nxt == FULL,
                                    )
                                ld.start()
                                return ld

                            timed("evict", evict_all)
                            ld = timed("start", start)
                            # Only the loader may hold the assembler (and
                            # through it the resident pool's tensors).
                            post = start = None
                            inflight = (nxt, ld)
                            rec["load_started_for"] = j
                            break
                if want != cur_name:
                    nm, ld = inflight
                    assert nm == want, (nm, want, i)
                    if mode == "slots":
                        hooks = slot_wait_hooks(model, store, ld, refs[want].gate)
                    else:
                        hooks = wait_hooks(model, ld, refs[want].gate, names)
                    r, lg = run_request(model, rq["ids"], args.decode, eos, hooks)
                    timed("join", ld.join)
                    rec["lead_s"] = r["t_start"] - ld.t0
                    rec["load_s"] = ld.t_ready[-1] - ld.t0

                    def check(ld=ld):
                        # Layer by layer against the host copy of the pool.
                        h, bad = host[want], []
                        for li, (n13, n2) in enumerate(names):
                            if mode == "slots":
                                mp = ld.maps[li]
                                L = store.layers[li]
                                ts = {n13: L["w13"][mp], n2: L["w2"][mp]}
                            else:
                                ts = ld.tensors[li]
                            if not (
                                torch.equal(ts[n13], h.w13[li].to("cuda"))
                                and torch.equal(ts[n2], h.w2[li].to("cuda"))
                            ):
                                bad.append(li)
                        fb = [
                            li
                            for li, x in enumerate(ld.load_info)
                            if x["fallback"]
                            or not x["copier_class"]
                            .lower()
                            .startswith(("dmab", "gath", "slot"))
                        ]
                        torch.cuda.synchronize()
                        return bad, fb

                    bad, fb = timed("check", check)
                    loads.append(
                        {
                            "i": i,
                            "pool": want,
                            "source": cur_name,
                            "mode": mode,
                            "bad_layers": bad,
                            "fallback": fb,
                        }
                    )
                    if mode == "slots":
                        loads[-1]["experts_read"] = sum(ld.entering)
                        loads[-1]["reads"] = sum(ld.reads)

                    def close(old=cur_loader, new=ld):
                        if mode == "slots":
                            # The old pool's slots that the new pool does
                            # not use become free.
                            store.commit(want, new.plan)
                        if old is not None:
                            old.close()
                        if mode == "delta":
                            # The delta buffers are no longer needed.
                            for x in new.loads:
                                if x is not None:
                                    x.close()
                            new.loads = [None] * len(new.loads)
                        # The assembler holds the old pool's tensors.
                        new.post = None

                    timed("close", close)
                    cur_loader, cur_name, inflight = ld, want, None

                    if gc_mode == "collect":
                        timed("gc", gc.collect)

                    def mem():
                        # Live PyTorch tensors, and device memory held
                        # outside PyTorch's allocator (the copier's buffers
                        # for a whole-pool load).
                        a = torch.cuda.memory_allocated()
                        free, total = torch.cuda.mem_get_info()
                        o = total - free - torch.cuda.memory_reserved()
                        alloc_after.append(a)
                        other_after.append(o)
                        rec["alloc_after_switch"] = a
                        rec["other_after_switch"] = o
                        free_min[0] = min(free_min[0], free)

                    timed("mem", mem)
                else:
                    r, lg = run_request(model, rq["ids"], args.decode, eos)
            timed("mem", count_device_calls)
            rec.update(
                {
                    "ttft_s": r["ttft_s"],
                    "total_s": r["total_s"],
                    "tokens": r["tokens"],
                }
            )
            t = clock()
            if ref is None:
                rec["logits"] = lg.cpu()
            else:
                rec["tokens_match"] = r["tokens"] == ref[i]["tokens"]
                rec["logits_bitwise"] = bool(torch.equal(lg.cpu(), ref[i]["logits"]))
            steps["record"] += clock() - t
            recs.append(rec)
        torch.cuda.synchronize()
        elapsed = clock() - t_pass0
        auto["on"] = False
        gc.callbacks.remove(gc_cb)
        harness = sum(steps[x] for x in HARNESS)
        s1 = sectors_read(dev)[0]
        if inflight is not None:  # a load started for a request past the end
            inflight[1].join()
            inflight[1].close()
        if cur_loader is not None:
            clear_slots(model)
            set_pool(model, refs[cur_name])
            cur_loader.close()
        if store is not None:
            cur_loader = inflight = None
            store.close()
        gc.collect()
        torch.cuda.empty_cache()
        return recs, {
            "pick_s": steps["pick"],
            "live_picks": n_picks[0],
            "pick_mismatches": pick_bad,
            "wall_s": elapsed - harness,
            "wall_with_harness_s": elapsed,
            "check_s": steps["check"],
            "steps_s": steps,
            "between_s": elapsed - sum(r["total_s"] for r in recs),
            "device_bytes_read": (s1 - s0) * 512,
            "initial_load_bytes": (s0 - evicted_before) * 512,
            "loads": loads,
            "mode": mode,
            "lookahead": look,
            "min_free_after_switch": free_min[0],
            "gc_mode": gc_mode,
            "alloc_after_switch": (
                {
                    "min": min(alloc_after),
                    "median": statistics.median(alloc_after),
                    "max": max(alloc_after),
                    "first": alloc_after[0],
                    "last": alloc_after[-1],
                }
                if alloc_after
                else None
            ),
            "other_after_switch": (
                {
                    "min": min(other_after),
                    "median": statistics.median(other_after),
                    "max": max(other_after),
                }
                if other_after
                else None
            ),
            "auto_gc": {"count": auto["n"], "seconds": auto["s"]},
            "memory": mem_snapshot(),
        }

    def mem_point(tag):
        """Record and print GPU memory at a stage (a diagnostic)."""
        free, total = torch.cuda.mem_get_info()
        m = mem_snapshot()
        m["free"], m["outside"] = free, total - free - m["reserved"]
        res.setdefault("memory_points", []).append([tag, m])
        print(
            f"mem {tag}: allocated {m['allocated'] / 1e9:.2f} reserved "
            f"{m['reserved'] / 1e9:.2f} outside {m['outside'] / 1e9:.2f} "
            f"free {free / 1e9:.2f} GB",
            flush=True,
        )

    def run_resident(stream, assign, picks=None):
        """The resident pass. The four pools and the full model do not fit
        in GPU memory together, so with the full model as a target the pass
        runs in two parts, each with its targets resident, and its records
        are merged in request order; the wall time is the sum."""
        groups = [[c for c in classes if c != FULL]]
        if FULL in set(assign):
            groups.append([FULL])
        recs, infos = [], []
        for g in groups:
            if not any(a in g for a in assign):
                continue
            refs_to_gpu(g)
            mem_point(f"resident {'+'.join(g)} loaded")
            r, info = run_pass(stream, assign, None, None, only=set(g), picks=picks)
            refs_to_host()
            mem_point(f"resident {'+'.join(g)} released")
            recs += r
            infos.append(info)
        recs.sort(key=lambda r: r["i"])
        assert [r["i"] for r in recs] == list(range(len(stream)))
        info = dict(infos[0])
        for k in ("wall_s", "wall_with_harness_s", "check_s", "between_s", "pick_s"):
            info[k] = sum(x[k] for x in infos)
        info["parts"] = infos
        return recs, info

    def run_arrival_pass(stream, arrivals, look, resident=False, forced=None):
        """Serve a stream whose requests arrive at the given offsets (s).

        resident: every pool resident (set_pool per request); forced is
        then the switch pass's per-request pools, replayed.
        """
        assert not router_sel, "arrival passes use an embedding selector"
        confident = args.arrival_rule in ("confident", "queue")
        assert not confident or args.selector == "emb-logreg"
        n = len(stream)
        clock = time.perf_counter
        clear_slots(model)
        cur = classes[0]
        K = 1 if resident else args.resident_pools
        loaded = [cur]  # resident pools, most recently used first
        store = None
        info = {
            "resident": resident,
            "lookahead": look,
            "rule": args.arrival_rule,
            "resident_pools": K,
        }
        if resident:
            set_pool(model, refs[cur])
        else:
            h0 = host[classes[0]]
            store = SlotStore(
                args.single_dir,
                {c: pjs[c] for c in classes},
                tuple(h0.w13[0].shape[1:]),
                tuple(h0.w2[0].shape[1:]),
                resident=K,
                host_tier=args.host_tier,
            )
            info["host_tier_bytes"] = store.host_bytes
            info["host_tier_fill_s"] = store.host_fill_s
            t = clock()
            ld = SlotLoader(store, cur)
            ld.start()
            ld.join()
            for li in range(nl):
                set_slot_layer(model, store, li, refs[cur].gate[li], ld.maps[li])
            store.commit(cur, ld.plan, maps=ld.maps)
            info["startup_load_s"] = clock() - t
            info["slots"] = store.slots()
            info["slot_bytes"] = store.bytes
        torch.cuda.synchronize()
        picks, mism, confs = [None] * n, [], [0.0] * n
        state = {"seen": 0, "pick_s": 0.0}
        recs, assign, loads = [], [], []
        inflight = None  # (pool, loader, started_for)
        t0 = clock()

        def now():
            return clock() - t0

        def make_visible():
            while state["seen"] < n and arrivals[state["seen"]] <= now():
                j = state["seen"]
                d, k = stream[j]
                rq = reqs[d][k]
                ts = clock()
                with torch.no_grad():
                    q = torch.tensor(rq["q"], device="cuda")
                    e = emb_w[q].float().mean(0).cpu()
                p = pick_of(e)
                if confident:
                    confs[j] = conf_of(e)
                state["pick_s"] += clock() - ts
                if p != rq["pick"]:
                    mism.append(j)
                picks[j] = p
                state["seen"] += 1

        hold = args.arrival_rule in ("hold", "confident", "queue")
        queue_rule = args.arrival_rule == "queue"
        tau = sel_info.get("confident", {}).get("threshold", float("inf"))

        def plan(i, c):
            out = []
            held = list(loaded)
            for j in range(i, state["seen"]):
                p = picks[j]
                nxt_vis = j + 1 < state["seen"]
                if queue_rule:
                    if nxt_vis:
                        agree = picks[j + 1] == p
                    else:
                        agree = (j >= 1 and picks[j - 1] == p) or confs[j] >= tau
                elif hold:
                    agree = (
                        (nxt_vis and picks[j + 1] == p)
                        or (j >= 1 and picks[j - 1] == p)
                        or (confident and confs[j] >= tau)
                    )
                else:
                    agree = not nxt_vis or picks[j + 1] == p
                if p != c and (agree or p in held):
                    c = p
                    held = [p] + [x for x in held if x != p][: K - 1]
                out.append(c)
            return out

        def start_load(pool, i):
            ld = SlotLoader(store, pool)
            ld.start()
            loads.append({"pool": pool, "started_before": i, "t": now()})
            return (pool, ld, i)

        for i, (d, k) in enumerate(stream):
            make_visible()
            if state["seen"] <= i:
                time.sleep(max(0.0, arrivals[i] - now()))
                make_visible()
            want = forced[i] if forced is not None else plan(i, cur)[0]
            rq = reqs[d][k]
            rec = {"i": i, "domain": d, "id": rq["id"], "pool": want}
            rec["arrival_s"] = arrivals[i]
            rec["switched"] = want not in loaded if not resident else want != cur
            rec["resident_swap"] = not resident and want != cur and want in loaded
            if resident:
                set_pool(model, refs[want])
                r, lg = run_request(model, rq["ids"], args.decode, eos)
            else:
                if (
                    inflight is not None
                    and want in loaded
                    and not inflight[1].thread.is_alive()
                    and inflight[0] != picks[i]
                    and inflight[0] not in plan(i, cur)[: look + 1]
                ):
                    # A finished prefetch nothing visible needs any more:
                    # drop it so another can start (its slots stay free).
                    inflight[1].join()
                    loads[-1]["dropped"] = True
                    inflight = None
                if inflight is not None and want not in loaded and inflight[0] != want:
                    # A prefetch for a pool this request does not use.
                    inflight[1].join()
                    loads[-1]["dropped"] = True
                    inflight = None
                if inflight is None:
                    nxt = next(
                        (p for p in plan(i, cur)[: look + 1] if p not in loaded), None
                    )
                    if want not in loaded:
                        nxt = want
                    elif nxt is None and hold and picks[i] not in loaded:
                        # Speculative: this request runs on the loaded
                        # pool; the next may confirm its pick.
                        nxt = picks[i]
                    if nxt is not None:
                        inflight = start_load(nxt, i)
                if rec["resident_swap"]:
                    # Another resident pool: point the layers at its slots.
                    for li in range(nl):
                        set_slot_layer(
                            model, store, li, refs[want].gate[li], store.maps[want][li]
                        )
                    r, lg = run_request(model, rq["ids"], args.decode, eos)
                elif want != cur:
                    pool, ld, _ = inflight
                    hooks = slot_wait_hooks(model, store, ld, refs[want].gate)
                    r, lg = run_request(model, rq["ids"], args.decode, eos, hooks)
                    ld.join()
                    rec["lead_s"] = r["t_start"] - ld.t0
                    rec["load_s"] = ld.t_ready[-1] - ld.t0
                    loads[-1]["used_by"] = i
                    store.commit(want, ld.plan, keep=loaded[: K - 1], maps=ld.maps)
                    inflight = None
                else:
                    r, lg = run_request(model, rq["ids"], args.decode, eos)
            cur = want
            loaded = [want] + [x for x in loaded if x != want][: K - 1]
            assign.append(want)
            rec.update(
                {
                    "start_s": r["t_start"] - t0,
                    "queue_s": r["t_start"] - t0 - arrivals[i],
                    "ttft_s": r["ttft_s"],
                    "total_s": r["total_s"],
                    "latency_s": r["t_start"] - t0 - arrivals[i] + r["ttft_s"],
                    "tokens": r["tokens"],
                    "logits": lg.cpu(),
                }
            )
            recs.append(rec)
        torch.cuda.synchronize()
        info["elapsed_s"] = now()
        if inflight is not None:
            inflight[1].join()
        if store is not None:
            clear_slots(model)
            set_pool(model, refs[classes[0]] if resident else host[classes[0]])
            store.close()
        gc.collect()
        torch.cuda.empty_cache()
        info.update(
            {
                "assign": assign,
                "pick_s": state["pick_s"],
                "pick_mismatches": mism,
                "loads": loads,
                "switches": sum(r["switched"] for r in recs),
                "resident_swaps": sum(r.get("resident_swap", False) for r in recs),
            }
        )
        return recs, info

    def latency_summary(rows):
        def q(v, f):
            v = sorted(v)
            return v[min(len(v) - 1, int(f * len(v)))] * 1e3 if v else None

        out = {}
        for name, sel in (
            ("all", rows),
            ("switched", [r for r in rows if r["switched"]]),
            ("first", rows[:1]),
        ):
            lat = [r["latency_s"] for r in sel]
            out[name] = {
                "n": len(sel),
                "latency_ms_median": q(lat, 0.5),
                "latency_ms_p90": q(lat, 0.9),
                "latency_ms_p99": q(lat, 0.99),
                "queue_ms_median": q([r["queue_s"] for r in sel], 0.5),
                "ttft_ms_median": q([r["ttft_s"] for r in sel], 0.5),
            }
        return out

    # Warm-up: untimed, a short stream through every pass type.
    n_items = {d: len(reqs[d]) for d in domains}
    warm = make_stream(domains, n_items, 1, args.seed - 1)[:12]
    wa = [reqs[d][k]["pick"] for d, k in warm]
    wp = None
    if router_sel:
        ws = router_seqs(warm)["selector"]
        wa, wp = ws["assign"], ws["picks"]
    mem_point("setup done")
    wref, _ = run_resident(warm, wa, wp)
    for mode in args.modes:
        for g in args.gc:
            run_pass(warm, wa, max(args.lookahead), wref, mode, g, picks=wp)

    res["streams"] = {}
    for R in args.run_lengths:
        stream = make_stream(domains, n_items, R, args.seed + R)
        if args.limit:
            stream = stream[: args.limit]
        picks = [reqs[d][k]["pick"] for d, k in stream]
        oracle = [d if d in classes else args.unpooled_pool for d, _ in stream]
        deb = debounce(picks, picks[0])
        pol_picks = {}
        if router_sel:
            rs = router_seqs(stream)
            picks, deb = rs["selector"]["assign"], rs["debounce"]["assign"]
            pol_picks = {p: rs[p]["picks"] for p in rs}
        allfull = [FULL] * len(stream)
        st = {
            "n": len(stream),
            "domain_switches": switches([d for d, _ in stream]),
            "order": [[d, reqs[d][k]["id"]] for d, k in stream],
            "offline": {
                name: {"pool_switches": switches(seq), "quality": quality(stream, seq)}
                for name, seq in (
                    ("selector", picks),
                    ("oracle", oracle),
                    ("debounce", deb),
                )
                + ((("full", allfull),) if FULL in classes else ())
            },
            "passes": {},
        }
        if router_sel:
            st["router_picks"] = rs
        res["streams"][str(R)] = st
        assigns = {
            "selector": picks,
            "debounce": deb,
            "oracle": oracle,
            "full": allfull,
        }
        med = statistics.median
        for pol in args.policies:
            seq = assigns[pol]
            key = lambda m, q, g: (  # noqa: E731
                f"{pol}/{m}-Q{q}" + ("-nogc" if g == "none" else "")
            )
            pp = pol_picks.get(pol)
            ref, info = run_resident(stream, seq, pp)
            st["passes"][f"{pol}/resident"] = {"info": info, "rows": ref}
            combos = [
                (m, q, g) for m in args.modes for q in args.lookahead for g in args.gc
            ]
            # Rotate the pass order across streams and policies.
            rot = (args.run_lengths.index(R) + args.policies.index(pol)) % len(combos)
            for m, q, g in combos[rot:] + combos[:rot]:
                rows, info = run_pass(stream, seq, q, ref, m, g, picks=pp)
                st["passes"][key(m, q, g)] = {"info": info, "rows": rows}
                aa = info["alloc_after_switch"] or {}
                print(
                    f"R={R} {pol} {m} Q={q} gc={g}: wall {info['wall_s']:.1f} s "
                    f"(with test steps {info['wall_with_harness_s']:.1f} s) vs "
                    f"resident {st['passes'][pol + '/resident']['info']['wall_s']:.1f}"
                    f" s, {len(info['loads'])} loads, min free "
                    f"{info['min_free_after_switch'] / 1e9:.1f} GB, allocated "
                    f"after switch {aa.get('min', 0) / 1e9:.2f}-"
                    f"{aa.get('max', 0) / 1e9:.2f} GB, auto gc "
                    f"{sum(info['auto_gc']['seconds']):.2f} s "
                    f"{info['auto_gc']['count']}, steps "
                    + " ".join(f"{a}={b:.1f}" for a, b in info["steps_s"].items()),
                    flush=True,
                )
            summ = {
                "pool_switches": switches(seq),
                "domain_switches": st["domain_switches"],
                "resident_wall_s": st["passes"][f"{pol}/resident"]["info"]["wall_s"],
                "resident_ttft_ms_median": med(r["ttft_s"] for r in ref) * 1e3,
                "resident_pick_s": st["passes"][f"{pol}/resident"]["info"]["pick_s"],
                "resident_pick_mismatches": len(
                    st["passes"][f"{pol}/resident"]["info"]["pick_mismatches"]
                ),
                "quality": st["offline"][pol]["quality"],
            }
            for m, q, g in combos:
                p = st["passes"][key(m, q, g)]
                rows = p["rows"]
                ex = [(a["ttft_s"] - b["ttft_s"]) * 1e3 for a, b in zip(rows, ref)]
                sw = [e for e, r in zip(ex, rows) if r["switched"]]
                limit = max(10.0, 0.05 * summ["resident_ttft_ms_median"])
                leads = [r["lead_s"] * 1e3 for r in rows if "lead_s" in r]
                loads = [r["load_s"] * 1e3 for r in rows if "load_s" in r]
                s_ = {
                    "wall_s": p["info"]["wall_s"],
                    "throughput_loss": p["info"]["wall_s"] / summ["resident_wall_s"]
                    - 1,
                    "ttft_excess_ms_median": med(ex),
                    "ttft_excess_ms_p90": sorted(ex)[int(0.9 * len(ex))],
                    "switched_n": len(sw),
                    "switched_excess_ms_median": med(sw) if sw else None,
                    "switched_excess_ms_p90": (
                        sorted(sw)[int(0.9 * len(sw))] if sw else None
                    ),
                    "switched_hidden_fraction": (
                        sum(e <= limit for e in sw) / len(sw) if sw else None
                    ),
                    "lead_ms_median": med(leads) if leads else None,
                    "load_ms_median": med(loads) if loads else None,
                    "device_bytes_read": p["info"]["device_bytes_read"],
                    "wall_with_harness_s": p["info"]["wall_with_harness_s"],
                    "steps_s": p["info"]["steps_s"],
                    "between_s": p["info"]["between_s"],
                    "pick_s": p["info"]["pick_s"],
                    "live_picks": p["info"]["live_picks"],
                    "pick_mismatches": len(p["info"]["pick_mismatches"]),
                    "correct": all(
                        r["tokens_match"] and r["logits_bitwise"] for r in rows
                    )
                    and all(
                        not ld["bad_layers"] and not ld["fallback"]
                        for ld in p["info"]["loads"]
                    ),
                }
                # A live pick that differs from the precomputed one would
                # serve another pool than the sequence assumes.
                s_["correct"] = (
                    s_["correct"]
                    and s_["pick_mismatches"] == 0
                    and summ["resident_pick_mismatches"] == 0
                )
                s_["keeps_up"] = (
                    s_["correct"]
                    and s_["throughput_loss"] <= 0.05
                    and (s_["switched_excess_ms_median"] or 0.0) <= limit
                )
                s_["alloc_after_switch"] = p["info"]["alloc_after_switch"]
                s_["auto_gc"] = p["info"]["auto_gc"]
                summ[key(m, q, g).split("/", 1)[1]] = s_
            st.setdefault("summary", {})[pol] = summ
            print(json.dumps({R: {pol: summ}}, indent=1), flush=True)
            for r in ref:
                r.pop("logits", None)
        if args.arrival_loads:
            assert args.modes == ["slots"], "arrival passes use slot switches"
            p0 = args.policies[0]
            s_mean = st["passes"][f"{p0}/resident"]["info"]["wall_s"] / len(stream)
            st["arrivals"] = {"mean_service_s": s_mean, "loads": {}}
            look = max(args.lookahead)
            for rho in args.arrival_loads:
                rng = random.Random(args.arrival_seed + int(rho * 1000) + R)
                arr, t = [], 0.0
                for _ in stream:
                    arr.append(t)
                    t += rng.expovariate(rho / s_mean)
                sw, sw_info = run_arrival_pass(stream, arr, look)
                refs_to_gpu()
                rs, rs_info = run_arrival_pass(
                    stream, arr, look, resident=True, forced=sw_info["assign"]
                )
                refs_to_host()
                ok_rows = all(
                    a["tokens"] == b["tokens"] and torch.equal(a["logits"], b["logits"])
                    for a, b in zip(sw, rs)
                )
                for r_ in sw + rs:
                    r_.pop("logits", None)
                summ = {
                    "offered_load": rho,
                    "switch": latency_summary(sw),
                    "resident": latency_summary(rs),
                    "switches": sw_info["switches"],
                    "resident_swaps": sw_info["resident_swaps"],
                    "resident_pools": args.resident_pools,
                    "slot_bytes": sw_info.get("slot_bytes"),
                    "dropped_prefetches": sum(
                        1 for x in sw_info["loads"] if x.get("dropped")
                    ),
                    "startup_load_s": sw_info["startup_load_s"],
                    "pick_ms_per_request": sw_info["pick_s"] / len(stream) * 1e3,
                    "pick_mismatches": len(sw_info["pick_mismatches"])
                    + len(rs_info["pick_mismatches"]),
                    "correct": ok_rows,
                    "elapsed_s": [sw_info["elapsed_s"], rs_info["elapsed_s"]],
                    "quality": quality(stream, sw_info["assign"]),
                }
                st["arrivals"]["loads"][str(rho)] = {
                    "summary": summ,
                    "switch": {"info": sw_info, "rows": sw},
                    "resident": {"info": rs_info, "rows": rs},
                }
                print(json.dumps({R: {f"arrivals@{rho}": summ}}, indent=1), flush=True)
        write_json(out_path, res)
    res["memory_final"] = mem_snapshot()
    write_json(out_path, res)


if __name__ == "__main__":
    main()
