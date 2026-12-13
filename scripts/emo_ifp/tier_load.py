#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Time a three-tier expert store that fetches every missed expert.

tier_sim.py replays a routing trace against a store with the routed
experts in GPU memory, pinned host memory and a drive, and projects the
wait from assumed costs per fetch. This script measures the wait. The
router is not restricted: when a decode step routes to an expert that
is not in GPU memory, the step stops in that layer, fetches the expert
and continues, so the output is that of the full model.

Per layer the GPU holds S + D expert slots:

  S fixed   the S experts a usage profile ranks highest
  D slots   start with the next D profile ranks; a fetched expert
            replaces the least recently used one (never a fixed one)

A missed expert within the first S + M profile ranks is copied from
pinned host memory. Any other missed expert is read from the drive
into GPU memory with io_uring fixed reads on a registered dma-buf.
An evicted expert is dropped: the host set is fixed and read-only, so
eviction copies nothing. For simplicity the process pins every layer
file in host memory and uses the copy only for the host set, so the
run does not show the host memory an M-expert set needs (M x expert
bytes x layers).

Per request the prompt is prefilled on the full weights (a prompt
routes to more experts than the slots hold, see tier_sim.py), then
the continuation is decoded one token at a time, teacher forced, with
the KV cache kept. Every arm decodes the same tokens:

  plain      full weights in GPU memory, no hook
  resident   full weights, with the hook that reads the routed experts
             of each layer (the cost of looking, with nothing to fetch)
  S+D/M      the store above

The added time of an arm is its time per token minus the resident
arm's time on the same token of the same request.

An arm can read ahead A layers. When layer i routes, the routers of
layers i+1 to i+A are applied to the same input, and the experts they
name are fetched without a wait: drive reads stay in flight and host
copies run on a second GPU stream while the layers before compute. A
guess only starts a fetch early. Each layer still fetches what its
own router picks, so the output stays that of the full model. A guess
replaces a least recently used slot, so a wrong guess can cost a
fetch. The added time includes the cost of the guess.

With --batch B the store decodes B requests together. A layer then
needs, before it runs, the union of the experts its router picks for
the B tokens of the step, so an arm needs at least B times the routed
experts per token in slots. The prompts of a batch are cut to the
length of the shortest (their last tokens are kept), and times are
per step of B tokens. --mix fills a batch from all domains in turn.

An arm can also guess for the next step (N). After a layer has its
experts, the N experts that follow the routed ones in the router's
order, for each request, are fetched for the same layer of the next
step, without a wait. The lead is one whole step, not one layer. A
guess must have at least --next-ratio of the probability of the last
routed expert, and it never replaces an expert that a step of the
last --guard steps used, so the recent experts stay as a window.

An arm may have fewer slots than B times the routed experts per
token. When the union of a step does not fit in a layer, the layer
runs the batch in two halves, one after the other (and halves again
if needed), so the output stays that of the full model.

--second-dir names a second copy of the layer files on another drive.
Every arm that reads the drive then runs a second time (name suffix
"two"), with each read split in two halves, one per drive, so one
missed expert is read from both drives at the same time. A mirror
stands in for a striped store, which would hold each half once.

--route RULE K0 [S D M] adds an arm with a changed routing in the
decode steps; the prompt keeps the model's routing. 'keep' lets each
token use only its K0 most probable experts. 'fill' is the batch-aware
routing of arXiv 2511.02237: each token keeps its K0 most probable
experts and fills its other places from the experts that some token of
the batch keeps, so a layer runs only the union of the kept sets. Each
expert has the weight that the unchanged router gives it. 'norm' is
'fill' with the router probabilities taken over that union only. 'res'
is 'fill' on a store, where a token may also fill its places from
every expert that a GPU slot of the layer holds at that step; routing
toward experts in memory is the idea of arXiv 2412.00099. Its output
depends on what the slots hold, so it is judged on the store arm. 'cap'
bounds the set: a layer runs only the K0 experts with the most router
probability summed over the batch, with the unchanged router's
weights. Such an arm runs on the full weights. Its output is not that of the
unchanged model, so it is judged by its loss per token against the
unchanged model on the same continuation. With S D M the arm also runs
on that store, which must reproduce the logits of the full-weight arm
with the same routing.

--answers Q scores the items as multiple-choice questions and stops:
each choice is decoded as the continuation of its question, and the
choice with the highest log probability per character is the answer.
The last Q tokens of the question are decoded as well, so a changed
routing then also applies to them. Batches hold prompts of like
length. With --generate G each arm also writes G tokens of its own
by greedy decode, and its written answer is the choice that shares
the most first tokens with this text.

--drift G is a free generation test and stops: the unchanged model
and each arm with a changed routing write G tokens by greedy decode
from the same prompts. The run reports where each text first leaves
the text of the unchanged model, and the loss per token that the
unchanged model gives to each text.

The run prints the GPU memory at each stage: in tensors, held by the
PyTorch allocator, and in use on the device. --compact moves the model
through host memory once after the load, so that its weights sit in
new allocator segments. The slot store allocates outside that
allocator and can use only what the allocator returns to the device.

Usage:
    tier_load.py MODEL_DIR OUT_DIR --configs TUNED.json \
        --single-dir DIR --domain NAME ITEMS.json --resident NAME POOL.json \
        --arm S D M [A [N]] [--arm ...] [--requests 16] [--tokens 96] \
        [--batch 1] [--mix] [--second-dir DIR] \
        [--route RULE K0 [S D M]] [--compact]

M of -1 puts every expert outside the GPU set in host memory. A is the
number of layers of read-ahead and N the number of next-step guesses
per request (both default 0).
"""

import argparse
import gc
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_model, runtime_identity, write_json  # noqa: E402
from slot_store import SlotStore  # noqa: E402


class Overflow(Exception):
    """The experts of a step do not fit in the slots of a layer."""


class Tier:
    """Slot state of one arm: S fixed and D least-recently-used slots."""

    def __init__(self, store, n_routed, S, D, M, A=0, two=False, N=0, guard=4):
        self.two = two
        self.N, self.guard, self.splits = N, guard, 0
        self.store, self.E, self.S, self.D = store, n_routed, S, D
        self.M = n_routed - S if M < 0 else M
        # Read-ahead: A layers. Its host copies run on a second stream
        # so that they overlap the compute of the layers before.
        self.A = A
        self.side = torch.cuda.Stream() if A or N else None
        self.pend = [[] for _ in store.layers]
        self.copies = [None] * store.nl
        self.pred = [{} for _ in store.layers]
        self.ph = self.pd = self.used = 0
        self.rec = [0] * (A + 1)
        self.recn = [0] * (A + 1)
        # Experts guessed, to give the share of guesses that were used.
        self.gn = [0] * (A + 1)
        self.order = None
        self.sm = [
            torch.zeros(n_routed, dtype=torch.int64, device="cuda")
            for _ in store.layers
        ]
        self.lay = [None] * store.nl
        self.h = self.d = self.n = 0
        self.drive_s = 0.0

    def _reap(self, uds):
        t = time.perf_counter()
        for ud, n in uds:
            res = self.store.ring.wait(ud)
            if res < 0:
                raise OSError(-res, os.strerror(-res))
            if res != n:
                raise IOError(f"short read: {res} of {n} bytes")
        self.drive_s += time.perf_counter() - t

    def _fetch(self, li, pairs, wait=True):
        """pairs: [(expert, slot)]. Host set by copy, the rest by read.

        With wait unset the fetch is a read-ahead: the copies go to the
        second stream and the reads stay in flight until need() of the
        layer collects them.
        """
        st, L = self.store, self.store.layers[li]
        rank = self.lay[li]["rank"]
        host = [[L["pos"][e], s, 1] for e, s in pairs if rank[e] < self.S + self.M]
        drive = [[L["pos"][e], s, 1] for e, s in pairs if rank[e] >= self.S + self.M]
        if host and wait:
            st._copy(li, host)
        elif host:
            with torch.cuda.stream(self.side):
                st._copy(li, host)
                # The stream runs in order: this event also covers the
                # earlier copies for the layer, and none for later ones.
                self.copies[li] = torch.cuda.Event()
                self.copies[li].record(self.side)
        if drive:
            st.split = self.two
            uds = st._queue(li, drive)
            st.ring.submit()
            if wait:
                self._reap(uds)
            else:
                self.pend[li] += uds
        return len(host), len(drive)

    def _settle(self, li, block):
        """Collect the read-ahead of layer li before its slots are used."""
        if self.pend[li]:
            self._reap(self.pend[li])
            self.pend[li] = []
        if self.copies[li] is not None:
            if block or self.N:
                # A read is about to target a slot: no copy may follow
                # it. Next-step guesses can queue more copies than one
                # step takes, so the wait for them is on the host too.
                self.copies[li].synchronize()
            else:
                torch.cuda.current_stream().wait_event(self.copies[li])
            self.copies[li] = None

    def seed(self, order):
        """Start of a request: the profile's first S + D experts."""
        # The arms share the slots of one store: load the whole set
        # again when another arm, or another profile, used them last.
        fresh = order is not self.order or self.store.owner is not self
        self.order = order
        self.store.owner = self
        for li in range(self.store.nl):
            o = order[li]
            if fresh:
                rank = [0] * self.E
                for r, e in enumerate(o):
                    rank[e] = r
                st = {"rank": rank, "slot": {}, "dyn": [None] * self.D}
                st["fly"] = set()
                self.lay[li] = st
                # Untimed: the fixed set, from host memory.
                self.store._copy(
                    li, [[self._pos(li, e), s, 1] for s, e in enumerate(o[: self.S])]
                )
            st = self.lay[li]
            put = []
            for j, e in enumerate(o[self.S : self.S + self.D]):
                if st["dyn"][j] != e:
                    put.append([self._pos(li, e), self.S + j, 1])
                    st["dyn"][j] = e
            if put:
                self.store._copy(li, put)
            st["slot"] = {e: s for s, e in enumerate(o[: self.S])}
            st["slot"].update({e: self.S + j for j, e in enumerate(st["dyn"])})
            # Before the first use, recency is the profile order.
            st["last"] = [-r - 1 for r in st["rank"]]
            self.sm[li].zero_()
            es = torch.tensor(list(st["slot"]), device="cuda")
            self.sm[li][es] = torch.tensor(list(st["slot"].values()), device="cuda")
        torch.cuda.synchronize()

    def _pos(self, li, e):
        return self.store.layers[li]["pos"][e]

    def need(self, li, ids, t):
        """Make the experts ids of layer li resident before they run."""
        st = self.lay[li]
        slot, last = st["slot"], st["last"]
        miss = [e for e in ids if e not in slot]
        want = set(ids)
        if len(miss) > sum(e not in want for e in st["dyn"]):
            raise Overflow
        self.n += len(ids)
        if self.A or self.N:
            for j, guess in self.pred[li].items():
                self.rec[j] += len(guess & want)
                self.recn[j] += len(ids)
                self.gn[j] += len(guess)
            self.pred[li] = {}
            self.used += len(st["fly"] & want)
            st["fly"] = set()
            drive = any(st["rank"][e] >= self.S + self.M for e in miss)
            self._settle(li, drive)
        for e in ids:
            last[e] = t
        if not miss:
            return
        out = sorted((e for e in st["dyn"] if e not in want), key=last.__getitem__)
        assert len(out) >= len(miss), (li, len(out), len(miss))
        pairs = []
        for e, v in zip(miss, out):
            s = slot.pop(v)
            slot[e] = s
            st["dyn"][s - self.S] = e
            pairs.append((e, s))
        h, d = self._fetch(li, pairs)
        self.h += h
        self.d += d
        es = torch.tensor([e for e, _ in pairs], device="cuda")
        self.sm[li][es] = torch.tensor([s for _, s in pairs], device="cuda")

    def census(self, t, windows=(16, 64)):
        """Slots in use at step t, summed over the layers.

        Returns the slots whose expert ran in step t, the slots whose
        expert did not run in the last w steps for each w in windows
        (None before step w), and the slots whose expert did not run
        since the start of the request. A slot gets a new expert only
        when a token routes to it, so the last use of the expert in a
        slot is the last use of the slot.
        """
        assert not self.A and not self.N
        now, never, stale = 0, 0, [0] * len(windows)
        for st in self.lay:
            last = [st["last"][e] for e in st["slot"]]
            now += sum(x == t for x in last)
            never += sum(x < 0 for x in last)
            for i, w in enumerate(windows):
                stale[i] += sum(x <= t - w for x in last)
        stale = [x if t >= w else None for x, w in zip(stale, windows)]
        return now, stale, never

    def drain(self):
        """Collect every fetch that is still in flight."""
        for li in range(self.store.nl):
            self._settle(li, True)

    def ahead(self, li, j, ids, t):
        """Start to fetch the experts guessed for layer li, j layers early.

        j of 0 is a guess for the next step of the same layer. It leaves
        alone the experts that the last guard steps used.
        """
        st = self.lay[li]
        slot, last, fly = st["slot"], st["last"], st["fly"]
        self.pred[li][j] = set(ids)
        miss = [e for e in ids if e not in slot]
        if not miss:
            return
        # Never replace an expert that this token guessed or fetched: a
        # second fetch into its slot could finish before the first.
        keep = set(ids) | fly
        out = sorted((e for e in st["dyn"] if e not in keep), key=last.__getitem__)
        if j == 0:
            out = [e for e in out if last[e] <= t - self.guard]
        pairs = []
        for e, v in zip(miss, out):
            s = slot.pop(v)
            slot[e] = s
            st["dyn"][s - self.S] = e
            # Newer than every earlier token, older than a routed expert.
            last[e] = t - 0.5
            fly.add(e)
            pairs.append((e, s))
        if not pairs:
            return
        h, d = self._fetch(li, pairs, wait=False)
        self.ph += h
        self.pd += d
        es = torch.tensor([e for e, _ in pairs], device="cuda")
        self.sm[li][es] = torch.tensor([s for _, s in pairs], device="cuda")


# 0.975 quantiles of Student's t for 1 to 30 degrees of freedom.
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228]
T975 += [2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086]
T975 += [2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def half_width(d, t=False):
    """Half width of the 95% interval of the mean of d: normal, or
    Student's t for a small number of values."""
    n = len(d)
    if n < 2:
        return None
    q = T975[n - 2] if t and n - 2 < len(T975) else 1.96
    return q * statistics.stdev(d) / n**0.5


def quantile(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def gpu_bytes():
    """GPU memory in bytes: in tensors, held by the PyTorch allocator and
    in use on the device by all holders. Also the largest free block in
    the allocator, and its segments as [size, number, bytes in use]."""
    free, total = torch.cuda.mem_get_info()
    sizes, idle = {}, 0
    for seg in torch.cuda.memory_snapshot():
        n = sizes.setdefault(seg["total_size"], [0, 0])
        n[0] += 1
        for b in seg["blocks"]:
            if b["state"] == "inactive":
                idle = max(idle, b["size"])
            else:
                n[1] += b["size"]
    return {
        "tensors": torch.cuda.memory_allocated(),
        "held": torch.cuda.memory_reserved(),
        "device_used": total - free,
        "largest_free_block": idle,
        "segments": sorted([size, *n] for size, n in sizes.items()),
    }


def max_diff(a, b):
    """Largest absolute difference of two logit tensors [T, B, V]. It
    takes one step at a time, so that no temporary has their size. The
    second tensor may be in host memory."""
    return max(float((x - y.to(x.device)).abs().max()) for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--single-dir", required=True)
    ap.add_argument("--domain", nargs=2, action="append", required=True)
    ap.add_argument("--resident", nargs=2, action="append", required=True)
    ap.add_argument(
        "--arm",
        nargs="+",
        type=int,
        action="append",
        required=True,
        metavar="N",
        help="S D M [A [N]]: fixed, slots, host experts, layers of "
        "read-ahead, next-step guesses per request",
    )
    ap.add_argument("--requests", type=int, default=16, help="per domain")
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--warmup", type=int, default=1, help="untimed batches")
    ap.add_argument(
        "--batch",
        type=int,
        default=1,
        help="requests decoded together; a layer then needs the union "
        "of the experts its router picks for them",
    )
    ap.add_argument(
        "--answers",
        type=int,
        metavar="Q",
        help="score the answers of the multiple-choice items and stop. "
        "Each choice is decoded as the continuation of its question, "
        "and the choice with the highest log probability per character "
        "is the answer. The last Q tokens of the question are decoded "
        "too, so with Q above 0 a changed routing also applies to them. "
        "Only 'plain' and the --route arms on the full weights run",
    )
    ap.add_argument(
        "--generate",
        type=int,
        default=0,
        metavar="G",
        help="with --answers 0: also let each arm write G tokens of its "
        "own (greedy), and take as its answer the choice that this "
        "text starts with",
    )
    ap.add_argument(
        "--drift",
        type=int,
        default=0,
        metavar="G",
        help="free generation test: each arm with a changed routing "
        "writes G tokens by greedy decode, and the run compares its "
        "text with the text of the unchanged model and scores both "
        "texts with the unchanged model",
    )
    ap.add_argument(
        "--prompt-max",
        type=int,
        help="with --answers: keep at most this many prompt tokens",
    )
    ap.add_argument(
        "--mix",
        action="store_true",
        help="fill a batch from all domains in turn, not from one; the "
        "profile is then the one of the first request of the batch",
    )
    ap.add_argument(
        "--second-dir",
        help="a copy of the layer files on a second drive; arms that "
        "read the drive also run with each read split over both",
    )
    ap.add_argument(
        "--next-ratio",
        type=float,
        default=0.5,
        help="a next-step guess needs this share of the probability of "
        "the last routed expert",
    )
    ap.add_argument(
        "--guard",
        type=int,
        default=4,
        help="a next-step guess never replaces an expert used in the "
        "last GUARD steps",
    )
    ap.add_argument(
        "--route",
        nargs="+",
        action="append",
        default=[],
        metavar="RULE",
        help="RULE K0 [S D M]: an arm with a changed routing in the "
        "decode steps. 'keep' uses only the K0 most probable experts "
        "of each token. 'fill' lets each token use its most probable "
        "experts among those that some token of the batch keeps. "
        "'norm' is 'fill' with the router probabilities taken over "
        "that set only. 'cap' uses the K0 experts with the most "
        "router probability summed over the batch. 'res' is 'fill' "
        "where a token may also use every expert that a GPU slot of "
        "the layer holds; it needs S D M. The arm runs on the full "
        "weights; with S D M it also runs on that store",
    )
    ap.add_argument("--host-ms", type=float, default=0.46)
    ap.add_argument("--drive-ms", type=float, default=1.7)
    ap.add_argument(
        "--compact",
        action="store_true",
        help="move the model through host memory once after the load, so "
        "that its weights sit in new allocator segments",
    )
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from fused_moe import ConfigTable, install_fused

    stages = {}

    def note(stage):
        """Record and print the GPU memory at a stage of the run."""
        g = stages[stage] = gpu_bytes()
        top = sorted(g["segments"], key=lambda x: -x[0] * x[1])[:4]
        print(
            f"GPU memory {stage}: tensors {g['tensors'] / 2**30:.2f}, allocator "
            f"{g['held'] / 2**30:.2f}, device {g['device_used'] / 2**30:.2f} GiB; "
            f"largest free block {g['largest_free_block'] / 2**30:.2f} GiB; "
            "largest segment sizes "
            + ", ".join(
                f"{n} x {size / 2**20:.0f} MiB ({used / 2**30:.2f} GiB in use)"
                for size, n, used in top
            ),
            flush=True,
        )

    model, tok = load_model(args.model_dir)
    note("after the load")
    layers = model.model.layers
    nl = len(layers)
    res = {"runtime": runtime_identity(), "args": vars(args), "gpu_bytes": stages}
    res["fused_configs"] = install_fused(model, ConfigTable(args.configs)).source
    note("after the stacking")
    if args.compact:
        # A round trip through host memory puts the weights in new
        # allocator segments, so that the allocator can return the
        # segments of the load to the device.
        model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        note("with the model in host memory")
        model.to("cuda")
        torch.cuda.synchronize()
        note("with the model back")
    m0 = layers[0].mlp
    n_routed = m0.num_routed
    k = m0.top_k - m0.num_shared
    T, B = args.tokens, args.batch
    full = [(l.mlp.w13.data, l.mlp.w2.data) for l in layers]
    expert_bytes = full[0][0][0].nbytes + full[0][1][0].nbytes
    if any(len(a) not in (3, 4, 5) for a in args.arm):
        ap.error("--arm takes S D M [A [N]]")
    args.arm = [tuple(a) + (0,) * (5 - len(a)) for a in args.arm]
    for S, D, M, A, N in args.arm:
        assert S >= 0 and S + D <= n_routed and 0 <= A < nl, (S, D, A)
        # One request routes a step to k experts in a layer. A batch
        # whose union does not fit runs the layer in halves.
        assert D >= k, f"{D} slots cannot hold {k} experts of one request"
        assert not A or B == 1, "layer read-ahead is for a batch of one"
        assert 0 <= N <= n_routed - k, N
    routes, route_tiers = {}, []
    for spec in args.route:
        if len(spec) not in (2, 5) or spec[0] not in (
            "keep",
            "fill",
            "norm",
            "cap",
            "res",
        ):
            ap.error("--route takes keep|fill|norm|cap|res K0 [S D M]")
        rule, k0 = spec[0], int(spec[1])
        assert 1 <= k0 <= (n_routed if rule == "cap" else k), spec
        routes[f"{rule} {k0}"] = (rule, k0)
        if len(spec) == 5:
            S, D, M = map(int, spec[2:])
            assert S >= 0 and S + D <= n_routed and D >= k, spec
            route_tiers.append((rule, k0, S, D, M))
    store = SlotStore(
        args.single_dir,
        {},
        tuple(full[0][0].shape[1:]),
        tuple(full[0][1].shape[1:]),
        host_tier=True,
        slots=max([a[0] + a[1] for a in args.arm] + [r[2] + r[3] for r in route_tiers]),
        second_dir=args.second_dir,
    )
    assert store.nl == nl
    for L in store.layers:
        assert sorted(L["pos"]) == list(range(n_routed)), "layout lacks experts"
    note("after the store")
    res.update(
        routed_experts=n_routed,
        routed_per_token=k,
        expert_bytes=expert_bytes,
        host_fill_s=store.host_fill_s,
        host_modes=store.host_modes,
    )

    # Profile order per domain, as tier_trace.py: experts by falling
    # mean router probability on calibration text without the domain.
    order = {}
    for name, path in args.resident:
        with open(path) as fh:
            pool = json.load(fh)
        rows = []
        for li in range(nl):
            p = pool["layers"][str(li)]["avg_probs"][:n_routed]
            rows.append(sorted(range(n_routed), key=lambda e: (-p[e], e)))
        order[name] = rows

    items = {}
    for name, path in args.domain:
        with open(path) as fh:
            items[name] = json.load(fh)["items"][: args.requests + 1]
        assert len(items[name]) == args.requests + 1, name
    doms = list(items)

    def ids_of(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    live = {"mode": None, "tier": None, "t": 0, "half": False}
    live.update(route=None, allow={}, n=0)

    def gate_hook(li):
        def hook(mod, inp, out):
            if live["mode"] is None:
                return
            # The routed experts, as FusedEmoMoe.route() picks them.
            tier = live["tier"]
            p = torch.softmax(out[:, :n_routed], dim=1, dtype=torch.float)
            nb = len(out)
            N = tier.N if tier else 0
            # The same call as the model makes: where two experts tie
            # for the last routed place, a wider top-k can pick the
            # other one.
            val, pick = torch.topk(p, k, dim=-1)
            if live["route"]:
                # A changed routing. It is computed here once, and
                # route() below hands the same tensors to the experts,
                # so the store and the layer cannot disagree.
                rule, k0 = live["route"]
                if rule == "keep":
                    val, pick = val[:, :k0], pick[:, :k0]
                    ids = pick.tolist()
                else:
                    if not live["half"]:
                        # The experts that some token of the batch
                        # keeps. A layer that runs in halves uses the
                        # set of the whole batch.
                        allow = torch.zeros(n_routed, dtype=torch.bool, device=p.device)
                        if rule == "cap":
                            # The K0 experts with the most router
                            # probability summed over the batch.
                            allow[torch.topk(p.sum(0), k0).indices] = True
                        else:
                            allow[pick[:, :k0].reshape(-1)] = True
                        if rule == "res" and tier is not None:
                            # Also every expert in a slot of the layer.
                            allow[
                                torch.tensor(
                                    list(tier.lay[li]["slot"]), device=p.device
                                )
                            ] = True
                        live["allow"][li] = allow
                    allow = live["allow"][li]
                    if rule == "norm":
                        p = torch.softmax(
                            out[:, :n_routed].masked_fill(~allow, float("-inf")),
                            dim=1,
                            dtype=torch.float,
                        )
                    # Below zero, so that an expert outside the set
                    # never ties with one inside it.
                    val, pick = torch.topk(p.masked_fill(~allow, -1.0), k, dim=-1)
                    # A set with fewer than k experts: the spare places
                    # repeat the first expert of the token with weight
                    # zero, so the layer keeps its usual width.
                    spare = val < 0
                    pick = torch.where(spare, pick[:, :1], pick)
                    val = val.masked_fill(spare, 0.0)
                    ids = pick.tolist()
                live["pick"] = (
                    val.to(out.dtype).float().contiguous(),
                    pick.contiguous(),
                )
                now = sorted({e for r in ids for e in r})
                if tier is not None:
                    tier.need(li, now, live["t"])
                else:
                    live["n"] += len(now)
                return
            if N:
                # Next-step guesses: the experts after the routed ones,
                # where the router gives them enough probability.
                rest = p.scatter(1, pick, -1.0)
                gv, gi = torch.topk(rest, N, dim=-1)
                low = gv < args.next_ratio * val[:, k - 1 : k]
                nxt = gi.masked_fill(low, -1).tolist()
            rows = []
            # Read-ahead guess: the router of a later layer, applied to
            # the input of this layer's router.
            far = range(li + 1, min(nl, li + 1 + (tier.A if tier else 0)))
            for lj in far:
                g = layers[lj].mlp.gate
                rows.append(F.linear(inp[0][:1], g.weight, g.bias)[:, :n_routed])
            if rows:
                p = torch.softmax(torch.cat(rows), dim=1, dtype=torch.float)
                pick = torch.cat([pick, torch.topk(p, k, dim=-1).indices])
            ids = pick.tolist()
            if tier is not None:
                now = ids[0] if nb == 1 else sorted({e for r in ids[:nb] for e in r})
                tier.need(li, now, live["t"])
                for lj, guess in zip(far, ids[nb:]):
                    tier.ahead(lj, lj - li, guess, live["t"])
                if N and not live["half"]:
                    # Best guesses first, over the requests in turn.
                    guess = [r[j] for j in range(N) for r in nxt if r[j] >= 0]
                    guess = list(dict.fromkeys(guess))
                    tier.ahead(li, 0, guess, live["t"])

        return hook

    def halves(orig):
        def forward(hs):
            try:
                return orig(hs)
            except Overflow:
                # The union of this step does not fit: run the layer on
                # each half of the batch in turn. No next-step guess is
                # made for a layer that runs in halves.
                assert hs.size(0) > 1
                live["tier"].splits += 1
                h = hs.size(0) // 2
                was, live["half"] = live["half"], True
                a, la = forward(hs[:h])
                # The second half replaces slots that the first half
                # reads: let the first half finish.
                torch.cuda.synchronize()
                b, lb = forward(hs[h:])
                live["half"] = was
                return torch.cat([a, b]), torch.cat([la, lb])

        return forward

    def routed(mlp, orig):
        def route(x, mask=None):
            if live["route"] is None:
                return orig(x, mask)
            assert mask is None
            logits = mlp.gate(x)  # the hook leaves the routing in "pick"
            w, ids = live.pop("pick")
            return logits, w, ids

        return route

    for li, layer in enumerate(layers):
        layer.mlp.gate.register_forward_hook(gate_hook(li))
        layer.mlp.forward = halves(layer.mlp.forward)
        layer.mlp.route = routed(layer.mlp, layer.mlp.route)

    def use_full():
        for layer, (w13, w2) in zip(layers, full):
            layer.mlp.w13.data, layer.mlp.w2.data = w13, w2
            layer.mlp.slot_map = None

    def use_slots(tier):
        for layer, L, sm in zip(layers, store.layers, tier.sm):
            layer.mlp.w13.data, layer.mlp.w2.data = L["w13"], L["w2"]
            layer.mlp.slot_map = sm

    def verify(tier):
        for li, L in enumerate(store.layers):
            for e, s in tier.lay[li]["slot"].items():
                if not (
                    torch.equal(L["w13"][s], full[li][0][e])
                    and torch.equal(L["w2"][s], full[li][1][e])
                ):
                    raise RuntimeError(f"layer {li} expert {e}: slot {s} differs")

    @torch.no_grad()
    def decode(prompts, conts, tier, mode, dom, route=None):
        """Return logits [T, B, V], ms per decode step, fetches per step."""
        use_full()
        live.update(mode=None, tier=None, route=None)
        out = model(input_ids=torch.tensor(prompts, device="cuda"), use_cache=True)
        past = out.past_key_values
        lg = [out.logits[:, -1].float()]
        if tier is not None:
            tier.seed(order[dom])
            use_slots(tier)
        live.update(mode=mode, tier=tier, route=route)
        ms, hs, ds, dw, pf, un, sp = [], [], [], [], [], [], []
        for t in range(len(conts[0]) - 1):
            x = torch.tensor([[c[t]] for c in conts], device="cuda")
            live["t"], live["n"] = t, 0
            if tier is not None:
                tier.h = tier.d = tier.n = tier.ph = tier.pd = tier.used = 0
                tier.drive_s, tier.splits = 0.0, 0
            # A step ends when its next tokens are in host memory, as
            # for a server that samples them. This waits for the model
            # only: fetches for the next step stay in flight, and the
            # steps follow one another without a pause.
            t0 = time.perf_counter()
            o = model(input_ids=x, past_key_values=past, use_cache=True)
            o.logits[:, -1].argmax(-1).cpu()
            ms.append((time.perf_counter() - t0) * 1e3)
            past = o.past_key_values
            lg.append(o.logits[:, -1].float())
            if tier is not None:
                un.append(tier.n)
                hs.append(tier.h)
                ds.append(tier.d)
                dw.append(tier.drive_s * 1e3)
                pf.append((tier.ph, tier.pd, tier.used))
                sp.append(tier.splits)
                if not tier.N:
                    assert not any(tier.pend) and not any(tier.copies)
            elif route:
                un.append(live["n"])
        live.update(mode=None, tier=None, route=None)
        torch.cuda.synchronize()
        if tier is not None:
            tier.drain()
            torch.cuda.synchronize()
            verify(tier)
        use_full()
        return torch.stack(lg), ms, hs, ds, dw, pf, un, sp

    def nll(logits, targets):
        """logits [T, B, V], targets [B][T]: loss per token [T, B]."""
        lp = torch.log_softmax(logits, dim=-1)
        tg = torch.tensor(targets, device="cuda").T
        return -lp.gather(-1, tg[..., None])[..., 0]

    store.owner = None
    tiers = {}
    for S, D, M, A, N in args.arm:
        name = f"{S}+{D}/{'all' if M < 0 else M}" + (f" ahead {A}" if A else "")
        name += f" next {N}" if N else ""
        tiers[name] = Tier(store, n_routed, S, D, M, A, N=N, guard=args.guard)
        if args.second_dir and 0 <= M < n_routed - S:
            tiers[name + " two"] = Tier(
                store, n_routed, S, D, M, A, two=True, N=N, guard=args.guard
            )
    # A store arm with a changed routing follows the full-weight arm
    # with the same routing, which it must reproduce.
    route_of = dict(routes)
    for rule, k0, S, D, M in route_tiers:
        name = f"{rule} {k0} {S}+{D}/{'all' if M < 0 else M}"
        tiers[name] = Tier(store, n_routed, S, D, M, guard=args.guard)
        route_of[name] = (rule, k0)
        if args.second_dir and 0 <= M < n_routed - S:
            tiers[name + " two"] = Tier(
                store, n_routed, S, D, M, two=True, guard=args.guard
            )
            route_of[name + " two"] = (rule, k0)
    twins = {route_of[a] for a in tiers if a in route_of}
    arms = ["plain", "resident"] + list(routes) + list(tiers)
    if args.drift:
        G = args.drift
        eos = tok.eos_token_id
        rank = {
            d: sorted(
                range(args.requests), key=lambda i: len(ids_of(items[d][i]["context"]))
            )
            for d in doms
        }
        if args.mix:
            flat = [(d, rank[d][j]) for j in range(args.requests) for d in doms]
        else:
            flat = [(d, i) for d in doms for i in rank[d]]
        # A store arm stands for its routing; a rule that reads the
        # slots has no arm on the full weights.
        # The arms with the unchanged routing on the store come
        # first: they write the text of the unchanged model, and
        # the idle slots of the other arms are compared with theirs.
        st = [x for x in tiers if x not in route_of]
        st += [x for x in tiers if x in route_of]
        if args.second_dir and any(x.endswith(" two") for x in st):
            st = [x for x in st if x.endswith(" two")]
        das = [a for a in routes if routes[a][0] != "res"] + st

        @torch.no_grad()
        def write(prompts, a, dom):
            """Greedy text of G tokens per request and the fetches per
            step, with the arm's routing in the decode steps."""
            tier = tiers.get(a) if a in st else None
            use_full()
            live.update(mode=None, tier=None, route=None)
            o = model(input_ids=torch.tensor(prompts, device="cuda"), use_cache=True)
            x = o.logits[:, -1].argmax(-1)
            past, toks, fe, cen = o.past_key_values, [x], [], []
            del o
            if tier is not None:
                tier.seed(order[dom])
                use_slots(tier)
            live.update(
                mode=None if a == "plain" else a, tier=tier, route=route_of.get(a)
            )
            for t in range(G - 1):
                live["t"], live["n"] = t, 0
                if tier is not None:
                    tier.h = tier.d = tier.n = tier.ph = tier.pd = tier.used = 0
                    tier.drive_s, tier.splits = 0.0, 0
                o = model(input_ids=x[:, None], past_key_values=past, use_cache=True)
                past, x = o.past_key_values, o.logits[:, -1].argmax(-1)
                toks.append(x)
                if tier is not None:
                    fe.append(tier.h + tier.d)
                    cen.append(tier.census(t))
            live.update(mode=None, tier=None, route=None)
            torch.cuda.synchronize()
            if tier is not None:
                tier.drain()
                torch.cuda.synchronize()
                verify(tier)
            use_full()
            return torch.stack(toks, 1).tolist(), fe, cen

        def idle_of(cen, tier):
            """One batch: the share of the slots of the arm that idle."""
            n = nl * (tier.S + tier.D)
            v = {"now": 1 - statistics.mean(c[0] for c in cen) / n}
            for i, w in enumerate((16, 64)):
                late = [c[1][i] for c in cen if c[1][i] is not None]
                if late:
                    v[f"last_{w}"] = statistics.mean(late) / n
            v["whole"] = cen[-1][2] / n
            return v

        rows, kept, fetch = [], [], {a: [] for a in st}
        idle = {a: [] for a in st}
        for g0 in range(0, len(flat) - B + 1, B):
            members = flat[g0 : g0 + B]
            ctx = [ids_of(items[d][i]["context"]) for d, i in members]
            short = min(len(x) for x in ctx)
            short = min(short, args.prompt_max or short)
            kept.append(short * B / sum(len(x) for x in ctx))
            prompts = [x[-short:] for x in ctx]
            dom = members[0][0]
            text, score = {}, {}
            for a in ["plain"] + das:
                text[a], fe, cen = write(prompts, a, dom)
                if a in fetch:
                    fetch[a] += fe
                    idle[a].append(idle_of(cen, tiers[a]))
                # The unchanged model scores every text.
                lg = decode(prompts, text[a], None, None, dom)[0]
                score[a] = nll(lg, text[a]).T.tolist()
                del lg
            for b, (d, i) in enumerate(members):
                r = {"domain": d, "id": items[d][i]["id"], "batch": g0 // B}
                p0 = text["plain"][b]
                r["arms"] = {}
                for a in text:
                    g = text[a][b]
                    # Compare up to the first end-of-text token of
                    # either text.
                    n = G
                    for seq in (p0, g):
                        if eos in seq:
                            n = min(n, seq.index(eos) + 1)
                    same = next((k_ for k_ in range(n) if g[k_] != p0[k_]), n)
                    r["arms"][a] = {
                        "text": g,
                        "length": n,
                        "first_diff": same,
                        "agree": sum(x == y for x, y in zip(g[:n], p0[:n])) / n,
                        "nll": statistics.mean(score[a][b][:n]),
                    }
                rows.append(r)
            print(f"batch {g0 // B + 1} of {len(flat) // B} done", flush=True)
        summary = {}
        nb = len(rows) // B
        for a in das:
            v = [r["arms"][a] for r in rows]
            d = [x["nll"] - r["arms"]["plain"]["nll"] for x, r in zip(v, rows)]
            db = [statistics.mean(d[i * B : (i + 1) * B]) for i in range(nb)]
            w = summary[a] = {
                "same_text": sum(x["first_diff"] == x["length"] for x in v),
                "items": len(v),
                "first_diff_median": statistics.median(x["first_diff"] for x in v),
                "first_diff_mean": statistics.mean(x["first_diff"] for x in v),
                "length_mean": statistics.mean(x["length"] for x in v),
                "agree_mean": statistics.mean(x["agree"] for x in v),
                "nll_mean": statistics.mean(x["nll"] for x in v),
                "nll_diff": statistics.mean(d),
                "nll_diff_per_request": d,
                "ci_items": half_width(d),
                "ci_batches": half_width(db, t=True),
            }
            if a in fetch:
                w["fetches_per_step"] = statistics.mean(fetch[a])
                # The share of the GPU slots that no token of the
                # batch uses: in one step, in the last 16 and 64
                # steps, and in the whole text. One value per batch.
                w["idle_per_batch"] = idle[a]
                w["idle"] = {
                    key: statistics.mean(x[key] for x in idle[a]) for key in idle[a][0]
                }
            print(
                f"{a}: same text {w['same_text']}/{w['items']}; first "
                f"different token median {w['first_diff_median']:.0f}, mean "
                f"{w['first_diff_mean']:.1f} of {w['length_mean']:.1f}; same "
                f"token at the same place {100 * w['agree_mean']:.1f}%; loss "
                f"of the text under the unchanged model {w['nll_mean']:.4f}, "
                f"against its own text {w['nll_diff']:+.4f} +- "
                f"{w['ci_items'] or 0:.4f} (items) +- "
                f"{w['ci_batches'] or 0:.4f} (batches)"
                + (
                    f"; fetches per step {w['fetches_per_step']:.2f}"
                    if a in fetch
                    else ""
                ),
                flush=True,
            )
        # Idle slots of each store arm against the first store arm,
        # paired by batch.
        for a in st:
            w = summary[a]
            line = f"{a}: idle slots"
            for key, share in w["idle"].items():
                d = [x[key] - y[key] for x, y in zip(idle[a], idle[st[0]])]
                w.setdefault("idle_diff", {})[key] = {
                    "mean": statistics.mean(d),
                    "ci_batches": half_width(d, t=True),
                }
                line += (
                    f"; {key} {100 * share:.1f}% ({100 * statistics.mean(d):+.1f}"
                    f" +- {100 * (half_width(d, t=True) or 0):.1f})"
                )
            print(line, flush=True)
        res.update(batch=B, mixed=args.mix, drift=G, summary=summary, rows=rows)
        res["prompt_tokens_kept"] = statistics.mean(kept)
        store.close()
        out = os.path.join(args.out_dir, "tier-drift.json")
        write_json(out, res)
        print(f"wrote {out}", flush=True)
        return
    if args.answers is not None:
        Q = args.answers
        # Batches of prompts of like length: a batch keeps as many
        # prompt tokens as its shortest prompt has.
        rank = {
            d: sorted(
                range(args.requests), key=lambda i: len(ids_of(items[d][i]["context"]))
            )
            for d in doms
        }
        if args.mix:
            flat = [(d, rank[d][j]) for j in range(args.requests) for d in doms]
        else:
            flat = [(d, i) for d in doms for i in rank[d]]
        scored, kept = [], []
        G = args.generate
        assert not G or Q == 0, "--generate needs --answers 0"

        @torch.no_grad()
        def generate(prompts, a, G):
            """Greedy text of G tokens per request, with the arm's routing
            in the decode steps."""
            use_full()
            live.update(mode=None, tier=None, route=None)
            o = model(input_ids=torch.tensor(prompts, device="cuda"), use_cache=True)
            x = o.logits[:, -1].argmax(-1)
            past, toks = o.past_key_values, [x]
            del o
            live.update(mode=None if a == "plain" else a, route=routes.get(a))
            for t in range(G - 1):
                live["t"], live["n"] = t, 0
                o = model(input_ids=x[:, None], past_key_values=past, use_cache=True)
                past, x = o.past_key_values, o.logits[:, -1].argmax(-1)
                toks.append(x)
            live.update(mode=None, tier=None, route=None)
            return torch.stack(toks, 1).tolist()

        for g0 in range(0, len(flat) - B + 1, B):
            members = flat[g0 : g0 + B]
            ctx = [ids_of(items[d][i]["context"]) for d, i in members]
            head = [x[: len(x) - Q] for x in ctx]
            tail = [x[len(x) - Q :] for x in ctx]
            short = min(len(x) for x in head)
            assert short > 0
            # The logits of a long prompt of a large batch do not fit.
            short = min(short, args.prompt_max or short)
            kept.append(short * B / sum(len(x) for x in head))
            prompts = [x[-short:] for x in head]
            nch = len(items[members[0][0]][members[0][1]]["choices"])
            # A store arm with a changed routing is scored too: what a
            # slot holds then decides the routing.
            st = [x for x in tiers if x in route_of]
            if args.second_dir:
                st = [x for x in st if x.endswith(" two")]
            lp = {a: [] for a in ["plain"] + list(routes) + st}
            for j in range(nch):
                ch = [ids_of(items[d][i]["choices"][j]) for d, i in members]
                L = Q + max(len(c) for c in ch)
                conts = []
                for (d, i), tl, c in zip(members, tail, ch):
                    # A short choice is followed by the next question,
                    # as the text of a request that goes on.
                    more = ids_of("\n\n" + items[d][i + 1]["context"])
                    conts.append((tl + c + more)[:L])
                    assert len(conts[-1]) == L
                for a in lp:
                    logits = decode(
                        prompts,
                        conts,
                        tiers.get(a) if a in st else None,
                        None if a == "plain" else a,
                        members[0][0],
                        route_of.get(a),
                    )[0]
                    v = nll(logits, conts)
                    lp[a].append(
                        [-float(v[Q : Q + len(c), b].sum()) for b, c in enumerate(ch)]
                    )
                    del logits, v
            gen = {a: generate(prompts, a, G) for a in lp} if G else {}
            for b, (d, i) in enumerate(members):
                it = items[d][i]
                r = {"domain": d, "id": it["id"], "gold": it["gold"], "arms": {}}
                r["batch"] = g0 // B
                for a, v in lp.items():
                    s = [x[b] for x in v]
                    pc = [x / len(c) for x, c in zip(s, it["choices"])]
                    r["arms"][a] = {
                        "sum_logprob": s,
                        "pred": max(range(nch), key=pc.__getitem__),
                        "pred_raw": max(range(nch), key=s.__getitem__),
                    }
                    if G:
                        g = gen[a][b]
                        # The choice that shares the most first tokens
                        # with the text. No choice when none shares a
                        # token or two choices share equally many.
                        lcp = []
                        for c in map(ids_of, it["choices"]):
                            n = 0
                            while n < min(len(c), G) and g[n] == c[n]:
                                n += 1
                            lcp.append(n)
                        top = max(lcp)
                        one = top > 0 and lcp.count(top) == 1
                        r["arms"][a]["gen"] = g
                        r["arms"][a]["gen_pred"] = lcp.index(top) if one else -1
                scored.append(r)
            print(f"batch {g0 // B + 1} of {len(flat) // B} done", flush=True)
        summary = {}
        for a in list(scored[0]["arms"]):
            ok = [r["arms"][a]["pred"] == r["gold"] for r in scored]
            base = [r["arms"]["plain"]["pred"] == r["gold"] for r in scored]
            d = [int(x) - int(y) for x, y in zip(ok, base)]
            nb = len(scored) // B
            db = [sum(d[i * B : (i + 1) * B]) / B for i in range(nb)]
            v = summary[a] = {
                "correct": sum(ok),
                "items": len(ok),
                "by_domain": {
                    dom: sum(x for x, r in zip(ok, scored) if r["domain"] == dom)
                    for dom in doms
                },
                "correct_raw": sum(
                    r["arms"][a]["pred_raw"] == r["gold"] for r in scored
                ),
                "gained": sum(x > 0 for x in d),
                "lost": sum(x < 0 for x in d),
                "diff_mean": statistics.mean(d),
                "ci_items": half_width(d),
                "ci_batches": half_width(db, t=True),
                "same_pred": sum(
                    r["arms"][a]["pred"] == r["arms"]["plain"]["pred"] for r in scored
                ),
            }
            if G:
                gp = [r["arms"][a]["gen_pred"] for r in scored]
                g0_ = [r["arms"]["plain"]["gen_pred"] for r in scored]
                gold = [r["gold"] for r in scored]
                d = [int(x == y) - int(z == y) for x, z, y in zip(gp, g0_, gold)]
                db = [sum(d[i * B : (i + 1) * B]) / B for i in range(nb)]
                same = [
                    next(
                        (
                            n
                            for n, (x, y) in enumerate(
                                zip(r["arms"][a]["gen"], r["arms"]["plain"]["gen"])
                            )
                            if x != y
                        ),
                        G,
                    )
                    for r in scored
                ]
                v["gen"] = {
                    "correct": sum(x == y for x, y in zip(gp, gold)),
                    "no_choice": sum(x < 0 for x in gp),
                    "gained": sum(x > 0 for x in d),
                    "lost": sum(x < 0 for x in d),
                    "diff_mean": statistics.mean(d),
                    "ci_items": half_width(d),
                    "ci_batches": half_width(db, t=True),
                    "same_pred": sum(x == y for x, y in zip(gp, g0_)),
                    "same_text": sum(n == G for n in same),
                    "same_tokens_mean": statistics.mean(same),
                }
                w = v["gen"]
                print(
                    f"{a} written: correct {w['correct']}/{v['items']}, no choice "
                    f"{w['no_choice']}; against plain "
                    f"{100 * w['diff_mean']:+.2f} points +- "
                    f"{100 * (w['ci_items'] or 0):.2f} (items) +- "
                    f"{100 * (w['ci_batches'] or 0):.2f} (batches), gained "
                    f"{w['gained']}, lost {w['lost']}, same answer "
                    f"{w['same_pred']}/{v['items']}; same {G} tokens "
                    f"{w['same_text']}/{v['items']}, mean equal start "
                    f"{w['same_tokens_mean']:.1f} tokens",
                    flush=True,
                )
            print(
                f"{a}: correct {v['correct']}/{v['items']} "
                f"({100 * v['correct'] / v['items']:.2f}%); by domain "
                + " ".join(f"{k_} {n}" for k_, n in v["by_domain"].items())
                + f"; against plain {100 * v['diff_mean']:+.2f} points +- "
                f"{100 * (v['ci_items'] or 0):.2f} (items) +- "
                f"{100 * (v['ci_batches'] or 0):.2f} (batches), gained "
                f"{v['gained']}, lost {v['lost']}, same answer "
                f"{v['same_pred']}/{v['items']}; raw sum {v['correct_raw']}",
                flush=True,
            )
        res.update(batch=B, mixed=args.mix, answers=Q, summary=summary, rows=scored)
        res["prompt_tokens_kept"] = statistics.mean(kept)
        print(f"kept {res['prompt_tokens_kept']:.3f} of the prompt tokens", flush=True)
        store.close()
        out = os.path.join(args.out_dir, "tier-answers.json")
        write_json(out, res)
        print(f"wrote {out}", flush=True)
        return
    rows = []
    # A batch: a label, the domain of its profile, its requests.
    if args.mix:
        flat = [(d, kk) for kk in range(args.requests) for d in doms]
        groups = [
            ("mixed", flat[i][0], flat[i : i + B]) for i in range(0, len(flat), B)
        ]
    else:
        groups = [
            (d, d, [(d, kk) for kk in range(i, i + B)])
            for d in doms
            for i in range(0, args.requests - B + 1, B)
        ]
    groups = [g for g in groups if len(g[2]) == B]
    kept = []
    for gi, (label, pd, members) in enumerate(groups):
        # Requests of one batch need prompts of one length: keep the
        # last tokens of each, as many as the shortest prompt has.
        prompts = [ids_of(items[d][kk]["context"]) for d, kk in members]
        short = min(len(x) for x in prompts)
        kept.append(short * B / sum(len(x) for x in prompts))
        prompts = [x[-short:] for x in prompts]
        for c in ("same", "shift"):
            conts = []
            for d, kk in members:
                it = items[d][kk]
                nxt = doms[(doms.index(d) + 1) % len(doms)]
                other = items[d][kk + 1] if c == "same" else items[nxt][kk]
                text = it["choices"][it["gold"]] + "\n\n" + other["context"]
                cont = ids_of(text)[:T]
                assert len(cont) == T, (d, kk, c, len(cont))
                conts.append(cont)
            row = {
                "domain": label,
                "cont": c,
                "id": [items[d][kk]["id"] for d, kk in members],
                "arms": {},
            }
            if gi < args.warmup:
                for a in arms:
                    decode(
                        prompts,
                        conts,
                        tiers.get(a),
                        a != "plain" or None,
                        pd,
                        route_of.get(a),
                    )
                for t in tiers.values():
                    t.rec, t.recn = [0] * (t.A + 1), [0] * (t.A + 1)
                    t.gn = [0] * (t.A + 1)
            ref, twin = None, {}
            for a in arms:
                logits, ms, hs, ds, dw, pf, un, sp = decode(
                    prompts,
                    conts,
                    tiers.get(a),
                    None if a == "plain" else a,
                    pd,
                    route_of.get(a),
                )
                v = nll(logits, conts)
                r = {"ms": ms, "nll": float(v.mean()), "nll_req": v.mean(0).tolist()}
                if a == "plain":
                    ref, ref_v, ref_top = logits, v, logits.argmax(-1)
                else:
                    r["max_logit_diff"] = max_diff(logits, ref)
                    r["max_nll_diff"] = float((v - ref_v).abs().max())
                    r["top_same"] = int((logits.argmax(-1) == ref_top).sum())
                if a in routes:
                    r["routed"] = un
                    if routes[a] in twins:
                        # Kept in host memory: at a large batch the
                        # logits of one decode are more than 1 GiB.
                        twin[routes[a]] = logits.cpu()
                elif a in route_of:
                    r["twin_logit_diff"] = max_diff(logits, twin[route_of[a]])
                if a in tiers:
                    r.update(host=hs, drive=ds, drive_wait_ms=dw, routed=un)
                    r["splits"] = sp
                    if tiers[a].A or tiers[a].N:
                        r["ahead"] = pf
                row["arms"][a] = r
                del logits
            rows.append(row)
        print(f"batch {gi + 1} of {len(groups)} ({label}) done", flush=True)
    res.update(batch=B, mixed=args.mix, prompt_tokens_kept=statistics.mean(kept))
    unit = "token" if B == 1 else f"step of {B} tokens"
    print(
        f"batch {B}{' mixed' if args.mix else ''}: kept "
        f"{res['prompt_tokens_kept']:.3f} of the prompt tokens; peak GPU memory "
        f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
        flush=True,
    )

    summary = {}
    for c in ("same", "shift"):
        sel = [r for r in rows if r["cont"] == c]
        base = [x for r in sel for x in r["arms"]["resident"]["ms"]]
        plain = [x for r in sel for x in r["arms"]["plain"]["ms"]]
        s = {
            "plain_ms_mean": statistics.mean(plain),
            "resident_ms_mean": statistics.mean(base),
            "resident_ms_p50": quantile(base, 0.5),
            "resident_ms_p99": quantile(base, 0.99),
        }
        print(
            f"{c}: plain {s['plain_ms_mean']:.2f} ms per {unit}, with the "
            f"routing hook {s['resident_ms_mean']:.2f} (p99 "
            f"{s['resident_ms_p99']:.2f})",
            flush=True,
        )
        for a in tiers:
            ms = [x for r in sel for x in r["arms"][a]["ms"]]
            add = [x - y for x, y in zip(ms, base)]
            h = [x for r in sel for x in r["arms"][a]["host"]]
            dr = [x for r in sel for x in r["arms"][a]["drive"]]
            dw = [x for r in sel for x in r["arms"][a]["drive_wait_ms"]]
            proj = [args.host_ms * x + args.drive_ms * y for x, y in zip(h, dr)]
            A = np.array([h, dr, [1.0] * len(h)]).T
            fit = np.linalg.lstsq(A, np.array(add), rcond=None)[0].tolist()
            v = {
                "ms_mean": statistics.mean(ms),
                "added_ms_mean": statistics.mean(add),
                "added_ms_p50": quantile(add, 0.5),
                "added_ms_p90": quantile(add, 0.9),
                "added_ms_p99": quantile(add, 0.99),
                "added_ms_max": max(add),
                "host_fetches_per_token": statistics.mean(h),
                "drive_fetches_per_token": statistics.mean(dr),
                "drive_wait_ms_mean": statistics.mean(dw),
                "projected_ms_mean": statistics.mean(proj),
                "projected_ms_p99": quantile(proj, 0.99),
                "fit_ms_per_host_fetch": fit[0],
                "fit_ms_per_drive_fetch": fit[1],
                "fit_ms_fixed": fit[2],
                "max_logit_diff": max(r["arms"][a]["max_logit_diff"] for r in sel),
                "max_nll_diff": max(r["arms"][a]["max_nll_diff"] for r in sel),
                "top_same": sum(r["arms"][a]["top_same"] for r in sel),
                "tokens": T * B * len(sel),
                # Distinct experts a layer routes to in one step.
                "routed_per_layer_step": statistics.mean(
                    x for r in sel for x in r["arms"][a]["routed"]
                )
                / nl,
                # Layers of a step that ran the batch in halves.
                "splits_per_step": statistics.mean(
                    x for r in sel for x in r["arms"][a]["splits"]
                ),
            }
            if tiers[a].A or tiers[a].N:
                pf = [x for r in sel for x in r["arms"][a]["ahead"]]
                n = len(pf)
                used = sum(x[2] for x in pf)
                got = sum(x[0] + x[1] for x in pf)
                v.update(
                    ahead_host_per_token=sum(x[0] for x in pf) / n,
                    ahead_drive_per_token=sum(x[1] for x in pf) / n,
                    ahead_used_per_token=used / n,
                    ahead_used_fraction=used / max(got, 1),
                    # The fit and the projection of this arm count only
                    # the fetches a layer waited for, not the early ones.
                    fetches_total_per_token=(got + sum(h) + sum(dr)) / n,
                    ahead_early_share=used / max(used + sum(h) + sum(dr), 1),
                )
                print(
                    f"  {a}: read ahead per token {v['ahead_host_per_token']:.2f} "
                    f"host, {v['ahead_drive_per_token']:.2f} drive; used "
                    f"{v['ahead_used_fraction']:.2f} of them; "
                    f"{v['ahead_early_share']:.2f} of the fetches the arm "
                    f"needed came early; {v['fetches_total_per_token']:.2f} "
                    "fetches per token in total",
                    flush=True,
                )
            if a in route_of:
                v["twin_logit_diff"] = max(r["arms"][a]["twin_logit_diff"] for r in sel)
                print(
                    f"  {a}: max logit difference from the full-weight arm "
                    f"with the same routing {v['twin_logit_diff']:.3g}",
                    flush=True,
                )
            s[a] = v
            print(
                f"  {a}: {v['routed_per_layer_step']:.1f} experts per layer and "
                f"step, {v['splits_per_step']:.2f} splits; added {v['added_ms_mean']:.2f} ms per {unit} (p50 "
                f"{v['added_ms_p50']:.2f}, p99 {v['added_ms_p99']:.2f}, max "
                f"{v['added_ms_max']:.2f}); fetches per {unit} {v['host_fetches_per_token']:.2f} "
                f"host, {v['drive_fetches_per_token']:.2f} drive; projected "
                f"{v['projected_ms_mean']:.2f} (p99 {v['projected_ms_p99']:.2f}); "
                f"fit {fit[0]:.3f} ms per host fetch, {fit[1]:.3f} per drive "
                f"fetch, {fit[2]:.2f} fixed; max logit difference "
                f"{v['max_logit_diff']:.3g}, same top token {v['top_same']}/"
                f"{v['tokens']}",
                flush=True,
            )

        # Arms with a changed routing on the full weights: the loss
        # against the unchanged model, paired by request. The requests
        # of a batch share one expert set, so the interval over batch
        # means is given too.
        def paired(a, b):
            dq = [
                x - y
                for r in sel
                for x, y in zip(r["arms"][a]["nll_req"], r["arms"][b]["nll_req"])
            ]
            db = [r["arms"][a]["nll"] - r["arms"][b]["nll"] for r in sel]
            return {
                "mean": statistics.mean(dq),
                "ci_requests": half_width(dq),
                "ci_batches": half_width(db, t=True),
                "worse_requests": sum(x > 0 for x in dq),
                "requests": len(dq),
                "batches": len(db),
            }

        for a, (rule, k0) in routes.items():
            ms = [x for r in sel for x in r["arms"][a]["ms"]]
            v = {
                "ms_mean": statistics.mean(ms),
                "ms_minus_resident": statistics.mean(ms) - s["resident_ms_mean"],
                "nll": statistics.mean(r["arms"][a]["nll"] for r in sel),
                "nll_plain": statistics.mean(r["arms"]["plain"]["nll"] for r in sel),
                "loss": paired(a, "plain"),
                "top_same": sum(r["arms"][a]["top_same"] for r in sel),
                "tokens": T * B * len(sel),
                "routed_per_layer_step": statistics.mean(
                    x for r in sel for x in r["arms"][a]["routed"]
                )
                / nl,
            }
            d = v["loss"]
            line = (
                f"  {a}: {v['routed_per_layer_step']:.1f} experts per layer and "
                f"step; loss {d['mean']:+.4f} +- {d['ci_requests'] or 0:.4f} "
                f"(requests) +- {d['ci_batches'] or 0:.4f} (batches) nats per "
                f"token, worse on {d['worse_requests']}/{d['requests']}; same "
                f"top token {v['top_same']}/{v['tokens']}; step "
                f"{v['ms_mean']:.2f} ms ({v['ms_minus_resident']:+.2f})"
            )
            if rule != "keep" and f"keep {k0}" in routes:
                d = v["against_keep"] = paired(a, f"keep {k0}")
                line += (
                    f"; against keep {k0}: {d['mean']:+.4f} +- "
                    f"{d['ci_requests'] or 0:.4f} (requests) +- "
                    f"{d['ci_batches'] or 0:.4f} (batches)"
                )
            s[a] = v
            print(line, flush=True)
        summary[c] = s
    # How well the read-ahead guess names the routed experts, by the
    # number of layers it looks ahead (both continuations together).
    res["guess_recall"] = {
        a: [x / max(n, 1) for x, n in zip(t.rec, t.recn)][0 if t.N else 1 :]
        for a, t in tiers.items()
        if t.A or t.N
    }
    # Share of the guessed experts that the guessed step routed to.
    res["guess_used"] = {
        a: [x / max(n, 1) for x, n in zip(t.rec, t.gn)][0 if t.N else 1 :]
        for a, t in tiers.items()
        if t.A or t.N
    }
    for a, v in res["guess_recall"].items():
        print(f"{a}: guess names " + ", ".join(f"{x:.3f}" for x in v), flush=True)
    res.update(summary=summary, arms=arms, rows=rows)
    res["routes"] = {a: list(v) for a, v in route_of.items()}
    note("after the decode")
    store.close()
    out = os.path.join(args.out_dir, "tier-load.json")
    write_json(out, res)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
