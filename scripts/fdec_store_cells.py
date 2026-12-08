#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""fdec cells for a selected KV store.

A store keeps selected cells of a record's own KV cache and codes them at
fewer bits (``research/kv_compactor``).  It shortens the KV cache without
training, so it is a candidate for the KV cache length pool of fdec.  This
script measures whether a store composes with the other bricks:

  w8    int8 weights for every linear layer in the decoder blocks
  kv    asymmetric KV cache, keys at 16 bits and values through FP8
  cert  certified LM-head decode, checked for exactness on the hidden states

``cut`` builds the stores of one cell.  A cell is one subset of ``w8`` and
``kv``.  The reader with the bricks of the cell prefills each record, scores
its cells and writes the store, so the store is the one that a deployment
with those bricks would write.

``read`` asks the multiple-choice questions of each record with the reader
of one cell, through no record, the whole record and each store.  The read
is the deterministic one of the store panel: the option whose answer text
has the highest mean log-probability, with thinking off.  It also replays
the LM-head certificate on the hidden states of every scored position and
reports whether it returns the float32 argmax.

``report`` reads the result files of the cells.  For every cell with bricks
and every store it prints the interaction term

    [m(bricks, store) - m(bricks, whole)] - [m(none, store) - m(none, whole)]

where m is the accuracy, or the margin of the right option over the best
wrong option in nats.  The 95% interval is a bootstrap over the questions.
The store composes with the bricks when the interval contains zero.

Attention runs through ``fp32_attention`` of fdec_matrix.py in every cell,
the cell without bricks included, as in the fdec matrix.

    python3 scripts/fdec_store_cells.py cut --bricks w8 --model M \\
        --revision R --data benchmark_v5.json --patients "patient_01" \\
        --scorer plus --store-scale 0.77 --out stores/w8
    python3 scripts/fdec_store_cells.py read --bricks w8 --model M \\
        --revision R --data benchmark_v5.json --patients "patient_01" \\
        --stores plus77=stores/w8 plus77@none=stores/none --out cells/w8.json
    python3 scripts/fdec_store_cells.py report cells/*.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT, os.path.join(ROOT, "lm_head", "kernel")):
    if path not in sys.path:
        sys.path.insert(0, path)
# The fdec attention functions replace the eager attention of the reader.
os.environ.setdefault("KV_ATTN_IMPL", "eager")

BRICKS = ("w8", "kv")


def parse_bricks(text):
    names = [b for b in text.replace(",", "+").split("+") if b and b != "none"]
    unknown = set(names) - set(BRICKS)
    assert not unknown, f"unknown bricks: {sorted(unknown)}"
    return tuple(b for b in BRICKS if b in names)


def cell_name(bricks):
    return "+".join(bricks) if bricks else "none"


def load_with_bricks(args, bricks):
    """The reader of the store panel with the fdec bricks of one cell."""
    from fdec_compose import quantize_weights_int8
    from fdec_matrix import install_asym_kv, install_fp32_attention
    from research.kv_compactor import train as T

    tok, model, eos = T.load_reader(args.model, args.revision, args.device)
    assert model.config._attn_implementation == "eager", "set KV_ATTN_IMPL=eager"
    install_fp32_attention(model)
    if "w8" in bricks:
        quantize_weights_int8(model, args.w8_group)
    if "kv" in bricks:
        assert install_asym_kv(model, args.kv_scale), "kv patched no attention"
    return tok, model, eos


def cmd_cut(args):
    from research.kv_compactor import panel as P

    bricks = parse_bricks(args.bricks)
    P.load_reader = lambda name, revision, device: load_with_bricks(args, bricks)
    layers = args.layers
    if not layers:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(args.model, revision=args.revision)
        layers = cfg.num_hidden_layers
    ns = argparse.Namespace(
        data=args.data,
        patients=args.patients,
        max_q=args.max_q,
        model=args.model,
        revision=args.revision,
        device=args.device,
        out=args.out,
        layer_cuts=str(layers),
        chunk=args.chunk,
        read_tol=args.read_tol,
        carts="",
        cart_rows_share=args.rows_share,
        cart_coder="",
        store_scale=args.store_scale,
        scorer=args.scorer,
        weights="",
        window="0",
        coder=args.coder,
        batch_tol=args.batch_tol,
    )
    torch.set_grad_enabled(False)
    t0 = time.time()
    P.cmd_cut(ns)
    index_path = Path(args.out, "index.json")
    index = json.loads(index_path.read_text())
    index["fdec"] = {
        "bricks": list(bricks),
        "w8_group": args.w8_group,
        "kv_scale": args.kv_scale,
        "layers": layers,
        "seconds": round(time.time() - t0, 1),
        "torch": torch.__version__,
    }
    index_path.write_text(json.dumps(index, indent=1))
    print(f"[fdec-store] cut {cell_name(bricks)} -> {args.out}", flush=True)


@torch.no_grad()
def option_read(model, grab, K, prefix, ids, replies):
    """Mean log-probability of each option's answer text after ``ids``, and
    the hidden states that the output head read at the scored positions."""
    best, hidden = [], []
    for r in replies:
        logits = K.forward(model, prefix, ids + r)[0][len(ids) - 1 : -1].float()
        lp = torch.log_softmax(logits, -1).gather(
            1, torch.tensor(r, device=logits.device)[:, None]
        )
        best.append(float(lp.mean()))
        hidden.append(grab["h"][0, len(ids) - 1 : -1].float().cpu())
    return best, torch.cat(hidden)


def cmd_read(args):
    from fdec_compose import cert_measure, load_ids, run_pass
    from research.kv_compactor import headstore as H
    from research.kv_compactor import kvpath as K
    from research.kv_compactor import panel as P

    ev = P.ev
    bricks = parse_bricks(args.bricks)
    torch.set_grad_enabled(False)
    t0 = time.time()
    tok, model, _ = load_with_bricks(args, bricks)
    head = model.get_output_embeddings()
    assert getattr(head, "bias", None) is None, "certificate assumes a bias-free head"
    grab = {}
    handle = head.register_forward_pre_hook(
        lambda mod, inp: grab.__setitem__("h", inp[0].detach())
    )
    stores = {}
    for item in args.stores:
        name, path = item.split("=", 1)
        index = json.loads(Path(path, "index.json").read_text())
        stores[name] = (Path(path), index)
    layers = args.layers or model.config.num_hidden_layers
    rows, hid = [], {}
    for p in P.patients(args.data, args.patients.split(), args.max_q):
        # a question whose right text matches two options has no single answer
        qs = [q for q in p.questions if P.unique(q)]
        bodies = [ev.user_prompt(q) for q in qs]
        block, _, conts = P.layout(tok, p.record, bodies, False)
        alone = [P.chat_ids(tok, b, False) for b in bodies]
        memories = [("none", None, alone), ("whole", P.prefill(model, block), conts)]
        for name, (path, index) in stores.items():
            entry = index["stores"][p.patient_id]
            f = entry["files"][f"L{layers}"]
            t, meta = H.load(path / f["file"])
            prefix = H.to_prefix(
                t, meta.get("coder", P.CODER), model.device, layer_rows=True
            )
            assert entry["rows"] == len(block), (name, entry["rows"], len(block))
            assert prefix.start == len(block), (name, prefix.start, len(block))
            memories.append((name, prefix, conts))
        for name, prefix, prompts in memories:
            right = 0
            for k, q in enumerate(qs):
                lp, h = option_read(
                    model, grab, K, prefix, prompts[k], P.option_ids(tok, q)
                )
                gold = ev.correct_index(q)
                pick = max(range(len(lp)), key=lp.__getitem__)
                wrong = max(x for i, x in enumerate(lp) if i != gold)
                right += pick == gold
                hid.setdefault(name, []).append(h)
                rows.append(
                    {
                        "patient": p.patient_id,
                        "question": q.question_id,
                        "memory": name,
                        "gold": gold,
                        "pick": pick,
                        "correct": int(pick == gold),
                        "margin": lp[gold] - wrong,
                        "logprob": [round(x, 5) for x in lp],
                    }
                )
            print(
                f"[fdec-store] {cell_name(bricks):<6} {p.patient_id} {name:<8} "
                f"right {right}/{len(qs)} {time.time() - t0:.0f}s",
                flush=True,
            )
        del memories, prefix
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # The certificate on the hidden states of every scored position: the
    # screen is built from WikiText-2 train states of this cell's own reader.
    cert = {}
    if args.cert_calib_seqs > 0:
        W_U = head.weight.detach()
        calib = load_ids(tok, "train", args.cert_calib_seqs, 512)
        basis = run_pass(model, head, calib, model.device)["H"]
        for name, parts in hid.items():
            states = torch.cat(parts)
            if len(states) > args.cert_positions:
                pick = torch.linspace(0, len(states) - 1, args.cert_positions).long()
                states = states[pick]
            m = cert_measure(
                basis, states, W_U, W_U.shape[1], 8, args.cert_clusters, model.device
            )
            cert[name] = {
                "positions": int(len(states)),
                "exact": float(m["argmax_match"]),
                "head_read": float(m["total_byteratio"]),
            }
            print(
                f"[fdec-store] {cell_name(bricks):<6} cert {name:<8} "
                f"exact {m['argmax_match']:.4f} head read {m['total_byteratio']:.3f}",
                flush=True,
            )
    handle.remove()
    summary = {}
    for r in rows:
        s = summary.setdefault(r["memory"], {"n": 0, "right": 0, "margin": 0.0})
        s["n"] += 1
        s["right"] += r["correct"]
        s["margin"] += r["margin"]
    for s in summary.values():
        s["accuracy"] = s["right"] / s["n"]
        s["margin"] = s["margin"] / s["n"]
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    res = {
        "model": args.model,
        "revision": args.revision,
        "bricks": list(bricks),
        "w8_group": args.w8_group,
        "kv_scale": args.kv_scale,
        "attention": "float32 scores, softmax and value sum",
        "read": "option with the highest mean log-probability, thinking off",
        "patients": args.patients.split(),
        "stores": {
            name: {
                "path": str(path),
                "bricks": index.get("fdec", {}).get("bricks"),
                "scorer": index["args"]["scorer"],
                "coder": index["args"]["coder"],
                "store_scale": index["args"]["store_scale"],
                "rows_share": index["args"]["cart_rows_share"],
            }
            for name, (path, index) in stores.items()
        },
        "summary": summary,
        "cert": cert,
        "rows": rows,
        "torch": torch.__version__,
        "seconds": round(time.time() - t0, 1),
        "peak_gib": round(peak, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(
        f"[fdec-store] read {cell_name(bricks)} -> {args.out} "
        + ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in summary.items()),
        flush=True,
    )


def bootstrap(values, draws, seed):
    """Mean of ``values`` and its 95% percentile bootstrap interval."""
    x = torch.tensor(values, dtype=torch.float64)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(x), (draws, len(x)), generator=gen)
    means = x[idx].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return float(x.mean()), float(lo), float(hi)


def cmd_report(args):
    """Tables of the cells and the interaction terms.

    A store that a cell built itself has the same name in every cell.  A
    store with ``@none`` in its name was built by the cell without bricks
    and read by another cell; its reference is the store of that name
    without the suffix, as the cell without bricks read it."""
    cells = {}
    for path in args.results:
        d = json.loads(Path(path).read_text())
        cells[cell_name(tuple(d["bricks"]))] = d
    assert "none" in cells, "the cell without bricks is the reference"
    order = sorted(cells, key=lambda n: (n.count("+"), n))
    table = {}
    for name, d in cells.items():
        for r in d["rows"]:
            table.setdefault((name, r["memory"]), {})[r["question"]] = r
    questions = sorted(table[("none", "whole")])

    def col(cell, memory, key, unit):
        rows = table[(cell, memory)]
        return [unit * float(rows[q][key]) for q in questions]

    out = {"model": cells["none"]["model"], "questions": len(questions)}
    out["cells"], out["contrasts"] = {}, []
    print(f"{len(questions)} questions, {cells['none']['model']}")
    print(f"{'cell':<8} {'memory':<14} {'accuracy':>9} {'margin':>8}  cert exact")
    for name in order:
        d = cells[name]
        for memory, s in d["summary"].items():
            c = d["cert"].get(memory, {})
            print(
                f"{name:<8} {memory:<14} {100 * s['accuracy']:8.2f}% "
                f"{s['margin']:+8.3f}  {c.get('exact', float('nan')):.4f}"
            )
            out["cells"][f"{name}/{memory}"] = {
                "accuracy": s["accuracy"],
                "margin": s["margin"],
                "cert_exact": c.get("exact"),
                "head_read": c.get("head_read"),
            }

    def contrast(cell, memory, kind, values, what):
        mean, lo, hi = bootstrap(values, args.draws, args.seed)
        zero = lo <= 0.0 <= hi
        print(
            f"{cell:<8} {memory:<14} {kind}, {what}: {mean:+.3f} "
            f"(95% interval {lo:+.3f} to {hi:+.3f}), "
            f"{'contains' if zero else 'excludes'} zero"
        )
        out["contrasts"].append(
            {
                "cell": cell,
                "memory": memory,
                "kind": kind,
                "measure": what,
                "mean": mean,
                "ci95": [lo, hi],
                "contains_zero": bool(zero),
            }
        )

    measures = (("correct", 100.0, "accuracy, points"), ("margin", 1.0, "margin, nats"))
    for key, unit, what in measures:
        base_whole = col("none", "whole", key, unit)
        for name in order:
            whole = col(name, "whole", key, unit)
            if name == "none":
                gap = [a - b for a, b in zip(whole, col("none", "none", key, unit))]
                contrast(name, "whole", "whole record minus no record", gap, what)
            else:
                cost = [a - b for a, b in zip(whole, base_whole)]
                contrast(name, "whole", "cost of the bricks", cost, what)
            for memory in cells[name]["summary"]:
                if memory in ("none", "whole"):
                    continue
                store = col(name, memory, key, unit)
                gap = [a - b for a, b in zip(store, whole)]
                if name == "none":
                    contrast(name, memory, "store minus whole record", gap, what)
                    continue
                ref = memory.split("@")[0]
                if ("none", ref) not in table:
                    continue
                ref_gap = [
                    a - b for a, b in zip(col("none", ref, key, unit), base_whole)
                ]
                inter = [a - b for a, b in zip(gap, ref_gap)]
                contrast(name, memory, "interaction", inter, what)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cut", "read"):
        p = sub.add_parser(name)
        p.add_argument("--bricks", default="none", help="none, w8, kv or w8+kv")
        p.add_argument("--model", required=True)
        p.add_argument("--revision", required=True)
        p.add_argument("--data", required=True, help="LongHealth benchmark_v5.json")
        p.add_argument("--patients", required=True)
        p.add_argument("--max-q", type=int, default=20)
        p.add_argument("--device", default="cuda")
        p.add_argument("--w8-group", type=int, default=128)
        p.add_argument("--kv-scale", choices=("one", "tensor"), default="one")
        p.add_argument("--layers", type=int, default=0, help="0: every layer")
        p.add_argument("--out", required=True)
    p = sub.choices["cut"]
    p.add_argument("--scorer", default="plus", choices=("repeat", "plus"))
    p.add_argument("--coder", default="k8v4r")
    p.add_argument(
        "--rows-share",
        type=float,
        default=0.05,
        help="the byte reference: a 16-bit prefix with this share of the rows",
    )
    p.add_argument("--store-scale", type=float, default=0.77)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--read-tol", type=float, default=0.9)
    p.add_argument("--batch-tol", type=float, default=6.0)
    p = sub.choices["read"]
    p.add_argument("--stores", nargs="*", default=[], metavar="NAME=DIR")
    p.add_argument("--cert-calib-seqs", type=int, default=64, help="0: no certificate")
    p.add_argument("--cert-clusters", type=int, default=256)
    p.add_argument("--cert-positions", type=int, default=4096)
    p = sub.add_parser("report")
    p.add_argument("results", nargs="+")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default="")
    args = ap.parse_args()
    {"cut": cmd_cut, "read": cmd_read, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
