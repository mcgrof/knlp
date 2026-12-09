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
The store composes with the bricks when the interval contains zero.  The
questions of one record share one store, so with eight records or more the
report adds an interval from a bootstrap over the records.  Several result
files of one cell are merged, so the records can be read in groups.

Attention runs through ``fp32_attention`` of fdec_matrix.py in every cell,
the cell without bricks included, as in the fdec matrix.

A store is a KV object that other requests reuse, so ``cut`` writes a
manifest for each record: the digest and the length of the source prefix,
a marker that the selection reads no query, the selector, the coder and
the digest of the code, the reader with its bricks, a digest of the
payload, and a file with the positions that each layer and head keeps.
``read`` refuses a store whose manifest names another source prefix,
another payload or another reader, or whose positions do not describe
the payload.  A store with ``@`` in its name
is declared as written by another reader of the same model.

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
import hashlib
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


def data_hash(args):
    """SHA-256 of the benchmark file.  With ``--data-sha256`` a file with
    another hash is refused, so two runs read the same questions."""
    digest = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    want = args.data_sha256
    assert not want or digest == want, f"{args.data}: SHA-256 is {digest}"
    return digest


def tokens_digest(ids):
    """SHA-256 of a token sequence: the identity of a source prefix."""
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode()).hexdigest()


def payload_digest(path):
    """SHA-256 of what a store file holds: its metadata and its tensors by
    name, in sorted order.  The hash of the file itself is not a stable
    identity: the file header writes the metadata keys in an order that can
    differ between two builds of the same store."""
    from research.kv_compactor import headstore as H

    t, meta = H.load(Path(path))
    h = hashlib.sha256()
    for k in sorted(meta or {}):
        h.update(f"{k}={meta[k]}\n".encode())
    for k in sorted(t):
        v = t[k].contiguous().reshape(-1)
        h.update(f"{k}:{t[k].dtype}:{tuple(t[k].shape)}\n".encode())
        if v.numel():
            h.update(v.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_positions(path, keep, template_rows):
    """Write which positions each layer and head keeps.  A store file holds
    the count of cells for each head and the cells in position order, not the
    positions: they are implicit in the rotation of the keys.  ``keep`` is
    [layers, heads, rows] bool, and row r of the source is position r."""
    import numpy as np
    from safetensors.torch import save_file

    keep = keep.cpu().bool()
    bits = torch.from_numpy(np.packbits(keep.numpy().reshape(-1)))
    shape = torch.tensor(list(keep.shape), dtype=torch.int64)
    save_file({"bits": bits, "shape": shape}, str(path))
    h = hashlib.sha256(str(tuple(keep.shape)).encode())
    h.update(bits.numpy().tobytes())
    return {
        "file": Path(path).name,
        "sha256": h.hexdigest(),
        "kept_cells": int(keep.sum()),
        "template_rows": int(template_rows),
    }


def load_positions(path, want):
    """The [layers, heads, rows] bool mask of a positions file, checked
    against its digest in the manifest."""
    import numpy as np
    from safetensors.torch import load_file

    t = load_file(str(path))
    shape = tuple(int(x) for x in t["shape"])
    h = hashlib.sha256(str(shape).encode())
    h.update(t["bits"].numpy().tobytes())
    assert h.hexdigest() == want["sha256"], f"{path}: positions changed"
    n = shape[0] * shape[1] * shape[2]
    flat = np.unpackbits(t["bits"].numpy())[:n]
    return torch.from_numpy(flat).bool().reshape(shape)


def tool_digest():
    """SHA-256 of the code that builds a store: the version of the transform."""
    files = sorted(Path(ROOT, "research", "kv_compactor").glob("*.py"))
    files += [Path(HERE, f"fdec_{n}.py") for n in ("store_cells", "matrix", "compose")]
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.relative_to(ROOT)}\n".encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def reader_identity(args, bricks):
    """What must be equal for a reader to read a store as its own."""
    return {
        "model": args.model,
        "revision": args.revision,
        "bricks": list(bricks),
        "w8_group": args.w8_group if "w8" in bricks else None,
        "kv_scale": args.kv_scale if "kv" in bricks else None,
    }


def check_manifest(name, index, pid, file, args, bricks, block):
    """Refuse a store that does not belong to this prefix or this reader.

    A store without a manifest is from an earlier version of this tool and
    is read as before.  A store with ``@`` in its name is declared as
    written by another reader, so only its model must match."""
    m = index.get("fdec", {}).get("manifest", {}).get(pid)
    if m is None:
        return "absent"
    want = reader_identity(args, bricks)
    assert m["source_sha256"] == tokens_digest(block), f"{name}: other source prefix"
    assert m["source_rows"] == len(block), f"{name}: other source length"
    assert m["payload_sha256"] == payload_digest(file), f"{name}: payload changed"
    keep = load_positions(Path(file).with_name(m["positions"]["file"]), m["positions"])
    from safetensors.torch import load_file

    counts = load_file(str(file))["counts"].long()
    assert keep.shape[2] == len(block), f"{name}: positions of another length"
    assert torch.equal(
        keep.sum(2) - m["positions"]["template_rows"], counts
    ), f"{name}: the positions do not describe this payload"
    for key in ("model", "revision"):
        assert m["reader"][key] == want[key], f"{name}: written by another {key}"
    if "@" in name:
        return "verified, other reader"
    assert m["reader"] == want, f"{name}: reader {m['reader']} is not {want}"
    return "verified"


def peak_gib():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 2**30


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


def fp8_values(prefix):
    """The values of a prefilled record as a cache with FP8 values holds
    them: the direct cast of fp32_attention, limited to 448."""
    prefix.layers = [
        (k, v.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(v.dtype))
        for k, v in prefix.layers
    ]
    return prefix


def cmd_cut(args):
    from research.kv_compactor import panel as P

    bricks = parse_bricks(args.bricks)
    digest = data_hash(args)
    P.load_reader = lambda name, revision, device: load_with_bricks(args, bricks)
    # The kv brick rounds the values inside the attention function, so the
    # prefill still returns 16-bit values.  A K16/V8 cache holds FP8 values
    # and can give the store coder nothing else: --store-values fp8.
    fp8 = args.store_values == "fp8"
    assert not fp8 or ("kv" in bricks and args.kv_scale == "one"), "fp8 needs kv"
    assert args.scorer in ("repeat", "plus"), "a selector that reads no query"
    inner, sources, masks, last = P.source_and_scores, [], [], {}

    def source(*a, **kw):
        if last:
            masks.append(last.pop("keep"))
        out = list(inner(*a, **kw))
        sources.append(tokens_digest(out[0]))
        if fp8:
            out[3] = fp8_values(out[3])
        return tuple(out)

    # the last selection that the coder receives for a record is the store
    inner_cut = P.H.cut

    def cut(src, keep, protected, *a, **kw):
        heads = src.layers[0][0].shape[1]
        full = keep if keep.dim() == 3 else keep[:, None].expand(-1, heads, -1)
        last["keep"] = (full.detach().cpu().clone(), len(protected))
        return inner_cut(src, keep, protected, *a, **kw)

    P.source_and_scores, P.H.cut = source, cut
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
    masks.append(last.pop("keep"))
    assert len(sources) == len(masks) == len(index["stores"]), "one per record"
    manifest = {}
    for digest_src, mask, (pid, entry) in zip(sources, masks, index["stores"].items()):
        f = entry["files"][f"L{layers}"]
        keep, template_rows = mask
        assert keep.shape[2] == entry["rows"], (pid, keep.shape, entry["rows"])
        positions = save_positions(
            Path(args.out, f["file"]).with_suffix(".positions"), keep, template_rows
        )
        manifest[pid] = {
            "source_sha256": digest_src,
            "source_rows": entry["rows"],
            "query": "QUERY_INDEPENDENT",
            "transform": {
                "selector": args.scorer,
                "coder": args.coder,
                "store_scale": args.store_scale,
                "rows_share": args.rows_share,
                "store_values": args.store_values,
                "tool_sha256": tool_digest(),
            },
            "reader": reader_identity(args, bricks),
            "positions": positions,
            "payload_sha256": payload_digest(Path(args.out, f["file"])),
        }
    index["fdec"] = {
        "manifest": manifest,
        "bricks": list(bricks),
        "w8_group": args.w8_group,
        "kv_scale": args.kv_scale,
        "store_values": args.store_values,
        "layers": layers,
        "data_sha256": digest,
        "seconds": round(time.time() - t0, 1),
        "torch": torch.__version__,
        "peak_gib": round(peak_gib(), 2),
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
    digest = data_hash(args)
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
    rows, hid, checked = [], {}, {}
    for p in P.patients(args.data, args.patients.split(), args.max_q):
        # a question whose right text matches two options has no single answer
        qs = [q for q in p.questions if P.unique(q)]
        bodies = [ev.user_prompt(q) for q in qs]
        block, _, conts = P.layout(tok, p.record, bodies, False)
        alone = [P.chat_ids(tok, b, False) for b in bodies]

        def stored(name):
            path, index = stores[name]
            entry = index["stores"][p.patient_id]
            f = entry["files"][f"L{layers}"]
            checked[name] = check_manifest(
                name, index, p.patient_id, path / f["file"], args, bricks, block
            )
            t, meta = H.load(path / f["file"])
            prefix = H.to_prefix(
                t, meta.get("coder", P.CODER), model.device, layer_rows=True
            )
            assert entry["rows"] == len(block), (name, entry["rows"], len(block))
            assert prefix.start == len(block), (name, prefix.start, len(block))
            return prefix

        # one memory on the device at a time: the whole record and a decoded
        # store are each far larger than the store file
        memories = [("none", lambda: None, alone)]
        memories.append(("whole", lambda: P.prefill(model, block), conts))
        memories += [(n, lambda n=n: stored(n), conts) for n in stores]
        for name, make, prompts in memories:
            prefix = make()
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
            del prefix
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
    summary = summarize(rows)
    res = {
        "model": args.model,
        "revision": args.revision,
        "bricks": list(bricks),
        "w8_group": args.w8_group,
        "kv_scale": args.kv_scale,
        "attention": "float32 scores, softmax and value sum",
        "read": "option with the highest mean log-probability, thinking off",
        "patients": args.patients.split(),
        "data_sha256": digest,
        "stores": {
            name: {
                "path": str(path),
                "bricks": index.get("fdec", {}).get("bricks"),
                "store_values": index.get("fdec", {}).get("store_values", "16bit"),
                "manifest": checked.get(name, "absent"),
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
        "peak_gib": round(peak_gib(), 2),
    }
    # a result file is complete or absent, so an interrupted job can resume
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(out)
    print(
        f"[fdec-store] read {cell_name(bricks)} -> {args.out} "
        + ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in summary.items()),
        flush=True,
    )


def summarize(rows):
    """Accuracy and mean margin of every memory."""
    summary = {}
    for r in rows:
        s = summary.setdefault(r["memory"], {"n": 0, "right": 0, "margin": 0.0})
        s["n"] += 1
        s["right"] += r["correct"]
        s["margin"] += r["margin"]
    for s in summary.values():
        s["accuracy"] = s["right"] / s["n"]
        s["margin"] = s["margin"] / s["n"]
    return summary


def load_cells(paths):
    """Result files by cell.  Several files of one cell hold different
    records of the same reader and are merged."""
    cells = {}
    for path in paths:
        d = json.loads(Path(path).read_text())
        name = cell_name(tuple(d["bricks"]))
        if name not in cells:
            cells[name] = d
            continue
        c = cells[name]
        for key in ("model", "revision", "w8_group", "kv_scale"):
            assert c[key] == d[key], f"{path}: {key} differs inside cell {name}"
        seen = {(r["memory"], r["question"]) for r in c["rows"]}
        new = {(r["memory"], r["question"]) for r in d["rows"]}
        assert not seen & new, f"{path}: questions already read in cell {name}"
        c["rows"] += d["rows"]
        c["patients"] += d["patients"]
        for memory, m in d["cert"].items():
            a = c["cert"].setdefault(memory, {"positions": 0, "exact": 0.0})
            a.setdefault("head_read", 0.0)
            n = a["positions"] + m["positions"]
            for key in ("exact", "head_read"):
                a[key] = (a[key] * a["positions"] + m[key] * m["positions"]) / n
            a["positions"] = n
    for c in cells.values():
        c["summary"] = summarize(c["rows"])
    return cells


def bootstrap(values, draws, seed):
    """Mean of ``values`` and its 95% percentile bootstrap interval."""
    x = torch.tensor(values, dtype=torch.float64)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(x), (draws, len(x)), generator=gen)
    means = x[idx].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return float(x.mean()), float(lo), float(hi)


def bootstrap_records(values, owners, draws, seed):
    """95% percentile interval of the mean when whole records are drawn:
    the questions of one record share one store and are not independent."""
    names = sorted(set(owners))
    pos = {n: i for i, n in enumerate(names)}
    sums = torch.zeros(len(names), dtype=torch.float64)
    counts = torch.zeros(len(names), dtype=torch.float64)
    for v, o in zip(values, owners):
        sums[pos[o]] += v
        counts[pos[o]] += 1
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(names), (draws, len(names)), generator=gen)
    means = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return float(lo), float(hi)


def cmd_report(args):
    """Tables of the cells and the interaction terms.

    A store that a cell built itself has the same name in every cell.  A
    store with ``@none`` in its name was built by the cell without bricks
    and read by another cell; its reference is the store of that name
    without the suffix, as the cell without bricks read it.  A store with
    ``~`` in its name is a variant of the store named before the ``~``: it
    has the same reference, and the report adds the paired difference
    between the two in the same cell.

    Every contrast has a 95% bootstrap interval over the questions.  With
    ``--min-records`` records or more it also has one over the records."""
    cells = load_cells(args.results)
    assert "none" in cells, "the cell without bricks is the reference"
    order = sorted(cells, key=lambda n: (n.count("+"), n))
    table = {}
    for name, d in cells.items():
        for r in d["rows"]:
            table.setdefault((name, r["memory"]), {})[r["question"]] = r
    base = table[("none", "whole")]
    questions = sorted(base)
    owners = [base[q]["patient"] for q in questions]
    records = len(set(owners))
    for key, rows in table.items():
        assert set(rows) == set(questions), f"{key} read other questions"

    def col(cell, memory, key, unit):
        rows = table[(cell, memory)]
        return [unit * float(rows[q][key]) for q in questions]

    out = {"model": cells["none"]["model"], "questions": len(questions)}
    out["records"], out["cells"], out["contrasts"] = records, {}, []
    print(f"{len(questions)} questions, {records} records, {out['model']}")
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
                "right": s["right"],
                "accuracy": s["accuracy"],
                "margin": s["margin"],
                "cert_exact": c.get("exact"),
                "cert_positions": c.get("positions"),
                "head_read": c.get("head_read"),
            }

    def contrast(cell, memory, kind, values, what):
        mean, lo, hi = bootstrap(values, args.draws, args.seed)
        zero = lo <= 0.0 <= hi
        rec = {
            "cell": cell,
            "memory": memory,
            "kind": kind,
            "measure": what,
            "mean": mean,
            "ci95": [lo, hi],
            "contains_zero": bool(zero),
        }
        text = f"95% interval {lo:+.3f} to {hi:+.3f}"
        if records >= args.min_records:
            rlo, rhi = bootstrap_records(values, owners, args.draws, args.seed)
            rec["ci95_records"] = [rlo, rhi]
            text += f"; over records {rlo:+.3f} to {rhi:+.3f}"
        print(
            f"{cell:<8} {memory:<14} {kind}, {what}: {mean:+.3f} ({text}), "
            f"{'contains' if zero else 'excludes'} zero"
        )
        out["contrasts"].append(rec)

    def minus(a, b):
        return [x - y for x, y in zip(a, b)]

    measures = (("correct", 100.0, "accuracy, points"), ("margin", 1.0, "margin, nats"))
    for key, unit, what in measures:
        base_none = col("none", "none", key, unit)
        base_whole = col("none", "whole", key, unit)
        for name in order:
            whole = col(name, "whole", key, unit)
            if name == "none":
                gap = minus(whole, base_none)
                contrast(name, "whole", "whole record minus no record", gap, what)
            else:
                cost = minus(whole, base_whole)
                contrast(name, "whole", "cost of the bricks", cost, what)
            for memory in cells[name]["summary"]:
                if memory in ("none", "whole"):
                    continue
                store = col(name, memory, key, unit)
                if name == "none":
                    gap = minus(store, base_none)
                    contrast(name, memory, "store minus no record", gap, what)
                    gap = minus(store, whole)
                    contrast(name, memory, "store minus whole record", gap, what)
                    continue
                ref = memory.split("@")[0].split("~")[0]
                if ("none", ref) not in table:
                    continue
                twin = memory.split("~")[0]
                if twin != memory and (name, twin) in table:
                    gap = minus(store, col(name, twin, key, unit))
                    contrast(name, memory, f"this store minus {twin}", gap, what)
                base_store = col("none", ref, key, unit)
                cost = minus(store, base_store)
                contrast(
                    name, memory, "cost of the bricks through the store", cost, what
                )
                inter = minus(minus(store, whole), minus(base_store, base_whole))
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
        p.add_argument("--data-sha256", default="", help="refuse another file")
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
    p.add_argument(
        "--store-values",
        choices=("16bit", "fp8"),
        default="16bit",
        help="values that the store coder receives; fp8: as a K16/V8 cache holds them",
    )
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
    p.add_argument(
        "--min-records",
        type=int,
        default=8,
        help="fewest records for the interval over records",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default="")
    args = ap.parse_args()
    {"cut": cmd_cut, "read": cmd_read, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
