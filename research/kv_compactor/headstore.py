# SPDX-License-Identifier: MIT
"""A saved prefix that keeps another row set, of another size, in
every layer and key-value head.

``layermask`` reads a condition as a mask on the whole record held in
the reader. This module cuts the kept cells out of the record, saves
them to a file, and reads the file without the record. One cell is one
row in one key-value head of one layer: a key and a value of
``head_dim`` numbers each. Keys stay rotated at their own positions,
so the file holds no position. The count of every head and the
position of the first continuation token are enough.

The template rows stay in every head at the precision of the reader.
A coder stores the other cells:

  bf16   key and value at 16 bits (the bits of the reader)
  v8     key at 16 bits, value at 8 bits
  k8v8   key and value at 8 bits
  k8v4   key at 8 bits, value at 4 bits
  k4v4   key and value at 4 bits
  k8v4r  key at 8 bits, value at 4 bits with its own row range
  k4v4r  key at 4 bits, value at 4 bits with its own row range
  k4v2r  key at 4 bits, value at 2 bits with its own row range
  k4v8   key at 4 bits, value at 8 bits
  p4v8   key at 4 bits before rotation, value at 8 bits
  p4v4r  key at 4 bits before rotation, value at 4 bits with its own
         row range
  c6v4r  key at 6 bits, value at 4 bits with its own row range
  g6v4r  key at 6 bits with a scale for every 64 cells, value at 4
         bits with its own row range
  g5v4r  the same with keys at 5 bits
  g4v4r  the same with keys at 4 bits

An 8-bit or 4-bit number is a signed integer with one scale for every
layer, head and channel: the largest magnitude of that channel over
the cells of that head. No other data sets the scale.

The coders that end in ``r`` store each value row with its own range:
an unsigned integer on an even grid from the row's least number, with
the least number and the step as two 16-bit floats per cell. Keys keep
the channel scale.

The coders that start with ``g`` give the keys one scale per channel
for every 64 cells of a head in their order (the last group may be
shorter), as a 16-bit float rounded up. Numbers at 5 and 6 bits are
packed bit by bit.

The coders that start with ``p`` turn every key back to position 0
before they scale it (the rotation is undone in 32-bit floats), and
turn it to its own position again at load. They store the position
of every cell as a 16-bit integer and the rotation base of the reader.

The reader takes the same number of rows in every head of a layer.
``to_prefix`` fills every head up to the largest count of the store
with zero rows; the band of the prefix closes them. With
``layer_rows`` it fills a head only up to the largest count of its
own layer, so a layer with shorter heads holds fewer rows and a layer
without cells holds the template rows only. ``read`` uses the layer
counts; ``read --equal-rows`` fills every layer to the store count.
In 32-bit floats the two give the same logits. In 16-bit floats the
logits differ by a rounding step, and a near tie can change its pick.

  python -m research.kv_compactor.headstore cut --manifest M.json \
      --model NAME --revision REV --conds 0-16:8192@own2 \
      --coders bf16,k8v8 --check 2 --out DIR
  python -m research.kv_compactor.headstore read --manifest M.json \
      --model NAME --revision REV --stores DIR --out score.json

``read`` never renders the record: it takes the questions from the
manifest and the cells from the files.
``cut --score`` also asks every question through the mask on the
whole record, so one process gives the counts that the files must
match.

The cut scores the cells with the repeat pass of ``recon`` by
default. ``cut --scorer gate --gate FILE`` scores them with the gate
of ``gate`` during the prefill, with no second pass. ``--window 2%``
gives the last 2% of the document rows the highest score before the
cut, for either scorer. ``--scores-out DIR`` keeps the scores that
the cut used.
"""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import gate as G
from . import kvpath as K
from . import recon as C
from . import replay as R
from .choice import LETTERS, ask, options
from .qualify import chat, system_block
from .train import load_reader

# coder: (key bits, value bits)
CODERS = {
    "bf16": (16, 16),
    "v8": (16, 8),
    "k8v8": (8, 8),
    "k8v4": (8, 4),
    "k4v4": (4, 4),
    "k8v4r": (8, 4),
    "k4v4r": (4, 4),
    "k4v2r": (4, 2),
    "k4v8": (4, 8),
    "p4v8": (4, 8),
    "p4v4r": (4, 4),
    "c6v4r": (6, 4),
    "g6v4r": (6, 4),
    "g5v4r": (5, 4),
    "g4v4r": (4, 4),
}
# coders whose values have a range per row
ROW_VALUES = {"k8v4r", "k4v4r", "k4v2r", "p4v4r", "c6v4r", "g6v4r", "g5v4r", "g4v4r"}
# coders whose keys have a scale per group of cells of a head
KEY_GROUP = {"g6v4r": 64, "g5v4r": 64, "g4v4r": 64}
# coders whose keys are scaled before rotation
ROT_KEYS = {"p4v8", "p4v4r"}


def rotate(x: torch.Tensor, pos: torch.Tensor, theta: float, back=False):
    """Keys [cells, dim] turned to ``pos`` (or from ``pos`` back to
    position 0), in 32-bit floats, with the reviewed rotation."""
    return K.still_module().apply_rope(
        x.float(), pos.to(x.device), float(theta), inverse=back
    )


def pack4(q: torch.Tensor) -> torch.Tensor:
    """[cells, dim] int8 in -7..7 as [cells, dim/2] uint8."""
    assert q.shape[1] % 2 == 0, q.shape
    u = (q + 8).to(torch.uint8)
    return (u[:, 0::2] << 4) | u[:, 1::2]


def unpack4(p: torch.Tensor) -> torch.Tensor:
    u = torch.stack([p >> 4, p & 15], dim=2).reshape(p.shape[0], p.shape[1] * 2)
    return u.to(torch.int8) - 8


def pack2(u: torch.Tensor) -> torch.Tensor:
    """[cells, dim] uint8 in 0..3 as [cells, dim/4] uint8."""
    assert u.shape[1] % 4 == 0, u.shape
    u = u.to(torch.uint8)
    return (u[:, 0::4] << 6) | (u[:, 1::4] << 4) | (u[:, 2::4] << 2) | u[:, 3::4]


def unpack2(p: torch.Tensor) -> torch.Tensor:
    u = torch.stack([p >> 6, (p >> 4) & 3, (p >> 2) & 3, p & 3], dim=2)
    return u.reshape(p.shape[0], p.shape[1] * 4)


def packbits(u: torch.Tensor, bits: int) -> torch.Tensor:
    """[cells, dim] uint8 below 2**bits as [cells, dim * bits / 8]
    uint8, high bit first."""
    assert u.shape[1] * bits % 8 == 0, (u.shape, bits)
    shift = torch.arange(bits - 1, -1, -1, dtype=torch.uint8, device=u.device)
    b = (u.to(torch.uint8)[..., None] >> shift) & 1
    b = b.reshape(u.shape[0], u.shape[1] * bits // 8, 8)
    w = torch.arange(7, -1, -1, dtype=torch.uint8, device=u.device)
    return (b << w).sum(-1).to(torch.uint8)


def unpackbits(p: torch.Tensor, bits: int) -> torch.Tensor:
    shift = torch.arange(7, -1, -1, dtype=torch.uint8, device=p.device)
    b = ((p[..., None] >> shift) & 1).reshape(p.shape[0], p.shape[1] * 8 // bits, bits)
    w = torch.arange(bits - 1, -1, -1, dtype=torch.uint8, device=p.device)
    return (b << w).sum(-1).to(torch.uint8)


def _top(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def _pack(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Signed levels in -top..top as the stored tensor."""
    if bits == 8:
        return q
    if bits == 4:
        return pack4(q)
    return packbits((q + _top(bits)).to(torch.uint8), bits)


def _unpack(stored: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 8:
        return stored
    if bits == 4:
        return unpack4(stored)
    return unpackbits(stored, bits).to(torch.int8) - _top(bits)


def _groups(counts: torch.Tensor, group: int) -> torch.Tensor:
    """The group of every cell: ``group`` cells of a head in their
    order, a new group at every head."""
    ids, at = [], 0
    for c in counts.tolist():
        n = -(-c // group)
        ids.append(torch.arange(c) // group + at)
        at += n
    return torch.cat(ids) if ids else torch.zeros(0, dtype=torch.long)


def encode_rows(x: torch.Tensor, bits: int):
    """Cells [cells, dim] at ``bits`` bits, each row on its own grid.
    Returns the stored tensor and the [cells, 2] float16 least number
    and step. The grid covers the row: the least number is rounded
    down and the step up."""
    top = 2**bits - 1
    x = x.float()
    lo, hi = x.amin(1), x.amax(1)
    low = lo.half()
    over = low.float() > lo
    low[over] = (lo[over] - lo[over].abs() * 2**-10 - 1e-7).half()
    step = ((hi - low.float()) / top).clamp_min(2**-14)
    half = step.half()
    short = low.float() + half.float() * top < hi
    half[short] = (step[short] * (1 + 2**-10)).half()
    u = ((x - low.float()[:, None]) / half.float()[:, None]).round().clamp(0, top)
    u = u.to(torch.uint8)
    stored = pack2(u) if bits == 2 else pack4(u.to(torch.int8) - 8)
    return stored, torch.stack([low, half], dim=1)


def decode_rows(stored, grid, bits: int, dtype):
    u = unpack2(stored) if bits == 2 else unpack4(stored) + 8
    grid = grid.to(stored.device).float()
    return (grid[:, :1] + u.float() * grid[:, 1:]).to(dtype)


def encode_groups(x: torch.Tensor, counts: torch.Tensor, bits: int, group: int):
    """Keys with one scale per channel for every ``group`` cells of a
    head. Returns the stored tensor and the [groups, dim] float16
    scale, rounded up."""
    top = _top(bits)
    x = x.float()
    gid = _groups(counts, group)
    n = int(gid.max()) + 1 if len(gid) else 0
    s = torch.zeros(n, x.shape[1]).index_reduce_(
        0, gid, x.abs(), "amax", include_self=True
    )
    s = s.clamp_min(2**-14)
    half = s.half()
    low = half.float() < s
    half[low] = (s[low] * (1 + 2**-10)).half()
    q = (x / half.float()[gid] * top).round().clamp(-top, top).to(torch.int8)
    return _pack(q, bits), half


def encode(x: torch.Tensor, counts: torch.Tensor, bits: int, rows=False, group=0):
    """Cells of one layer, [cells, dim] in head order, at ``bits``
    bits. Returns the stored tensor and the [heads, dim] scale (None
    at 16 bits), the [cells, 2] grid with ``rows``, or the [groups,
    dim] scale with ``group``."""
    if bits == 16:
        return x.contiguous(), None
    if rows:
        return encode_rows(x, bits)
    if group:
        return encode_groups(x, counts, bits, group)
    top = _top(bits)
    x = x.float()
    scale = torch.ones(len(counts), x.shape[1])
    q = torch.empty(x.shape, dtype=torch.int8)
    at = 0
    for h, c in enumerate(counts.tolist()):
        if c:
            part = x[at : at + c]
            s = part.abs().amax(0).clamp_min(1e-12)
            scale[h] = s
            q[at : at + c] = (part / s * top).round().clamp(-top, top).to(torch.int8)
        at += c
    return _pack(q, bits), scale


def decode(stored, scale, counts: torch.Tensor, bits: int, dtype, rows=False, group=0):
    if bits == 16:
        return stored.to(dtype)
    if rows:
        return decode_rows(stored, scale, bits, dtype)
    top = _top(bits)
    q = _unpack(stored, bits).float()
    if group:
        each = scale.to(q.device).float()[_groups(counts, group).to(q.device)]
    else:
        each = scale.to(q.device).repeat_interleave(counts.to(q.device), dim=0)
    return (q * each / top).to(dtype)


def cut(
    source: K.Prefix,
    keep: torch.Tensor,
    protected,
    coder: str,
    theta=None,
    windows=None,
) -> dict:
    """The tensors of a store: the cells of ``source`` that ``keep``
    ([layers, heads, rows] or [layers, rows] bool) holds. The template
    rows must be kept in every head. Row r of ``source`` is at
    position r; ``theta`` is the rotation base (``p`` coders only).
    ``windows`` (``kvpath.layer_windows``) names the layers with a
    sliding window: such a layer keeps the same rows in every head and
    the store records their positions (``cell.pos.i``) and those of
    the template rows (``fixed.pos``), which the reader's window
    needs."""
    kbits, vbits = CODERS[coder]
    turn = coder in ROT_KEYS
    assert not turn or theta is not None, "a p coder needs the rotation base"
    layers, heads = len(source.layers), source.layers[0][0].shape[1]
    if keep.dim() == 2:
        keep = keep[:, None].expand(-1, heads, -1)
    keep = keep.cpu()
    assert tuple(keep.shape) == (layers, heads, source.rows), keep.shape
    fixed = torch.tensor(sorted(protected))
    assert bool(keep[:, :, fixed].all()), "a template row is not kept"
    cells = keep.clone()
    cells[:, :, fixed] = False
    counts = cells.sum(2)
    t = {
        "counts": counts.to(torch.int32),
        "start": torch.tensor([source.start], dtype=torch.int32),
    }
    if turn:
        assert source.rows < 2**15, source.rows
        t["rope_theta"] = torch.tensor([theta], dtype=torch.float64)
    where = torch.arange(source.rows).expand(heads, -1)
    if windows is not None and any(w is not None for w in windows):
        t["fixed.pos"] = fixed.to(torch.int32)
    for i, (k, v) in enumerate(source.layers):
        k, v = k[0].cpu(), v[0].cpu()
        t[f"fixed.key.{i}"] = k[:, fixed].contiguous()
        t[f"fixed.value.{i}"] = v[:, fixed].contiguous()
        if windows is not None and windows[i] is not None:
            same = bool((cells[i] == cells[i][:1]).all())
            assert same, f"layer {i}: a windowed layer keeps one row set"
            t[f"cell.pos.{i}"] = cells[i][0].nonzero()[:, 0].to(torch.int32)
        for name, x, bits in (("key", k, kbits), ("value", v, vbits)):
            rows = name == "value" and coder in ROW_VALUES
            x = x[cells[i]]
            if turn and name == "key":
                pos = where[cells[i]]
                t[f"key.pos.{i}"] = pos.to(torch.int16)
                x = rotate(x, pos, theta, back=True)
            group = KEY_GROUP.get(coder, 0) if name == "key" else 0
            stored, scale = encode(x, counts[i], bits, rows, group)
            t[f"{name}.{i}"] = stored
            if scale is not None:
                t[f"{name}.scale.{i}"] = scale
    return t


def to_prefix(
    t: dict, coder: str, device, dtype=torch.bfloat16, layer_rows=False
) -> K.Prefix:
    """The store as rows of equal count: template rows, then the cells
    of the head, then zero rows that the band closes. The count is
    that of the longest head of the store or, with ``layer_rows``, of
    the longest head of each layer. A layer whose cells carry
    positions (``cell.pos.i``, a sliding layer) gets them as the
    prefix's ``row_pos`` for that layer."""
    kbits, vbits = CODERS[coder]
    counts = t["counts"].long().cpu()
    layers, heads = counts.shape
    fixed = t["fixed.key.0"].shape[1]
    ones = torch.ones(heads, fixed, dtype=torch.bool)
    pairs, band, row_pos = [], [], []
    for i in range(layers):
        most = int(counts[i].max() if layer_rows else counts.max())
        slot = torch.arange(most)[None] < counts[i][:, None]
        band.append(torch.cat([ones, slot], dim=1))
        if f"cell.pos.{i}" in t:
            cell = t[f"cell.pos.{i}"].long().cpu()
            assert len(cell) == int(counts[i][0]) and bool(
                (counts[i] == counts[i][0]).all()
            )
            pad = torch.full((most - len(cell),), -(10**9), dtype=torch.long)
            row_pos.append(
                torch.cat([t["fixed.pos"].long().cpu(), cell, pad]).to(device)
            )
        else:
            row_pos.append(None)
        pair = []
        for name, bits in (("key", kbits), ("value", vbits)):
            head = t[f"fixed.{name}.{i}"].to(device=device, dtype=dtype)
            turn = name == "key" and coder in ROT_KEYS
            x = decode(
                t[f"{name}.{i}"].to(device),
                t.get(f"{name}.scale.{i}"),
                counts[i],
                bits,
                torch.float32 if turn else dtype,
                name == "value" and coder in ROW_VALUES,
                KEY_GROUP.get(coder, 0) if name == "key" else 0,
            )
            if turn:
                pos = t[f"key.pos.{i}"].long()
                x = rotate(x, pos, float(t["rope_theta"][0])).to(dtype)
            body = torch.zeros(heads, most, head.shape[2], device=device, dtype=dtype)
            body[slot.to(device)] = x
            pair.append(torch.cat([head, body], dim=1)[None])
        pairs.append(tuple(pair))
    if not layer_rows:
        band = torch.stack(band)
    if all(r is None for r in row_pos):
        row_pos = None
    return K.Prefix(pairs, None, int(t["start"][0]), band=band, row_pos=row_pos)


def save(path: Path, t: dict, meta: dict) -> str:
    """Write a store; returns the SHA-256 of the file."""
    save_file(t, str(path), metadata={k: str(v) for k, v in meta.items()})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
    return load_file(str(path)), meta


def cell_bytes(t: dict) -> int:
    """Bytes of the stored cells and their scales, without the
    template rows and the counts."""
    return sum(
        v.numel() * v.element_size()
        for k, v in t.items()
        if k.startswith(("key.", "value."))
    )


def _slug(cond: str) -> str:
    return cond.replace(":", "_").replace("@", "_").replace("+", "_")


def _letters(tok):
    letters = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(x) == 1 for x in letters), letters
    return [x[0] for x in letters]


def _option_logits(model, prefix, ids, letters):
    return K.forward(model, prefix, ids)[0][-1].float()[letters]


def _score(model, tok, prefix, choices, shifts, letters, name, key, rows):
    """Ask every question at every option order; returns the right
    answers and appends one row for each item."""
    stub, right = len(system_block(tok, "x")), 0
    for q in choices:
        for shift in shifts:
            text, gold = ask(q, shift)
            ids = chat(tok, "x", text)[stub:]
            logit = _option_logits(model, prefix, ids, letters[: len(options(q))])
            pick = int(logit.argmax())
            right += pick == gold
            rows.append(
                {
                    "document": name,
                    "question": q["No"],
                    "shift": shift,
                    "condition": key,
                    "gold": gold,
                    "pick": pick,
                    "correct": pick == gold,
                    "logits": [round(float(x), 3) for x in logit],
                }
            )
    return right


def _summary(rows):
    conds = sorted({r["condition"] for r in rows})
    return {
        c: {
            "right": sum(r["correct"] for r in rows if r["condition"] == c),
            "asked": sum(r["condition"] == c for r in rows),
        }
        for c in conds
    }


def cmd_cut(args):
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, _ = load_reader(args.model, args.revision, args.device)
    if args.float32:
        model.float()
    dtype = torch.float32 if args.float32 else torch.bfloat16
    tol = args.check_tol or (1e-3 if args.float32 else 2.0)
    letters = _letters(tok)
    theta = K.rope_theta(model.config)
    scaling = getattr(model.config, "rope_scaling", None)
    assert not scaling or scaling.get("rope_type", "default") == "default", scaling
    conditions = args.conds.split(",")
    coders = args.coders.split(",")
    assert all(c in CODERS for c in coders), coders
    stub = len(system_block(tok, "x"))
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    gate = None
    if args.scorer == "gate":
        assert args.gate and not args.repeat_scores, "a gate scorer needs --gate only"
        gate = G.load(args.gate, model.device)
    else:
        assert not args.gate, "--gate needs --scorer gate"
    mask = K.LayerMask(model)
    index = {
        "manifest_digest": manifest["digest"],
        "identity": R.identity(model, tok, args.revision),
        "args": vars(args),
        "stores": {},
    }
    shifts = [int(x) for x in args.shifts.split(",")]
    masked = []
    t0 = time.time()
    for fam in C._families(manifest, args.split, args.documents):
        name = fam["family_id"]
        version = fam["versions"][0]
        record = version["record"]
        block, protected, _, _ = C.template_rows(tok, record)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        with G.scoring(model, gate) if gate else nullcontext({}) as seen:
            source = K.full_prefix(model, block)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        prefill = time.time() - t1
        request, document = C.recon_ids(tok, record, block, protected)
        if gate is None:
            kept = (
                Path(args.repeat_scores, f"{name}.pt") if args.repeat_scores else None
            )
            scores, scores_sha = C.kept_scores(
                model, source, request + document, args.score_chunk, record, kept
            )
        else:
            scores = G.stack(seen)
            scores_sha = hashlib.sha256(
                scores.contiguous().numpy().tobytes()
            ).hexdigest()
        scores, window = G.window(scores, protected, args.window)
        if args.scores_out:
            digest = hashlib.sha256(record.encode()).hexdigest()
            path = Path(args.scores_out, f"{name}.pt")
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"scores": scores, "record_sha256": digest}, path)
        (root / name).mkdir(exist_ok=True)
        entry = index["stores"][name] = {
            "rows": source.rows,
            "template_rows": len(protected),
            "prefill_seconds": round(prefill, 3),
            f"{args.scorer}_sha256": scores_sha,
            "scorer": args.scorer,
            "window_rows": window,
            "files": {},
        }
        for cond in conditions:
            keep = C.cond_mask(cond, scores, protected)
            if args.score:
                mask.keep = keep.to(model.device)
                right = _score(
                    model,
                    tok,
                    source,
                    version["choices"],
                    shifts,
                    letters,
                    name,
                    cond,
                    masked,
                )
                mask.keep = None
                print(name, cond, "mask", right, flush=True)
            for coder in coders:
                t = cut(source, keep, protected, coder, theta)
                path = root / name / f"{_slug(cond)}.{coder}.safetensors"
                digest = save(path, t, {"condition": cond, "coder": coder})
                counts = t["counts"]
                got = {
                    "file": str(path.relative_to(root)),
                    "sha256": digest,
                    "file_bytes": path.stat().st_size,
                    "cell_bytes": cell_bytes(t),
                    "head_cells": int(counts.sum()),
                    "largest_head": int(counts.max()),
                    "layer_cells": counts.sum(1).tolist(),
                }
                worst = 0.0
                for q in version["choices"][: args.check]:
                    text, _ = ask(q, 0)
                    ids = chat(tok, "x", text)[stub:]
                    mask.keep = keep.to(model.device)
                    want = _option_logits(model, source, ids, letters)
                    mask.keep = None
                    prefix = to_prefix(load(path)[0], coder, model.device, dtype)
                    have = _option_logits(model, prefix, ids, letters)
                    worst = max(worst, float((want - have).abs().max()))
                    del prefix
                if args.check:
                    got["check"] = round(worst, 5)
                    if coder == "bf16":
                        assert worst <= tol, (name, cond, worst)
                entry["files"][f"{cond}.{coder}"] = got
                print(
                    name,
                    cond,
                    coder,
                    "cells",
                    got["head_cells"],
                    "largest",
                    got["largest_head"],
                    "bytes",
                    got["file_bytes"],
                    "check",
                    got.get("check"),
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )
        del source, scores
        if model.device.type == "cuda":
            torch.cuda.empty_cache()
        (root / "index.json").write_text(json.dumps(index, indent=1))
        if args.score:
            got = {
                "manifest_digest": index["manifest_digest"],
                "identity": index["identity"],
                "summary": _summary(masked),
                "rows": masked,
            }
            (root / "mask.json").write_text(json.dumps(got, indent=1))
    mask.remove()
    print("HEADSTORE cut", len(index["stores"]), "records")


def cmd_read(args):
    manifest = json.loads(Path(args.manifest).read_text())
    root = Path(args.stores)
    index = json.loads((root / "index.json").read_text())
    assert index["manifest_digest"] == manifest["digest"], "another manifest"
    # kept with the arguments in the output
    args.layer_rows = not args.equal_rows
    families = C._families(manifest, args.split, args.documents)
    # the questions only: this command must not see a record
    asked = {f["family_id"]: f["versions"][0]["choices"] for f in families}
    del manifest, families
    tok, model, _ = load_reader(args.model, args.revision, args.device)
    assert R.identity(model, tok, args.revision) == index["identity"], "reader"
    if args.float32:
        model.float()
    dtype = torch.float32 if args.float32 else torch.bfloat16
    cuda = model.device.type == "cuda"
    letters = _letters(tok)
    shifts = [int(s) for s in args.shifts.split(",")]
    rows, t0 = [], time.time()
    out = {
        "manifest_digest": index["manifest_digest"],
        "identity": index["identity"],
        "args": vars(args),
        "reader_bytes": torch.cuda.memory_allocated() if cuda else None,
        "cells": {},
    }
    for name, choices in asked.items():
        files = index["stores"][name]["files"]
        names = args.names.split(",") if args.names else list(files)
        out["cells"][name] = {}
        right = dict.fromkeys(names, 0)
        for key in names:
            path = root / files[key]["file"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == files[key]["sha256"], f"{path}: file changed"
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t1 = time.time()
            t, meta = load(path)
            prefix = to_prefix(t, meta["coder"], model.device, dtype, args.layer_rows)
            if cuda:
                torch.cuda.synchronize()
            t2 = time.time()
            pairs = prefix.layers
            cell = out["cells"][name][key] = {
                "load_seconds": round(t2 - t1, 3),
                "rows": prefix.rows,
                # the rows that the reader holds, counted for every head
                "head_rows": sum(k.shape[1] * k.shape[2] for k, _ in pairs),
                "prefix_bytes": sum(
                    x.numel() * x.element_size() for pair in pairs for x in pair
                ),
                "file_bytes": files[key]["file_bytes"],
                "head_cells": files[key]["head_cells"],
            }
            right[key] = _score(
                model, tok, prefix, choices, shifts, letters, name, key, rows
            )
            if cuda:
                torch.cuda.synchronize()
                cell["peak_bytes"] = torch.cuda.max_memory_allocated()
            cell["score_seconds"] = round(time.time() - t2, 3)
            del prefix, t, pairs
            if cuda:
                torch.cuda.empty_cache()
        print(
            name,
            "asked",
            len(choices) * len(shifts),
            " ".join(f"{c} {right[c]}" for c in names),
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        out["summary"] = _summary(rows)
        out["rows"] = rows
        Path(args.out).write_text(json.dumps(out, indent=1))
    print("HEADSTORE read", json.dumps(out["summary"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cut", "read"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", required=True)
        p.add_argument("--split", default="docs")
        p.add_argument("--documents", default="")
        p.add_argument("--model", required=True)
        p.add_argument("--revision", required=True)
        p.add_argument("--device", default="cpu")
        p.add_argument("--out", required=True)
    p = sub.choices["cut"]
    p.add_argument("--conds", required=True)
    p.add_argument("--coders", default="bf16")
    p.add_argument("--score-chunk", type=int, default=512)
    p.add_argument("--repeat-scores", default="", metavar="DIR")
    p.add_argument("--scorer", choices=("repeat", "gate"), default="repeat")
    p.add_argument("--gate", default="", metavar="FILE")
    p.add_argument("--window", default="0", metavar="ROWS|SHARE%")
    p.add_argument("--scores-out", default="", metavar="DIR")
    p.add_argument("--check", type=int, default=0, metavar="N")
    p.add_argument("--check-tol", type=float, default=0.0, metavar="LOGIT")
    p.add_argument("--float32", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--shifts", default="0,1,2,3,4")
    p = sub.choices["read"]
    p.add_argument("--stores", required=True)
    p.add_argument("--names", default="")
    p.add_argument("--shifts", default="0,1,2,3,4")
    p.add_argument("--float32", action="store_true")
    p.add_argument(
        "--equal-rows",
        action="store_true",
        help="fill every head up to the longest head of the store",
    )
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    {"cut": cmd_cut, "read": cmd_read}[args.cmd](args)


if __name__ == "__main__":
    main()
