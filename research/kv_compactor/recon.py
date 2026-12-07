# SPDX-License-Identifier: MIT
"""Exact key-value rows chosen from the source alone.

A source record is prefilled once. A second pass, in a cache that is
thrown away, asks the reader to repeat the record and teacher-forces
the record's own tokens. Every source row is scored by the largest
attention it receives during that pass, separately for every layer and
key-value head. A fixed budget of rows is kept per layer and head: the
chat template rows, then the best scored document rows. This is the
scoring of KVzip (Kim et al., NeurIPS 2025) at a fixed row budget; it
is not a reproduction of that paper's benchmark.

Kept rows are the reader's own keys and values, unchanged. Keys stay
rotated at their source positions and the reader continues at the
source length, so a stored row needs no position of its own. Nothing
about a question, an answer or the other version of a record enters
the selection; ``build`` takes the record text and the reader only.

The score is computed here from the query and key vectors the reader
itself produced, in float32, with the reader's attention code left as
it is. ``attention_scores`` is the whole calculation: scaled dot
product, the causal mask, a softmax over every visible key and then
the slice of source columns, with no renormalisation.

arms:
  template_recent64  template rows and the last document rows, 64 rows
  scored64           template rows and the best scored rows, 64 rows
  scored128          the same scores, 128 rows

commands:
  preflight  checks on a few families: score against the reader's own
             attention weights, row contents, nesting, unchanged
             source, the file round trip and every source swap
  export     build and save every arm of every record, answer every
             question from the in-memory rows
  intervene  answers and log odds under the correct, swapped and
             wrong-family stored rows
  table      a consumer's answers as evaluation rows for ``boot.py``
  audit      which document rows each arm keeps (tokenizer only)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import diag as D
from . import kvpath as K
from . import replay as R
from . import synth as S
from .qualify import chat, system_block
from .train import MAX_NEW, check_pairs, load_reader

REQUEST = "Repeat the previous context exactly."
ARMS = {
    "template_recent64": ("recent", 64),
    "scored64": ("scored", 64),
    "scored128": ("scored", 128),
}
SOURCES = ("correct", "swapped", "wrong")


def template_rows(tok, record: str):
    """The record's system block and the rows that hold the chat
    template rather than the document.

    A token is document content when any of its characters lie inside
    the record text. The first row is always a template row."""
    text = tok.apply_chat_template(
        [{"role": "system", "content": record}],
        tokenize=False,
        add_generation_prompt=False,
    )
    assert text.count(record) == 1, "record not rendered exactly once"
    lo = text.index(record)
    hi = lo + len(record)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    block = list(enc["input_ids"])
    assert block == system_block(tok, record), "offsets are of another rendering"
    spans = [tuple(s) for s in enc["offset_mapping"]]
    protected = [i for i, (a, b) in enumerate(spans) if not (a < hi and b > lo)]
    assert protected and protected[0] == 0, "first row is not a template row"
    return block, protected, spans, lo


def recon_ids(tok, record: str, block, protected):
    """Tokens of the scoring pass: the request turn up to the start of
    the reply, then the document tokens as the forced reply."""
    request = chat(tok, record, REQUEST)[len(block) :]
    keep = set(protected)
    document = [t for i, t in enumerate(block) if i not in keep]
    return request, document


def rotate_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-b, a), dim=-1)


def rotary_tables(cos, sin, head_dim):
    """The rotary tables at the width of a head. Most readers hand
    [b, t, d] tables with the frequencies repeated over both halves;
    gpt-oss hands [b, t, d/2] tables and rotates the halves itself,
    which is the same rotation once the tables are repeated."""
    if cos.shape[-1] * 2 == head_dim:
        cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
    return cos, sin


def rotate_queries(q, cos, sin):
    """Rotary embedding of [b, heads, t, d] queries with [b, t, *] tables."""
    cos, sin = rotary_tables(cos, sin, q.shape[-1])
    return q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)


def visible_rows(total: int, t: int, window, device):
    """[t, total] bool: which cached row each of the last t appended
    tokens reads. Row r of the cache is at position r (the source rows
    0..n-1, then the appended rows), so token i at row total - t + i
    sees rows 0..total - t + i, and within ``window`` rows when the
    layer has a sliding window."""
    col = torch.arange(total, device=device)
    row = torch.arange(total - t, total, device=device)
    visible = col[None, :] <= row[:, None]
    if window is not None:
        visible &= (row[:, None] - col[None, :]) < window
    return visible


def softmax_rows(logits, sinks=None):
    """Softmax over the last axis of [kv heads, groups, t, rows]
    logits. With ``sinks`` ([query heads] learned logits, gpt-oss) a
    sink column joins the normalization and is dropped after, as the
    reader does."""
    if sinks is None:
        return torch.softmax(logits, dim=-1)
    heads, groups, t = logits.shape[:3]
    s = sinks.float().reshape(heads, groups, 1, 1).expand(-1, -1, t, 1)
    joined = torch.cat([logits, s], dim=-1)
    return torch.softmax(joined, dim=-1)[..., :-1]


def attention_scores(q, keys, n: int, scaling: float, sinks=None, window=None):
    """Largest attention every source row receives.

    q: [query heads, t, d], the queries of the last t appended tokens;
    keys: [kv heads, n + m, d], the n source rows then the m >= t
    appended rows. Query heads 2k and 2k+1 read key-value head k (and
    so on for other group sizes). Appended token i sees the source and
    appended rows 0..i, within ``window`` rows on a sliding layer.
    ``sinks`` are the reader's per-head sink logits, when it has them.
    Returns [kv heads, n]."""
    heads, total, d = keys.shape
    t = q.shape[1]
    assert total >= n + t and q.shape[0] % heads == 0
    q = q.reshape(heads, -1, t, d).float()
    logits = torch.einsum("hgtd,hkd->hgtk", q, keys.float()) * scaling
    visible = visible_rows(total, t, window, q.device)
    logits = logits.masked_fill(~visible, float("-inf"))
    return softmax_rows(logits, sinks)[..., :n].amax(dim=(1, 2))


@torch.no_grad()
def recon_queries(model, source: K.Prefix, ids):
    """Run the scoring pass in a cache of its own. Returns, per layer,
    the rotated queries of the appended tokens [query heads, t, d] and
    the keys of the source and appended rows [kv heads, n + t, d]."""
    seen = {}

    def capture(i):
        def hook(module, args, kwargs):
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            if "position_embeddings" in kwargs:
                pe = kwargs["position_embeddings"]
            else:
                pe = args[1]
            seen[i] = (h, pe)

        return hook

    hooks = [
        layer.self_attn.register_forward_pre_hook(capture(i), with_kwargs=True)
        for i, layer in enumerate(model.model.layers)
    ]
    try:
        _, cache = K.forward(model, source, ids)
    finally:
        for h in hooks:
            h.remove()
    out = []
    for i, layer in enumerate(model.model.layers):
        a = layer.self_attn
        h, (cos, sin) = seen[i]
        q = a.q_proj(h).view(1, len(ids), -1, a.head_dim)
        q = (a.q_norm(q) if hasattr(a, "q_norm") else q).transpose(1, 2)
        q = rotate_queries(q, cos, sin)
        out.append((q[0], K._layer(cache, i)[0][0]))
    return out


def attention_extras(model):
    """Per layer, the sink logits and the sliding window that the
    recomputed attention must honor; (None, None) on a plain reader."""
    windows = K.layer_windows(model)
    return [
        (getattr(layer.self_attn, "sinks", None), windows[i])
        for i, layer in enumerate(model.model.layers)
    ]


@torch.no_grad()
def recon_scores_chunked(model, source: K.Prefix, ids, chunk: int) -> torch.Tensor:
    """The scores of ``recon_scores`` with the appended tokens run
    ``chunk`` at a time in one growing cache. The largest attention a
    source row receives over all appended tokens is the largest of the
    per-chunk values, so the result is the same up to rounding, and
    the memory no longer grows with the square of the document."""
    n, dev = source.rows, model.device
    cache, seen, best = K.to_cache(source), {}, None
    extras = attention_extras(model)

    def capture(i):
        def hook(module, args, kwargs):
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            if "position_embeddings" in kwargs:
                pe = kwargs["position_embeddings"]
            else:
                pe = args[1]
            seen[i] = (h, pe)

        return hook

    hooks = [
        layer.self_attn.register_forward_pre_hook(capture(i), with_kwargs=True)
        for i, layer in enumerate(model.model.layers)
    ]
    try:
        for at in range(0, len(ids), chunk):
            part = ids[at : at + chunk]
            t = len(part)
            model(
                input_ids=torch.tensor([part], device=dev),
                past_key_values=cache,
                position_ids=torch.arange(
                    source.start + at, source.start + at + t, device=dev
                )[None],
                cache_position=torch.arange(n + at, n + at + t, device=dev),
                use_cache=True,
            )
            now = []
            for i, layer in enumerate(model.model.layers):
                a = layer.self_attn
                h, (cos, sin) = seen[i]
                q = a.q_proj(h).view(1, t, -1, a.head_dim)
                q = (a.q_norm(q) if hasattr(a, "q_norm") else q).transpose(1, 2)
                q = rotate_queries(q, cos, sin)
                keys = K._layer(cache, i)[0][0]
                sinks, window = extras[i]
                now.append(attention_scores(q[0], keys, n, a.scaling, sinks, window))
            now = torch.stack(now)
            best = now if best is None else torch.maximum(best, now)
    finally:
        for h in hooks:
            h.remove()
    return best.cpu()


@torch.no_grad()
def recon_scores(model, source: K.Prefix, ids, chunk: int = 0) -> torch.Tensor:
    """[layers, kv heads, source rows] float32 scores of the source.
    With ``chunk`` and more appended tokens than that, the pass runs
    ``chunk`` tokens at a time (``recon_scores_chunked``)."""
    if chunk and len(ids) > chunk:
        return recon_scores_chunked(model, source, ids, chunk)
    n = source.rows
    out = []
    extras = attention_extras(model)
    for i, (q, keys) in enumerate(recon_queries(model, source, ids)):
        scaling = model.model.layers[i].self_attn.scaling
        sinks, window = extras[i]
        out.append(attention_scores(q, keys, n, scaling, sinks, window))
    return torch.stack(out).cpu()


def kept_scores(model, source: K.Prefix, ids, chunk: int, record: str, path):
    """``recon_scores`` kept in a file. The pass over a long record is
    not bit-repeatable on every GPU stack, so a run that must repeat
    another reads the scores of the first run. With ``path`` None the
    scores are computed. Otherwise ``path`` holds the scores and the
    SHA-256 of ``record``: they are read if the file is there and
    written if it is not. Returns the scores and the SHA-256 of their
    bytes."""
    digest = hashlib.sha256(record.encode()).hexdigest()
    if path is not None and Path(path).exists():
        kept = torch.load(path, map_location="cpu", weights_only=True)
        assert kept["record_sha256"] == digest, f"{path}: another record"
        scores = kept["scores"]
        assert scores.shape[-1] == source.rows, (path, scores.shape, source.rows)
    else:
        scores = recon_scores(model, source, ids, chunk).cpu()
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"scores": scores, "record_sha256": digest}, path)
    raw = scores.float().contiguous().numpy().tobytes()
    return scores, hashlib.sha256(raw).hexdigest()


def scored_index(scores, protected, budget: int) -> torch.Tensor:
    """[layers, heads, budget] rows: the template rows and the best
    scored other rows, in source order. Equal scores keep the earlier
    row."""
    layers, heads, n = scores.shape
    p = torch.tensor(sorted(protected))
    assert len(p) < budget <= n, (len(p), budget, n)
    assert bool(torch.isfinite(scores).all()), "a score is not finite"
    s = scores.clone()
    s[..., p] = float("-inf")
    best = torch.argsort(s, dim=-1, descending=True, stable=True)
    best = best[..., : budget - len(p)]
    index = torch.cat([p.expand(layers, heads, -1), best], dim=-1)
    return index.sort(dim=-1).values


def band_spec(spec: str, layers: int):
    """[(first layer, end layer, rows or None)] of a condition."""
    if spec == "template":
        return []
    out = []
    for part in spec.split("+"):
        band, _, rows = part.partition(":")
        a, b = (int(x) for x in band.split("-"))
        assert 0 <= a < b <= layers, f"{spec}: layers {a}-{b} of {layers}"
        out.append((a, b, int(rows) if rows else None))
    return out


def band_mask(spec: str, per, protected):
    """[layers, rows] bool: the rows that every layer keeps. ``per``
    is the [layers, rows] score that ranks the document rows."""
    layers, n = per.shape
    keep = torch.zeros(layers, n, dtype=torch.bool)
    keep[:, torch.tensor(protected)] = True
    for a, b, rows in band_spec(spec, layers):
        if rows is None or rows >= n:
            keep[a:b] = True
            continue
        index = scored_index(per[a:b, None].float(), protected, rows)
        keep[a:b].scatter_(1, index[:, 0], True)
    return keep


SCORE_FORMS = {"~": "share", "^": "rank"}


def head_form(scores, protected, form: str):
    """The [layers, heads, rows] score in a form that gives every
    head of a layer the same weight. In a layer, one head can hold
    most of the score, so it alone ranks the rows of the layer.
    ``share`` divides the score of a document row by the mean of its
    head over the document rows; ``rank`` replaces it with the place
    of the row among the document rows of its head, from 0 (lowest)
    to 1. The template rows keep their score."""
    assert form in SCORE_FORMS.values(), form
    document = torch.ones(scores.shape[2], dtype=torch.bool)
    document[torch.tensor(protected)] = False
    doc = scores[:, :, document].float()
    if form == "share":
        new = doc / doc.mean(2, keepdim=True)
    else:
        d = doc.shape[2]
        place = torch.arange(d, dtype=doc.dtype) / max(d - 1, 1)
        new = torch.empty_like(doc)
        new.scatter_(2, doc.argsort(dim=2, stable=True), place.expand_as(doc))
    out = scores.float().clone()
    out[:, :, document] = new
    return out


def cond_mask(cond: str, scores, protected, seed: int = 0):
    """The mask of a condition: [layers, rows] bool, or [layers,
    heads, rows] bool when a part ends in ``@RULEn``. A first
    character ``~`` or ``^`` puts the score in the ``share`` or
    ``rank`` form of ``head_form`` before the rows are chosen."""
    form = SCORE_FORMS.get(cond[:1])
    if form:
        cond, scores = cond[1:], head_form(scores, protected, form)
    if "@" in cond:
        return head_mask(cond, scores, protected, seed)
    return band_mask(cond, scores.mean(1), protected)


HEAD_RULES = ("top", "low", "rnd", "own", "deal")
CELL_RULES = ("each", "cell", "grid", "cap", "spot", "peak")


def head_spec(spec: str, layers: int):
    """[(first layer, end layer, rows or None, rule or None, heads)]
    of a condition whose parts can end in ``@RULEn``, for example
    ``0-16:2048@top4``."""
    out = []
    for part in spec.split("+"):
        band, _, rule = part.partition("@")
        ((a, b, rows),) = band_spec(band, layers)
        name, count = None, 0
        if rule:
            name = rule.rstrip("0123456789")
            known = name in HEAD_RULES + CELL_RULES
            assert known and rule != name, f"{spec}: rule {rule}"
            count = int(rule[len(name) :])
        out.append((a, b, rows, name, count))
    return out


def cell_mask(band, document, rows: int, rule: str, count: int):
    """[layers, heads, rows] bool: the document cells that a part
    with a cell rule keeps. ``band`` is the [layers, heads, rows]
    score of the layers of the part. A cell is one row in one head of
    one layer. Every rule keeps as many cells as ``rows`` document
    rows in ``count`` heads of every layer; the rules differ in which
    cells those are (see ``head_mask``)."""
    layers, heads, n = band.shape
    at = document.nonzero()[:, 0]
    s = band[:, :, at].float()
    d = len(at)
    rows = min(rows, d)
    keep = torch.zeros(layers, heads, d, dtype=torch.bool)
    if rule == "each":
        index = s.topk(rows * count // heads, dim=2).indices
        keep.scatter_(2, index, True)
    elif rule == "cell":
        assert count <= heads, f"{count} of {heads} heads"
        index = s.reshape(layers, -1).topk(rows * count, dim=1).indices
        keep.view(layers, -1).scatter_(1, index, True)
    elif rule == "grid":
        assert count <= heads, f"{count} of {heads} heads"
        index = s.reshape(-1).topk(rows * count * layers).indices
        keep.view(-1)[index] = True
    elif rule == "cap":
        # the highest cells under a limit of R cells in each head: a
        # cell below rank R in its own head is never kept, so the
        # greedy choice is the highest of the top R cells of each head
        assert count <= heads, f"{count} of {heads} heads"
        top = s.topk(rows, dim=2)
        index = top.values.reshape(-1).topk(rows * count * layers).indices
        flat = torch.zeros(layers * heads * rows, dtype=torch.bool)
        flat[index] = True
        keep.view(-1, d).scatter_(1, top.indices.view(-1, rows), flat.view(-1, rows))
    elif rule == "spot":
        assert count <= layers * heads, f"{count} of {layers * heads} cells"
        chosen = s.mean((0, 1)).topk(rows).indices
        flat = s[:, :, chosen].reshape(layers * heads, rows)
        part = torch.zeros(layers * heads, rows, dtype=torch.bool)
        part.scatter_(0, flat.topk(count, dim=0).indices, True)
        keep[:, :, chosen] = part.view(layers, heads, rows)
    else:
        assert rule == "peak" and count <= heads, f"{rule}{count}"
        top = s.topk(count, dim=1)
        chosen = top.values.mean(1).topk(rows, dim=1).indices
        for i in range(layers):
            c = chosen[i]
            keep[i, top.indices[i][:, c], c[None].expand(count, -1)] = True
    out = torch.zeros(layers, heads, n, dtype=torch.bool)
    out[:, :, at] = keep
    return out


def head_mask(spec: str, scores, protected, seed: int = 0):
    """[layers, heads, rows] bool: the rows that every key-value head
    of every layer keeps. ``scores`` is the [layers, heads, rows]
    score; its mean over the heads ranks the document rows of a layer
    as in ``band_mask``. A part without a rule keeps its rows in every
    head. A rule keeps the document rows of its part in n heads only:

      topn   the n heads of the layer with the largest mean score
             over the document rows
      lown   the n heads with the smallest mean score
      rndn   n heads drawn for the layer from ``seed``
      ownn   for each row, the n heads that score that row highest
      dealn  for the row of rank r in the layer, heads r*n to r*n+n-1
             (modulo the head count): no score chooses the heads

    A cell rule keeps the same number of cells, R document rows
    times n heads in every layer of the part, and does not first
    choose the rows by the mean over the heads:

      eachn  every head keeps the R*n/heads rows that it scores
             highest, so the heads hold equal counts
      celln  every layer keeps its R*n highest cells
      gridn  the part keeps its R*n*layers highest cells, so the
             layers hold different counts
      capn   as gridn, but no head keeps more than R cells, so no
             head is longer than in ownn
      spotn  the R rows with the largest mean score over the part;
             each is kept in its n highest cells of all layers and
             heads of the part (n up to layers*heads)
      peakn  as ownn, but a layer ranks its rows by the mean score
             of their n highest heads

    The template rows stay in every head."""
    layers, heads, n = scores.shape
    per = scores.mean(1)
    document = torch.ones(n, dtype=torch.bool)
    document[torch.tensor(protected)] = False
    keep = torch.zeros(layers, heads, n, dtype=torch.bool)
    keep[:, :, ~document] = True
    draw = torch.Generator().manual_seed(seed)
    for a, b, rows, rule, count in head_spec(spec, layers):
        chosen_rows = torch.zeros(b - a, n, dtype=torch.bool)
        if rows is None or rows >= n:
            chosen_rows[:] = True
        else:
            index = scored_index(per[a:b, None].float(), protected, rows)
            chosen_rows.scatter_(1, index[:, 0], True)
        if rule is None:
            keep[a:b] |= chosen_rows[:, None]
            continue
        if rule in CELL_RULES:
            want = int(document.sum())
            if rows is not None and rows < n:
                want = rows - len(protected)
            keep[a:b] |= cell_mask(scores[a:b], document, want, rule, count)
            continue
        assert 0 < count <= heads, f"{spec}: {count} of {heads} heads"
        for i in range(a, b):
            at = (chosen_rows[i - a] & document).nonzero()[:, 0]
            if rule == "rnd":
                pick = torch.randperm(heads, generator=draw)[:count]
                pick = pick[:, None].expand(-1, len(at))
            elif rule in ("top", "low"):
                mean = scores[i][:, document].float().mean(1)
                order = torch.argsort(mean, descending=rule == "top", stable=True)
                pick = order[:count, None].expand(-1, len(at))
            elif rule == "own":
                pick = scores[i][:, at].float().topk(count, dim=0).indices
            else:
                order = torch.argsort(per[i][at].float(), descending=True, stable=True)
                at = at[order]
                rank = torch.arange(len(at))[None] * count
                pick = (rank + torch.arange(count)[:, None]) % heads
            keep[i, pick, at[None].expand(count, -1)] = True
    return keep


def recent_index(n: int, protected, budget: int, layers: int, heads: int):
    """The template rows and the last document rows, the same for
    every layer and head."""
    keep = set(protected)
    assert len(keep) < budget <= n, (len(keep), budget, n)
    document = [i for i in range(n) if i not in keep]
    rows = sorted(keep | set(document[len(document) - (budget - len(keep)) :]))
    return torch.tensor(rows).expand(layers, heads, -1).clone()


def _sync(model):
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def build(model, tok, record: str):
    """Every arm's rows for one record, from the record text and the
    reader alone."""
    block, protected, _, _ = template_rows(tok, record)
    request, document = recon_ids(tok, record, block, protected)
    t0 = _sync(model)
    source = K.full_prefix(model, block)
    before = [(k.clone(), v.clone()) for k, v in source.layers]
    t1 = _sync(model)
    scores = recon_scores(model, source, request + document)
    t2 = _sync(model)
    unchanged = all(
        torch.equal(k, k0) and torch.equal(v, v0)
        for (k, v), (k0, v0) in zip(source.layers, before)
    )
    layers, heads, n = scores.shape
    index = {}
    for arm, (kind, budget) in ARMS.items():
        if kind == "scored":
            index[arm] = scored_index(scores, protected, budget)
        else:
            index[arm] = recent_index(n, protected, budget, layers, heads)
    t3 = time.perf_counter()
    return {
        "block": block,
        "protected": protected,
        "source": source,
        "scores": scores,
        "index": index,
        "source_unchanged": unchanged,
        "request": {
            "text": REQUEST,
            "request_tokens": len(request),
            "reply_tokens": len(document),
            "ids_sha256": hashlib.sha256(
                json.dumps(request + document).encode()
            ).hexdigest(),
        },
        "seconds": {"prefill": t1 - t0, "score": t2 - t1, "select": t3 - t2},
    }


def check_rows(built, arm):
    """The invariants of one arm's rows; raises on a failure."""
    index, n = built["index"][arm], built["source"].rows
    budget = ARMS[arm][1]
    assert tuple(index.shape[2:]) == (budget,), index.shape
    assert bool((index[..., 1:] > index[..., :-1]).all()), "rows repeat"
    assert int(index.min()) >= 0 and int(index.max()) < n
    p = torch.tensor(built["protected"])
    kept = (index[..., None] == p).any(-2)
    assert bool(kept.all()), "a template row is missing"


def _questions(version, other):
    others = {p["probe_id"]: p for p in other["probes"]}
    return [
        {
            "probe": p["probe_id"],
            "question": p["question"],
            "kind": p["kind"],
            "gold": p["gold"],
            "distractors": p["distractors"],
            "other_gold": others[p["probe_id"]]["gold"],
        }
        for p in version["probes"]
    ]


@torch.no_grad()
def export_record(model, tok, eos, ident, root, name, record, questions, logits):
    """Build and save every arm of one record, then answer its
    questions from the in-memory rows. Returns the live rows."""
    built = build(model, tok, record)
    if not built["source_unchanged"]:
        raise RuntimeError(f"{name}: the scoring pass changed the source cache")
    rows = []
    for arm in ARMS:
        check_rows(built, arm)
        prefix = K.select_heads(built["source"], built["index"][arm])
        d = root / arm / name
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        payload = R.write_prefix(d, prefix)
        seconds = dict(built["seconds"], write=time.perf_counter() - t0)
        meta = {
            "identity": ident,
            "arm": arm,
            "budget": ARMS[arm][1],
            "positions": None,
            "row_layout": "index[layer, head, row] is the source position",
            "start": prefix.start,
            "rows": prefix.rows,
            "protected_rows": built["protected"],
            "source_sha256": hashlib.sha256(record.encode()).hexdigest(),
            "source_tokens": len(built["block"]),
            "request": built["request"],
            "sink_sha256": R.sink_digest(prefix.layers),
            "payload_sha256": payload,
            "payload_bytes": (d / "payload.safetensors").stat().st_size,
            "seconds": seconds,
            "questions": [dict(q) for q in questions],
        }
        saved = {}
        for j, q in enumerate(meta["questions"]):
            ids = R._question_ids(tok, q["question"])
            reply = K.greedy(model, prefix, ids, MAX_NEW, eos)
            answer = tok.decode(reply, skip_special_tokens=True)
            q["reference_reply_ids"] = reply
            if logits:
                saved[f"logits.{j}"] = R.reference_logits(model, prefix, ids, reply)
                saved[f"logits.{j}"] = saved[f"logits.{j}"].contiguous().cpu()
            rows.append(
                {
                    "artifact": f"{arm}/{name}",
                    "probe": q["probe"],
                    "kind": q["kind"],
                    "reply_ids": reply,
                    "answer": answer,
                    "correct": S.score(answer, q),
                    "margin": R.log_odds(
                        model, tok, prefix, ids, q["gold"], q["other_gold"]
                    ),
                    "has_logits": bool(logits),
                }
            )
        if logits:
            save_file(saved, str(d / "logits.safetensors"))
            meta["logits_sha256"] = R._digest(d / "logits.safetensors")
        (d / "manifest.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    return rows, built


def _families(manifest, split, names):
    fams = manifest["splits"][split]
    if names:
        keep = names.split(",")
        fams = [f for f in fams if f["family_id"] in set(keep)]
        assert [f["family_id"] for f in fams] == keep, "families not in split order"
    return fams


@torch.no_grad()
def cmd_export(args):
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    ident = R.identity(model, tok, args.revision)
    fams = _families(manifest, args.split, args.families)
    with_logits = set(args.logits_families.split(",")) if args.logits_families else ()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    rows, seconds, t0 = [], {}, time.perf_counter()
    for fam in fams:
        for vi, version in enumerate(fam["versions"]):
            got, built = export_record(
                model,
                tok,
                eos,
                ident,
                root,
                f"{fam['family_id']}_v{vi}",
                version["record"],
                _questions(version, fam["versions"][1 - vi]),
                fam["family_id"] in with_logits,
            )
            rows += got
            for k, v in built["seconds"].items():
                seconds[k] = seconds.get(k, 0.0) + v
    scored = R._scored(rows, {})
    index = {
        "process_id": os.getpid(),
        "expected": [[r["artifact"], r["probe"]] for r in rows],
        "identity": ident,
        "manifest_digest": manifest["digest"],
        "split": args.split,
        "families": [f["family_id"] for f in fams],
        "arms": {a: {"kind": k, "budget": b} for a, (k, b) in ARMS.items()},
        "answers": len(rows),
        "correct": scored["correct"],
        "pairs_correct": scored["pairs_correct"],
        "pairs": scored["pairs"],
        "records": len(fams) * 2,
        "build_seconds": seconds,
        "seconds": time.perf_counter() - t0,
    }
    (root / "index.json").write_text(json.dumps(index, indent=1))
    (root / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "answers from", len(fams) * 2, "records,", len(ARMS), "arms")


class Stored(D.Reader):
    """A reader whose source rows come from saved files. The record
    text only names the file; no source token reaches the reader."""

    def __init__(self, model, tok, eos, ident, root: Path, device):
        super().__init__(model, tok, eos, None)
        self.ident, self.device, self.where = ident, device, {}
        self.expected = 0
        for name, d in R.artifact_dirs(root):
            meta = json.loads((d / "manifest.json").read_text())
            self.where[meta["source_sha256"]] = (name, d, meta)

    def source(self, record):
        name, d, meta = self.where[hashlib.sha256(record.encode()).hexdigest()]
        if meta["identity"] != self.ident:
            raise RuntimeError(f"{name}: reader identity mismatch")
        if R._digest(d / "payload.safetensors") != meta["payload_sha256"]:
            raise RuntimeError(f"{name}: payload digest mismatch")
        prefix = R.read_prefix(d, meta, self.ident["layers"], self.device)
        return prefix, meta["source_tokens"]

    def answer(self, prefix, ids):
        reply = K.greedy(self.model, prefix, ids, MAX_NEW, self.eos)
        self.expected += R.greedy_tokens(ids, reply)
        return self.tok.decode(reply, skip_special_tokens=True)

    def margin(self, prefix, ids, div):
        self.expected += len(ids) + len(div[0])
        return super().margin(prefix, ids, div)


@torch.no_grad()
def cmd_intervene(args):
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    ident = R.identity(model, tok, args.revision)
    fams = _families(manifest, args.split, args.families)
    same = D.same_questions(fams)
    out = {"families": [f["family_id"] for f in fams], "sources": SOURCES, "arms": {}}
    build, K.full_prefix = K.full_prefix, R._no_source
    try:
        for arm in filter(None, args.arms.split(",")) if args.arms else ARMS:
            reader = Stored(
                model, tok, eos, ident, Path(args.artifacts) / arm, args.device
            )
            with R.TokenCount(model) as count:
                rows = D.run_arm(reader, fams, SOURCES)
            out["arms"][arm] = {
                "summary": D.summarize(rows, SOURCES),
                "pair_odds": D.pair_odds(rows, same),
                "reader_tokens": count.tokens,
                "source_tokens_processed": count.tokens - reader.expected,
                "rows": rows,
            }
            s = out["arms"][arm]["summary"]
            print(arm, {k: s[k].get("pairs_correct") for k in ("correct", "swapped")})
    finally:
        K.full_prefix = build
    Path(args.out).write_text(json.dumps(out, indent=1))


def cmd_table(args):
    rows = []
    path = Path(args.consumer) / "answers.jsonl"
    for r in map(json.loads, path.read_text().splitlines()):
        arm, name = r["artifact"].split("/")
        family, version = name.rsplit("_v", 1)
        rows.append(
            {
                "family": family,
                "version": int(version),
                "probe": r["probe"],
                "kind": r["kind"],
                "condition": arm,
                "answer": r["answer"],
                "reply_ids": r["reply_ids"],
                "correct": r["correct"],
            }
        )
    summary = {}
    for arm in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == arm]
        check_pairs(rs, {r["probe"] for r in rs})
        pairs = {}
        for r in rs:
            pairs.setdefault((r["kind"], r["probe"]), []).append(r["correct"])
        summary[arm] = {
            "answers": len(rs),
            "correct": sum(r["correct"] for r in rs),
            "pairs": len(pairs),
            "pairs_correct": sum(all(v) for v in pairs.values()),
        }
        for kind in sorted({k for k, _ in pairs}):
            vs = [v for (k, _), v in pairs.items() if k == kind]
            summary[arm][f"pairs_correct_{kind}"] = sum(all(v) for v in vs)
            summary[arm][f"pairs_{kind}"] = len(vs)
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary))


def entry_rows(record, spans, lo):
    """Rows of every line of the record: [(first row, last row + 1)]."""
    out, at = [], lo
    for line in record.split("\n"):
        a, b = at, at + len(line)
        rows = [i for i, (x, y) in enumerate(spans) if x < b and y > a]
        out.append((min(rows), max(rows) + 1))
        at = b + 1
    return out


def gold_rows(record, spans, lo, gold):
    """Rows of every place the gold answer is written in the record."""
    rows, at = set(), record.find(gold)
    while at >= 0:
        a, b = lo + at, lo + at + len(gold)
        rows |= {i for i, (x, y) in enumerate(spans) if x < b and y > a}
        at = record.find(gold, at + 1)
    return sorted(rows)


def cmd_audit(args):
    """Descriptive only: which document rows the saved arms keep."""
    from transformers import AutoTokenizer

    manifest = json.loads(Path(args.manifest).read_text())
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    records = {
        hashlib.sha256(v["record"].encode()).hexdigest(): (f["family_id"], vi, v)
        for f in manifest["splits"][args.split]
        for vi, v in enumerate(f["versions"])
    }
    out = {}
    for name, d in R.artifact_dirs(Path(args.artifacts)):
        meta = json.loads((d / "manifest.json").read_text())
        _, _, version = records[meta["source_sha256"]]
        record = version["record"]
        block, protected, spans, lo = template_rows(tok, record)
        assert protected == meta["protected_rows"], name
        with safe_open(str(d / "payload.safetensors"), "pt") as f:
            index = f.get_tensor("index").long()
        layers, heads, budget = index.shape
        kept = torch.zeros(layers, heads, len(block), dtype=torch.bool)
        kept.scatter_(2, index, True)
        a = out.setdefault(
            meta["arm"],
            {
                "records": 0,
                "document_rows_kept_by_any_head": [],
                "entry_rows_kept": [],
                "gold": {"lookup": [], "binding": []},
            },
        )
        a["records"] += 1
        document = [i for i in range(len(block)) if i not in set(protected)]
        union = kept.any(1)[:, document].float().mean(1)
        a["document_rows_kept_by_any_head"].append(float(union.mean()))
        entries = entry_rows(record, spans, lo)
        a["entry_rows_kept"].append(
            [float(kept[:, :, x:y].float().sum(-1).mean()) for x, y in entries]
        )
        for p in version["probes"]:
            rows = gold_rows(record, spans, lo, p["gold"])
            if not rows:
                continue
            g = kept[:, :, rows]
            a["gold"][p["kind"]].append(
                {
                    "sets_with_every_gold_row": float(g.all(-1).float().mean()),
                    "sets_with_a_gold_row": float(g.any(-1).float().mean()),
                    "layers_where_some_head_has_every_gold_row": float(
                        g.all(-1).any(-1).float().mean()
                    ),
                }
            )
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    report = {}
    for arm, a in out.items():
        lines = list(zip(*a["entry_rows_kept"]))
        report[arm] = {
            "records": a["records"],
            "document_rows_kept_by_any_head": mean(a["document_rows_kept_by_any_head"]),
            "mean_rows_kept_per_line": [mean(x) for x in lines],
            "gold": {
                kind: {
                    k: mean([g[k] for g in gs])
                    for k in (
                        "sets_with_every_gold_row",
                        "sets_with_a_gold_row",
                        "layers_where_some_head_has_every_gold_row",
                    )
                }
                | {"questions": len(gs)}
                for kind, gs in a["gold"].items()
            },
        }
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


@torch.no_grad()
def reader_attention(model, source: K.Prefix, ids):
    """The reader's own attention weights of the scoring pass, as the
    same scores: [layers, kv heads, source rows]. Uses the plain
    attention code path, so it is a check and not the scorer."""
    was = model.config._attn_implementation
    model.config._attn_implementation = "eager"
    try:
        cache, n, t = K.to_cache(source), source.rows, len(ids)
        out = model(
            input_ids=torch.tensor([ids], device=model.device),
            past_key_values=cache,
            position_ids=torch.arange(n, n + t, device=model.device)[None],
            cache_position=torch.arange(n, n + t, device=model.device),
            use_cache=True,
            output_attentions=True,
        )
    finally:
        model.config._attn_implementation = was
    heads = model.config.num_key_value_heads
    scores = []
    for a in out.attentions:
        assert a.shape[-1] == n + t and a.shape[-2] == t, a.shape
        a = a[0, :, :, :n].float().reshape(heads, -1, t, n)
        scores.append(a.amax(dim=(1, 2)))
    return torch.stack(scores).cpu()


@torch.no_grad()
def cmd_preflight(args):
    """Checks that must hold before any development record is scored."""
    import tempfile

    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    if args.float32:
        model.float()
    ident = R.identity(model, tok, args.revision)
    fams = _families(manifest, args.split, args.families)
    report = {"families": [f["family_id"] for f in fams], "records": []}
    worst = 0.0
    for fam in fams:
        for vi, version in enumerate(fam["versions"]):
            record = version["record"]
            block, protected, _, _ = template_rows(tok, record)
            request, document = recon_ids(tok, record, block, protected)
            probe = R._question_ids(tok, version["probes"][0]["question"])
            first = K.full_prefix(model, block)
            before, _ = K.forward(model, first, probe)
            built = build(model, tok, record)
            after, _ = K.forward(model, built["source"], probe)
            own = reader_attention(model, built["source"], request + document)
            last, _ = K.forward(model, K.full_prefix(model, block), probe)
            gap = float((own - built["scores"]).abs().max())
            worst = max(worst, gap)
            top = {}
            for arm in ("scored64", "scored128"):
                check_rows(built, arm)
                b = ARMS[arm][1]
                mine = built["index"][arm]
                theirs = scored_index(own, protected, b)
                top[arm] = {
                    "sets_identical": float((mine == theirs).all(-1).float().mean()),
                    "rows_shared": float(
                        (mine[..., None] == theirs[..., None, :]).any(-1).float().mean()
                    ),
                }
            small, large = built["index"]["scored64"], built["index"]["scored128"]
            nested = bool((small[..., None] == large[..., None, :]).any(-1).all())
            rec = {
                "record": f"{fam['family_id']}_v{vi}",
                "source_tokens": len(block),
                "protected_rows": protected,
                "request_tokens": len(request),
                "reply_tokens": len(document),
                "scores_finite": bool(torch.isfinite(built["scores"]).all()),
                "score_max_abs_gap_to_reader_attention": gap,
                "row_sets_equal_to_reader_attention": top,
                "small_budget_inside_large": nested,
                "source_unchanged": built["source_unchanged"],
                "logits_unchanged_by_scoring": bool(torch.equal(before, after)),
                "logits_unchanged_by_attention_check": bool(torch.equal(before, last)),
                "arms": {},
            }
            with tempfile.TemporaryDirectory() as tmp:
                for arm in ARMS:
                    check_rows(built, arm)
                    index = built["index"][arm]
                    prefix = K.select_heads(built["source"], index)
                    exact = True
                    for li, (k, v) in enumerate(built["source"].layers):
                        for h in range(index.shape[1]):
                            rows = index[li, h].to(k.device)
                            exact &= torch.equal(
                                prefix.layers[li][0][0, h], k[0, h, rows]
                            )
                            exact &= torch.equal(
                                prefix.layers[li][1][0, h], v[0, h, rows]
                            )
                    d = Path(tmp) / arm
                    d.mkdir()
                    R.write_prefix(d, prefix)
                    meta = {
                        "positions": None,
                        "start": prefix.start,
                        "rows": prefix.rows,
                    }
                    back = R.read_prefix(d, meta, ident["layers"], args.device)
                    same = bool(torch.equal(back.index, index)) and all(
                        torch.equal(a, c) and torch.equal(b_, e)
                        for (a, b_), (c, e) in zip(back.layers, prefix.layers)
                    )
                    live, _ = K.forward(model, prefix, probe)
                    again, _ = K.forward(model, back, probe)
                    rec["arms"][arm] = {
                        "rows": prefix.rows,
                        "start": prefix.start,
                        "rows_are_exact_source_rows": bool(exact),
                        "file_round_trip_exact": same,
                        "logits_same_after_round_trip": bool(torch.equal(live, again)),
                        "payload_bytes": (d / "payload.safetensors").stat().st_size,
                        "sink_same_as_source": R.sink_digest(prefix.layers)
                        == R.sink_digest(built["source"].layers),
                    }
            rec["seconds"] = built["seconds"]
            report["records"].append(rec)
    # The score is a float32 softmax over the reader's queries and keys.
    # A float32 reader must reproduce it; a bfloat16 reader rounds its
    # own attention, so that gap is recorded and does not gate.
    ok = worst <= args.tolerance or not args.float32
    for rec in report["records"]:
        ok &= rec["scores_finite"] and rec["small_budget_inside_large"]
        ok &= rec["source_unchanged"] and rec["logits_unchanged_by_scoring"]
        ok &= rec["logits_unchanged_by_attention_check"]
        for a in rec["arms"].values():
            ok &= a["rows_are_exact_source_rows"] and a["file_round_trip_exact"]
            ok &= a["logits_same_after_round_trip"] and a["sink_same_as_source"]
            ok &= a["start"] == rec["source_tokens"]
    report["reader_dtype"] = str(next(model.parameters()).dtype)
    report["score_gap_gates"] = bool(args.float32)
    report["score_tolerance"] = args.tolerance
    report["score_max_abs_gap_to_reader_attention"] = worst
    report["pass"] = bool(ok)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("preflight", "PASS" if ok else "FAIL", "worst score gap", worst)
    raise SystemExit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)

    def reader(p):
        p.add_argument("--manifest", required=True)
        p.add_argument("--model", default="Qwen/Qwen3-1.7B")
        p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
        p.add_argument("--device", default="cuda")
        p.add_argument("--split", default="dev")
        p.add_argument("--families", default="", help="comma list; default all")

    p = sub.add_parser("preflight")
    reader(p)
    p.add_argument("--float32", action="store_true", help="run the reader in float32")
    p.add_argument("--tolerance", type=float, default=1e-4)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("export")
    reader(p)
    p.add_argument(
        "--logits-families", default="", help="families that save reference logits"
    )
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("intervene")
    reader(p)
    p.add_argument("--artifacts", required=True)
    p.add_argument("--arms", default="", help="comma list; empty: the built arms")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_intervene)

    p = sub.add_parser("table")
    p.add_argument("--consumer", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_table)

    p = sub.add_parser("audit")
    p.add_argument("--manifest", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    p.add_argument("--split", default="dev")
    p.add_argument("--artifacts", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_audit)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
