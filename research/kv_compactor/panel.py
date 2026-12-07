# SPDX-License-Identifier: MIT
"""A head store of a LongHealth record, read on the cartridge panel.

The panel of ``cas_eval_table15`` gives a frozen reader the Table 15
system prompt and a user turn that holds the record, then the
question and its five options. The reader thinks and answers with the
option text in answer tags. The store here holds the rows of that
same prompt up to the end of the record, so the question continues it
at its own positions, as in the panel's full-record mode. The template
rows (the system turn and the user header) stay in every head. The
repeat pass of ``recon`` scores the record rows, a cell rule of
``recon`` keeps the best of them, and ``headstore`` stores them.

  layers  which layer cut to use: the option whose answer text the
          reader finds most likely, with thinking off, through a mask
          on the whole record, on patients that the test does not read
  cut     a store of each test patient at the bytes of its cartridge
  answer  the panel answers through a store, a cartridge, the whole
          record, or with no record

``cut --scorer`` picks how the record rows are scored before the
cell rule keeps the best of them: ``repeat`` is the repeat pass of
``recon`` (KVzip); ``plus`` weights that attention by the norm of each
value row's output and the norm of the query's input (KVzip+);
``gate`` is a Fast KVzip gate on the hidden states of the one prefill;
``zap`` is a KVzap head on the same hidden states. ``--window`` gives
the last rows of the record the highest score. ``--coder`` names the
store's coder (``k8v4r``: keys at 8 bits, values at 4 bits with a
range per row; ``bf16``: the reader's own 16 bits).

A cartridge holds its frozen sink and its trained rows at positions 0
to S-1, and the prompt without the record follows at position S, as
the vLLM connector serves it. ``cut --cart-coder`` also stores each
cartridge with the store's coder (the sink stays at 16 bits, as the
template rows of a store do) and sets the store's bytes to that file.

The ``answer`` sampler runs a batch of questions after one prefix. Its
attention mask closes the rows that a store does not hold in a head,
the padding of shorter prompts, and later tokens.
"""

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from . import gate as G
from . import headstore as H
from . import kvpath as K
from . import recon as C
from .train import load_reader

HERE = Path(__file__).resolve().parents[1] / "cartridges_cas" / "scripts"
sys.path.insert(0, str(HERE))
import cas_eval_table15 as ev  # noqa: E402

CODER = "k8v4r"


def patients(path, ids, max_q=20):
    data = json.loads(Path(path).read_text())
    out = []
    for pid in ids:
        row = data[pid]
        qs = [
            SimpleNamespace(question_id=f"{pid}_{q['No']}", **q)
            for q in row["questions"][:max_q]
        ]
        record = "\n\n".join(row["texts"].values())
        out.append(SimpleNamespace(patient_id=pid, record=record, questions=qs))
    return out


def think_kwargs(tok, think):
    """The chat-template arguments that set thinking for this reader.

    Qwen3 takes ``enable_thinking``. Seed-OSS takes ``thinking_budget``,
    and its thinking-off form (budget 0) inserts a second system turn
    ahead of the user turn, which would move the record and break the
    shared prefix that the cut and the panel rely on; so a Seed-OSS
    reader always gets the unlimited budget (-1) and the assistant turn
    opens bare, whatever ``think`` says. gpt-oss has no thinking switch:
    it takes ``reasoning_effort`` (medium here) and its harmony template
    writes the current date into the system turn through
    ``strftime_now``, which would change the template rows from one day
    to the next; the date is pinned to 2026-12-07 by rendering a copy of
    the template with the call replaced by that literal, so the cut and
    every panel read share one prefix. Other readers get no argument."""
    name = (getattr(tok, "name_or_path", "") or "").lower()
    if "seed-oss" in name:
        return {"thinking_budget": -1}
    if "qwen3" in name:
        return {"enable_thinking": think}
    if "gpt-oss" in name:
        out = {"reasoning_effort": "medium"}
        template = getattr(tok, "chat_template", None)
        if template and "strftime_now(" in template:
            out["chat_template"] = re.sub(
                r'strftime_now\("[^"]*"\)', f'"{PINNED_DATE}"', template
            )
        return out
    return {}


PINNED_DATE = "2026-12-07"


def render(tok, record, body, think):
    return tok.apply_chat_template(
        [
            {"role": "system", "content": ev.SYSTEM_PROMPT},
            {"role": "user", "content": f"{record}\n\n{body}"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        **think_kwargs(tok, think),
    )


def layout(tok, record, bodies, think=True):
    """The source tokens, its template rows, and the tokens of every
    prompt that follow the source. The source is the longest run of
    tokens that every prompt shares and that ends inside the record:
    the tokenizer can join the last characters of the record with the
    text after it, and those tokens then belong to each prompt."""
    first = render(tok, record, bodies[0], think)
    assert first.count(record) == 1, "record not rendered exactly once"
    lo = first.index(record)
    hi = lo + len(record)
    enc = tok(first, add_special_tokens=False, return_offsets_mapping=True)
    full, spans = list(enc["input_ids"]), [tuple(x) for x in enc["offset_mapping"]]
    n = sum(1 for a, b in spans if b <= hi)
    prompts = []
    for body in bodies:
        ids = tok(render(tok, record, body, think), add_special_tokens=False)
        ids = list(ids["input_ids"])
        same = next((k for k, (a, b) in enumerate(zip(ids, full)) if a != b), len(ids))
        n = min(n, same)
        prompts.append(ids)
    assert hi - spans[n - 1][1] < 8, "the source ends far from the record end"
    block = full[:n]
    protected = [i for i in range(n) if not (spans[i][0] < hi and spans[i][1] > lo)]
    assert protected and protected[0] == 0, "first row is not a template row"
    return block, protected, [ids[n:] for ids in prompts]


def repeat_ids(tok, record, block, protected):
    """The request to repeat the record, then the record as the reply.

    The request is the chat's own continuation after the source block:
    the rest of the user turn with the request text, then the opening
    of the assistant turn with thinking off, rendered by the reader's
    chat template so that any reader's tokens are right."""
    ids = tok(render(tok, record, C.REQUEST, False), add_special_tokens=False)
    ids = list(ids["input_ids"])
    n = len(block)
    assert ids[:n] == list(block), "the request does not continue the block"
    keep = set(protected)
    return ids[n:] + [t for i, t in enumerate(block) if i not in keep]


def unique(q):
    options = [q.answer_a, q.answer_b, q.answer_c, q.answer_d, q.answer_e]
    return sum(ev._norm(o) == ev._norm(q.correct) for o in options) == 1


def cart_tokens(path):
    """Rows that a cartridge file serves: the frozen sink and the trained rows."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    fk = ck.get("frozen_keys") or []
    sink = torch.as_tensor(getattr(fk[0], "data", fk[0])).shape[2] if fk else 0
    tk = ck["trainable_keys"][0]
    return sink + torch.as_tensor(getattr(tk, "data", tk)).shape[2]


def cart_source(path):
    """A cartridge as a prefix: the frozen sink, then the trained rows,
    at positions 0 to S-1, with the prompt at S. Returns the prefix and
    the sink rows."""
    ck = torch.load(path, map_location="cpu", weights_only=False)

    def t(x):
        return torch.as_tensor(getattr(x, "data", x)).to(torch.bfloat16)

    fk, fv = ck.get("frozen_keys") or [], ck.get("frozen_values") or []
    layers = []
    for i, (k, v) in enumerate(zip(ck["trainable_keys"], ck["trainable_values"])):
        if fk:
            k, v = torch.cat([t(fk[i]), t(k)], 2), torch.cat([t(fv[i]), t(v)], 2)
        layers.append((t(k), t(v)))
    sink = t(fk[0]).shape[2] if fk else 0
    n = layers[0][0].shape[2]
    return K.Prefix(layers, torch.arange(n), n), list(range(sink))


def cart_coded(path, coder):
    """The tensors of a cartridge stored by ``coder``: every trained
    row in every head, the sink at 16 bits."""
    source, sink = cart_source(path)
    assert sink, "a coded cartridge keeps its sink at 16 bits"
    keep = torch.ones(len(source.layers), source.rows, dtype=torch.bool)
    return H.cut(source, keep, sink, coder)


def to_device(prefix, device):
    layers = [(k.to(device), v.to(device)) for k, v in prefix.layers]
    return K.Prefix(layers, prefix.positions, prefix.start, band=prefix.band)


def kv_bytes(model, rows):
    """Bytes of ``rows`` rows of the reader's cache at 16 bits. A layer
    with a sliding window of w rows holds at most w - 1 of them for the
    tokens that follow: a longer prefix is not readable there, so it is
    not counted."""
    c = model.config
    dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
    per_row = c.num_key_value_heads * dim * 2 * 2
    held = sum(min(rows, w - 1) if w else rows for w in K.layer_windows(model))
    return held * per_row


def fixed_bytes(t, windowed):
    """Bytes of a store's tensors that no budget can move on a reader
    with sliding windows: the template rows of every layer and every
    tensor of the windowed layers (their window rows, scales and
    positions)."""
    tails = tuple(f".{i}" for i in windowed)
    return sum(
        v.numel() * v.element_size()
        for k, v in t.items()
        if k.startswith("fixed.")
        or (tails and k.endswith(tails) and k.split(".")[0] in ("key", "value", "cell"))
    )


def window_rows(model, n):
    """Per layer, the [n] bool of the last w - 1 source rows that a
    sliding layer of window w can still read after the source, or None
    for a full-attention layer. These rows are the whole store of such
    a layer: every other row is unreadable there, whatever its score."""
    out = []
    for w in K.layer_windows(model):
        if w is None:
            out.append(None)
        else:
            keep = torch.zeros(n, dtype=torch.bool)
            keep[max(0, n - (w - 1)) :] = True
            out.append(keep)
    return out


def cond(layers, cells, heads):
    """The grid rule that keeps ``cells`` cells in layers 0 to ``layers``.
    The rule spreads the total over the layers by their score mass, so
    on a reader with sliding windows, whose windowed layers carry the
    floor score, the full-attention layers take the whole total by
    themselves; the count must not be divided by their number again."""
    rows = cells // (heads * layers)
    return f"0-{layers}:{rows}@grid{heads}"


PREFILL_CHUNK = 512


@torch.no_grad()
def prefill(model, ids):
    """``K.full_prefix`` without the output layer, whose logits for a
    long record do not fit next to an 8B reader on a 24 GB card. Under
    eager attention (gpt-oss) the record goes in chunks of
    ``PREFILL_CHUNK`` rows: eager attention holds the whole
    [heads, queries, keys] logit block in 32-bit floats, 40 GB for a
    12,800-row record on 64 heads, and 1.7 GB per chunk of 512."""
    from transformers import DynamicCache

    cache = DynamicCache()
    n = len(ids)
    eager = getattr(model.config, "_attn_implementation", None) == "eager"
    step = PREFILL_CHUNK if eager else n
    dev = model.device
    for at in range(0, n, step):
        part = ids[at : at + step]
        model.model(
            input_ids=torch.tensor([part], device=dev),
            past_key_values=cache,
            position_ids=torch.arange(at, at + len(part), device=dev)[None],
            cache_position=torch.arange(at, at + len(part), device=dev),
            use_cache=True,
        )
    layers = [K._layer(cache, i) for i in range(model.config.num_hidden_layers)]
    return K.Prefix(layers, torch.arange(n), n)


def chat_ids(tok, user, think):
    ids = tok.apply_chat_template(
        [
            {"role": "system", "content": ev.SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        tokenize=True,
        add_generation_prompt=True,
        **think_kwargs(tok, think),
    )
    if not isinstance(ids, list):
        ids = list(ids["input_ids"])
    return [int(t) for t in ids]


def zap_load(path, device):
    """{layer: {name: tensor}} of a KVzap head file. The tensors of
    layer ``i`` are under ``layers.{i}.{name}`` (or ``{i}.{name}``):
    ``weight`` and ``bias`` of a linear head, or ``0.weight``,
    ``0.bias``, ``2.weight`` and ``2.bias`` of a two-layer head."""
    layers = {}
    for key, v in load_file(str(path)).items():
        parts = key.split(".")
        if parts[0] == "layers":
            parts = parts[1:]
        layers.setdefault(int(parts[0]), {})[".".join(parts[1:])] = v.float().to(device)
    return layers


def zap_score(p, h):
    """[heads, n] scores of one layer from its attention input h [n, hidden]."""
    x = h.float()
    if "weight" in p:
        y = F.linear(x, p["weight"], p["bias"])
    else:
        y = F.gelu(F.linear(x, p["0.weight"], p["0.bias"]))
        y = F.linear(y, p["2.weight"], p["2.bias"])
    return y.T


@contextmanager
def hidden_scoring(model, fn):
    """Call ``fn(i, h)`` on the input ``h`` [n, hidden] of attention
    layer ``i`` in the forward passes inside the block. Yields the
    dict {layer: result} that the passes fill."""
    out = {}

    def capture(i):
        def hook(module, args, kwargs):
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            assert h.shape[0] == 1, h.shape
            out[i] = fn(i, h[0])

        return hook

    hooks = [
        layer.self_attn.register_forward_pre_hook(capture(i), with_kwargs=True)
        for i, layer in enumerate(model.model.layers)
    ]
    try:
        yield out
    finally:
        for h in hooks:
            h.remove()


def plus_attention(q, keys, n, scaling, hinv, wov, sinks=None, window=None):
    """``recon.attention_scores`` with each weight multiplied by the
    norm of the source row's value output and divided by the norm of
    the query's input, the KVzip+ factor |W_O v_i| / |h_j|. ``sinks``
    and ``window`` as there."""
    heads, total, d = keys.shape
    t = q.shape[1]
    assert total >= n + t and q.shape[0] % heads == 0
    q = q.reshape(heads, -1, t, d).float()
    logits = torch.einsum("hgtd,hkd->hgtk", q, keys.float()) * scaling
    visible = C.visible_rows(total, t, window, q.device)
    logits = logits.masked_fill(~visible, float("-inf"))
    p = C.softmax_rows(logits, sinks)[..., :n]
    p = p * hinv[None, None, :, None]
    p = p * wov[:, :, None, :]
    return p.amax(dim=(1, 2))


@torch.no_grad()
def plus_scores(model, source, ids, chunk):
    """[layers, kv heads, source rows] KVzip+ scores: the repeat pass
    run ``chunk`` tokens at a time, as ``recon.recon_scores_chunked``,
    with the value-weighted attention of ``plus_attention``."""
    n, dev = source.rows, model.device
    wov = []
    for i, layer in enumerate(model.model.layers):
        a = layer.self_attn
        v = source.layers[i][1][0].float()
        hidden = a.o_proj.weight.shape[0]
        nh = a.o_proj.weight.shape[1] // a.head_dim
        groups = nh // v.shape[0]
        wo = a.o_proj.weight.float().T.reshape(nh, a.head_dim, hidden)
        w = torch.stack([(v[j // groups] @ wo[j]).norm(dim=-1) for j in range(nh)])
        wov.append(w.view(v.shape[0], groups, n))
    cache, seen, best = K.to_cache(source), {}, None
    extras = C.attention_extras(model)

    def capture(i):
        def hook(module, args, kwargs):
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            pe = (
                kwargs["position_embeddings"]
                if "position_embeddings" in kwargs
                else args[1]
            )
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
                # Qwen3 norms the query per head; Seed-OSS has no norm
                q = (a.q_norm(q) if hasattr(a, "q_norm") else q).transpose(1, 2)
                q = C.rotate_queries(q, cos, sin)
                keys = K._layer(cache, i)[0][0]
                hinv = 1 / h[0].float().norm(dim=-1)
                sinks, window = extras[i]
                now.append(
                    plus_attention(
                        q[0], keys, n, a.scaling, hinv, wov[i], sinks, window
                    )
                )
            now = torch.stack(now)
            best = now if best is None else torch.maximum(best, now)
    finally:
        for h in hooks:
            h.remove()
    return best.float().cpu()


SCORERS = ("repeat", "plus", "gate", "zap")


def load_weights(scorer, path, device):
    """The weights a scorer needs: a gate file or a KVzap head file."""
    if scorer == "gate":
        return G.load(path, device)
    if scorer == "zap":
        return zap_load(path, device)
    assert not path, f"{scorer} takes no weights"
    return None


def source_and_scores(
    model,
    tok,
    record,
    bodies,
    chunk,
    think=True,
    scorer="repeat",
    weights=None,
    window="0",
):
    """The source prefix of the record and the [layers, kv heads, rows]
    scores of its cells by ``scorer``. ``window`` (``gate.window``)
    gives the last rows of the record the highest score."""
    block, protected, conts = layout(tok, record, bodies, think)
    heads = model.config.num_key_value_heads
    t0 = time.time()
    if scorer in ("gate", "zap"):
        if scorer == "gate":
            assert sorted(weights) == list(
                range(model.config.num_hidden_layers)
            ), "gate layers"
            fn = lambda i, h: G.score(weights[i], h)  # noqa: E731
        else:
            fn = lambda i, h: (  # noqa: E731
                zap_score(weights[i], h)
                if i in weights
                else torch.zeros(heads, h.shape[0], device=h.device)
            )
        with hidden_scoring(model, fn) as out:
            source = prefill(model, block)
        scores = torch.stack([out[i] for i in range(len(out))]).float().cpu()
    else:
        source = prefill(model, block)
        ids = repeat_ids(tok, record, block, protected)
        if scorer == "plus":
            scores = plus_scores(model, source, ids, chunk)
        else:
            scores = C.recon_scores(model, source, ids, chunk)
    assert scores.shape == (
        model.config.num_hidden_layers,
        heads,
        len(block),
    ), scores.shape
    assert torch.isfinite(scores).all(), "scores not finite"
    scores, _ = G.window(scores, protected, window)
    return block, protected, conts, source, scores, time.time() - t0


def option_ids(tok, q):
    options = [q.answer_a, q.answer_b, q.answer_c, q.answer_d, q.answer_e]
    return [
        tok(f"<answer> {o} </answer>", add_special_tokens=False)["input_ids"]
        for o in options
    ]


def option_pick(model, prefix, ids, replies):
    """The option whose answer the reader gives the highest mean
    log-probability, with thinking off, as the panel's answer reads."""
    best = []
    for r in replies:
        logits = K.forward(model, prefix, ids + r)[0][len(ids) - 1 : -1].float()
        lp = torch.log_softmax(logits, -1).gather(
            1, torch.tensor(r, device=logits.device)[:, None]
        )
        best.append(float(lp.mean()))
    return int(torch.tensor(best).argmax()), best


def cmd_layers(args):
    tok, model, _ = load_reader(args.model, args.revision, args.device)
    heads = model.config.num_key_value_heads
    cuts = [int(x) for x in args.layer_cuts.split(",")]
    out = {"args": vars(args), "patients": {}, "rows": []}
    for p in patients(args.data, args.patients.split(), args.max_q):
        # a question whose right text matches two options has no single answer
        p.questions = [q for q in p.questions if unique(q)]
        bodies = [ev.user_prompt(q) for q in p.questions]
        block, protected, conts, source, scores, secs = source_and_scores(
            model, tok, p.record, bodies, args.chunk, think=False
        )
        alone = [chat_ids(tok, b, False) for b in bodies]
        rows = len(block) // 20
        cells = int((kv_bytes(model, rows) - kv_bytes(model, len(protected))) / 196)
        conds = {"none": None, "full": "full"}
        conds.update({f"L{n}": cond(n, cells, heads) for n in cuts})
        entry = out["patients"][p.patient_id] = {
            "rows": len(block),
            "template_rows": len(protected),
            "cart_rows": rows,
            "cells": cells,
            "conds": conds,
            "repeat_seconds": round(secs, 1),
            "right": {},
        }
        for name, c in conds.items():
            prefix = None if c is None else source
            if c not in (None, "full"):
                keep = C.cond_mask(c, scores, protected)
                prefix = K.Prefix(source.layers, None, source.start, band=keep)
            right = 0
            for k, q in enumerate(p.questions):
                ids = alone[k] if prefix is None else conts[k]
                pick, lp = option_pick(model, prefix, ids, option_ids(tok, q))
                gold = ev.correct_index(q)
                right += pick == gold
                out["rows"].append(
                    {
                        "patient": p.patient_id,
                        "question": q.question_id,
                        "condition": name,
                        "gold": gold,
                        "pick": pick,
                        "correct": pick == gold,
                        "logprob": [round(x, 4) for x in lp],
                    }
                )
            entry["right"][name] = right
            print("LAYERS", p.patient_id, name, c, right, len(conts), flush=True)
        # the masked prefixes hold the record's cache too
        del source, scores, prefix
        gc.collect()
        torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps(out, indent=1))
    total = {}
    for e in out["patients"].values():
        for name, n in e["right"].items():
            total[name] = total.get(name, 0) + n
    out["total"] = total
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("LAYERS total", json.dumps(total), flush=True)


def cmd_cut(args):
    tok, model, _ = load_reader(args.model, args.revision, args.device)
    heads = model.config.num_key_value_heads
    carts = dict(kv.split("=", 1) for kv in args.carts.split())
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    index = {"args": vars(args), "stores": {}}
    assert not (args.cart_coder and args.store_scale != 1.0), "one size rule"
    assert carts or args.cart_rows_share > 0, "cartridges or --cart-rows-share"
    assert not (carts and args.cart_rows_share), "one byte reference"
    assert carts or not args.cart_coder, "--cart-coder needs cartridges"
    coder = args.coder
    weights = load_weights(args.scorer, args.weights, model.device)
    wsha = (
        hashlib.sha256(Path(args.weights).read_bytes()).hexdigest()
        if args.weights
        else ""
    )
    cuts = [int(x) for x in args.layer_cuts.split(",") if x]
    windows = K.layer_windows(model)
    for p in patients(args.data, args.patients.split(), args.max_q):
        bodies = [ev.user_prompt(q) for q in p.questions]
        block, protected, conts, source, scores, secs = source_and_scores(
            model,
            tok,
            p.record,
            bodies,
            args.chunk,
            scorer=args.scorer,
            weights=weights,
            window=args.window,
        )
        # a sliding layer stores exactly the rows its window still reads
        # after the source; its cells take no part in the scored grid
        wrows = window_rows(model, len(block))
        for i, keep_i in enumerate(wrows):
            if keep_i is not None:
                # below every real score (attention masses are at least
                # 0), finite, and safe in the grid's means over heads,
                # where the dtype's minimum overflows to minus infinity
                scores[i] = -1.0
        prot = torch.zeros(len(block), dtype=torch.bool)
        prot[torch.tensor(sorted(protected))] = True
        if carts:
            n = cart_tokens(carts[p.patient_id])
        else:
            n = round(args.cart_rows_share * len(block))
        target = int(kv_bytes(model, n) * args.store_scale)
        coded = None
        if args.cart_coder:
            coded = cart_coded(carts[p.patient_id], args.cart_coder)
            target = sum(v.numel() * v.element_size() for v in coded.values())
        entry = index["stores"][p.patient_id] = {
            "rows": len(block),
            "template_rows": len(protected),
            "cart_rows": n,
            "cart_rows_share": args.cart_rows_share,
            "cart_bytes": target,
            "store_scale": args.store_scale,
            "scorer": args.scorer,
            "weights_sha256": wsha,
            "window": args.window,
            "coder": coder,
            "repeat_seconds": round(secs, 1),
            "scores_sha256": hashlib.sha256(
                scores.contiguous().numpy().tobytes()
            ).hexdigest(),
            "conts": conts,
            "files": {},
        }
        if coded is not None:
            path = root / p.patient_id / f"cart.{args.cart_coder}.safetensors"
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = H.save(path, coded, {"coder": args.cart_coder})
            # the coded cartridge against its 16-bit rows, and the batch
            # sampler against one read, on cartridge prompts
            plain, _ = cart_source(carts[p.patient_id])
            plain = to_device(plain, model.device)
            prefix = H.to_prefix(coded, args.cart_coder, model.device, layer_rows=True)
            asked = [chat_ids(tok, b, True) for b in bodies[:3]]
            same, worst = [], 0.0
            for ids in asked[:2]:
                want = K.forward(model, plain, ids)[0].float()
                have = K.forward(model, prefix, ids)[0].float()
                same.append(float((want.argmax(-1) == have.argmax(-1)).float().mean()))
                worst = max(worst, float((want - have).abs().max()))
            batch = []
            sample(model, prefix, asked, [0, 1, 2], 1, set(), logits_out=batch)
            alone, apart = [], 0.0
            for j, ids in enumerate(asked):
                one = K.forward(model, prefix, ids)[0][-1].float().cpu()
                alone.append(int(one.argmax()) == int(batch[0][j].argmax()))
                apart = max(apart, float((one - batch[0][j]).abs().max()))
            entry["files"]["cart"] = {
                "file": str(path.relative_to(root)),
                "kind": "cart",
                "coder": args.cart_coder,
                "sha256": digest,
                "file_bytes": target,
                "cart_16bit_bytes": kv_bytes(model, n),
                "cart_same_top": [round(x, 4) for x in same],
                "cart_largest": round(worst, 3),
                "batch_same_top": alone,
                "batch_largest": round(apart, 3),
            }
            assert all(alone) and apart <= args.batch_tol, entry["files"]["cart"]
            print(
                "CART",
                p.patient_id,
                args.cart_coder,
                "bytes",
                target,
                "of",
                kv_bytes(model, n),
                "16-bit",
                [round(x, 4) for x in same],
                round(worst, 3),
                "batch",
                round(apart, 3),
                flush=True,
            )
            del plain, prefix, coded
        for layers in cuts:
            # set the cell count from the bytes of a first cut, then
            # correct it from the bytes of the last one
            cells, size = 100_000, None
            full = sum(1 for w in windows[:layers] if w is None)  # for the room check
            # On a reader with sliding windows the template rows (kept at
            # 16 bits in every layer) and the window rows of the sliding
            # layers are a fixed cost that the small rows of such a
            # reader cannot absorb inside a cartridge-sized budget (on
            # gpt-oss-20b 116 template rows over 24 layers are 5.7 MB
            # against a 14.6 MB reference). The budget then buys the
            # scored cells, and the fixed part is reported beside it.
            # Readers without windows keep everything inside the budget.
            windowed = [i for i in range(layers) if windows[i] is not None]
            for _ in range(5):
                c = cond(layers, cells, heads)
                keep = C.cond_mask(c, scores, protected)
                for i, keep_i in enumerate(wrows[:layers]):
                    if keep_i is not None:
                        keep[i] = (keep_i | prot)[None].expand(heads, -1)
                t = H.cut(source, keep, protected, coder, windows=windows)
                size = sum(v.numel() * v.element_size() for v in t.values())
                over = fixed_bytes(t, windowed) if windowed else 0
                scored_b = size - over
                print(
                    "CUT_ITER",
                    p.patient_id,
                    c,
                    "cells",
                    cells,
                    "size",
                    size,
                    "fixed",
                    over,
                    "scored",
                    scored_b,
                    "target",
                    target,
                    "counts",
                    int(t["counts"].sum()),
                    flush=True,
                )
                if 0.98 * target <= scored_b <= 0.995 * target:
                    break
                per = H.cell_bytes(t) / int(t["counts"].sum())
                cells += int((0.99 * target - scored_b) / per)
                assert cells > heads * max(full, 1), (
                    f"{p.patient_id}: the budget {target} leaves no room for scored "
                    f"cells beside {over} fixed bytes"
                )
            path = root / p.patient_id / f"L{layers}.{coder}.safetensors"
            path.parent.mkdir(exist_ok=True)
            digest = H.save(path, t, {"condition": c, "coder": coder})
            size = path.stat().st_size
            scored_b = size - over
            assert 0.97 * target <= scored_b <= target, (
                p.patient_id,
                layers,
                scored_b,
                over,
                target,
            )
            entry["files"][f"L{layers}"] = {
                "file": str(path.relative_to(root)),
                "condition": c,
                "sha256": digest,
                "file_bytes": size,
                "fixed_bytes": over,
                "scored_bytes": scored_b,
                "head_cells": int(t["counts"].sum()),
                "largest_head": int(t["counts"].max()),
                "layer_cells": t["counts"].sum(1).tolist(),
            }
            # the store reads as the mask of its cells on the whole record,
            # and the batch sampler reads the store as one prompt alone does
            masked = K.Prefix(source.layers, None, source.start, band=keep)
            prefix = H.to_prefix(t, coder, model.device, layer_rows=True)
            assert prefix.row_pos is None or len(prefix.row_pos) == len(
                prefix.layers
            ), "row positions per layer"
            got = entry["files"][f"L{layers}"]
            same, worst = [], 0.0
            for ids in conts[:2]:
                want = K.forward(model, masked, ids)[0].float()
                have = K.forward(model, prefix, ids)[0].float()
                same.append(float((want.argmax(-1) == have.argmax(-1)).float().mean()))
                worst = max(worst, float((want - have).abs().max()))
            got["mask_same_top"] = [round(x, 4) for x in same]
            got["mask_largest"] = round(worst, 3)
            batch = []
            sample(model, prefix, conts[:3], [0, 1, 2], 1, set(), logits_out=batch)
            alone, apart = [], 0.0
            for j, ids in enumerate(conts[:3]):
                one = K.forward(model, prefix, ids)[0][-1].float().cpu()
                alone.append(int(one.argmax()) == int(batch[0][j].argmax()))
                apart = max(apart, float((one - batch[0][j]).abs().max()))
            got["batch_same_top"] = alone
            got["batch_largest"] = round(apart, 3)
            assert (
                min(same) >= args.read_tol and all(alone) and apart <= args.batch_tol
            ), got
            print(
                "CUT",
                p.patient_id,
                c,
                "bytes",
                size,
                "scored",
                scored_b,
                "fixed",
                over,
                "of",
                target,
                "cells",
                int(t["counts"].sum()),
                "mask",
                got["mask_same_top"],
                round(worst, 3),
                "batch",
                round(apart, 3),
                flush=True,
            )
            del prefix, masked, keep, t
        del source, scores
        gc.collect()
        torch.cuda.empty_cache()
        (root / "index.json").write_text(json.dumps(index, indent=1))
    print("CUT", len(index["stores"]), "patients", flush=True)


@contextmanager
def batch_mask(model, bands, state, row_pos=None):
    """Attention masks for a batch that reads one prefix. ``bands`` holds
    a [key-value heads, rows] bool tensor for each layer (the prefix
    rows that the layer reads in each head). ``state["keep"]`` is the
    [batch, columns] bool of the rows after the prefix that are real
    tokens, through the tokens of this step; ``state["pos"]`` their
    logical positions. On a reader with sliding layers, ``row_pos``
    gives the logical position of every prefix row of such a layer
    ([rows], or None for positions 0..rows-1), and a row or a column is
    read only within the window of the query's position."""
    heads = model.config.num_attention_heads
    cols = [b.repeat_interleave(heads // b.shape[0], 0) for b in bands]
    windows = K.layer_windows(model)

    def hook(i):
        def fn(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            b, t = h.shape[:2]
            keep = state["keep"]
            s = keep.shape[1]
            later = torch.ones(t, s, dtype=torch.bool, device=h.device).tril(s - t)
            after = (keep[:, None, None, :] & later[None, None]).expand(b, heads, t, s)
            before = cols[i][None, :, None, :].expand(b, heads, t, -1)
            w = windows[i]
            if w is not None:
                pos = state["pos"].to(h.device)
                qpos = pos[:, -t:]
                rp = None if row_pos is None else row_pos[i]
                if rp is None:
                    rp = torch.arange(before.shape[-1], device=h.device)
                near_old = (
                    qpos[:, None, :, None] - rp.to(h.device)[None, None, None, :]
                ) < w
                near_new = (qpos[:, None, :, None] - pos[:, None, None, :]) < w
                before = before & near_old
                after = after & near_new
            ok = torch.cat([before, after], dim=-1)
            mask = torch.zeros(ok.shape, dtype=h.dtype, device=h.device)
            kwargs["attention_mask"] = mask.masked_fill_(~ok, torch.finfo(h.dtype).min)
            return args, kwargs

        return fn

    handles = [
        layer.register_forward_pre_hook(hook(i), with_kwargs=True)
        for i, layer in enumerate(model.model.layers)
    ]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def prefix_bands(model, prefix):
    """The per-layer bands, the continuation start and the per-layer
    row positions (None when the prefix carries none) of a prefix."""
    if prefix is None:
        kv = model.config.num_key_value_heads
        empty = torch.ones(kv, 0, dtype=torch.bool, device=model.device)
        return [empty] * model.config.num_hidden_layers, 0, None
    out = []
    for i, (k, _) in enumerate(prefix.layers):
        band = prefix.band[i] if isinstance(prefix.band, list) else None
        if band is None:
            band = torch.ones(k.shape[1], k.shape[2], dtype=torch.bool)
        assert band.shape == (k.shape[1], k.shape[2]), (i, band.shape, k.shape)
        out.append(band.to(model.device))
    return out, prefix.start, prefix.row_pos


def draw(probs, gen, top_k, top_p):
    """Top-k, then nucleus, as the panel's sampler draws. A top_k of 0
    turns the top-k step off, for readers whose shipped sampler has
    none."""
    k = probs.numel() if top_k <= 0 else min(top_k, probs.numel())
    vals, idx = torch.topk(probs, k)
    keep = (torch.cumsum(vals, dim=-1) - vals) < top_p
    keep[0] = True
    vals = vals * keep
    return int(idx[torch.multinomial(vals / vals.sum(), 1, generator=gen)])


@torch.no_grad()
def sample(
    model,
    prefix,
    prompts,
    seeds,
    cap,
    eos,
    temperature=0.6,
    top_k=20,
    top_p=0.95,
    logits_out=None,
):
    """Sampled continuations of ``prompts`` after one prefix, as one
    batch. Prompts are padded on the left; every real token keeps its
    own position. With ``logits_out`` a list, the first step's logits
    are appended to it and nothing is sampled."""
    from transformers import DynamicCache

    dev = model.device
    bands, start, row_pos = prefix_bands(model, prefix)
    b, width = len(prompts), max(len(p) for p in prompts)
    cache = DynamicCache()
    if prefix is not None:
        for i, (k, v) in enumerate(prefix.layers):
            cache.update(
                k.expand(b, -1, -1, -1).contiguous(),
                v.expand(b, -1, -1, -1).contiguous(),
                i,
            )
    phys = prefix.rows if prefix is not None else 0
    x = torch.zeros(b, width, dtype=torch.long, device=dev)
    pos = torch.zeros(b, width, dtype=torch.long, device=dev)
    keep = torch.zeros(b, width, dtype=torch.bool, device=dev)
    for j, p in enumerate(prompts):
        pad = width - len(p)
        x[j, pad:] = torch.tensor(p, device=dev)
        pos[j, pad:] = torch.arange(start, start + len(p), device=dev)
        keep[j, pad:] = True
    nxt = torch.tensor([start + len(p) for p in prompts], device=dev)
    gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
    state = {"keep": keep, "pos": pos.clone()}
    done, got = [False] * b, [[] for _ in prompts]
    with batch_mask(model, bands, state, row_pos):
        for _ in range(cap):
            n = x.shape[1]
            logits = model(
                input_ids=x,
                past_key_values=cache,
                position_ids=pos,
                cache_position=torch.arange(phys, phys + n, device=dev),
                use_cache=True,
                logits_to_keep=1,
            ).logits[:, -1]
            if logits_out is not None:
                logits_out.append(logits.float().cpu())
                return None
            phys += n
            probs = torch.softmax(logits.float() / temperature, dim=-1).cpu()
            picks = []
            for j in range(b):
                t = 0 if done[j] else draw(probs[j], gens[j], top_k, top_p)
                if not done[j]:
                    if t in eos:
                        done[j] = True
                    else:
                        got[j].append(t)
                picks.append(t)
            if all(done):
                break
            x = torch.tensor(picks, device=dev)[:, None]
            pos = nxt[:, None].clone()
            nxt = nxt + 1
            alive = torch.tensor([not d for d in done], device=dev)[:, None]
            state["keep"] = torch.cat([state["keep"], alive], dim=1)
            state["pos"] = torch.cat([state["pos"], pos], dim=1)
    return got


def cmd_answer(args):
    tok, model, _ = load_reader(args.model, args.revision, args.device)
    shipped = (
        model.generation_config.eos_token_id
    )  # a list (Qwen3, gpt-oss) or one id (Seed-OSS)
    eos = set(shipped) if isinstance(shipped, (list, tuple)) else {shipped}
    pts = patients(args.data, args.patients.split(), args.max_q)
    index = (
        json.loads(Path(args.stores, "index.json").read_text()) if args.stores else None
    )
    carts = dict(kv.split("=", 1) for kv in args.carts.split())
    assert not (carts and index), "a store or 16-bit cartridges, not both"
    raw, per, t0, ntok = [], {}, time.time(), 0
    for p in pts:
        if args.layers == "full":
            # the whole record's cache, as the panel's full-record mode
            bodies = [ev.user_prompt(q) for q in p.questions]
            block, _, prompts = layout(tok, p.record, bodies, True)
            prefix = prefill(model, block)
        elif index is None:
            prefix = None
            prompts = [chat_ids(tok, ev.user_prompt(q), True) for q in p.questions]
            if carts:
                prefix = to_device(cart_source(carts[p.patient_id])[0], model.device)
        else:
            entry = index["stores"][p.patient_id]
            f = entry["files"][args.layers]
            t, meta = H.load(Path(args.stores, f["file"]))
            prefix = H.to_prefix(
                t, meta.get("coder", CODER), model.device, layer_rows=True
            )
            prompts = entry["conts"]
            if f.get("kind") == "cart":
                prompts = [chat_ids(tok, ev.user_prompt(q), True) for q in p.questions]
        # the runs of one question answer at similar length, so a batch
        # of them waits less for its longest answer
        jobs = [(run, k) for k in range(len(p.questions)) for run in range(args.runs)]
        for at in range(0, len(jobs), args.batch):
            part = jobs[at : at + args.batch]
            seeds = [args.seed * 1_000_000 + run * 10_000 + k for run, k in part]
            got = sample(
                model,
                prefix,
                [prompts[k] for _, k in part],
                seeds,
                args.cap,
                eos,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )
            for (run, k), ids in zip(part, got):
                q = p.questions[k]
                text = tok.decode(ids, skip_special_tokens=True)
                correct, tag = ev.score_response(text, q)
                ntok += len(ids)
                per.setdefault(p.patient_id, {}).setdefault(run, []).append(
                    (correct, tag)
                )
                raw.append(
                    dict(
                        run=run,
                        patient=p.patient_id,
                        qid=q.question_id,
                        correct=correct,
                        tag_found=tag,
                        n_tokens=len(ids),
                        text=text,
                    )
                )
            print(
                "ANSWER",
                p.patient_id,
                at + len(part),
                len(jobs),
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
            Path(args.out + ".raw.json").write_text(json.dumps(raw))
        del prefix
        torch.cuda.empty_cache()
    summary = {
        pid: ev.aggregate(
            [
                (sum(c for c, _ in r), len(r), sum(1 for _, g in r if not g))
                for _, r in sorted(runs.items())
            ]
        )
        for pid, runs in per.items()
    }
    for pid, s in summary.items():
        print(f"ANSWER,{pid},acc={s['acc_mean']:.4f}+/-{s['acc_std']:.4f}", flush=True)
    res = dict(
        args=vars(args),
        generate_s=round(time.time() - t0, 1),
        generated_tokens=ntok,
        summary=summary,
    )
    Path(args.out).write_text(json.dumps(res, indent=1))
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    print(
        "ANSWER_DONE",
        f"{time.time() - t0:.0f}s",
        ntok,
        f"peak {peak:.1f} GiB",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("layers", "cut", "answer"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True, help="LongHealth benchmark_v5.json")
        p.add_argument("--patients", required=True)
        p.add_argument("--max-q", type=int, default=20)
        p.add_argument("--model", required=True)
        p.add_argument("--revision", required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--out", required=True)
    for name in ("layers", "cut"):
        sub.choices[name].add_argument(
            "--layer-cuts", required=True, help="36, 20,36; empty: none"
        )
        sub.choices[name].add_argument("--chunk", type=int, default=128)
    sub.choices["cut"].add_argument(
        "--read-tol",
        type=float,
        default=0.9,
        help="least top-1 agreement of the packed store with the masked source on "
        "the check continuations (0.9; gpt-oss with 8-bit cells reads 0.86 to 0.97)",
    )
    sub.choices["cut"].add_argument(
        "--carts", default="", metavar="PID=PATH ...", help="16-bit cartridges"
    )
    sub.choices["cut"].add_argument(
        "--cart-rows-share",
        type=float,
        default=0.0,
        help="with no cartridge: size the target as a 16-bit cartridge "
        "holding this share of the record's rows (the recipe's is 0.05)",
    )
    sub.choices["cut"].add_argument(
        "--cart-coder",
        default="",
        help="also store each cartridge so; the store takes its bytes",
    )
    sub.choices["cut"].add_argument(
        "--store-scale",
        type=float,
        default=1.0,
        help="the store takes this share of the 16-bit cartridge's bytes",
    )
    sub.choices["cut"].add_argument("--scorer", default="repeat", choices=SCORERS)
    sub.choices["cut"].add_argument(
        "--weights", default="", help="gate or KVzap head file"
    )
    sub.choices["cut"].add_argument(
        "--window", default="0", help="0, a row count, or 2%%"
    )
    sub.choices["cut"].add_argument("--coder", default=CODER, choices=sorted(H.CODERS))
    sub.choices["cut"].add_argument(
        "--batch-tol",
        type=float,
        default=2.0,
        help="largest logit gap allowed between the batch sampler and one "
        "prompt alone on the same store; the top-1 token must agree anyway",
    )
    p = sub.choices["answer"]
    p.add_argument("--stores", default="", help="cut output; none: no record")
    p.add_argument("--layers", default="", help="a cut of the store, cart, or full")
    p.add_argument("--carts", default="", help="PID=PATH ...: 16-bit cartridges")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-k", type=int, default=20, help="0: no top-k step")
    p.add_argument("--top-p", type=float, default=0.95)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    {"layers": cmd_layers, "cut": cmd_cut, "answer": cmd_answer}[args.cmd](args)


if __name__ == "__main__":
    main()
