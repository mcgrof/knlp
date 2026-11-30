#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Value-cache amortisation (LowRAM, arXiv 2611.07025) as an fdec brick,
measured against the asymmetric K16/V8 cache at matched value bytes.

LowRAM keeps the keys and predicts each cached value from its own key
with a small per-layer, per-KV-head network fitted at prefill time:

    v_hat = W2 relu(W1 k + b1) + b2 + Wlin k        (pre-RoPE key k)

Residual corrections dv = v - v_hat are stored only for the tokens the
network reconstructs worst, so the value cache becomes the network
parameters plus a sparse residual store.  Keys are left exact here (the
paper's "amortisation in isolation", its Table 5); the paper's low-rank
key factorisation (xKV) is a separate method and is not emulated.

This script asks one question: at the same value-cache byte budget, how
does amortisation compare with the FP8 value cache (K16/V8) that fused
serving kernels already support, and does storing the residuals in FP8
with the same per-tensor codec buy a larger residual budget for free?

Cells (comma separated in --cells):
  ref                  exact bf16 cache
  k16v8                every value through FP8 e4m3, one scale per tensor
  amort:R              amortised values, residuals bf16, value bytes / R
  amort:R:fp8          amortised values, residuals FP8 (our codec)
  amort:R:fp8:v8attn   as above, and the reconstructed values also pass
                       through FP8 at attention time (a kernel that
                       consumes FP8 values could take them directly)

Each document is split into a context of --ctx tokens and --targets
following tokens.  The context is prefilled with an exact cache, the
cache values are replaced by the cell's compressed values, and the
targets are scored with that cache.  Reported per cell: NLL of the gold
targets, KL(ref || cell) and top-1 agreement against the exact cache,
the realised value-byte ratio and residual fraction, the fit time and
final reconstruction error.  A passkey probe (--needles > 0) hides
numeric codes in the context and asks for one, greedy decode, exact
match.

Every cell, the reference included, runs the float32 eager attention of
fdec_matrix so no cell inherits the bf16 score rounding of the stock
eager path.
"""

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdec_matrix import (  # noqa: E402
    fp32_attention,
    install_asym_kv,
    install_attention,
    install_fp32_attention,
    restore,
)

IDX_BYTES = 4  # one int32 position index per stored residual


# ---- cache access across transformers versions ------------------------------


def cache_values(cache, i):
    if hasattr(cache, "layers"):
        return cache.layers[i].values
    return cache.value_cache[i]


def set_cache_values(cache, i, v):
    if hasattr(cache, "layers"):
        cache.layers[i].values = v
    else:
        cache.value_cache[i] = v


def n_layers(cache):
    return len(cache.layers) if hasattr(cache, "layers") else len(cache.value_cache)


# ---- pre-RoPE key capture ---------------------------------------------------


class KeyTap:
    """Records the pre-RoPE key states of every attention layer during one
    prefill.  Qwen3 applies an RMSNorm to the keys before the rotation, so
    its tap sits on k_norm; Llama and Qwen2.5 are tapped at k_proj."""

    def __init__(self, model):
        self.keys = {}
        self.handles = []
        for m in model.modules():
            if not (hasattr(m, "num_key_value_groups") and hasattr(m, "layer_idx")):
                continue
            tgt = m.k_norm if hasattr(m, "k_norm") else m.k_proj
            self.handles.append(tgt.register_forward_hook(self._hook(m)))

    def _hook(self, attn):
        def h(mod, inp, out):
            # out is [B, T, Hkv*d] (k_proj) or [B, T, Hkv, d] (k_norm)
            o = out.detach()
            if o.dim() == 3:
                o = o.view(o.shape[0], o.shape[1], -1, attn.head_dim)
            self.keys[attn.layer_idx] = o[0].transpose(0, 1).float()  # [Hkv, T, d]

        return h

    def close(self):
        for h in self.handles:
            h.remove()


# ---- the brick --------------------------------------------------------------


def fp8_roundtrip(x):
    """Our K16/V8 codec: e4m3 with one scale per tensor."""
    scale = x.abs().amax().clamp(min=1e-6) / 448.0
    return (x / scale).to(torch.float8_e4m3fn).float() * scale


def param_count(d, dv, hidden):
    return d * hidden + hidden + hidden * dv + dv + d * dv


def residual_budget(T, H, d, dv, hidden, ratio, res_bytes, val_bytes=2):
    """Paper eq. 12-13: value bytes / ratio = parameter bytes + R * cost of
    one residual.  Returns R per head (equal split) and the realised ratio."""
    N = T * H * dv
    p_theta = H * param_count(d, dv, hidden)
    cres = dv * res_bytes + IDX_BYTES
    R = int(max(0, math.floor((N * val_bytes / ratio - p_theta * val_bytes) / cres)))
    R = min(R, T * H)
    r_head = R // H
    used = p_theta * val_bytes + r_head * H * cres
    return r_head, (N * val_bytes) / max(used, 1), p_theta


def fit_predictor(K, V, hidden, steps, lr, seed=0):
    """Fit the per-head predictor on K [H,T,d] -> V [H,T,dv], full batch,
    Adam, MSE (paper Table 6).  Wlin starts from the least-squares map of
    the context so a short budget starts near the best linear fit."""
    H, T, d = K.shape
    dv = V.shape[-1]
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = K.device
    Wlin = torch.linalg.lstsq(K, V).solution.contiguous()  # [H, d, dv]
    W1 = (torch.randn(H, d, hidden, generator=g) / math.sqrt(d)).to(dev)
    b1 = torch.zeros(H, 1, hidden, device=dev)
    W2 = torch.zeros(H, hidden, dv, device=dev)
    b2 = torch.zeros(H, 1, dv, device=dev)
    params = [W1, b1, W2, b2, Wlin]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)

    def f(k):
        return (
            torch.bmm(torch.relu(torch.bmm(k, W1) + b1), W2) + b2 + torch.bmm(k, Wlin)
        )

    with torch.enable_grad():
        loss0 = F.mse_loss(f(K), V).item()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(f(K), V)
            loss.backward()
            opt.step()
    with torch.no_grad():
        vhat = f(K)
        loss1 = F.mse_loss(vhat, V).item()
    return vhat.detach(), loss0, loss1


@torch.no_grad()
def amortise(cache, keys, hidden, ratio, res_fp8, steps, lr, log):
    """Replace the cached values of every layer by predictor output plus the
    stored residuals.  Returns byte accounting and fit statistics."""
    L = n_layers(cache)
    stats = []
    t0 = time.time()
    for i in range(L):
        V = cache_values(cache, i)  # [1, H, T, dv]
        K = keys[i]
        H, T, d = K.shape
        dv = V.shape[-1]
        Vf = V[0].float()
        vhat, l0, l1 = fit_predictor(K, Vf, hidden or d, steps, lr, seed=i)
        r_head, realised, p_theta = residual_budget(
            T, H, d, dv, hidden or d, ratio, 1 if res_fp8 else 2
        )
        err = (vhat - Vf).pow(2).sum(-1)  # [H, T]
        out = vhat.clone()
        if r_head > 0:
            idx = err.topk(r_head, dim=-1).indices  # [H, r]
            dvres = torch.gather(Vf - vhat, 1, idx.unsqueeze(-1).expand(-1, -1, dv))
            if res_fp8:
                dvres = fp8_roundtrip(dvres)
            out.scatter_add_(1, idx.unsqueeze(-1).expand(-1, -1, dv), dvres)
        set_cache_values(cache, i, out.unsqueeze(0).to(V.dtype))
        energy = Vf.pow(2).mean().item()
        stats.append(
            dict(
                layer=i,
                mse_init=l0,
                mse_fit=l1,
                value_energy=energy,
                residual_frac=r_head / T,
                realised_ratio=realised,
                param_bytes=p_theta * 2,
            )
        )
    fit_s = time.time() - t0
    rel = [s["mse_fit"] / max(s["value_energy"], 1e-12) for s in stats]
    log(
        f"    amortise ratio {ratio} res_fp8={res_fp8} steps={steps}: fit {fit_s:.1f}s, "
        f"residual frac {stats[0]['residual_frac']:.3f}, realised {stats[0]['realised_ratio']:.2f}x, "
        f"relative mse mean {sum(rel)/len(rel):.4f} (layer0 {rel[0]:.4f}, last {rel[-1]:.4f})"
    )
    return dict(
        fit_seconds=fit_s,
        residual_frac=stats[0]["residual_frac"],
        realised_value_ratio=stats[0]["realised_ratio"],
        relative_mse_mean=sum(rel) / len(rel),
        per_layer=stats,
    )


# ---- evaluation -------------------------------------------------------------


def parse_cell(cell):
    parts = cell.split(":")
    c = dict(name=cell, kind=parts[0], ratio=None, res_fp8=False, v8attn=False)
    if parts[0] == "amort":
        c["ratio"] = float(parts[1])
        c["res_fp8"] = "fp8" in parts[2:]
        c["v8attn"] = "v8attn" in parts[2:]
    elif parts[0] not in ("ref", "k16v8"):
        raise SystemExit(f"unknown cell {cell}")
    return c


@torch.no_grad()
def score_targets(model, cache, tgt_ids, ref_lp=None):
    out = model(tgt_ids, past_key_values=cache, use_cache=True)
    lp = F.log_softmax(out.logits[0].float(), dim=-1)  # [Tt, V]
    gold = tgt_ids[0, 1:]
    nll = -lp[:-1].gather(-1, gold.unsqueeze(-1)).mean().item()
    res = dict(nll=nll)
    if ref_lp is not None:
        p = ref_lp.exp()
        res["kl_ref_cell"] = (p * (ref_lp - lp)).sum(-1).mean().item()
        res["top1_agree"] = (ref_lp.argmax(-1) == lp.argmax(-1)).float().mean().item()
    return res, lp


@torch.no_grad()
def greedy(model, tok, cache, prompt_ids, n_new):
    ids = prompt_ids
    out_ids = []
    for _ in range(n_new):
        out = model(ids, past_key_values=cache, use_cache=True)
        nxt = out.logits[0, -1].argmax().view(1, 1)
        out_ids.append(nxt.item())
        ids = nxt
    return tok.decode(out_ids)


def make_needle_doc(tok, filler_ids, ctx, n_needles, rng):
    """Context of ctx tokens made of filler text with n_needles sentences
    'The secret code for <name> is <8 digits>.' at random depths, then a
    question about one of them.  Returns (context_ids, question_ids, answer)."""
    names = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    picks = rng.sample(names, n_needles)
    codes = {n: "".join(rng.choice("0123456789") for _ in range(8)) for n in picks}
    text = tok.decode(filler_ids[: ctx * 4])
    sents = re.split(r"(?<=[.!?])\s+", text)
    for n in picks:
        pos = rng.randint(1, max(1, len(sents) - 2))
        sents.insert(pos, f"The secret code for {n} is {codes[n]}.")
    doc = " ".join(sents)
    ids = tok(doc, return_tensors="pt").input_ids[0][:ctx]
    ask = rng.choice(picks)
    q = tok(f"\n\nThe secret code for {ask} is", return_tensors="pt").input_ids[0]
    if (
        hasattr(tok, "bos_token_id")
        and tok.bos_token_id is not None
        and q[0] == tok.bos_token_id
    ):
        q = q[1:]
    return ids, q, codes[ask], doc.count("secret code for") == n_needles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--targets", type=int, default=512)
    ap.add_argument("--docs", type=int, default=6)
    ap.add_argument(
        "--needles", type=int, default=0, help="passkey probes per doc (0 = off)"
    )
    ap.add_argument(
        "--cells", default="ref,k16v8,amort:2,amort:4,amort:4:fp8,amort:4:fp8:v8attn"
    )
    ap.add_argument("--fit-steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument(
        "--hidden", type=int, default=0, help="predictor width, 0 = head dim"
    )
    ap.add_argument("--source", default="wikitext", choices=["wikitext", "c4"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from fdec_quant_eval import _c4_text, _wikitext

    log_lines = []

    def log(s):
        print(s, flush=True)
        log_lines.append(s)

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), attn_implementation="eager"
    ).to(device)
    model.eval()
    base_saved = install_fp32_attention(model)
    cells = [parse_cell(c) for c in args.cells.split(",") if c]
    rng = random.Random(args.seed)

    text = (
        _wikitext("test")
        if args.source == "wikitext"
        else _c4_text(args.docs * (args.ctx + args.targets) * 8)
    )
    all_ids = tok(text, return_tensors="pt").input_ids[0]
    span = args.ctx + args.targets
    assert all_ids.numel() >= args.docs * span, "not enough text for the requested docs"
    docs = [all_ids[i * span : (i + 1) * span] for i in range(args.docs)]

    results = {
        c["name"]: dict(nll=[], kl=[], top1=[], fit=[], needle=[]) for c in cells
    }
    for di, ids in enumerate(docs):
        ctx_ids = ids[: args.ctx].unsqueeze(0).to(device)
        tgt_ids = ids[args.ctx :].unsqueeze(0).to(device)
        log(f"[doc {di}] prefill {args.ctx} tokens, score {args.targets}")
        tap = KeyTap(model)
        with torch.no_grad():
            out = model(ctx_ids, use_cache=True)
        tap.close()
        exact_cache = out.past_key_values
        keys = tap.keys
        ref_lp = None
        for c in cells:
            cache = copy.deepcopy(exact_cache)
            saved = {}
            fit = None
            if c["kind"] == "k16v8":
                saved = install_asym_kv(model)
            elif c["kind"] == "amort":
                fit = amortise(
                    cache,
                    keys,
                    args.hidden,
                    c["ratio"],
                    c["res_fp8"],
                    args.fit_steps,
                    args.lr,
                    log,
                )
                if c["v8attn"]:
                    saved = install_asym_kv(model)
            sc, lp = score_targets(model, cache, tgt_ids, ref_lp)
            if c["kind"] == "ref":
                ref_lp = lp
            if saved:
                restore(saved)
                install_fp32_attention(model)
            r = results[c["name"]]
            r["nll"].append(sc["nll"])
            if "kl_ref_cell" in sc:
                r["kl"].append(sc["kl_ref_cell"])
                r["top1"].append(sc["top1_agree"])
            if fit:
                r["fit"].append({k: v for k, v in fit.items() if k != "per_layer"})
            log(
                f"  {c['name']:22s} nll {sc['nll']:.4f}"
                + (
                    f"  kl {sc['kl_ref_cell']:.5f}  top1 {sc['top1_agree']:.4f}"
                    if ref_lp is not None and c["kind"] != "ref"
                    else ""
                )
            )
            del cache
        del exact_cache
        torch.cuda.empty_cache() if device.type == "cuda" else None

    if args.needles > 0:
        filler = tok(_wikitext("train"), return_tensors="pt").input_ids[0]
        for di in range(args.docs):
            off = rng.randint(0, max(0, filler.numel() - args.ctx * 4 - 1))
            cids, qids, answer, ok = make_needle_doc(
                tok, filler[off:], args.ctx, args.needles, rng
            )
            if not ok:
                log(f"[needle {di}] skipped: needle lost at truncation")
                continue
            cids = cids.unsqueeze(0).to(device)
            qids = qids.unsqueeze(0).to(device)
            tap = KeyTap(model)
            with torch.no_grad():
                out = model(cids, use_cache=True)
            tap.close()
            exact_cache = out.past_key_values
            for c in cells:
                cache = copy.deepcopy(exact_cache)
                saved = {}
                if c["kind"] == "k16v8":
                    saved = install_asym_kv(model)
                elif c["kind"] == "amort":
                    amortise(
                        cache,
                        tap.keys,
                        args.hidden,
                        c["ratio"],
                        c["res_fp8"],
                        args.fit_steps,
                        args.lr,
                        log,
                    )
                    if c["v8attn"]:
                        saved = install_asym_kv(model)
                gen = greedy(model, tok, cache, qids, 12)
                if saved:
                    restore(saved)
                    install_fp32_attention(model)
                hit = answer in gen.replace(" ", "")
                results[c["name"]]["needle"].append(int(hit))
                log(
                    f"[needle {di}] {c['name']:22s} {'HIT ' if hit else 'MISS'} got {gen.strip()[:20]!r} want {answer}"
                )
                del cache
            del exact_cache

    def mean(xs):
        return sum(xs) / len(xs) if xs else None

    summary = {}
    for c in cells:
        r = results[c["name"]]
        summary[c["name"]] = dict(
            nll=mean(r["nll"]),
            kl_ref_cell=mean(r["kl"]),
            top1_agree=mean(r["top1"]),
            needle_acc=mean(r["needle"]),
            needle_n=len(r["needle"]),
            fit_seconds=mean([f["fit_seconds"] for f in r["fit"]]),
            residual_frac=mean([f["residual_frac"] for f in r["fit"]]),
            realised_value_ratio=(
                mean([f["realised_value_ratio"] for f in r["fit"]])
                if r["fit"]
                else (2.0 if c["kind"] == "k16v8" else 1.0)
            ),
            relative_mse_mean=mean([f["relative_mse_mean"] for f in r["fit"]]),
        )
    log("\nsummary (mean over docs)")
    log(
        f"{'cell':22s} {'Vbytes':>7s} {'nll':>8s} {'dNLL':>8s} {'KL':>9s} {'top1':>7s} {'needle':>7s} {'fit s':>6s}"
    )
    ref_nll = summary["ref"]["nll"] if "ref" in summary else None
    for name, s in summary.items():
        d = s["nll"] - ref_nll if ref_nll is not None else float("nan")
        log(
            f"{name:22s} {1/s['realised_value_ratio']:7.3f} {s['nll']:8.4f} {d:+8.4f} "
            f"{(s['kl_ref_cell'] if s['kl_ref_cell'] is not None else float('nan')):9.5f} "
            f"{(s['top1_agree'] if s['top1_agree'] is not None else float('nan')):7.4f} "
            f"{(s['needle_acc'] if s['needle_acc'] is not None else float('nan')):7.3f} "
            f"{(s['fit_seconds'] if s['fit_seconds'] is not None else 0):6.1f}"
        )
    restore(base_saved)
    res = dict(
        model=args.model,
        ctx=args.ctx,
        targets=args.targets,
        docs=args.docs,
        needles=args.needles,
        fit_steps=args.fit_steps,
        lr=args.lr,
        hidden=args.hidden,
        source=args.source,
        cells=[c["name"] for c in cells],
        summary=summary,
        per_doc=results,
        log=log_lines,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    log(f"[wrote] {args.out}")


if __name__ == "__main__":
    main()
