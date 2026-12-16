#!/usr/bin/env python3
"""Render the inline SVG figures of three knlp pages from their data files.

Pages and the ``<script type="application/json">`` block each page keeps
its numbers in:

* docs/cartridges-optimal-training.html, block ``figure-data``
* docs/cartridges-vs-stores.html (the cross-reader section), block
  ``reader-records``
* docs/kv-cache-sharing.html (the attention-cache rotation test), block
  ``cache-rotation-records``

Each figure is an SVG fragment written between ``<!-- fig:NAME -->`` and
``<!-- /fig:NAME -->`` markers of its page. Colors are CSS custom
properties of the page, so the figures follow its theme. Run it after any
change to a page's numbers::

    python3 scripts/cartridges_optimal_training_figures.py

``--preview DIR`` also writes each figure as a standalone SVG with the
theme colors substituted, for a quick look with rsvg-convert.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

W, H = 900, 460
LEFT, RIGHT, TOP, BOTTOM = 78, 110, 70, 70

# The knlp pages built on kv-frontier.css use --ink/--muted/--line and the
# series colors defined by cartridges-optimal-training.css. The KV-cache
# sharing page has its own inline palette.
THEMES = {
    "frontier": {
        "series": ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)"],
        "ink": "var(--ink)",
        "muted": "var(--muted)",
        "line": "var(--line)",
        "surface": "var(--surface)",
        "preview": {
            "var(--s1)": "#3987e5",
            "var(--s2)": "#d95926",
            "var(--s3)": "#199e70",
            "var(--s4)": "#c98500",
            "var(--s5)": "#d55181",
            "var(--ink)": "#f1f4f8",
            "var(--muted)": "#b1bdcf",
            "var(--line)": "#344052",
            "var(--surface)": "#181f2b",
        },
    },
    "sharing": {
        "series": [
            "var(--blue)",
            "var(--mot)",
            "var(--droid)",
            "var(--lingo)",
            "var(--amber)",
        ],
        "ink": "var(--text)",
        "muted": "var(--muted)",
        "line": "var(--line)",
        "surface": "var(--card2)",
        "preview": {
            "var(--blue)": "#64b6ff",
            "var(--mot)": "#f0a06b",
            "var(--droid)": "#52e1bd",
            "var(--lingo)": "#b69aff",
            "var(--amber)": "#f1ba67",
            "var(--text)": "#e7edf2",
            "var(--muted)": "#99a7b3",
            "var(--line)": "#26313d",
            "var(--card2)": "#0d141c",
        },
    },
}
T = THEMES["frontier"]


def esc(text) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


class Axes:
    """A linear or log scale on each axis inside the fixed plot box."""

    def __init__(self, x0, x1, y0, y1, xlog=False, ylog=False, width=W, height=H):
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        self.xlog, self.ylog = xlog, ylog
        self.px0, self.px1 = LEFT, width - RIGHT
        self.py0, self.py1 = height - BOTTOM, TOP
        self.width, self.height = width, height

    @staticmethod
    def _t(v, lo, hi, log):
        if log:
            v, lo, hi = math.log10(v), math.log10(lo), math.log10(hi)
        return (v - lo) / (hi - lo)

    def x(self, v):
        return self.px0 + self._t(v, self.x0, self.x1, self.xlog) * (
            self.px1 - self.px0
        )

    def y(self, v):
        return self.py0 + self._t(v, self.y0, self.y1, self.ylog) * (
            self.py1 - self.py0
        )


def text(x, y, s, size=12, anchor="start", fill=None, weight=None, extra=""):
    fill = fill or T["muted"]
    w = f' font-weight="{weight}"' if weight else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{fill}" '
        f'font-size="{size}"{w} {extra}>{esc(s)}</text>'
    )


def grid_y(ax, ticks, fmt):
    out = []
    for v in ticks:
        y = ax.y(v)
        out.append(
            f'<line x1="{ax.px0}" y1="{y:.1f}" x2="{ax.px1}" y2="{y:.1f}" '
            f'stroke="{T["line"]}" stroke-width="1"/>'
        )
        out.append(text(ax.px0 - 10, y + 4, fmt(v), anchor="end"))
    return out


def axis_x(ax, ticks, fmt, label):
    out = []
    for v in ticks:
        x = ax.x(v)
        out.append(
            f'<line x1="{x:.1f}" y1="{ax.py0}" x2="{x:.1f}" y2="{ax.py0 + 6}" '
            f'stroke="{T["line"]}" stroke-width="1"/>'
        )
        out.append(text(x, ax.py0 + 22, fmt(v), anchor="middle"))
    out.append(
        text((ax.px0 + ax.px1) / 2, ax.height - 14, label, size=13, anchor="middle")
    )
    return out


def axis_y_label(ax, label):
    cy = (TOP + ax.height - BOTTOM) / 2
    return (
        f'<text x="16" y="{cy:.1f}" text-anchor="middle" fill="{T["muted"]}" '
        f'font-size="13" transform="rotate(-90 16 {cy:.1f})">{esc(label)}</text>'
    )


def hline(ax, v, label, color=None, dash="4 4", at="right"):
    color = color or T["ink"]
    y = ax.y(v)
    out = [
        f'<line x1="{ax.px0}" y1="{y:.1f}" x2="{ax.px1}" y2="{y:.1f}" '
        f'stroke="{color}" stroke-width="1" stroke-dasharray="{dash}" opacity="0.7"/>'
    ]
    if label and at == "margin":
        lines = [label] if isinstance(label, str) else list(label)
        y0 = y + 4 - 6 * (len(lines) - 1)
        for i, line in enumerate(lines):
            out.append(text(ax.px1 + 8, y0 + 12 * i, line, size=11, fill=T["ink"]))
    elif label:
        x = ax.px1 if at == "right" else ax.px0 + 6
        out.append(
            text(
                x,
                y - 6,
                label,
                size=11,
                anchor="end" if at == "right" else "start",
                fill=T["ink"],
            )
        )
    return out


def polyline(points, color, dashed=False, width=2):
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    dash = ' stroke-dasharray="7 5"' if dashed else ""
    return (
        f'<polyline points="{pts}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linejoin="round" '
        f'stroke-linecap="round"{dash}/>'
    )


def marker(x, y, color, title, r=4.5, hollow=False):
    fill = T["surface"] if hollow else color
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" '
        f'stroke="{color if hollow else T["surface"]}" stroke-width="2">'
        f"<title>{esc(title)}</title></circle>"
    )


def triangle(x, y, color, title):
    return (
        f'<path d="M{x - 6:.1f},{y + 6:.1f} L{x:.1f},{y - 6:.1f} '
        f'L{x + 6:.1f},{y + 6:.1f} Z" fill="{color}" stroke="{T["surface"]}" '
        f'stroke-width="2"><title>{esc(title)}</title></path>'
    )


def legend(items, x=LEFT + 8, y=22, gap=14, width=W):
    """Rows of swatch + label pairs, wrapped when a row gets long."""
    out, cx, cy = [], x, y
    for color, label, dashed in items:
        w = 18 + 6.4 * len(label) + gap
        if cx + w > width - RIGHT and cx > x:
            cx, cy = x, cy + 18
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        out.append(
            f'<line x1="{cx}" y1="{cy - 4}" x2="{cx + 18}" y2="{cy - 4}" '
            f'stroke="{color}" stroke-width="3"{dash}/>'
        )
        out.append(text(cx + 24, cy, label, size=12, fill=T["ink"]))
        cx += w
    return out


def svg(ident, title, desc, body, width=W, height=H):
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="auto" '
        f'role="img" aria-labelledby="{ident}-t {ident}-d" class="fig">\n'
        f'<title id="{ident}-t">{esc(title)}</title>\n'
        f'<desc id="{ident}-d">{esc(desc)}</desc>\n' + "\n".join(body) + "\n</svg>"
    )


# ---------------------------------------------------------------------------
# cartridges-optimal-training.html


def fig_speedup(d):
    sp = d["speedup"]
    rows = sp["rows"]
    flo, fhi = sp["fraction_low"], sp["fraction_high"]
    top, group_h, bar_h = 34, 84, 22
    height = top + group_h * len(rows) + 46
    x0, x1 = 250, W - 200
    xmax = 6.5
    scale = lambda h: x0 + (h / xmax) * (x1 - x0)
    body = []
    for h in (0, 1, 2, 3, 4, 5, 6):
        x = scale(h)
        body.append(
            f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" '
            f'y2="{top + group_h * len(rows)}" stroke="{T["line"]}" stroke-width="1"/>'
        )
        body.append(text(x, top + group_h * len(rows) + 20, f"{h} h", anchor="middle"))
    for i, r in enumerate(rows):
        gy = top + group_h * i
        y1 = gy + 14
        y2 = y1 + bar_h + 6
        full = r["batch128"]
        lo, hi = full * flo, full * fhi
        body.append(
            text(
                x0 - 12,
                gy + 36,
                r["gpu"],
                size=13,
                anchor="end",
                fill=T["ink"],
                weight=600,
            )
        )
        body.append(
            f'<rect x="{x0}" y="{y1}" width="{scale(full) - x0:.1f}" height="{bar_h}" '
            f'rx="4" fill="{T["series"][1]}" opacity="0.9"><title>{esc(r["gpu"])}, '
            f'batch 128: {full:g} h ({esc(r["basis"])})</title></rect>'
        )
        body.append(
            text(
                scale(full) + 8,
                y1 + 15,
                f"batch 128 · {full:g} h",
                size=12,
                fill=T["ink"],
            )
        )
        body.append(
            f'<rect x="{x0}" y="{y2}" width="{scale(lo) - x0:.1f}" height="{bar_h}" '
            f'rx="4" fill="{T["series"][0]}" opacity="0.9"><title>{esc(r["gpu"])}, '
            f"batch 32 to the same loss: {lo:.2g} to {hi:.2g} h</title></rect>"
        )
        body.append(
            f'<rect x="{scale(lo):.1f}" y="{y2}" width="{scale(hi) - scale(lo):.1f}" '
            f'height="{bar_h}" fill="{T["series"][0]}" opacity="0.45"/>'
        )
        body.append(
            text(
                scale(hi) + 8,
                y2 + 15,
                f"batch 32 · {lo:.2g} to {hi:.2g} h",
                size=12,
                fill=T["ink"],
            )
        )
        body.append(
            text(
                W - 24,
                gy + 40,
                f"{1/fhi:.1f} to {1/flo:.1f}× faster",
                size=15,
                anchor="end",
                fill=T["ink"],
                weight=700,
            )
        )
    return svg(
        "speedup",
        "Hours to the same held-out loss at batch 128 and batch 32",
        "Paired horizontal bars per GPU. A100: 5.0 hours at batch 128 against 2.1 to "
        "2.5 hours at batch 32. H100: 1.87 hours against 0.78 to 0.93. RTX 4090 at "
        "the test budget: 1.77 hours against 0.74 to 0.89. Every row is 2.0 to 2.4 "
        "times faster at batch 32.",
        body,
        height=height,
    )


def fig_cost(d):
    rows = d["cost"]["rows"]
    top, row_h = 40, 52
    height = top + row_h * len(rows) + 50
    x0, x1 = 330, W - 40
    scale = lambda h: x0 + (h / 25.0) * (x1 - x0)
    body = []
    for h in (0, 5, 10, 15, 20, 25):
        x = scale(h)
        body.append(
            f'<line x1="{x:.1f}" y1="{top - 10}" x2="{x:.1f}" '
            f'y2="{top + row_h * len(rows)}" stroke="{T["line"]}" stroke-width="1"/>'
        )
        body.append(text(x, top + row_h * len(rows) + 20, f"{h} h", anchor="middle"))
    for i, r in enumerate(rows):
        y = top + row_h * i + row_h / 2
        color = (
            T["series"][0]
            if "A100" in r["label"]
            else (T["series"][2] if "H200" in r["label"] else T["series"][1])
        )
        lo, hi = r["low"], r["high"]
        xa, xb = scale(lo), scale(max(hi, lo + 0.25))
        body.append(
            f'<rect x="{xa:.1f}" y="{y - 11:.1f}" width="{xb - xa:.1f}" '
            f'height="22" rx="4" fill="{color}" opacity="0.9">'
            f'<title>{esc(r["label"])}: {lo:g} to {hi:g} hours '
            f'({esc(r["basis"])})</title></rect>'
        )
        label = r["label"].split(" · ")
        body.append(
            text(
                x0 - 12,
                y - 3,
                " · ".join(label[:2]),
                size=12,
                anchor="end",
                fill=T["ink"],
                weight=600,
            )
        )
        body.append(text(x0 - 12, y + 13, label[2], size=11, anchor="end"))
        val = f"{lo:g} h" if lo == hi else f"{lo:g} to {hi:g} h"
        body.append(text(xb + 8, y + 4, val, size=12, fill=T["ink"]))
    return svg(
        "cost",
        "Hours to train one cartridge",
        "Horizontal bars of wall-clock hours per cartridge on one GPU. The "
        "Cartridges at Scale recipe takes 16.6 to 23.5 hours on an A100 and a projected "
        "6.2 to 8.8 hours on an H100; the 240-update recipe takes 5.0 hours on an "
        "A100 and 1.9 to 2.2 hours on an H100; the 14B reader takes 4.1 to 4.2 "
        "hours on an H100 and the 36B reader 8.8 to 9.0 hours on an H200.",
        body,
        height=height,
    )


def fig_noise(d):
    ns = d["noise_scale"]
    cats = ["start"] + ns["checkpoints"]
    ax = Axes(0, len(cats) - 1, 1, 500, ylog=True)
    cb = ns["critical_batch"]
    body = [
        f'<rect x="{ax.px0}" y="{ax.y(cb["high"]):.1f}" width="{ax.px1 - ax.px0}" '
        f'height="{ax.y(cb["low"]) - ax.y(cb["high"]):.1f}" fill="{T["series"][2]}" '
        'opacity="0.12"><title>Critical batch: about 200 sequences, '
        "resolution 100 to 400</title></rect>"
    ]
    body += grid_y(ax, [1, 2, 5, 10, 20, 50, 100, 200, 500], lambda v: f"{v:g}")
    body += hline(ax, cb["center"], ("critical batch", "about 200"), at="margin")
    body += hline(
        ax, ns["recipe_batch"], ("Cartridges at Scale", "batch, 128"), at="margin"
    )
    body += axis_x(
        ax,
        range(len(cats)),
        lambda i: cats[i],
        "Training checkpoint (optimizer updates)",
    )
    body.append(axis_y_label(ax, "Gradient noise scale, packed sequences (log)"))
    items = []
    for i, (p, vals) in enumerate(ns["patients"].items()):
        color = T["series"][i]
        pts = [(ax.x(j + 1), ax.y(v)) for j, v in enumerate(vals)]
        body.append(polyline(pts, color))
        for j, (x, y) in enumerate(pts):
            body.append(
                marker(x, y, color, f"patient {p}, update {cats[j + 1]}: {vals[j]}")
            )
        items.append((color, f"patient {p}", False))
    lo, hi = ns["native_start_range"]
    x = ax.x(0)
    body.append(
        f'<line x1="{x:.1f}" y1="{ax.y(lo):.1f}" x2="{x:.1f}" y2="{ax.y(hi):.1f}" '
        f'stroke="{T["ink"]}" stroke-width="6" stroke-linecap="round" opacity="0.8">'
        f"<title>native start, all four patients: {lo} to {hi}</title></line>"
    )
    body.append(
        text(x + 10, ax.y(2.5) + 4, "native start: 2 to 3", size=11, fill=T["ink"])
    )
    for p, v in ns["fitted_start"].items():
        color = T["series"][list(ns["patients"]).index(p)]
        body.append(
            marker(
                x, ax.y(v), color, f"fitted start, patient {p}: {v}", hollow=True, r=5.5
            )
        )
    body.append(
        text(
            x + 10,
            ax.y(8.2) + 4,
            "fitted start: 7 to 10 (hollow)",
            size=11,
            fill=T["ink"],
        )
    )
    body += legend(items)
    return svg(
        "noise",
        "Gradient noise scale of cartridge training on four patient records",
        "Line chart on a log axis. From update 60 to the end the Adam-preconditioned "
        "noise scale of all four patients stays between 56 and 345 sequences, around "
        "a shaded band from 100 to 400 with the Cartridges at Scale batch of 128 just below its "
        "center of 200. At the start the native scale is 2 to 3 sequences and the "
        "fitted start 7 to 10.",
        body,
    )


def fig_matched(d):
    m = d["matched_tokens"]
    seqs = m["sequences"]
    ax = Axes(0, 7680, 0.016, 0.032)
    body = grid_y(ax, [0.016, 0.020, 0.024, 0.028, 0.032], lambda v: f"{v:.3f}")
    body += axis_x(
        ax,
        [0, 1920, 3840, 5760, 7680],
        lambda v: f"{v:,}",
        "Packed sequences seen (equal tokens)",
    )
    body.append(axis_y_label(ax, "Held-out loss, patient 01 (lower is better)"))
    body += hline(
        ax, m["control_final"], f"batch 128 final: {m['control_final']:.6f}", at="left"
    )
    styles = {
        "batch 128 at 0.1, order 1": (T["series"][0], False),
        "batch 128 at 0.1, order 2": (T["series"][0], True),
        "batch 128 at 0.035, order 1": (T["series"][3], False),
        "batch 32 at 0.035, order 1": (T["series"][1], False),
        "batch 32 at 0.035, order 2": (T["series"][1], True),
    }
    items = []
    for name, vals in m["curves"].items():
        color, dashed = styles[name]
        pts = [(ax.x(s), ax.y(min(v, 0.032))) for s, v in zip(seqs, vals)]
        body.append(polyline(pts, color, dashed))
        for s, v, (x, yy) in zip(seqs, vals, pts):
            body.append(
                marker(x, yy, color, f"{name}, {s:,} sequences: {v:.6f}", r=3.5)
            )
        items.append((color, name, dashed))
    for k, (order, s) in enumerate(m["crossing_sequences"].items()):
        x = ax.x(s)
        body.append(
            f'<line x1="{x:.1f}" y1="{ax.py1}" x2="{x:.1f}" y2="{ax.py0}" '
            f'stroke="{T["series"][1]}" stroke-width="1" stroke-dasharray="2 4" opacity="0.8"/>'
        )
        body.append(
            text(
                x + 5,
                ax.py1 + 16 + 16 * k,
                f"batch 32 reaches it at {s:,} ({order})",
                size=11,
                fill=T["ink"],
            )
        )
    body += legend(items)
    return svg(
        "matched",
        "Batch 32 reaches the batch-128 loss with half the tokens",
        "Line chart of held-out loss against packed sequences seen. Both batch-32 "
        "runs at rate 0.035 fall below the batch-128 final loss of 0.017825 at "
        "3,200 and 3,840 sequences out of 7,680, and end at 0.017008 and 0.017156. "
        "The batch-128 control at the low rate 0.035 only reaches that loss at the "
        "very end, so the gain is a batch effect, not a rate effect.",
        body,
    )


def fig_rate(d):
    rb = d["rate_bracket"]
    ax = Axes(0.006, 0.16, 0.0166, 0.0182, xlog=True)
    body = grid_y(ax, [0.0166, 0.0170, 0.0174, 0.0178, 0.0182], lambda v: f"{v:.4f}")
    body += axis_x(
        ax,
        [0.0098, 0.03, 0.035, 0.06, 0.1],
        lambda v: f"{v:g}",
        "Peak learning rate (log)",
    )
    body.append(axis_y_label(ax, "Held-out loss after 7,680 sequences"))
    colors = {8: T["series"][0], 32: T["series"][1], 128: T["series"][2]}
    items = [(colors[b], f"batch {b}", False) for b in (8, 32, 128)]
    body += legend(
        items
        + [(T["muted"], "hollow: second data order; triangle: above the axis", False)]
    )
    jitter = {8: -7, 32: 0, 128: 7}
    for r in rb["runs"]:
        color = colors[r["batch"]]
        hollow = r["order"] == 2
        x = ax.x(r["rate"]) + jitter[r["batch"]]
        title = (
            f"batch {r['batch']} at {r['rate']:g}, order {r['order']}: {r['loss']:.5f}"
        )
        if r["label"]:
            title += f", {r['label']}"
        if r["loss"] > ax.y1:
            y = ax.py1 + 8
            body.append(triangle(x, y, color, title + " (above the axis)"))
            short = "diverged" if r.get("diverged") else "late jump"
            anchor = "end" if r.get("diverged") else "start"
            dx = -10 if anchor == "end" else 10
            body.append(
                text(
                    x + dx,
                    y + 4,
                    f"{short}, {r['loss']:.3f}",
                    size=11,
                    fill=T["ink"],
                    anchor=anchor,
                )
            )
            continue
        y = ax.y(r["loss"])
        body.append(marker(x, y, color, title, r=6, hollow=hollow))
        if r["label"] and r["order"] == 1:
            body.append(text(x + 12, y + 4, r["label"], size=11, fill=T["ink"]))
    return svg(
        "rate",
        "The learning rate barely depends on the batch between 8 and 32",
        "Scatter of final held-out loss against peak learning rate on a log axis, "
        "one color per batch. Batch 8 at the formula rate 0.0098 ends at 0.01745 "
        "and 0.01752; at 0.03 it ends at 0.01686 and 0.01705, the lowest points; "
        "at 0.06 one order diverges. Batch 32 is flat from 0.035 to 0.06 and worse "
        "at 0.1. Batch 128 at 0.1 and at 0.035 ends near 0.0177 and 0.0178.",
        body,
    )


def fig_sched(d):
    s = d["schedules"]
    seqs = s["sequences"]
    ax = Axes(0, 7680, 0.0165, 0.029)
    body = grid_y(
        ax, [0.017, 0.019, 0.021, 0.023, 0.025, 0.027, 0.029], lambda v: f"{v:.3f}"
    )
    body += axis_x(
        ax,
        [640, 1920, 3840, 5760, 7680],
        lambda v: f"{v:,}",
        "Packed sequences seen (equal tokens, equal wall time)",
    )
    body.append(axis_y_label(ax, "Held-out loss, patient 01, order 1"))
    items = []
    for i, (name, vals) in enumerate(s["curves"].items()):
        color = T["series"][i]
        dashed = name.startswith("schedule")
        pts = [(ax.x(q), ax.y(v)) for q, v in zip(seqs, vals)]
        body.append(polyline(pts, color, dashed))
        for q, v, (x, y) in zip(seqs, vals, pts):
            body.append(marker(x, y, color, f"{name}, {q:,} sequences: {v:.5f}"))
        items.append((color, name, dashed))
    body += legend(items)
    return svg(
        "sched",
        "A batch that grows during training does not help",
        "Line chart of held-out loss against sequences for fixed batches 128, 32 "
        "and 8 and two growing schedules at the flat rate 0.035. Fixed 8 ends "
        "lowest at 0.01686, fixed 32 and the 8-16-32 schedule tie at 0.01703 and "
        "0.01706, the noise-scale schedule 4-16-32-80-160 ends at 0.01817, above "
        "fixed 128 at 0.01774.",
        body,
    )


def fig_accuracy(d):
    a = d["accuracy_equal_packs"]
    packs = a["packs"]
    ax = Axes(2000, 10000, 0.50, 0.85)
    body = grid_y(
        ax,
        [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85],
        lambda v: f"{100 * v:.0f}%",
    )
    body += axis_x(
        ax, packs, lambda v: f"{v:,}", "Packs of 8,192 tokens seen (equal tokens)"
    )
    body.append(axis_y_label(ax, "Development-panel accuracy, four runs"))
    styles = [
        (T["series"][0], False),
        (T["series"][0], True),
        (T["series"][1], False),
        (T["series"][1], True),
    ]
    items = []
    for (name, vals), (color, dashed) in zip(a["arms"].items(), styles):
        pts = [(ax.x(p), ax.y(v)) for p, v in zip(packs, vals)]
        body.append(polyline(pts, color, dashed))
        for p, v, (x, y) in zip(packs, vals, pts):
            body.append(marker(x, y, color, f"{name}, {p:,} packs: {100 * v:.1f}%"))
        body.append(
            text(
                pts[-1][0] + 10,
                pts[-1][1] + 4,
                f"{100 * vals[-1]:.1f}%",
                size=12,
                fill=T["ink"],
                weight=600,
            )
        )
        items.append((color, name, dashed))
    body += legend(items)
    return svg(
        "accuracy",
        "At equal tokens, batch 10 scores higher than batch 40",
        "Line chart of development-panel accuracy against packs seen for four "
        "arms. Keys and values at batch 10 rise from 64.3% to 79.2%; at batch 40 "
        "from 65.4% to 72.5%. Values-only arms track 2 to 3 points below their "
        "keys-and-values arm at each batch.",
        body,
    )


# ---------------------------------------------------------------------------
# cartridges-vs-stores.html, the cross-reader section


def fig_readers(d):
    ax = Axes(0.15, 8, 0.30, 0.92, xlog=True)
    body = grid_y(ax, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], lambda v: f"{100 * v:.0f}%")
    body += axis_x(
        ax,
        [0.2, 0.385, 0.5, 0.77, 1, 2, 4, 6],
        lambda v: f"{v:g}×",
        "Store budget as a multiple of the cartridge's 16-bit bytes (log)",
    )
    body.append(axis_y_label(ax, "Answer accuracy, four records"))
    items = []
    for i, r in enumerate(d["readers"]):
        color = T["series"][i]
        pts = [(ax.x(b), ax.y(v)) for b, v in r["store"]]
        body.append(polyline(pts, color))
        for (b, v), (x, y) in zip(r["store"], pts):
            body.append(
                marker(
                    x,
                    y,
                    color,
                    f"{r['name']}, KVzip+ store at {b:g}× the cartridge bytes: {100 * v:.1f}%",
                )
            )
        for b, v in r.get("cartridge", []):
            x, y = ax.x(b), ax.y(v)
            body.append(
                f'<rect x="{x - 6:.1f}" y="{y - 6:.1f}" width="12" height="12" rx="2" '
                f'fill="{T["surface"]}" stroke="{color}" stroke-width="2.5">'
                f'<title>{esc(r["name"])}, trained cartridge at {b:g}×: {100 * v:.1f}%</title></rect>'
            )
        yw = ax.y(r["whole"])
        body.append(
            f'<line x1="{ax.px1 - 40}" y1="{yw:.1f}" x2="{ax.px1}" y2="{yw:.1f}" '
            f'stroke="{color}" stroke-width="3" stroke-dasharray="3 3">'
            f'<title>{esc(r["name"])}, whole record: {100 * r["whole"]:.1f}%</title></line>'
        )
        items.append((color, r["name"], False))
    wholes = sorted((r["whole"], i) for i, r in enumerate(d["readers"]))
    ylab = None
    for v, i in wholes:
        y = ax.y(v) + 4
        if ylab is not None and ylab - y < 13:
            y = ylab - 13
        ylab = y
        name = d["readers"][i]["name"]
        body.append(
            text(ax.px1 + 6, y, f"{100 * v:.1f}% {name}", size=10, fill=T["ink"])
        )
    body += legend(
        items
        + [
            (
                T["muted"],
                "squares: trained cartridges; dashes at right: whole record",
                False,
            )
        ]
    )
    return svg(
        "readers",
        "Store accuracy against budget on four readers",
        "Line chart on a log budget axis. The two Qwen readers reach their whole-record "
        "accuracy by 0.77 times the cartridge's bytes; Seed-OSS-36B does the same at "
        "0.77 after a steep rise from 0.385. gpt-oss-20b stays near its no-record "
        "level up to 1 times the bytes and only approaches the whole record at 4 "
        "times. Hollow squares mark the trained cartridges where one exists.",
        body,
    )


# ---------------------------------------------------------------------------
# kv-cache-sharing.html, the attention-cache rotation test


def fig_platos_cache(d):
    cells = d["cells"]
    n = len(cells)
    row_h = 44
    height = TOP + row_h * n + BOTTOM
    ax = Axes(0, 3.2, 0, n, height=height)
    ax.px0 = 200
    body = []
    for v in (0, 0.5, 1, 1.5, 2, 2.5, 3):
        x = ax.x(v)
        body.append(
            f'<line x1="{x:.1f}" y1="{TOP}" x2="{x:.1f}" y2="{TOP + row_h * n}" '
            f'stroke="{T["line"]}" stroke-width="1"/>'
        )
        body.append(text(x, TOP + row_h * n + 22, f"{v:g}", anchor="middle"))
    body.append(
        text(
            (ax.px0 + ax.px1) / 2,
            height - 14,
            "Excess loss of the translated cache, nats per token (lower is better)",
            size=13,
            anchor="middle",
        )
    )
    x_margin = ax.x(d["margin"])
    body.append(
        f'<line x1="{x_margin:.1f}" y1="{TOP - 8}" x2="{x_margin:.1f}" y2="{TOP + row_h * n}" '
        f'stroke="{T["ink"]}" stroke-width="1" stroke-dasharray="4 4" opacity="0.7"/>'
    )
    body.append(
        text(
            x_margin + 5,
            TOP - 12,
            f"registered margin {d['margin']:g}",
            size=11,
            fill=T["ink"],
        )
    )
    for i, c in enumerate(cells):
        y = TOP + row_h * i + row_h / 2
        body.append(
            text(
                ax.px0 - 10,
                y - 2,
                c["direction"],
                size=12,
                anchor="end",
                fill=T["ink"],
                weight=600,
            )
        )
        body.append(
            text(
                ax.px0 - 10,
                y + 13,
                f"{c['prefix']:,} tokens · native {c['native']}/256",
                size=11,
                anchor="end",
            )
        )
        for k, (key, color, label) in enumerate(
            (
                ("rotation", T["series"][0], "rotation"),
                ("ridge", T["series"][1], "ridge map"),
            )
        ):
            lo, mid, hi = c[key]["interval"][0], c[key]["nll"], c[key]["interval"][1]
            yy = y - 7 + 14 * k
            body.append(
                f'<line x1="{ax.x(lo):.1f}" y1="{yy:.1f}" x2="{ax.x(hi):.1f}" y2="{yy:.1f}" '
                f'stroke="{color}" stroke-width="2" opacity="0.8"/>'
            )
            body.append(
                marker(
                    ax.x(mid),
                    yy,
                    color,
                    f"{c['direction']} at {c['prefix']:,} tokens, {label}: excess loss {mid:.3f} [{lo:.3f}, {hi:.3f}], retrieval {c[key]['retrieval']}/256",
                    r=4.5,
                )
            )
        body.append(
            text(
                ax.x(max(c["rotation"]["interval"][1], c["ridge"]["interval"][1])) + 10,
                y + 4,
                f"lookup {c['rotation']['retrieval']} · {c['ridge']['retrieval']} of 256",
                size=11,
                fill=T["ink"],
            )
        )
    body += legend(
        [
            (T["series"][0], "centered rotation and scale (Plato's Key)", False),
            (T["series"][1], "ridge map, development-selected", False),
        ],
        y=TOP - 36,
    )
    return svg(
        "platos-cache",
        "A rotation does not carry an attention cache between models",
        "Dot plot of the excess next-token loss of a translated attention cache for "
        "six directed model pairs at two prefix lengths, with paired bootstrap "
        "intervals. Every value is above the registered margin of 0.10 nats per "
        "token; the smallest is 0.149 for Llama 8B to 3B. Record lookups with the "
        "translated cache are 0 to 22 of 256 against 238 to 256 for the native cache.",
        body,
        height=height,
    )


PAGES = [
    {
        "theme": "frontier",
        "page": DOCS / "cartridges-optimal-training.html",
        "block": "figure-data",
        "figures": {
            "speedup": fig_speedup,
            "cost": fig_cost,
            "noise": fig_noise,
            "matched": fig_matched,
            "accuracy": fig_accuracy,
            "rate": fig_rate,
            "sched": fig_sched,
        },
    },
    {
        "theme": "frontier",
        "page": DOCS / "cartridges-vs-stores.html",
        "block": "reader-records",
        "figures": {"readers": fig_readers},
    },
    {
        "theme": "sharing",
        "page": DOCS / "kv-cache-sharing.html",
        "block": "cache-rotation-records",
        "figures": {"platos-cache": fig_platos_cache},
    },
]


def page_data(page_path: Path, block: str) -> dict:
    """Read the page's own JSON block, the one source of its numbers."""
    m = re.search(
        rf'<script id="{block}" type="application/json">\n(.*?)\n</script>',
        page_path.read_text(),
        re.S,
    )
    if not m:
        raise SystemExit(f"{page_path.name}: no JSON block {block}")
    return json.loads(m.group(1))


def inline(page_path: Path, name: str, body: str) -> bool:
    page = page_path.read_text()
    pattern = re.compile(rf"(<!-- fig:{name} -->)(.*?)(<!-- /fig:{name} -->)", re.S)
    if not pattern.search(page):
        return False
    page = pattern.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", page)
    page_path.write_text(page)
    return True


def main():
    global T
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preview", type=Path, help="also write standalone SVGs here")
    args = parser.parse_args()
    for spec in PAGES:
        T = THEMES[spec["theme"]]
        data = page_data(spec["page"], spec["block"])
        for name, fn in spec["figures"].items():
            body = fn(data)
            if args.preview:
                args.preview.mkdir(parents=True, exist_ok=True)
                out = body
                for var, hexval in T["preview"].items():
                    out = out.replace(var, hexval)
                out = re.sub(
                    r"(</desc>\n)",
                    rf'\1<rect width="100%" height="100%" fill="{T["preview"][T["surface"]]}"/>\n',
                    out,
                    count=1,
                ).replace('class="fig"', 'style="font-family:sans-serif"')
                (args.preview / f"{name}.svg").write_text(out + "\n")
            if not inline(spec["page"], name, body):
                print(f"{spec['page'].name}: no markers for {name}")
            else:
                print(f"{spec['page'].name}: {name}")


if __name__ == "__main__":
    main()
