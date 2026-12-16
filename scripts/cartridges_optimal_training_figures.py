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

# The knlp pages built on kv-frontier.css use --ink/--muted/--line and their
# own series colors. The KV-cache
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
# Cartridge training. The small canvas keeps labels legible in a two-column
# layout. The first set of charts shares one scale across all three budgets.
SMALL = "var(--small)"
LARGE = "var(--large)"
WARN = "var(--warn)"
ACCENT = "var(--accent)"


def label(x, y, value, color=None, anchor="start", size=16, weight=500):
    return text(x, y, value, size, anchor, color, weight)


def rule(x1, y1, x2, y2, color=None, width=1, dash=""):
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{color or T["line"]}" stroke-width="{width}"{dashed}/>'
    )


def square(x, y, color, title):
    return (
        f'<rect x="{x - 5:.2f}" y="{y - 5:.2f}" width="10" height="10" '
        f'rx="1.5" fill="{color}"><title>{esc(title)}</title></rect>'
    )


def fig_records(d, name, candidate, control):
    records = d["a100"]["records"]
    budget = d["a100"]["sequences"]
    body = [label(2, 19, "Record"), label(498, 19, "Δ pts", anchor="end")]

    def x(v):
        return 90 + (v - 0.60) * 920

    for i in range(60, 91, 10):
        pos = x(i / 100)
        body += [label(pos, 19, f"{i}%", anchor="middle"), rule(pos, 34, pos, 235)]
    description = [
        f"Batch 32 at {budget[candidate]:,} sequences compared with "
        f"batch 128 at {budget[control]:,} sequences."
    ]
    for i, (patient, rec) in enumerate(records.items()):
        y = 59 + 50 * i
        a, b = rec["128"][control], rec["32"][candidate]
        offset = 6 if abs(x(a) - x(b)) < 13 else 0
        diff = (b - a) * 100
        change = f"{diff:+.1f}".replace("-", "−")
        description.append(f"Record {patient} from {a:.1%} to {b:.1%}.")
        body += [
            label(4, y + 6, patient, T["ink"], size=18, weight=650),
            rule(x(a), y + offset, x(b), y - offset, SMALL if b >= a else WARN, 3),
            square(x(a), y + offset, LARGE, f"Batch 128 · {a:.2%}"),
            marker(x(b), y - offset, SMALL, f"Batch 32 · {b:.2%}", 7),
            label(498, y + 6, change, SMALL if b >= a else WARN, "end", 18, 650),
        ]
        for value, color, left in [(a, LARGE, a <= b), (b, SMALL, b < a)]:
            body.append(label(x(value) + (-12 if left else 12), y + 6, f"{value:.1%}",
                              color, "end" if left else "start", 17, 600))
    return svg(name, "Answer accuracy by record", " ".join(description), body, 500, 241)


def fig_timing(d):
    """Use the same first-crossing rule for both batches in each pair."""
    runs = d["accuracy_equal_packs"]
    times = runs["kv_times_seconds"]
    end = str(runs["packs"][-1])
    body = [label(1, 19, "Record / seed"), label(497, 19, "Batch 10", anchor="end")]
    desc = []
    for i, (pair, result) in enumerate(runs["kv_crossings"].items()):
        record, seed = pair.split("_")
        y = 57 + i * 59
        def first_hit(curve):
            return next((n for n, score in zip(runs["packs"], curve)
                         if score >= result["target"]), None)

        baseline_step = first_hit(result["baseline_curve"])
        control = times[f"{record}_KV40_{seed}"][str(baseline_step)] / 60
        candidate = times[f"{record}_KV10_{seed}"]
        step = first_hit(result["curve"])
        name = f"{record[1:]} / {seed[1:]}"
        body.append(label(1, y + 6, name, T["ink"], size=17, weight=650))
        if step is None:
            desc.append(f"{name} batch 10 did not match the target in {candidate[end] / 60:.1f} minutes.")
            body += [
                label(124, y - 4, "Target missed", WARN, size=16, weight=600),
                label(498, y + 5, "—", WARN, "end", 19),
            ]
        else:
            minutes = candidate[str(step)] / 60
            outcome = "Same check" if step == baseline_step else (
                "Earlier" if step < baseline_step else "Later"
            )
            desc.append(f"{name} batch 10 first matched at {minutes:.1f} minutes.")
            body += [
                rule(125, y - 10, 125 + minutes * 1.56, y - 10, SMALL, 10),
                label(133 + minutes * 1.56, y - 4, f"{minutes:.1f}", SMALL, size=16, weight=650),
                label(498, y + 6, outcome, SMALL if step < baseline_step else T["muted"],
                      "end", 16, 600),
            ]
        desc.append(f"Batch 40 first matched at {control:.1f} minutes.")
        body += [
            rule(125, y + 11, 125 + control * 1.56, y + 11, LARGE, 10),
            label(133 + control * 1.56, y + 17, f"{control:.1f}", LARGE, size=16, weight=650),
        ]
        if i < len(runs["kv_crossings"]) - 1:
            body.append(rule(1, y + 30, 498, y + 30))
    return svg("timing", "H100 minutes to match answer accuracy", " ".join(desc),
               body, 500, 270)


def fig_matched(d):
    run = d["matched_tokens"]
    target = run["control_final"]
    seqs = run["sequences"]
    start = seqs.index(1920)

    def x(n):
        return 72 + (n - seqs[start]) / (seqs[-1] - seqs[start]) * 396

    def y(v):
        return 211 - (v - .017) * 23500

    body = []
    for v in [.017, .019, .021, .023]:
        body += [rule(72, y(v), 468, y(v)), label(62, y(v) + 5, f"{v:.3f}", anchor="end")]
    for n in seqs[start::3]:
        body.append(label(x(n), 247, f"{n:,}", anchor="middle"))
    body.append(rule(72, y(target), 468, y(target), ACCENT, 2, "5 4"))
    for batch, rate, color in [(128, "0.1", LARGE), (32, "0.035", SMALL)]:
        for order in (1, 2):
            key = f"batch {batch} at {rate}, order {order}"
            values = run["curves"][key]
            points = [(x(n), y(v)) for n, v in zip(seqs[start:], values[start:])]
            body.append(polyline(points, color, order == 2, 2.8))
            if batch == 32:
                n = run["crossing_sequences"][f"order {order}"]
                v = values[seqs.index(n)]
                body.append(marker(x(n), y(v), SMALL, f"{key} · {n:,} packs · {v:.6f}", 6, order == 2))
    return svg("matched", "Held-out loss by packed sequences seen",
               f"From 1,920 sequences onward. Batch 32 first clears {target:.6f} "
               "at 3,200 and 3,840 sequences. The second order uses dashed lines.",
               body, 500, 261)


def fig_accuracy(d):
    a = d["accuracy_equal_packs"]
    packs = a["packs"]
    body = []
    desc = ["Packs seen " + ", ".join(str(n) for n in packs) + "."]

    def y(v):
        return 225 - (v - .60) * 930

    for value in [.60, .65, .70, .75, .80]:
        body += [rule(58, y(value), 396, y(value)),
                 label(48, y(value) + 5, f"{value:.0%}", anchor="end")]
    for i, n in enumerate(packs):
        body.append(label(63 + 110 * i, 257, f"{n:,}", anchor="middle"))
    for batch, color in [(40, LARGE), (10, SMALL)]:
        key = next(k for k in a["arms"] if k.startswith(f"keys and values, batch {batch} "))
        values = a["arms"][key]
        desc.append(f"Batch {batch} scores " + ", ".join(f"{v:.1%}" for v in values) + ".")
        pts = [(63 + i * 110, y(v)) for i, v in enumerate(values)]
        body.append(polyline(pts, color, width=3.5))
        for (x, yy), n, v in zip(pts, packs, values):
            tip = f"Batch {batch} · {n:,} packs · {v:.1%}"
            body.append(square(x, yy, color, tip) if batch == 40 else marker(x, yy, color, tip, 6))
        body += [label(410, pts[-1][1] - 6, f"Batch {batch}", color),
                 label(410, pts[-1][1] + 17, f"{values[-1]:.1%}", color, size=20, weight=700)]
    return svg("accuracy", "H100 development accuracy by packs seen", " ".join(desc),
               body, 500, 270)


def fig_noise(d):
    ns = d["noise_scale"]
    body = [label(1, 19, "Record")]
    desc = ["Updates " + ", ".join(ns["checkpoints"]) + ". Brighter cells indicate larger estimates."]
    for i, tick in enumerate(ns["checkpoints"]):
        body.append(label(106 + 71 * i, 19, tick, anchor="middle"))
    for j, (patient, row) in enumerate(ns["patients"].items()):
        y = 55 + 47 * j
        desc.append(f"Record {patient} has " + ", ".join(map(str, row)) + ".")
        body.append(label(5, y + 6, patient, T["ink"], size=18, weight=600))
        for i, value in enumerate(row):
            x = 106 + 71 * i
            body.append(
                f'<rect x="{x - 33}" y="{y - 21}" width="66" height="42" rx="5" '
                f'fill="{SMALL}" fill-opacity="{value / 870:.2f}"/>'
            )
            body.append(label(x, y + 6, value, T["ink"], "middle", 18, 600))
    return svg("noise", "Adam-adjusted noise scale in packed sequences",
               " ".join(desc), body, 500, 221)


def fig_rate(d):
    runs = d["rate_bracket"]["runs"]
    body = []
    desc = []
    for i, (pos, name) in enumerate([(2, "Batch"), (146, "Peak rate"), (320, "Order 1"), (493, "Order 2")]):
        body.append(label(pos, 20, name, anchor="end" if i else "start"))
    pairs = list(dict.fromkeys((r["batch"], r["rate"]) for r in runs))
    for i, (batch, rate) in enumerate(pairs):
        row = [r for r in runs if r["batch"] == batch and r["rate"] == rate]
        y = 56 + i * 36
        if not i or batch != pairs[i - 1][0]:
            body.append(rule(2, y - 24, 498, y - 24))
        body += [label(3, y, batch, T["ink"]), label(146, y, rate, T["ink"], "end", 17)]
        for r in row:
            value = r["loss"]
            desc.append(f"Batch {batch}, rate {rate}, order {r['order']} reached {value}.")
            color = WARN if value > .02 else T["ink"]
            losses = [
                t["loss"] for t in runs
                if t["order"] == r["order"] and t["batch"] == batch
            ]
            if len(losses) > 1 and value == min(losses):
                color = SMALL
            x = 320 if r["order"] == 1 else 493
            body.append(label(x, y, f"{value:.5f}", color, "end", 18, 600))
        if len(row) == 1:
            body.append(label(493, y, "—", anchor="end"))
    return svg("rate", "Final held-out loss by learning rate", " ".join(desc), body, 500, 289)


def fig_sched(d):
    s = d["schedules"]
    body = []
    desc = []
    rows = sorted(zip(s["curves"].items(), s["end_order_2"]), key=lambda r: r[0][1][-1])

    def x(v):
        return 170 + (v - .0168) / .0016 * 307

    for t in [.017, .0175, .018]:
        body += [rule(x(t), 34, x(t), 244), label(x(t), 19, f"{t:.4f}", anchor="middle")]
    for i, ((name, curve), second) in enumerate(rows):
        y = 51 + 44 * i
        short = name.split(" at ")[0].replace("schedule ", "").replace(", ", "→").capitalize()
        body.append(label(2, y + 6, short, T["ink"], size=16))
        first = curve[-1]
        desc.append(f"{short} gave {first}" + (f" and {second}." if second else "."))
        if second is not None:
            body.append(rule(x(first), y, x(second), y, T["muted"], 2))
            body.append(marker(x(second), y, LARGE, f"Order 2 · {second}", 7, True))
        body.append(marker(x(first), y, SMALL, f"Order 1 · {first}", 5))
    return svg("sched", "Final loss at fixed and growing batches",
               " ".join(desc), body, 500, 250)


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


THEMES["training"] = {
    **THEMES["frontier"],
    "preview": {
        **THEMES["frontier"]["preview"],
        SMALL: "#76eac4",
        LARGE: "#b6bbff",
        WARN: "#ffad99",
        ACCENT: "#f6c875",
    },
}

PAGES = [
    {
        "theme": "training",
        "page": DOCS / "cartridges-optimal-training.html",
        "block": "figure-data",
        "figures": {
            "timing": fig_timing,
            "third": lambda d: fig_records(d, "third", 1, 2),
            "equal": lambda d: fig_records(d, "equal", 2, 2),
            "half": lambda d: fig_records(d, "half", 0, 1),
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
    parser.add_argument("--page", choices=[spec["page"].name for spec in PAGES],
                        help="only render this HTML file")
    args = parser.parse_args()
    for spec in PAGES:
        if args.page and spec["page"].name != args.page:
            continue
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
                raise SystemExit(f"{spec['page'].name}: no markers for {name}")
            else:
                print(f"{spec['page'].name}: {name}")


if __name__ == "__main__":
    main()
