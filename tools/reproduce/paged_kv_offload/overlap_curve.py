#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Inference that met its targets against the KV restored each second.

Usage: overlap_curve.py TABLE.json [TABLE.json ...] --out-dir DIR
                        [--attainment 0.9] [--overhead]

Each TABLE.json is the --json output of overlap_tab.py for one server
run. A window carries tags: method, tier (host, storage or gpu), offered
(the useful KV per second that was offered, in GiB), traced (0 or 1)
and control (normal or serialized). For every method, tier, load and
offered restore rate the script takes the load levels that were run
and keeps those whose attainment is at least --attainment in every
window of the level. The largest goodput among them is the maximum
sustained inference rate at that restore rate; with no such level it
is 0. Beside it stand the restore rate that completed, the part that
completed on time, and the returns that were late, still open, not
sent or failed, so a method that starves restores cannot look like a
gain for inference.

It writes curve.csv, curve.json and curve.svg to --out-dir, which
must be outside the source tree. The plot has one panel for each load
and tier. A filled marker means that at least 90% of the offered
restore volume completed on time; a hollow marker means less. Windows
with no inference load are the idle copy calibration; they go to
their own table and not on the plot. Traced windows are left out of
the curve; --overhead compares them with their untraced twins.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

# Fixed order: an engine method keeps its color whatever else is on the
# plot. The colors are one validated categorical palette, used in slot
# order; a ninth series would repeat a hue, so it is drawn in gray.
METHODS = (
    "lmcache",
    "sglang-kernel-lf",
    "sglang-direct-lf",
    "sglang-kernel-pf",
    "sglang-direct-pfd",
)
COLORS = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
PANEL_NAMES = {
    "host": "host-memory hits",
    "storage": "storage misses",
    "gpu": "KV still on the GPU, no restore",
    "side": "transport side load beside the engine",
}


def panel_of(point):
    """The panel of a point: its tier, or the side loads as their own panel."""
    return "side" if point["method"].startswith("side-") else point["tier"]


def color_map(names):
    """Colors for the series of one panel, in the fixed order of the palette."""
    ordered = [m for m in METHODS if m in names]
    ordered += sorted(set(names) - set(ordered))
    return {m: (COLORS[i] if i < len(COLORS) else MUTED) for i, m in enumerate(ordered)}


def nice_ticks(top, count=4):
    """Round tick values from 0 to at least top."""
    if top <= 0:
        return [0.0, 1.0]
    raw = top / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    n = math.ceil(top / step)
    return [step * i for i in range(n + 1)]


def med(values):
    return statistics.median(values) if values else None


def collect(paths):
    rows = []
    for path in paths:
        rows.extend(json.loads(Path(path).read_text()))
    return rows


def key_of(row):
    tags = row.get("tags") or {}
    return (
        tags.get("method", "unknown"),
        tags.get("tier", "host"),
        row["load"],
        float(tags.get("offered", row.get("restore_offered_gib_s") or 0)),
        tags.get("control", "normal"),
    )


def curve_points(rows, attainment):
    """One point per method, tier, load, control and offered rate."""
    groups = {}
    for row in rows:
        if (row.get("tags") or {}).get("traced") == "1" or not row["level"]:
            continue
        groups.setdefault(key_of(row), {}).setdefault(row["level"], []).append(row)
    points = []
    for (method, tier, load, offered, control), levels in sorted(groups.items()):
        best = None
        tried = []
        for level, wins in sorted(levels.items()):
            att = [w["attainment"] for w in wins if w["attainment"] is not None]
            entry = {
                "level": level,
                "windows": len(wins),
                "attainment_min": min(att) if att else None,
                "goodput_tok_s": med([w["goodput_tok_s"] for w in wins]),
                "inference_tok_s": med([w["inference_tok_s"] for w in wins]),
                "wins": wins,
            }
            tried.append(entry)
            ok = (
                entry["attainment_min"] is not None
                and entry["attainment_min"] >= attainment
            )
            if ok and (best is None or entry["goodput_tok_s"] > best["goodput_tok_s"]):
                best = entry
        ref = best or tried[0]
        wins = ref["wins"]
        point = {
            "method": method,
            "tier": tier,
            "load": load,
            "control": control,
            "offered_gib_s": offered,
            "max_sustained_tok_s": best["goodput_tok_s"] if best else 0.0,
            "at_level": best["level"] if best else None,
            "windows": ref["windows"],
            "attainment_min": ref["attainment_min"],
            "levels_tried": [
                {
                    k: e[k]
                    for k in ("level", "windows", "attainment_min", "goodput_tok_s")
                }
                for e in tried
            ],
            "restore_achieved_gib_s": med([w["restore_achieved_gib_s"] for w in wins]),
            "restore_on_time_gib_s": med([w["restore_on_time_gib_s"] for w in wins]),
            "restores_scheduled": sum(w["restores_scheduled"] or 0 for w in wins),
            "restores_late": sum(w["restores_late"] for w in wins),
            "restores_unfinished": sum(w["restores_unfinished"] for w in wins),
            "restores_rejected": sum(w["restores_rejected"] for w in wins),
            "restores_failed": sum(w["restores_failed"] for w in wins),
            "inference_requests": sum(w["inference_requests"] for w in wins),
        }
        points.append(point)
    return points


def idle_rows(rows):
    """Windows with no inference load: copy calibration only."""
    out = []
    for row in rows:
        tags = row.get("tags") or {}
        # A prime window only brings the conversations back into the
        # tier before the measured windows; it calibrates nothing.
        if row["level"] or tags.get("traced") == "1" or tags.get("prime") == "1":
            continue
        method, tier, _, offered, control = key_of(row)
        out.append(
            {
                "method": method,
                "tier": tier,
                "control": control,
                "offered_gib_s": offered,
                "restore_achieved_gib_s": row["restore_achieved_gib_s"],
                "restore_on_time_gib_s": row["restore_on_time_gib_s"],
                "restores_scheduled": row["restores_scheduled"],
                "restores_late": row["restores_late"],
                "restores_unfinished": row["restores_unfinished"],
                "restores_rejected": row["restores_rejected"],
                "restores_failed": row["restores_failed"],
                "return_first_token_median_s": row.get("ttft_median_s"),
                "return_first_token_n": row.get("ttft_n"),
            }
        )
    return out


def overhead(rows):
    """Traced windows against untraced windows of the same cell."""
    cells = {}
    for row in rows:
        traced = (row.get("tags") or {}).get("traced", "0")
        cells.setdefault(key_of(row) + (row["level"],), {}).setdefault(
            traced, []
        ).append(row)
    out = []
    for cell, by in sorted(cells.items()):
        if "0" not in by or "1" not in by:
            continue

        def m(rows_, field):
            return med([r[field] for r in rows_ if r.get(field) is not None])

        entry = {
            "method": cell[0],
            "tier": cell[1],
            "load": cell[2],
            "offered_gib_s": cell[3],
            "control": cell[4],
            "level": cell[5],
            "windows_untraced": len(by["0"]),
            "windows_traced": len(by["1"]),
        }
        for field in (
            "goodput_tok_s",
            "inference_tok_s",
            "ttft_median_s",
            "itl_out_median_s",
        ):
            a, b = m(by["0"], field), m(by["1"], field)
            entry[field + "_untraced"] = a
            entry[field + "_traced"] = b
            entry[field + "_ratio"] = b / a if a and b is not None else None
        out.append(entry)
    return out


def svg_plot(points, attainment, targets):
    """Small multiples: one panel for each load and each tier or side load.

    Every panel has its own legend, because the engines and the side
    loads are different series. A line is 2 px; a marker is filled when
    at least 90% of the offered restore volume was on time. Every value
    is also in curve.csv, and each marker has a tooltip.
    """
    loads = sorted({p["load"] for p in points})
    order = ["host", "storage", "gpu", "side"]
    panels = [t for t in order if any(panel_of(p) == t for p in points)]
    panels += sorted({panel_of(p) for p in points} - set(panels))
    pw, ph, sh = 330, 200, 44
    left, top, gap_x, gap_y = 74, 64, 84, 150
    width = max(760, left + len(panels) * (pw + gap_x))
    height = top + len(loads) * (ph + sh + gap_y) + 40
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="system-ui, -apple-system, '
        '\'Segoe UI\', sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="{left}" y="24" font-size="15" fill="{INK}">Inference that met its '
        "targets, against the KV restored each second</text>",
    ]
    xmax = max([p["offered_gib_s"] for p in points] + [1.0])
    xticks = sorted({p["offered_gib_s"] for p in points})
    for li, load in enumerate(loads):
        for ti, panel in enumerate(panels):
            mine = [
                p
                for p in points
                if p["load"] == load
                and panel_of(p) == panel
                and p["control"] == "normal"
            ]
            if not mine:
                continue
            colors = color_map({p["method"] for p in mine})
            yticks = nice_ticks(max(p["max_sustained_tok_s"] for p in mine))
            ymax = yticks[-1]
            ox = left + ti * (pw + gap_x)
            oy = top + li * (ph + sh + gap_y) + 46

            def sx(v):
                return ox + v / xmax * pw

            def sy(v):
                return oy + ph - v / ymax * ph

            out.append(
                f'<text x="{ox}" y="{oy - 44}" fill="{INK}" font-size="13">{load} load, '
                f"{PANEL_NAMES.get(panel, panel)}</text>"
            )
            # The legend of this panel, wrapped to its width.
            lx, ly = ox, oy - 26
            for method, color in colors.items():
                span = 34 + 6.6 * len(method)
                if lx + span > ox + pw + gap_x - 10 and lx > ox:
                    lx, ly = ox, ly + 15
                out.append(
                    f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{color}" '
                    f'stroke-width="2" stroke-linecap="round"/><circle cx="{lx + 9}" cy="{ly - 4}" '
                    f'r="4" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>'
                    f'<text x="{lx + 24}" y="{ly}" fill="{MUTED}" font-size="11">{method}</text>'
                )
                lx += span
            for v in yticks:
                out.append(
                    f'<line x1="{ox}" y1="{sy(v):.1f}" x2="{ox + pw}" y2="{sy(v):.1f}" '
                    f'stroke="{GRID}"/><text x="{ox - 6}" y="{sy(v) + 4:.1f}" fill="{MUTED}" '
                    f'text-anchor="end">{v:,.0f}</text>'
                )
            base = oy + ph + 40 + sh
            out.append(
                f'<text x="{ox - 56}" y="{oy + ph / 2:.0f}" fill="{MUTED}" '
                f'transform="rotate(-90 {ox - 56} {oy + ph / 2:.0f})" text-anchor="middle">'
                "tokens/s within targets</text>"
            )
            for v in (0.0, 1.0):
                y = base - v * sh
                out.append(
                    f'<line x1="{ox}" y1="{y:.1f}" x2="{ox + pw}" y2="{y:.1f}" stroke="{GRID}"/>'
                    f'<text x="{ox - 6}" y="{y + 4:.1f}" fill="{MUTED}" text-anchor="end">'
                    f"{v:.0f}</text>"
                )
            out.append(
                f'<text x="{ox}" y="{oy + ph + 28}" fill="{MUTED}">restored on time, as a '
                "share of the offered volume</text>"
            )
            for v in xticks:
                out.append(
                    f'<text x="{sx(v):.1f}" y="{base + 16}" fill="{MUTED}" '
                    f'text-anchor="middle">{v:g}</text>'
                )
            out.append(
                f'<text x="{ox + pw / 2:.0f}" y="{base + 34}" fill="{MUTED}" '
                'text-anchor="middle">useful KV restore offered, GiB/s</text>'
            )
            for method, color in colors.items():
                pts = sorted(
                    (p for p in mine if p["method"] == method),
                    key=lambda p: p["offered_gib_s"],
                )
                path = " ".join(
                    f'{sx(p["offered_gib_s"]):.1f},{sy(p["max_sustained_tok_s"]):.1f}'
                    for p in pts
                )
                out.append(
                    f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
                    'stroke-linejoin="round" stroke-linecap="round"/>'
                )
                share_path = []
                for p in pts:
                    offered = p["offered_gib_s"]
                    share = (
                        1.0
                        if not offered
                        else (p["restore_on_time_gib_s"] or 0) / offered
                    )
                    share = max(0.0, min(1.2, share))
                    kept = share >= 0.9
                    cx, cy = sx(offered), sy(p["max_sustained_tok_s"])
                    tip = (
                        f'{method}: {p["max_sustained_tok_s"]:.0f} tokens/s at level '
                        f'{p["at_level"]}, {p["windows"]} windows; restored on time '
                        f'{(p["restore_on_time_gib_s"] or 0):.2f} of {offered:g} GiB/s; late '
                        f'{p["restores_late"]}, open {p["restores_unfinished"]}, not sent '
                        f'{p["restores_rejected"]}, failed {p["restores_failed"]}'
                    )
                    # A surface ring keeps a marker legible on a line; a
                    # hollow marker keeps its colored outline inside it.
                    out.append(
                        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{SURFACE}"/>'
                        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{4.5 if kept else 3.5}" '
                        f'fill="{color if kept else SURFACE}" stroke="{color}" '
                        f'stroke-width="{0 if kept else 2}"><title>{tip}</title></circle>'
                    )
                    share_path.append(f"{cx:.1f},{base - share * sh:.1f}")
                out.append(
                    f'<polyline points="{" ".join(share_path)}" fill="none" stroke="{color}" '
                    'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
                )
    notes = (
        f"A request counts when its first token came within {targets[0]:g} s and the 95th "
        f"percentile of its gaps is at most {targets[1]:g} s.",
        f"A load level counts when {attainment:.0%} of its requests met both targets.",
        "Filled marker: at least 90% of the offered restore volume completed on time. "
        "Hollow marker: less.",
    )
    for i, note in enumerate(notes):
        out.append(
            f'<text x="{left}" y="{height - 40 + 15 * i}" fill="{MUTED}">{note}</text>'
        )
    out.append("</svg>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tables", nargs="+")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--attainment", type=float, default=0.9)
    ap.add_argument("--overhead", action="store_true")
    a = ap.parse_args()
    out_dir = Path(a.out_dir).resolve()
    here = Path(__file__).resolve()
    # Results do not belong beside the tools or anywhere in their checkout.
    roots = [here.parent] + [p for p in here.parents if (p / ".git").exists()]
    if any(root == out_dir or root in out_dir.parents for root in roots):
        raise SystemExit("overlap_curve.py: --out-dir must be outside the source tree")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = collect(a.tables)
    points = curve_points(rows, a.attainment)
    idle = idle_rows(rows)
    result = {"attainment": a.attainment, "points": points, "idle_calibration": idle}
    if a.overhead:
        result["tracing_overhead"] = overhead(rows)
    (out_dir / "curve.json").write_text(json.dumps(result, indent=1))
    fields = [k for k in points[0] if k != "levels_tried"] if points else []
    with open(out_dir / "curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(points)
    targets = (1.0, 0.1)
    if rows:
        targets = (rows[0]["ttft_target_s"], rows[0]["itl_target_s"])
    if points:
        (out_dir / "curve.svg").write_text(svg_plot(points, a.attainment, targets))
    for p in points:
        print(
            f'{p["method"]:18s} {p["tier"]:7s} {p["load"]:7s} {p["control"]:10s} '
            f'offered {p["offered_gib_s"]:5.2f} GiB/s: {p["max_sustained_tok_s"]:8.1f} tok/s '
            f'at level {p["at_level"]} (attainment {p["attainment_min"]}, '
            f'{p["windows"]} windows, {p["inference_requests"]} requests); restored '
            f'{(p["restore_achieved_gib_s"] or 0):.2f}, on time '
            f'{(p["restore_on_time_gib_s"] or 0):.2f} GiB/s; late {p["restores_late"]} '
            f'open {p["restores_unfinished"]} not sent {p["restores_rejected"]} '
            f'failed {p["restores_failed"]} of {p["restores_scheduled"]}'
        )
    for r in idle:
        print(
            f'idle copy calibration {r["method"]} {r["tier"]} offered '
            f'{r["offered_gib_s"]:g}: restored {r["restore_achieved_gib_s"]:.2f} GiB/s, '
            f'late {r["restores_late"]}, open {r["restores_unfinished"]}'
        )
    for e in result.get("tracing_overhead", []):
        print(
            f'tracing {e["method"]} {e["tier"]} {e["load"]} level {e["level"]} offered '
            f'{e["offered_gib_s"]:g}: goodput ratio {e["goodput_tok_s_ratio"]}, '
            f'first-token ratio {e["ttft_median_s_ratio"]} '
            f'({e["windows_traced"]} traced, {e["windows_untraced"]} untraced windows)'
        )


if __name__ == "__main__":
    main()
