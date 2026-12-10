"""Render d-paged-bench summaries without publishing raw request records."""

from __future__ import annotations

import html
import json
import math
from collections import defaultdict
from statistics import median

POLICIES = (
    ("batch", "1", "Batched descriptors", "#62dce5"),
    ("gather", "2", "Gather / scatter", "#ae94ff"),
    ("contiguous", "3", "Contiguous blocks", "#f0b65c"),
)
NATIVE_POLICIES = {
    "descriptor_batch": "batch",
    "staged_scatter": "gather",
    "block_contiguous": "contiguous",
}
COLORS = {key: color for key, _, _, color in POLICIES}
LABELS = {key: label for key, _, label, _ in POLICIES}


def esc(value):
    return html.escape(str(value), quote=True)


def numeric(value):
    """Exclude booleans, infinities and missing values from chart geometry."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def number(value, digits=3):
    if not numeric(value):
        return "—"
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.{digits}g}"


def byte_size(value):
    if not numeric(value):
        return "—"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if abs(value) < 1024 or unit == "PiB":
            return f"{number(value)} {unit}"
        value /= 1024


def fraction(value):
    return f"{number(value * 100)}%" if numeric(value) else "—"


def _at(value, *keys):
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _by_policy(simulation):
    return {row.get("paradigm"): row for row in simulation.get("results", [])}


def _total_failure_fraction(row):
    """Read new summaries; derive the same denominator for older bundles."""
    reported = row.get("total_failure_fraction")
    if numeric(reported):
        return reported
    events, completed, rejected = (
        row.get(k) for k in ("events", "completed", "rejected")
    )
    if not all(numeric(v) for v in (events, completed, rejected)) or events <= 0:
        return None
    if completed == 0:
        return rejected / events
    misses = row.get(
        "completed_deadline_miss_fraction", row.get("deadline_miss_fraction")
    )
    return (rejected + completed * misses) / events if numeric(misses) else None


def _bar_chart(title, rows, unit, caption="", formatter=None):
    """Keep labels in HTML so narrow screens do not shrink SVG text."""
    formatter = formatter or number
    finite = [row[1] for row in rows if numeric(row[1]) and row[1] >= 0]
    maximum = max(finite, default=0)
    axis_max = maximum * 1.12 if maximum else 1
    parts = [
        f'<figure class="chart"><figcaption><strong>{esc(title)}</strong></figcaption><div class="bar-chart">'
    ]
    for row in rows:
        policy, value = row[:2]
        label = row[2] if len(row) > 2 else LABELS.get(policy, policy)
        color = COLORS.get(policy, "#93a59a")
        parts.append(f'<div class="bar-row"><span class="bar-name">{esc(label)}</span>')
        parts.append(
            f'<svg viewBox="0 0 100 22" preserveAspectRatio="none" role="img" aria-label="{esc(label)}: {esc(formatter(value))} {esc(unit)}"><title>{esc(label)}: {esc(formatter(value))} {esc(unit)}</title>'
        )
        for x in (0, 25, 50, 75, 100):
            parts.append(
                f'<line x1="{x}" x2="{x}" y1="0" y2="22" class="grid" vector-effect="non-scaling-stroke"/>'
            )
        if numeric(value) and value >= 0:
            parts.append(
                f'<rect x="0" y="2" width="{value / axis_max * 100:.5f}" height="18" rx="1" fill="{color}"/>'
            )
            label_value = formatter(value)
        else:
            label_value = "No sample"
        parts.append(f'</svg><span class="bar-value">{esc(label_value)}</span></div>')
    parts.append('<div class="bar-axis"><span>' + esc(unit) + "</span><div>")
    for i in range(3):
        parts.append(f"<span>{esc(number(axis_max * i / 2))}</span>")
    parts.append("</div><span></span></div></div>")
    if caption:
        parts.append(f'<p class="caption">{esc(caption)}</p>')
    parts.append("</figure>")
    return "".join(parts)


def _metric_table(rows, metrics, caption):
    parts = [
        f'<div class="table-scroll"><table><caption>{esc(caption)}</caption><thead><tr><th scope="col">Quantity</th>'
    ]
    for policy, numeral, label, _ in POLICIES:
        parts.append(f'<th scope="col" class="{policy}">{numeral}. {esc(label)}</th>')
    parts.append("</tr></thead><tbody>")
    for label, key, formatter in metrics:
        parts.append(f'<tr><th scope="row">{esc(label)}</th>')
        for policy, _, _, _ in POLICIES:
            value = rows.get(policy, {}).get(key)
            parts.append(f"<td>{esc(formatter(value))}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def _case_panel(case, index):
    simulation = case.get("simulation", {})
    config = simulation.get("config", {})
    geometry = config.get("geometry", {})
    workload = config.get("workload", {})
    layout = config.get("layout", {})
    rows = _by_policy(simulation)
    context = workload.get("initial_context_tokens")
    retained = geometry.get("kv_bytes_per_token")
    if retained is None:
        fields = [
            geometry.get(key)
            for key in (
                "layers",
                "kv_heads",
                "head_dim",
                "key_bytes",
                "value_bytes",
                "tensor_parallel",
            )
        ]
        if all(numeric(value) for value in fields) and fields[-1] > 0:
            layers, heads, dim, key_bytes, value_bytes, tp = fields
            retained = layers * heads * dim * (key_bytes + value_bytes) / tp
    parts = [
        f'<article class="case-panel" id="case-{index}"{" hidden" if index else ""}>'
    ]
    parts.append(f'<h3>{esc(case.get("name", "Scenario " + str(index + 1)))}</h3>')
    if case.get("description"):
        parts.append(f'<p>{esc(case["description"])}</p>')
    chips = (
        f"{number(context)} initial tokens",
        f"{byte_size(retained)} / token",
        f"{fraction(workload.get('active_fraction'))} selected",
        str(workload.get("selection", "selection unspecified")),
        f"{number(workload.get('sessions'))} sessions",
        f"{number(workload.get('tool_wait_p50_s'))} s tool-gap p50",
        f"{number(workload.get('user_wait_p50_s'))} s user-gap p50",
        f"{number(workload.get('prefetch_notice_s'))} s prefetch notice",
        f"{number(workload.get('deadline_s'))} s deadline",
        f"{number(layout.get('page_tokens'))}-token pages",
        (
            f"Storage tokens: 1/2 use {number(layout.get('page_tokens'))}; 3 uses {number(layout.get('contiguous_block_tokens'))}"
            if layout.get("storage_mode") == "coupled"
            else f"{number(layout.get('storage_object_tokens'))}-token storage units"
        ),
        f"{layout.get('storage_mode', 'unspecified')} storage units",
    )
    parts.append(
        '<div class="chips">'
        + "".join(f"<span>{esc(chip)}</span>" for chip in chips)
        + "</div>"
    )
    parts.append('<div class="chart-grid">')
    parts.append(
        _bar_chart(
            "Projected p95 restore wait",
            [
                (
                    key,
                    (
                        v * 1000
                        if numeric(v := _at(rows.get(key, {}), "latency_s", "p95"))
                        else None
                    ),
                )
                for key, _, _, _ in POLICIES
            ],
            "ms",
            "Model output, including modeled queueing. Missing bars mean no completed restores; they do not mean zero latency.",
        )
    )
    parts.append(
        _bar_chart(
            "Uncached read amplification",
            [
                (
                    key,
                    (
                        rows.get(key, {}).get("uncached_read_amplification")
                        if rows.get(key, {}).get("completed", 0) > 0
                        else None
                    ),
                )
                for key, _, _, _ in POLICIES
            ],
            "×",
            "Bytes read for a cache miss divided by the useful bytes requested. A larger storage unit can pull in unselected data.",
        )
    )
    parts.append(
        _bar_chart(
            "Copy descriptors across the trace",
            [(key, rows.get(key, {}).get("descriptors")) for key, _, _, _ in POLICIES],
            "count",
            "The synthetic layout determines these counts. Descriptor count is not a count of NVMe commands.",
        )
    )
    parts.append(
        _bar_chart(
            "Projected CPU submission time across the trace",
            [
                (
                    key,
                    (
                        v * 1000
                        if numeric(
                            v := rows.get(key, {}).get(
                                "submit_cpu_s", rows.get(key, {}).get("cpu_service_s")
                            )
                        )
                        else None
                    ),
                )
                for key, _, _, _ in POLICIES
            ],
            "ms",
            "Calculated from the configured per-descriptor and per-call costs. For driver copies this time overlaps the transfer. This is not a local CPU measurement.",
        )
    )
    parts.append("</div>")
    flat_rows = {}
    for policy, row in rows.items():
        flat_rows[policy] = dict(
            row,
            queue_p95_s=_at(row, "queue_s", "p95"),
            total_failure_fraction=_total_failure_fraction(row),
            completed_deadline_miss_fraction=(
                row.get(
                    "completed_deadline_miss_fraction",
                    row.get("deadline_miss_fraction"),
                )
                if row.get("completed", 0) > 0
                else None
            ),
        )
    parts.append(
        _metric_table(
            flat_rows,
            (
                ("Completed restores", "completed", number),
                ("Rejected events", "rejected", number),
                (
                    "Projected p95 queue wait",
                    "queue_p95_s",
                    lambda x: f"{number(x * 1000)} ms" if numeric(x) else "—",
                ),
                (
                    "Total failures, including rejections",
                    "total_failure_fraction",
                    fraction,
                ),
                (
                    "Deadline misses among completed restores",
                    "completed_deadline_miss_fraction",
                    fraction,
                ),
                ("Useful bytes requested", "useful_bytes", byte_size),
                ("Bytes read from storage", "read_bytes", byte_size),
                ("Bytes moved over the link", "link_bytes", byte_size),
                ("Host-cache byte hit fraction", "host_cache_hit_fraction", fraction),
                ("Peak host staging", "staging_peak_bytes", byte_size),
                (
                    "Largest GPU staging buffer (unbudgeted)",
                    "gpu_staging_peak_bytes",
                    byte_size,
                ),
                (
                    "Largest single-context KV allocation",
                    "allocated_kv_peak_bytes",
                    byte_size,
                ),
                ("Driver calls (modeled)", "driver_calls", number),
                ("Kernel launches (modeled)", "kernel_launches", number),
                ("Storage commands (modeled)", "nvme_commands", number),
            ),
            "Capacity and work counts. Byte and service totals cover completed restores; rejections remain in the total-failure fraction.",
        )
    )
    assumptions = simulation.get("assumptions", [])
    parts.append("<details><summary>Parameters and model limits</summary>")
    if case.get("source"):
        parts.append(f'<p>Workload source and assumptions: {esc(case["source"])}</p>')
    if isinstance(assumptions, dict):
        parts.append(
            f"<pre>{esc(json.dumps(assumptions, indent=2, sort_keys=True))}</pre>"
        )
    elif assumptions:
        parts.append(
            "<ul>" + "".join(f"<li>{esc(item)}</li>" for item in assumptions) + "</ul>"
        )
    parts.append(
        f"<pre>{esc(json.dumps(config, indent=2, sort_keys=True))}</pre></details></article>"
    )
    return "".join(parts)


def _trend_chart(axis, cases):
    """One finite numeric sweep; context uses a labeled log axis, y starts at zero."""
    values = sorted(
        {float(case["value"]) for case in cases if numeric(case.get("value"))}
    )
    if len(values) < 2:
        return ""
    # Never join different cases at the same x value into a fake trajectory.
    if len(values) != len(cases):
        return ""
    series = defaultdict(list)
    for case in sorted(cases, key=lambda c: c["value"]):
        for policy, row in _by_policy(case.get("simulation", {})).items():
            y = _at(row, "latency_s", "p95")
            if numeric(y) and y >= 0:
                series[policy].append((float(case["value"]), y * 1000))
    if not any(series.values()):
        return ""
    axis_key = axis.split(" · ", 1)[0]
    axis_names = {
        "context": "Context length (tokens)",
        "descriptor-cost": "CPU cost per descriptor (µs), driver copies at every size",
        "kernel-segment-cost": "Kernel GPU time per segment (µs)",
        "floor-kernel-segment-cost": "GPU time per segment of the batched path's kernel (µs)",
        "host-cache": "Host cache capacity",
        "kernel-bandwidth": "Assumed kernel payload bandwidth (GB/s)",
        "locality-clustered": "Selected fraction · clustered pages",
        "locality-random": "Selected fraction · random pages",
        "queue-depth": "Assumed storage queue depth",
        "segment-floor": "Smallest segment moved by a driver copy (bytes)",
        "submit-overlap": "Norm that combines submission and transfer time, driver copies at every size",
        "sessions": "Concurrent sessions",
    }
    display_axis = axis_names.get(axis_key, axis_key.replace("-", " "))
    tick_format = byte_size if axis_key == "host-cache" else number
    logarithmic = axis_key == "context" and min(values) > 0
    transform = math.log2 if logarithmic else float
    width, height, left, right, top, bottom = 720, 270, 76, 24, 25, 55
    ymax = max(y for points in series.values() for _, y in points) * 1.1 or 1
    xmin, xmax = transform(min(values)), transform(max(values))
    xcoord = lambda x: left + (transform(x) - xmin) / (xmax - xmin) * (
        width - left - right
    )
    ycoord = lambda y: height - bottom - y / ymax * (height - top - bottom)
    parts = [
        f'<figure class="chart trend"><figcaption><strong>{esc(display_axis)} sweep</strong></figcaption>',
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Projected p95 wait across {esc(display_axis)}"><title>Projected p95 restore wait, {esc(display_axis)} sweep</title>',
    ]
    for index in range(5):
        y = ymax * index / 4
        pixel = ycoord(y)
        parts.append(
            f'<line x1="{left}" x2="{width-right}" y1="{pixel:.3f}" y2="{pixel:.3f}" class="grid"/><text x="{left-9}" y="{pixel+4:.3f}" class="tick" text-anchor="end">{esc(number(y))}</text>'
        )
    tick_values = (
        values
        if len(values) <= 7
        else [values[round(i * (len(values) - 1) / 6)] for i in range(7)]
    )
    for x in tick_values:
        parts.append(
            f'<text x="{xcoord(x):.3f}" y="{height-bottom+21}" class="tick" text-anchor="middle">{esc(tick_format(x))}</text>'
        )
    for policy, _, label, color in POLICIES:
        points = series.get(policy, [])
        # Keep rejected cells as gaps rather than bridging an unmeasured region.
        point_map = dict(points)
        run = []
        for x in values + [None]:
            if x is not None and x in point_map:
                run.append((x, point_map[x]))
                continue
            if run:
                coordinates = " ".join(
                    f"{xcoord(a):.3f},{ycoord(b):.3f}" for a, b in run
                )
                parts.append(
                    f'<polyline points="{coordinates}" stroke="{color}" stroke-width="2" fill="none"/>'
                )
                run = []
        for x, y in points:
            parts.append(
                f'<circle cx="{xcoord(x):.3f}" cy="{ycoord(y):.3f}" r="3.6" fill="{color}"><title>{esc(label)}: {esc(number(x))}, {esc(number(y))} ms</title></circle>'
            )
    parts.append(
        f'<text x="{left}" y="14" class="tick">Projected p95 wait · ms</text><text x="{(width+left-right)/2}" y="{height-6}" class="tick" text-anchor="middle">{esc(display_axis)} · {"log scale" if logarithmic else "linear scale"}</text></svg><p class="caption">Lines connect synthetic scenarios under the shown assumptions. Gaps mean no completed restores; inspect their rejection counts in the scenario selector. These are not forecasts of workload frequency or measured engine performance.</p></figure>'
    )
    return "".join(parts)


def _sweep_chart(sweep):
    """Median time of the three paths against one swept setting.

    Both axes are logarithmic: the question is the ratio between the paths
    and where it reverses, not an area. Every plotted value is in the table.
    """
    rows = [row for row in sweep.get("rows", []) if numeric(row.get("x"))]
    points = {
        policy: [
            (float(row["x"]), float(row[path]["ms"]))
            for row in rows
            if isinstance(row.get(path), dict)
            and numeric(row[path].get("ms"))
            and row[path]["ms"] > 0
        ]
        for path, policy in NATIVE_POLICIES.items()
    }
    xs = sorted({x for series in points.values() for x, _ in series})
    ys = [y for series in points.values() for _, y in series]
    if len(xs) < 2 or min(xs) <= 0 or not ys:
        return ""
    width, height, left, right, top, bottom = 720, 300, 76, 24, 25, 55
    low, high = math.log10(min(ys)), math.log10(max(ys))
    low, high = low - 0.08 * (high - low + 0.2), high + 0.08 * (high - low + 0.2)
    xmin, xmax = math.log2(xs[0]), math.log2(xs[-1])
    xcoord = lambda x: left + (math.log2(x) - xmin) / (xmax - xmin) * (
        width - left - right
    )
    ycoord = (
        lambda y: height
        - bottom
        - (math.log10(y) - low) / (high - low) * (height - top - bottom)
    )
    x_label = sweep.get("x_label", "Setting")
    title = sweep.get("title", "Measured sweep")
    parts = [
        f'<figure class="chart trend"><figcaption><strong>{esc(title)}</strong></figcaption>',
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Median time against {esc(x_label)}, {esc(title)}"><title>Median time against {esc(x_label)}: {esc(title)}</title>',
    ]
    ticks = [
        m * 10**e
        for e in range(math.floor(low) - 1, math.ceil(high) + 1)
        for m in (1, 2, 5)
        if low <= math.log10(m * 10**e) <= high
    ]
    for y in ticks:
        pixel = ycoord(y)
        parts.append(
            f'<line x1="{left}" x2="{width-right}" y1="{pixel:.3f}" y2="{pixel:.3f}" class="grid"/><text x="{left-9}" y="{pixel+4:.3f}" class="tick" text-anchor="end">{esc(number(y))}</text>'
        )
    for x in xs:
        parts.append(
            f'<text x="{xcoord(x):.3f}" y="{height-bottom+21}" class="tick" text-anchor="middle">{esc(number(x))}</text>'
        )
    for policy, _, label, color in POLICIES:
        series = sorted(points.get(policy, []))
        if len(series) > 1:
            coordinates = " ".join(
                f"{xcoord(a):.3f},{ycoord(b):.3f}" for a, b in series
            )
            parts.append(
                f'<polyline points="{coordinates}" stroke="{color}" stroke-width="2" fill="none"/>'
            )
        for x, y in series:
            parts.append(
                f'<circle cx="{xcoord(x):.3f}" cy="{ycoord(y):.3f}" r="4" fill="{color}" stroke="var(--panel)" stroke-width="2"><title>{esc(label)}: {esc(x_label)} {esc(number(x))}, {esc(number(y))} ms</title></circle>'
            )
    parts.append(
        f'<text x="{left}" y="14" class="tick">Median time · ms · log scale</text><text x="{(width+left-right)/2}" y="{height-6}" class="tick" text-anchor="middle">{esc(x_label)} · log scale</text></svg>'
    )
    if sweep.get("note"):
        parts.append(f'<p class="caption">{esc(sweep["note"])}</p>')
    parts.append("</figure>")
    return "".join(parts)


def _sweep_table(sweep):
    x_label = sweep.get("x_label", "Setting")
    parts = [
        f'<div class="table-scroll"><table><caption>{esc(sweep.get("title", "Measured sweep"))}: median time in ms, with the range of the per-seed medians, and the reads and bytes of one repetition{", with the read requests that the block device completed" if any(numeric((row.get(path) or {}).get("device_requests")) for row in sweep.get("rows", []) for path in NATIVE_POLICIES) else ""}</caption><thead><tr><th scope="col">{esc(x_label)}</th>'
    ]
    for policy, numeral, label, _ in POLICIES:
        parts.append(f'<th scope="col" class="{policy}">{numeral}. {esc(label)}</th>')
    # Requests that the block device completed, when the runs counted them.
    counted = any(
        numeric((row.get(path) or {}).get("device_requests"))
        for row in sweep.get("rows", [])
        for path in NATIVE_POLICIES
    )
    parts.append(
        '<th scope="col">Reads, paths 1 / 2 / 3</th>'
        + ('<th scope="col">Device requests, paths 1 / 2 / 3</th>' if counted else "")
        + '<th scope="col">Bytes read, paths 1 and 2 / path 3</th></tr></thead><tbody>'
    )
    for row in sweep.get("rows", []):
        cells = [row.get(path) or {} for path in NATIVE_POLICIES]
        times = [c.get("ms") for c in cells if numeric(c.get("ms"))]
        best = min(times) if times else None
        # A setting can be a number (reads in flight) or a name (a
        # destination); a sweep over names has a table and no line chart.
        setting = row.get("x")
        setting = number(setting) if numeric(setting) else str(setting)
        parts.append(f'<tr><th scope="row">{esc(setting)}</th>')
        for cell in cells:
            if not numeric(cell.get("ms")):
                parts.append("<td>—</td>")
                continue
            text = number(cell["ms"])
            # One seed gives no range to show.
            if (
                numeric(cell.get("lo"))
                and numeric(cell.get("hi"))
                and cell["lo"] != cell["hi"]
            ):
                text += f' ({number(cell["lo"])} to {number(cell["hi"])})'
            if cell["ms"] == best:
                text = f"<strong>{esc(text)}</strong>"
            else:
                text = esc(text)
            parts.append(f"<td>{text}</td>")
        reads = " / ".join(number(c.get("reads")) for c in cells)
        volume = (
            f'{byte_size(cells[0].get("bytes"))} / {byte_size(cells[2].get("bytes"))}'
        )
        parts.append(f"<td>{esc(reads)}</td>")
        if counted:
            requests = " / ".join(number(c.get("device_requests")) for c in cells)
            parts.append(f"<td>{esc(requests)}</td>")
        parts.append(f"<td>{esc(volume)}</td></tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def _sweep_section(sweeps):
    """Measured sweeps pooled from native replay results outside this tool."""
    if not sweeps:
        return ""
    parts = [
        '<section id="measured"><span class="eyebrow">Measured · every selected byte checked</span><h2>Measured sweeps</h2><p>Each point is the median over the seeds of the median time of one replay cell. The three paths move the same selected bytes. The fastest path of each row is in bold. A range is the spread of the per-seed medians, not a confidence interval.</p><div class="legend">'
    ]
    for _, numeral, label, color in POLICIES:
        parts.append(
            f'<span><i style="background:{color}"></i>{numeral}. {esc(label)}</span>'
        )
    parts.append("</div>")
    for sweep in sweeps:
        if not isinstance(sweep, dict):
            continue
        chart = _sweep_chart(sweep)
        parts.append(chart)
        parts.append(_sweep_table(sweep))
        # The chart carries the note; a sweep without a chart keeps it.
        if not chart and sweep.get("note"):
            parts.append(f'<p class="caption">{esc(sweep["note"])}</p>')
    parts.append("</section>")
    return "".join(parts)


def _table_anchor(table, index):
    """A fragment name from the table's id: lower-case letters, digits, dashes."""
    name = "".join(
        ch for ch in str(table.get("id", "")).lower() if ch.isalnum() or ch == "-"
    )
    return name or f"table-{index + 1}"


def _tables_section(tables):
    """Tables measured outside this tool, each as a section of its own.

    The caller gives the title, a paragraph that defines the columns, the
    column heads and the rows. A numeric cell is formatted like every
    other number of the report; text is printed as given.
    """
    parts = []
    for index, table in enumerate(tables):
        if not isinstance(table, dict):
            continue
        columns, rows = table.get("columns"), table.get("rows")
        if not isinstance(columns, list) or not isinstance(rows, list) or not rows:
            continue
        title = table.get("title", "Measured table")
        parts.append(
            f'<section id="{esc(_table_anchor(table, index))}"><span class="eyebrow">{esc(table.get("eyebrow", "Measured"))}</span><h2>{esc(title)}</h2>'
        )
        if table.get("text"):
            parts.append(f'<p>{esc(table["text"])}</p>')
        parts.append(
            f'<div class="table-scroll"><table class="free" aria-label="{esc(title)}"><thead><tr>'
            + "".join(f'<th scope="col">{esc(column)}</th>' for column in columns)
            + "</tr></thead><tbody>"
        )
        for row in rows:
            if not isinstance(row, list) or not row:
                continue
            cells = [number(cell) if numeric(cell) else str(cell) for cell in row]
            parts.append(
                f'<tr><th scope="row">{esc(cells[0])}</th>'
                + "".join(f"<td>{esc(cell)}</td>" for cell in cells[1:])
                + "</tr>"
            )
        parts.append("</tbody></table></div>")
        if table.get("note"):
            parts.append(f'<p class="caption">{esc(table["note"])}</p>')
        parts.append("</section>")
    return "".join(parts)


def _native_section(native):
    if not native:
        return '<section id="cpu"><h2>CPU measurements</h2><p>No local CPU replay results were included in this report. The figures above remain projections.</p></section>'
    parts = [
        '<section id="cpu"><span class="eyebrow">Measured locally</span><h2>Replay results</h2><p>These runs execute host-memory copies or regular-file reads. They check every selected byte. With a host destination the staged path scatters on the CPU; it does not measure a GPU kernel. A run marked DMA-BUF reads with io_uring straight into a registered buffer; with GPU memory its staged path scatters on the GPU. A run through host staging reads into pinned host memory and then copies to GPU memory: after the last read, or beside the reads when marked so. Reads submitted are not NVMe commands.</p>'
    ]
    for index, entry in enumerate(native):
        run = entry.get("result", entry) if isinstance(entry, dict) else {}
        config = run.get("config", {})
        mode = run.get("cache_mode", "unspecified")
        mode_labels = {
            "buffered_warm": "Warm buffered file reads",
            "buffered_drop_hint": "Buffered reads with a cache-drop hint",
            "direct": "Direct regular-file reads",
            "memory": "Host-memory copies",
        }
        destinations = {
            "dmabuf-heap": "DMA-BUF in host memory",
            "dmabuf-gpu": "DMA-BUF in GPU memory",
            "gpu-via-host": "GPU memory through host staging",
        }
        destination = destinations.get(run.get("destination"))
        pipelined = run.get("upload_order") == "pipelined"
        if destination and pipelined:
            destination += ", copies beside the reads"
        headline = entry.get(
            "name"
        ) or f"{mode_labels.get(mode, mode)} · {config.get('selection', 'unspecified')} selection" + (
            f" · {destination}" if destination else ""
        )
        io = "io_uring" if run.get("io") == "uring" else "one read at a time"
        parts.append(
            f'<article class="native-run"><h3>{esc(headline)}</h3><div class="chips"><span>{esc(byte_size(config.get("bytes")))} dataset</span><span>{esc(byte_size(config.get("fragment_bytes")))} fragments</span><span>{esc(byte_size(config.get("block_bytes")))} blocks</span><span>{esc(fraction(config.get("active_fraction")))} selected</span><span>{esc(number(config.get("iterations")))} repetitions</span><span>{esc(io)}, queue depth {esc(number(run.get("queue_depth")))}</span><span>{esc(destination or "Host memory destination")}</span><span>{esc(mode_labels.get(mode, mode))}</span><span>Filesystem: {esc(run.get("filesystem_class", "not classified"))}</span></div>'
        )
        if mode == "buffered_warm":
            parts.append(
                '<p class="notice">The source was written and warmed before timing. These results measure the buffered file path and page cache, not cold storage or an SSD bandwidth limit.</p>'
            )
        elif mode == "buffered_drop_hint":
            parts.append(
                '<p class="notice">Cache eviction was requested, not proven. A drop hint does not establish that every read reached the device.</p>'
            )
        elif mode == "direct" and run.get("read_protocol") == "fresh_blocks":
            parts.append(
                '<p class="notice">Direct I/O bypasses the filesystem page cache. Each path read its own copy of the data and each repetition new fragments, after a read of unrelated blocks, so no path gained from blocks that the drive had just read.</p>'
            )
        elif mode == "direct":
            parts.append(
                '<p class="notice">Direct I/O bypasses the filesystem page cache. All paths and repetitions read the same blocks; a drive can answer such repeated reads faster, so the order of the paths can decide this result.</p>'
            )
        rows = {}
        for row in run.get("results", []):
            policy = NATIVE_POLICIES.get(row.get("path"))
            if not policy:
                continue
            rows[policy] = dict(row)
            samples = row.get("samples", [])
            for key in (
                "syscalls",
                "submissions",
                "descriptors",
                "memcpy_calls",
                "memcpy_bytes",
                "kernel_launches",
                "upload_calls",
                "upload_ms",
                "upload_wait_ms",
            ):
                values = [sample[key] for sample in samples if numeric(sample.get(key))]
                rows[policy][key] = median(values) if values else row.get(key)
        parts.append('<div class="chart-grid">')
        parts.append(
            _bar_chart(
                "Measured median wall time",
                [
                    (key, rows.get(key, {}).get("median_wall_ms"))
                    for key, _, _, _ in POLICIES
                ],
                "ms",
                "Includes descriptor construction and the scatter. Selection, buffer clearing and correctness checks are outside timing.",
            )
        )
        parts.append(
            _bar_chart(
                "Measured transfer amplification",
                [
                    (key, rows.get(key, {}).get("read_amplification"))
                    for key, _, _, _ in POLICIES
                ],
                "×",
                "All three paths use the same selected logical fragments. The block path also transfers other fragments in touched blocks.",
            )
        )
        parts.append("</div>")
        parts.append(
            _metric_table(
                rows,
                (
                    ("Transferred source bytes", "source_bytes", byte_size),
                    (
                        "Median CPU time",
                        "median_cpu_ms",
                        lambda x: f"{number(x)} ms" if numeric(x) else "—",
                    ),
                    (
                        "Fastest wall-time sample",
                        "min_wall_ms",
                        lambda x: f"{number(x)} ms" if numeric(x) else "—",
                    ),
                    (
                        "Slowest wall-time sample",
                        "max_wall_ms",
                        lambda x: f"{number(x)} ms" if numeric(x) else "—",
                    ),
                    ("Reads submitted per repetition (median)", "submissions", number),
                    ("System calls per repetition (median)", "syscalls", number),
                    ("Descriptors per repetition (median)", "descriptors", number),
                    ("Host memcpy bytes (median)", "memcpy_bytes", byte_size),
                    ("GPU kernel launches (median)", "kernel_launches", number),
                    *(
                        (
                            (
                                "Driver copies to the GPU (median)",
                                "upload_calls",
                                number,
                            ),
                            (
                                (
                                    "Time in the copy calls and the last wait (median)"
                                    if pipelined
                                    else "Time of those copies (median)"
                                ),
                                "upload_ms",
                                lambda x: f"{number(x)} ms" if numeric(x) else "—",
                            ),
                            (
                                "Wait for the driver after the last copy call (median)",
                                "upload_wait_ms",
                                lambda x: f"{number(x)} ms" if numeric(x) else "—",
                            ),
                        )
                        if run.get("destination") == "gpu-via-host"
                        else ()
                    ),
                    ("Staging allocation", "staging_bytes", byte_size),
                ),
                (
                    (
                        "Measured reads into pinned host memory, with a driver copy to GPU memory as each read completes"
                        if pipelined
                        else "Measured reads into pinned host memory and driver copies to GPU memory"
                    )
                    if run.get("destination") == "gpu-via-host"
                    else (
                        "Measured reads into GPU memory; the scatter runs on the GPU"
                        if run.get("gpu_measured")
                        else "Measured CPU/POSIX work; no GPU timing is included"
                    )
                ),
            )
        )
        correctness = run.get("correctness", "not supplied")
        if correctness == "all_selected_bytes_verified":
            correctness = "all selected bytes matched"
        control = run.get("repeat_control")
        repeated = ""
        if isinstance(control, dict) and control.get("repeated_wall_ms"):
            repeated = f' Repeat control: the descriptor path took {number(control.get("fresh_wall_ms"))} ms on fresh blocks and {number(median(control["repeated_wall_ms"]))} ms when the same reads followed at once.'
        parts.append(
            f'<p class="caption">Correctness: {esc(correctness)}. Useful payload: {esc(byte_size(run.get("useful_bytes")))}.{esc(repeated)} The report preserves the observed timing range; a few repetitions do not establish a stable tail-latency estimate.</p></article>'
        )
    parts.append("</section>")
    return "".join(parts)


CSS = """
:root{--bg:#080d0b;--panel:#101a15;--line:#25382d;--text:#e3eee7;--muted:#9bada1;--cyan:#62dce5;--violet:#ae94ff;--amber:#f0b65c;--green:#2ae6a3;--sans:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;--mono:ui-monospace,SFMono-Regular,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.7 var(--sans)}a{color:var(--cyan);text-underline-offset:3px}main{max-width:1200px;margin:auto;padding:52px 24px 80px}header{border-bottom:1px solid var(--line);padding:14px 24px}header nav{max-width:1152px;margin:auto;display:flex;gap:22px;flex-wrap:wrap;font:12px var(--mono)}header a{color:var(--muted);text-decoration:none}.logo{color:var(--green)!important;font-weight:700}.eyebrow{font:600 11px var(--mono);text-transform:uppercase;letter-spacing:.1em;color:var(--green)}h1{font-size:clamp(38px,7vw,68px);line-height:1.08;letter-spacing:-.04em;margin:16px 0 20px}h2{font-size:28px;line-height:1.25;letter-spacing:-.02em;margin:12px 0 18px}h3{font-size:20px;line-height:1.4;margin:20px 0 12px}p{max-width:92ch;color:var(--muted)}strong{color:var(--text)}.lead{font-size:19px;max-width:77ch}.notice{padding:13px 17px;border-left:3px solid var(--amber);background:rgba(240,182,92,.06);font-size:14px}.overview{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:25px 0}.overview>div{padding:18px;background:var(--panel);border:1px solid var(--line);border-radius:8px}.overview b{display:block;font:700 29px var(--mono);color:var(--green)}.overview span{color:var(--muted);font-size:13px}.policies{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:28px 0}.policy{padding:18px;border:1px solid var(--line);border-radius:8px;background:var(--panel)}.policy h3{font-size:16px;display:flex;gap:9px;align-items:center;margin:0}.circle{display:inline-grid;place-items:center;flex:0 0 26px;width:26px;height:26px;border:1px solid currentColor;border-radius:50%;font:600 13px var(--mono)}.batch{color:var(--cyan)}.gather{color:var(--violet)}.contiguous{color:var(--amber)}.policy p{font-size:13px;margin:10px 0 0}.policy small{display:block;color:var(--muted);font-size:12px;margin-top:12px}section{padding:38px 0;border-top:1px solid var(--line);margin-top:30px}.select-row{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin:24px 0}.select-row label{font-weight:650}select{max-width:100%;background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:5px;padding:11px 13px;font:14px var(--sans)}.chips{display:flex;flex-wrap:wrap;gap:8px;margin:15px 0 22px}.chips span{font:11px/1.5 var(--mono);color:var(--muted);padding:5px 8px;border:1px solid var(--line);border-radius:4px}.bar-chart{margin-top:18px}.bar-row,.bar-axis{display:grid;grid-template-columns:126px minmax(70px,1fr) 62px;gap:9px;align-items:center}.bar-row{margin:12px 0;font-size:12px}.bar-name{line-height:1.3}.bar-value{text-align:right;font:12px var(--mono);color:var(--text)}.bar-row svg{margin:0!important;height:25px!important;width:100%}.bar-axis{font-size:10px;color:var(--muted)}.bar-axis>div{display:flex;justify-content:space-between;gap:6px}.chart-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:24px 0}.chart{margin:0;min-width:0;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px}.chart figcaption{font-size:15px;line-height:1.4}.chart svg{display:block;width:100%;height:auto;margin-top:14px}.chart text{font-family:var(--sans)}.grid{stroke:var(--line);stroke-width:1}.axis-label{fill:var(--text);font-size:12px}.tick{fill:var(--muted);font-size:11px}.value{fill:var(--text);font-size:12px;font-variant-numeric:tabular-nums}.caption{font-size:12px;line-height:1.6;margin:12px 0 0;max-width:none}.table-scroll{overflow-x:auto;margin:24px 0}table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}caption{text-align:left;color:var(--muted);font-size:12px;margin-bottom:10px}th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}th:first-child{text-align:left}thead th{font-size:11px;color:var(--muted);font-weight:650}thead .batch{color:var(--cyan)}thead .gather{color:var(--violet)}thead .contiguous{color:var(--amber)}tbody th{font-weight:500;color:var(--muted)}tbody td{white-space:nowrap}table.free tbody td{white-space:normal}table.free th,table.free td{text-align:left}details{margin-top:20px;border-top:1px solid var(--line);padding:16px 0}summary{cursor:pointer;font-weight:600}details li{color:var(--muted);max-width:100ch;margin:8px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--panel);padding:18px;border-radius:6px;font:12px/1.6 var(--mono);color:var(--muted)}.native-run{padding:20px 0 28px;border-bottom:1px solid var(--line)}.native-run:last-child{border-bottom:0}.trend{margin-top:18px}.legend{display:flex;gap:18px;flex-wrap:wrap;margin:12px 0;color:var(--muted);font-size:12px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px}footer{color:var(--muted);font-size:12px;margin-top:35px;padding-top:25px;border-top:1px solid var(--line)}[hidden]{display:none!important}:focus-visible{outline:2px solid var(--cyan);outline-offset:4px}.skip{position:absolute;top:-100px;left:16px;background:var(--panel);padding:8px}.skip:focus{top:8px;z-index:10}
@media(max-width:800px){.chart-grid,.policies{grid-template-columns:1fr}.overview{gap:8px}.overview>div{padding:13px}.overview b{font-size:24px}.chart{padding:13px}.table-scroll table{min-width:600px}}
@media(max-width:480px){.bar-row,.bar-axis{grid-template-columns:105px minmax(50px,1fr) 50px;gap:7px}.bar-row{font-size:11px}.bar-value{font-size:11px}.bar-axis{font-size:9px}main{padding:34px 16px 55px}header{padding:14px 16px}.lead{font-size:17px}.overview{grid-template-columns:1fr}.overview>div{display:flex;gap:15px;align-items:center}.overview b{min-width:3ch}.chart .axis-label{font-size:13px}.chart .value{font-size:13px}.select-row{display:block}.select-row label{display:block;margin-bottom:8px}select{width:100%}.chips{gap:6px}.chips span{font-size:10px}h2{font-size:25px}}
"""


def render_report(bundle: dict, title="d-paged-bench") -> str:
    """Build an offline report from summary fields, excluding raw traces/samples.

    The selector switches pre-rendered scenarios. It never runs a second,
    potentially divergent performance model in the browser.
    """
    cases = bundle.get("cases", [])
    native = bundle.get("native", [])
    sweeps = bundle.get("sweeps", [])
    tables = bundle.get("tables", [])
    if (
        not isinstance(cases, list)
        or not isinstance(native, list)
        or not isinstance(sweeps, list)
        or not isinstance(tables, list)
    ):
        raise ValueError("cases, native, sweeps and tables must be lists")
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{esc(title)} — KV transfer experiments</title><style>{CSS}</style></head><body>",
        '<a class="skip" href="#content">Skip to content</a><header><nav aria-label="Related work"><a class="logo" href="https://knlp.io/">knlp</a><a href="https://knlp.io/fragmented-paged-attention.html">Paged attention and KV offload</a><a href="https://github.com/mcgrof/knlp/tree/main/tools/d-paged-bench">Benchmark source</a><a href="https://kvcache.io/context-demand.html">Context trends</a><a href="https://kvcache.io/attention-trends.html">Attention trends</a></nav></header><main id="content">',
        '<span class="eyebrow">Synthetic KV offload experiments</span>',
        f"<h1>{esc(title)}</h1>",
        '<p class="lead">Find where fragmented copies, staging buffers and contiguous blocks become expensive. The same logical requests pass through three transfer policies, with context size, locality, reuse and arrival timing held under explicit control.</p>',
        "<p>A GPU is not needed to count bytes, test capacity limits or measure host-side file operations. GPU transfer rates and engine latency still need calibration on real hardware. This report keeps measurements separate from model projections.</p>",
        '<div class="overview">',
        f"<div><b>{len(cases)}</b><span>synthetic scenarios</span></div><div><b>{len(native) + len(sweeps)}</b><span>measured replay cases and sweeps</span></div><div><b>3</b><span>transfer primitives, not an engine ranking</span></div></div>",
        '<div class="policies" aria-label="Three transfer primitives">',
    ]
    descriptions = {
        "batch": (
            "Keep scattered pages. Submit a list of copy descriptors.",
            "Motivating example: vLLM's batched copy path.",
        ),
        "gather": (
            "Move data between scattered pages and a packed representation.",
            "Motivating example: SGLang's kernel path. The CPU replay uses host scatter.",
        ),
        "contiguous": (
            "Allocate all layers of a token block together and move that block directly.",
            "Motivating example: MAX's contiguous allocation.",
        ),
    }
    for key, numeral, label, _ in POLICIES:
        description, example = descriptions[key]
        parts.append(
            f'<div class="policy"><h3><span class="circle {key}">{numeral}</span>{esc(label)}</h3><p>{esc(description)}</p><small>{esc(example)}</small></div>'
        )
    parts.append(
        '</div><p class="notice">Actual engines combine these techniques and make separate storage and cache-policy choices. The benchmark isolates mechanisms. Selecting fewer KV pages is an explicit experiment; sparse attention alone does not prove that the other pages can be discarded.</p>'
    )
    summary = bundle.get("summary")
    table_links = "".join(
        f'<a href="#{esc(_table_anchor(table, index))}">{esc(table.get("link", table.get("title", "Table")))}</a> · '
        for index, table in enumerate(tables)
        if isinstance(table, dict) and table.get("rows")
    )
    if isinstance(summary, dict) and summary.get("text"):
        parts.append(
            f'<section id="finding"><span class="eyebrow">Finding</span><h2>{esc(summary.get("heading", "What this run shows"))}</h2><p class="lead">{esc(summary["text"])}</p><p>{'<a href="#measured">Measured sweeps</a> · ' if sweeps else ""}{table_links}<a href="#cpu">Replay results</a> · <a href="#projections">Configured projections</a> · <a href="#trends">Sensitivity sweeps</a></p></section>'
        )
    parts.append(_sweep_section(sweeps))
    parts.append(_tables_section(tables))
    if cases:
        parts.append(
            '<section id="projections"><span class="eyebrow">Projection · configured costs</span><h2>Explore the failure boundaries</h2><p>Choose a scenario to compare work counts, modeled latency and memory pressure. Rejected restores stay visible. A shorter projected wait does not establish a faster GPU kernel.</p><div class="select-row"><label for="scenario">Scenario</label><select id="scenario">'
        )
        for index, case in enumerate(cases):
            parts.append(
                f'<option value="case-{index}">{esc(case.get("name", "Scenario " + str(index + 1)))}</option>'
            )
        parts.append('</select></div><div id="scenario-panels">')
        for index, case in enumerate(cases):
            parts.append(_case_panel(case, index))
        parts.append(
            "</div><noscript><p>The first scenario is shown. Enable JavaScript to select other precomputed scenarios.</p></noscript></section>"
        )
        grouped = defaultdict(list)
        for case in cases:
            if case.get("axis") and numeric(case.get("value")):
                grouped[(str(case["axis"]), str(case.get("preset", "")))].append(case)
        trends = []
        for (axis, preset), group in grouped.items():
            chart = _trend_chart(axis + (" · " + preset if preset else ""), group)
            if chart:
                trends.append(chart)
        if trends:
            parts.append(
                '<section id="trends"><span class="eyebrow">Sensitivity · no adoption forecast</span><h2>What changes as the workload grows?</h2><p>Each sweep changes one named input within a preset. The same costs apply to all policies. Nonlinear curves can come from queueing, admission or cache capacity, not only transfer speed.</p><div class="legend">'
            )
            for _, numeral, label, color in POLICIES:
                parts.append(
                    f'<span><i style="background:{color}"></i>{numeral}. {esc(label)}</span>'
                )
            parts.append("</div>" + "".join(trends) + "</section>")
    parts.append(_native_section(native))
    parts.append(
        '<section id="limits"><h2>What this establishes</h2><p>For a fixed synthetic trace, layout and selection determine the useful payload, overfetch and operation counts. The native replay adds measured CPU and regular-file costs, and reads into a DMA-BUF where a result says so. Projection curves show the consequences of supplied hardware costs and scheduling assumptions.</p><p>The model checks host-staging admission, not GPU memory admission. The report does not measure attention quality, GPU occupancy, real kernel speed, filesystem-to-device command mapping or an inference engine under production traffic. Tool gaps are not automatically prefetch notice. A billed prompt-cache hit does not identify GPU, host or storage residency.</p><p>Use real copy and device traces to calibrate the next run, then check whether the predicted crossover survives. Keep the failed and rejected cases with the successful ones.</p></section><footer><a href="https://github.com/mcgrof/knlp/tree/main/tools/d-paged-bench">Source and reproduction instructions</a> · <a href="https://knlp.io/fragmented-paged-attention.html">Paged attention and KV offload</a>. This report contains display summaries and supplied assumptions; raw request records and timing samples are not embedded.</footer></main>'
    )
    parts.append("""<script>
const selector=document.getElementById('scenario');
if(selector){selector.addEventListener('change',()=>{for(const panel of document.querySelectorAll('.case-panel')){panel.hidden=panel.id!==selector.value;}});}
</script></body></html>""")
    return "".join(parts)
