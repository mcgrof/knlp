# SPDX-License-Identifier: MIT
"""Render both public tables from the complete set of reviewed, external receipts."""

import argparse
import hashlib
from html import escape
from itertools import groupby
import json
from pathlib import Path
import re

from .catalog import ROOT, method
from .evidence import board, number, digest, summarize

START = "<!-- kv-summary:start -->"
END = "<!-- kv-summary:end -->"


def reviewed(paths):
    runs = {}
    for path in paths:
        raw = path.read_bytes()
        value = json.loads(raw)
        ident = value["run_id"]
        if (
            path.name != hashlib.sha256(raw).hexdigest() + ".json"
            or digest(value) != path.stem
            or value["schema"] != "knlp.kv-sharing.evidence.v1"
            or value["status"] != "completed"
            or value["paper_id"] != method(value["algorithm_id"])["paper_id"]
            or value["device"] not in ("cuda", "rocm")
            or not value["rows"]
            or not re.fullmatch("[0-9a-f]{32}", ident)
            or ident in runs
        ):
            raise ValueError("invalid or duplicate reviewed receipt")
        for row in value["rows"]:
            summarize(row)
            if (
                row["device"] != value["device"]
                or not re.fullmatch("[a-f0-9]{64}", row["cohort"])
                or row["integrity"]
                not in ("pass", "fail", "inconclusive", "unmeasured")
            ):
                raise ValueError("invalid cohort or integrity metadata")
        runs[ident] = dict(value, eligible=True)
    if not runs:
        raise ValueError("no reviewed receipts")
    return board(runs.values())["rows"]


def article(title, caption, head, body):
    labels = "".join(f'<th scope="col">{escape(k)}</th>' for k in head)
    cells = "".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in line) + "</tr>"
        for line in body
    )
    return (
        f'<article class="cohort" data-kv-summary><h3>{escape(title)}</h3>'
        f'<p class="small">{escape(caption)}</p><div class="scroll"><table>'
        f"<thead><tr>{labels}</tr></thead><tbody>{cells}</tbody></table></div></article>"
    )


def tables(rows, integrity):
    if integrity:
        by_run = {}
        for row in rows:
            if row["run_id"] not in by_run or row["integrity"] != "unmeasured":
                by_run[row["run_id"]] = row
        lines = [
            (
                r["algorithm_id"],
                r["integrity"],
                r.get("integrity_scope", "—"),
                r.get("integrity_prefixes", "—"),
                r.get("integrity_branches", "—"),
                r["evidence_sha256"][:16],
            )
            for r in by_run.values()
        ]
        return article(
            "Shared-prefix checks",
            "Each run tests one transfer path. Unknown coverage stays unmeasured.",
            [
                "Method",
                "Integrity",
                "Scope",
                "Prefixes",
                "Branches",
                "Evidence SHA-256 prefix",
            ],
            lines,
        )
    output = []
    for cohort, group in groupby(rows, key=lambda r: r["cohort"]):
        items = list(group)
        first = items[0]
        direction = (
            "higher is better" if first["higher_is_better"] else "lower is better"
        )
        title = f'{first["source"]} → {first["target"]} · {first["task"]}'
        caption = f'{first["metric"]} ({first["unit"]}) · {direction} · n={first["n"]} · {first["protocol"]} · {first["device"]} · {cohort[:12]}'
        lines = []
        previous = None
        for i, r in enumerate(items):
            if any(
                first[k] != r[k]
                for k in (
                    "source",
                    "target",
                    "task",
                    "metric",
                    "unit",
                    "protocol",
                    "device",
                    "n",
                    "higher_is_better",
                    "native",
                )
            ):
                raise ValueError("cohort fields differ")
            if previous != r["candidate"]:
                rank = i + 1
            previous = r["candidate"]
            ci = r["paired_delta_ci95"]
            lines.append(
                (
                    rank if len({v["algorithm_id"] for v in items}) > 1 else "—",
                    r["algorithm_id"],
                    f'{r["native"]:.6g}',
                    f'{r["candidate"]:.6g}',
                    f'{r["candidate"]-r["native"]:+.6g}',
                    " to ".join(f"{number(v):.6g}" for v in ci) if ci else "—",
                    r["integrity"],
                    r["evidence_sha256"][:16],
                )
            )
        output.append(
            article(
                title,
                caption,
                [
                    "Rank",
                    "Method",
                    "Native",
                    "Candidate",
                    "Change",
                    "95% paired interval",
                    "Integrity",
                    "Evidence SHA-256 prefix",
                ],
                lines,
            )
        )
    return "\n".join(output)


def render(receipts, docs):
    rows = reviewed(receipts.glob("*.json"))
    updates = {}
    for integrity, name in enumerate(
        ("kv-sharing-leaderboard.html", "prefix-integrity-leaderboard.html")
    ):
        path = docs / name
        text = path.read_text()
        if text.count(START) != 1 or text.count(END) != 1:
            raise ValueError("missing or repeated publication markers")
        before, rest = text.split(START)
        old, after = rest.split(END)
        new = tables(rows, integrity)
        if not set(re.findall(r"<td>([0-9a-f]{16})</td>", old)).issubset(
            {r["evidence_sha256"][:16] for r in rows}
        ):
            raise ValueError("reviewed set omits a previously published receipt")
        updates[path] = before + START + "\n" + new + "\n" + END + after
    for path, text in updates.items():
        path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", required=True, type=Path)
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    render(args.reviewed, args.docs)
