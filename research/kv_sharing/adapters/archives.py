# SPDX-License-Identifier: MIT
"""Re-run two external frozen experiments. Never infer a portable rank from them."""

import json
import os
import re
import subprocess
import sys

from .common import check, path, sha256


def validate(algorithm_id, params):
    if algorithm_id == "knlp_byte_bridge":
        check(
            algorithm_id,
            algorithm_id,
            params,
            ("checkout", "source_sha256", "prepared", "pair"),
        )
        path(params["prepared"])
        if not re.fullmatch(r"P[1-6]", params["pair"]):
            raise ValueError("expected a registered direction")
    else:
        check(
            algorithm_id,
            "knlp_query_ridge",
            params,
            ("checkout", "source_sha256", "bank", "bank_sha256", "cache"),
        )
        path(params["cache"])
        path(params["bank"])
        if not re.fullmatch("[a-f0-9]{64}", params["bank_sha256"]):
            raise ValueError("missing bank hash")
    path(params["checkout"])
    if not re.fullmatch("[a-f0-9]{64}", params["source_sha256"]):
        raise ValueError("missing source hash")


def query_scores(root):
    output = []
    seen = set()
    for file in sorted(root.glob("Q--*.json")):
        report = json.loads(file.read_text())
        if (report["domain"], report["step"]) in seen or len(report["rows"]) != 24:
            raise ValueError("invalid query cohort")
        seen.add((report["domain"], report["step"]))
        for kind in ("K", "joint"):
            metrics = [row["cases"][kind]["metrics"] for row in report["rows"]]
            if any(m["tokens"] <= 0 for m in metrics):
                raise ValueError("empty continuation")
            for metric, name in (("delta_nll_sum", "excess_nll"), ("kl_sum", "kl")):
                # Token-weighted change relative to native. The native change is zero.
                value = sum(m[metric] for m in metrics) / sum(
                    m["tokens"] for m in metrics
                )
                output.append(
                    {
                        "task": f'{report["domain"]}_{report["step"]}_{kind}',
                        "metric": name,
                        "unit": "nats/token",
                        "native": 0.0,
                        "candidate": value,
                        "higher_is_better": False,
                        "n": len(metrics),
                    }
                )
    if len(seen) != 3 or not (root / "Q_COMPLETE.json").is_file():
        raise ValueError("incomplete query-aware development sweep")
    return output


def source_digest(checkout):
    from ..evidence import digest

    files = sorted((checkout / "research").rglob("*.py"))
    if not files:
        raise ValueError("no experiment sources")
    return digest({str(file.relative_to(checkout)): sha256(file) for file in files})


def run(algorithm_id, params, out):
    validate(algorithm_id, params)
    checkout = path(params["checkout"])
    if source_digest(checkout) != params["source_sha256"]:
        raise ValueError("external source digest mismatch")

    def execute(module, *args):
        subprocess.run(
            [sys.executable, "-m", module, *args],
            cwd=checkout,
            check=True,
            env={**os.environ, "PYTHONPATH": ".", "PYTHONDONTWRITEBYTECODE": "1"},
        )

    work = out / "results"
    scores = []
    if algorithm_id == "knlp_byte_bridge":
        module = "research.kv_translate.platos_cache"
        execute(module, "self-test")
        execute(
            module,
            "run",
            "--prepared",
            params["prepared"],
            "--output",
            work,
            "--pairs",
            params["pair"],
        )
    else:
        if sha256(path(params["bank"])) != params["bank_sha256"]:
            raise ValueError("bank changed")
        args = ["--bank", params["bank"], "--out", work, "--cache", params["cache"]]
        for stage in (
            "runtime",
            "qualify_reduction",
            "rope_audit",
            "mapper",
            "diagnostics",
            "query_followup",
        ):
            module = "research.platonic_kv.transfer_" + stage
            if stage == "mapper":
                execute(module, *args, "--timing")
            execute(module, *args)
        scores = query_scores(work)
    files = {
        str(p.relative_to(work)): sha256(p)
        for p in work.rglob("*.json*")
        if p.is_file()
    }
    if not files:
        raise ValueError("missing archived output")
    return {
        "rows": scores,
        "diagnostics": {
            "scope": "archived protocol",
            "outputs": files,
            "source_sha256": params["source_sha256"],
        },
    }
