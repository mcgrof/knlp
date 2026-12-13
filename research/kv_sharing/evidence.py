# SPDX-License-Identifier: MIT
"""Paired scoring and explicit public projection. Never export raw operator files."""

import hashlib
import json
import math
import os
import random
import re
from statistics import fmean
import tempfile

from .catalog import method


def canonical(value):
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write(path, value):
    raw = canonical(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def read(path):
    return json.loads(path.read_bytes())


def label(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9 ._+/@%()=-]{0,127}", value
    ):
        raise ValueError("expected short public label")
    return value


def number(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("expected a finite measurement")
    return value


def paired_interval(pairs):
    # Resample the paired unit, never the arms independently.
    if len(pairs) < 2:
        return None
    diffs = [b - a for a, b in pairs]
    rng = random.Random(42)
    means = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(1000))
    return [means[24], means[974]]


def summarize(row):
    result = {k: label(row[k]) for k in ("task", "metric", "unit")}
    n = row["n"]
    if type(n) is not int or n <= 0 or type(row["higher_is_better"]) is not bool:
        raise ValueError("invalid sample count or metric direction")
    native, candidate = number(row["native"]), number(row["candidate"])
    if result["unit"] == "fraction" and not (0 <= native <= 1 and 0 <= candidate <= 1):
        raise ValueError("fraction outside [0,1]")
    interval = None
    if "pairs" in row:
        pairs = row["pairs"]
        if len(pairs) != n or any(len(p) != 2 for p in pairs):
            raise ValueError("incomplete paired observations")
        for column, mean in enumerate((native, candidate)):
            values = [number(p[column]) for p in pairs]
            if (
                result["unit"] == "fraction"
                and not 0 <= min(values) <= max(values) <= 1
            ):
                raise ValueError("invalid paired fraction")
            if not math.isclose(fmean(values), mean, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError("paired observations disagree with summary")
        interval = paired_interval(pairs)
    return dict(
        result,
        n=n,
        native=native,
        candidate=candidate,
        delta=candidate - native,
        higher_is_better=row["higher_is_better"],
        paired_delta_ci95=interval,
    )


def analyze(payload, profile, device):
    rows = []
    diagnostics = payload["diagnostics"]
    if not isinstance(diagnostics, dict) or not isinstance(payload["rows"], list):
        raise ValueError("invalid runner receipt")
    integrity = "unmeasured"
    check = diagnostics.get("prefix_integrity")
    if check is not None:
        integrity = check["status"]
        if integrity not in ("pass", "fail", "inconclusive"):
            raise ValueError("unknown integrity verdict")
        if integrity == "pass" and (
            type(check["prefixes"]) is not int
            or type(check["branches"]) is not int
            or check["prefixes"] < 1
            or check["branches"] < 2 * check["prefixes"]
            or check["mutated"] is not False
            or check.get("rebuilt_tensor_mismatch", False) is not False
            or number(check["max_logit_error"]) != 0
        ):
            raise ValueError("incomplete prefix evidence")
    reported_integrity = integrity
    if check and check.get("scope") != "held_out":
        integrity = "unmeasured"
    restore = diagnostics.get("native_restore")
    if isinstance(restore, dict):
        restore = restore.get("status")
    if method(profile["algorithm_id"])["adapter"] == "maps" and restore != "pass":
        restore = "fail"
    detail = {}
    if integrity != "unmeasured":
        bank = check["bank_sha256"]
        expected = profile["params"].get("prefix_bank_sha256") or profile["params"].get(
            "bank_sha256"
        )
        if not re.fullmatch("[a-f0-9]{64}", bank) or expected != bank:
            raise ValueError("branch bank mismatch")
        detail = dict(
            integrity_bank_sha256=bank,
            integrity_prefixes=check["prefixes"],
            integrity_branches=check["branches"],
            integrity_scope=(
                "first 4B to 8B switch"
                if profile["algorithm_id"] == "kv_lingo"
                else "local shared prefix"
            ),
        )
    seen = set()
    for item in payload["rows"]:
        result = summarize(item)
        key = (result["task"], result["metric"])
        if key in seen:
            raise ValueError("duplicate task metric")
        seen.add(key)
        # Match workload identity, task, metric definition and native control.
        cohort = digest(
            [
                profile["comparison"],
                device,
                key,
                result["unit"],
                result["n"],
                result["higher_is_better"],
                result["native"],
            ]
        )
        row_integrity = integrity
        if profile["algorithm_id"] == "kv_lingo" and not result["task"].startswith(
            "coqa_4B_"
        ):
            row_integrity = "unmeasured"
        included = detail if row_integrity != "unmeasured" else {}
        rows.append(
            dict(
                result,
                cohort=cohort,
                integrity=row_integrity,
                device=device,
                **included,
                **{
                    k: profile["comparison"][k]
                    for k in ("source", "target", "protocol")
                }
            )
        )
    eligible = bool(
        rows
        and profile["scope"] == "held_out"
        and diagnostics.get("scope", "held_out") == "held_out"
        and restore not in ("fail", False)
        and device in ("cuda", "rocm")
    )
    return {
        "rows": rows,
        "eligible": eligible,
        "integrity": integrity,
        "receipt_sha256": digest(payload),
        "diagnostics_scope": diagnostics.get("scope", profile["scope"]),
        "checks": {
            "prefix_integrity": reported_integrity,
            "native_restore": "fail" if restore is False else (restore or "unmeasured"),
        },
    }


def public_record(run):
    # A failed scientific hypothesis can still have publishable measurements.
    if run["status"] != "completed" or not run.get("eligible") or not run.get("rows"):
        raise ValueError("requires completed held-out GPU scores")
    algorithm = run["algorithm_id"]
    return {
        "schema": "knlp.kv-sharing.evidence.v1",
        "paper_id": method(algorithm)["paper_id"],
        **{
            key: run[key]
            for key in (
                "algorithm_id",
                "run_id",
                "knlp_commit",
                "status",
                "device",
                "receipt_sha256",
                "rows",
                "integrity",
                "profile_sha256",
            )
        },
    }


def export(run, out):
    value = public_record(run)
    sha = digest(value)
    write(out / (sha + ".json"), value)
    return {"evidence_sha256": sha, "path": str(out / (sha + ".json"))}


def board(runs):
    rows = []
    for run in runs:
        if run["status"] == "completed" and run.get("eligible"):
            receipt = public_record(run)
            for row in receipt["rows"]:
                rows.append(
                    dict(
                        row,
                        algorithm_id=run["algorithm_id"],
                        run_id=run["run_id"],
                        evidence_sha256=digest(receipt),
                    )
                )
    rows.sort(
        key=lambda x: (
            x["cohort"],
            (-1 if x["higher_is_better"] else 1) * x["candidate"],
            x["run_id"],
        )
    )
    return {"schema": "knlp.kv-sharing.results.v1", "rows": rows}
