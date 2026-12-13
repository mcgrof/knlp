# SPDX-License-Identifier: MIT
"""Keep application intent, file traffic, and device traffic separate."""

from .schema import validate


def analyze(capture):
    c = validate("capture", capture)
    counts, checks = c["counts"], c["checks"]
    warnings = list(c["provenance"]["notes"])
    intent = counts["intent_bytes"]
    usable_intent = checks["intent_complete"] and intent is not None and intent > 0
    device = counts["nvme_read_bytes"]
    level = c["evidence_kind"]
    device_status = "unavailable"
    if device is not None:
        if level == "archived_receipt":
            device_status = "archived_measurement"
            warnings.append(
                "Archived counters; the original device trace was not revalidated."
            )
        elif level == "modeled":
            device_status = "modeled"
        elif all(
            (
                checks["device_capture_complete"] is True,
                checks["dropped_events"] == 0,
                checks["read_errors"] == 0,
                checks["unpaired_reads"] == 0,
                checks["attribution_valid"] is True,
            )
        ):
            device_status = "observed"
        else:
            warnings.append(
                "Device counts lack a complete, error-free, attributed capture; device ratios are withheld."
            )
    if not usable_intent:
        warnings.append(
            "A complete nonzero intent denominator is required; amplification ratios are withheld."
        )
    if counts["unique_intent_bytes"] is not None and intent is not None:
        if counts["unique_intent_bytes"] > intent:
            raise ValueError(
                "Unique intent bytes exceed intent bytes including repeats"
            )
    ratios = {
        "file_over_intent": None,
        "file_completed_over_intent": None,
        "nvme_over_intent": None,
        "nvme_over_unique_intent": None,
    }
    if usable_intent:
        if counts["file_submitted_bytes"] is not None:
            ratios["file_over_intent"] = counts["file_submitted_bytes"] / intent
        if counts["file_completed_bytes"] is not None:
            ratios["file_completed_over_intent"] = (
                counts["file_completed_bytes"] / intent
            )
        if device_status != "unavailable":
            ratios["nvme_over_intent"] = device / intent
            if counts["unique_intent_bytes"]:
                ratios["nvme_over_unique_intent"] = (
                    device / counts["unique_intent_bytes"]
                )
    warnings.append(
        "NVMe traffic is host-visible device I/O, not NAND-internal read amplification."
    )
    return {
        "schema_version": 1,
        "workflow_id": c["workflow_id"],
        "variant": c["variant"],
        "evidence_kind": level,
        "intent_definition": c["intent_definition"],
        "controls": c["controls"],
        "counts": counts,
        "features": c["features"],
        "ratios": ratios,
        "device_evidence": device_status,
        "timing": c["timing"],
        "checks": checks,
        "warnings": list(dict.fromkeys(warnings)),
    }


def compare(baseline, candidate, recipe=None):
    left, right = analyze(baseline), analyze(candidate)
    blockers = []
    if left["workflow_id"] != right["workflow_id"]:
        blockers.append("Different workflows")
    if left["evidence_kind"] != right["evidence_kind"]:
        blockers.append("Different evidence kinds")
    if left["intent_definition"] != right["intent_definition"]:
        blockers.append("Different intent definitions")
    for key, value in left["controls"].items():
        other = right["controls"][key]
        if value is None or other is None or value == "unknown" or other == "unknown":
            blockers.append(f"Unspecified comparison control: {key}")
        elif value != other:
            blockers.append(f"Different comparison control: {key}")
    for key in ("intent_bytes", "operations"):
        if left["counts"][key] is None or left["counts"][key] != right["counts"][key]:
            blockers.append(f"Unmatched amount of work: {key}")
    a, b = left["checks"]["output_digest"], right["checks"]["output_digest"]
    if not a or not b:
        blockers.append("Output identity is unverified")
    elif a != b:
        blockers.append(
            "Returned content changed; a separate quality evaluation is required"
        )
    if not left["checks"]["intent_complete"] or not right["checks"]["intent_complete"]:
        blockers.append("Incomplete intent evidence")
    primary = (recipe or {}).get("primary_metric", "nvme_read_bytes")
    if primary == "nvme_read_bytes" and (
        left["device_evidence"] not in ("observed", "archived_measurement")
        or right["device_evidence"] not in ("observed", "archived_measurement")
    ):
        blockers.append("Primary device metric is unavailable or modeled")
    deltas = {}
    regressions = []
    for category, names in (
        ("counts", ("file_submitted_bytes", "nvme_read_bytes")),
        ("timing", ("wall_seconds", "cpu_seconds", "p95_ms")),
    ):
        for key in names:
            a, b = left[category][key], right[category][key]
            if a is None or b is None:
                deltas[key] = None
                continue
            deltas[key] = {
                "baseline": a,
                "candidate": b,
                "absolute": b - a,
                "fraction": (b - a) / a if a else None,
            }
            if b > a:
                regressions.append(key)
    metric = deltas.get(primary)
    if blockers or metric is None:
        decision = "INCONCLUSIVE"
    elif metric["absolute"] >= 0:
        decision = "NO_PRIMARY_IMPROVEMENT"
    elif regressions:
        decision = "TRADEOFF_REQUIRES_REVIEW"
    else:
        decision = "PROMISING_NEEDS_PAIRED_REPEATS"
    return {
        "schema_version": 1,
        "decision": decision,
        "primary_metric": primary,
        "comparison_blockers": blockers,
        "deltas": deltas,
        "observed_regressions": regressions,
        "evidence_kind": left["evidence_kind"],
        "limits": [
            "A two-capture comparison is not a statistical significance test.",
            "Missing timing or quality measurements are not evidence of no regression.",
            "One observed regression may be noise; retain paired repeats and uncertainty.",
        ],
    }


def applicability(recipe, features):
    missing, rejected = [], []
    for name, expected in recipe["requirements"].items():
        value = features.get(name)
        if value is None:
            missing.append(name)
        elif value != expected:
            rejected.append(name)
    return {
        "recipe_id": recipe["id"],
        "status": (
            "NOT_APPLICABLE"
            if rejected
            else "NEEDS_EVIDENCE" if missing else "CANDIDATE_EXPERIMENT"
        ),
        "missing_evidence": missing,
        "failed_requirements": rejected,
        "benefit_established": False,
    }
