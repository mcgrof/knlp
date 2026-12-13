# SPDX-License-Identifier: MIT
"""Versioned contracts shared by CLI, MCP, runners, and agent jobs."""

from copy import deepcopy

from jsonschema import Draft202012Validator

TEXT = {"type": "string", "minLength": 1, "maxLength": 8192}
ID = {"type": "string", "pattern": "^[a-z0-9][a-z0-9_-]{0,95}$"}
SHA = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
COUNT = {"type": ["integer", "null"], "minimum": 0}
NUMBER = {"type": ["number", "null"], "minimum": 0}
MAYBE_TEXT = {"type": ["string", "null"], "minLength": 1}
BOOL = {"type": ["boolean", "null"]}


def obj(properties, required=None):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


SOURCE = obj({"uri": TEXT, "sha256": SHA})
CONTROLS = obj(
    {
        "dataset_id": MAYBE_TEXT,
        "query_id": MAYBE_TEXT,
        "scope_id": MAYBE_TEXT,
        "cache_state": {"enum": ["cold", "warm", "direct", "mixed", "unknown"]},
        "memory_limit_bytes": COUNT,
        "environment_id": MAYBE_TEXT,
        "comparison_group": MAYBE_TEXT,
    }
)
COUNTS = obj(
    {
        name: COUNT
        for name in (
            "intent_bytes",
            "unique_intent_bytes",
            "file_submitted_bytes",
            "file_completed_bytes",
            "nvme_read_bytes",
            "file_requests",
            "nvme_requests",
            "operations",
        )
    }
)
CHECKS = obj(
    {
        "intent_complete": {"type": "boolean"},
        "device_capture_complete": BOOL,
        "dropped_events": COUNT,
        "read_errors": COUNT,
        "unpaired_reads": COUNT,
        "attribution_valid": BOOL,
        "output_digest": {"anyOf": [SHA, {"type": "null"}]},
    }
)
FEATURES = obj(
    {
        "immutable_records": BOOL,
        "repeated_pages_within_batch": BOOL,
        "reorderable_layout": BOOL,
        "reorderable_queries": BOOL,
        "record_bytes": COUNT,
        "intent_requests": COUNT,
        "intent_under_4096": COUNT,
        "intent_noncontiguous": COUNT,
        "submission_under_4096": COUNT,
        "nvme_under_4096": COUNT,
        "full_backing_available": BOOL,
    },
    required=[],
)
CAPTURE = obj(
    {
        "schema_version": {"const": 1},
        "workflow_id": ID,
        "variant": TEXT,
        "evidence_kind": {
            "enum": [
                "observed_capture",
                "archived_receipt",
                "synthetic_workload",
                "modeled",
            ]
        },
        "intent_definition": TEXT,
        "controls": CONTROLS,
        "counts": COUNTS,
        "checks": CHECKS,
        "features": FEATURES,
        "timing": obj(
            {"wall_seconds": NUMBER, "cpu_seconds": NUMBER, "p95_ms": NUMBER}
        ),
        "provenance": obj(
            {
                "adapter": TEXT,
                "code_revision": MAYBE_TEXT,
                "sources": {"type": "array", "items": SOURCE, "maxItems": 64},
                "notes": {"type": "array", "items": TEXT, "maxItems": 64},
            }
        ),
    }
)
CANDIDATE = obj(
    {
        "queue": {"enum": ["papers", "ecosystem"]},
        "source_url": {"type": "string", "pattern": "^https://", "maxLength": 4096},
        "revision": TEXT,
        "title": TEXT,
        "event_kind": {
            "enum": [
                "paper",
                "repository",
                "pull_request",
                "merge",
                "release",
                "feature",
            ]
        },
        "summary": TEXT,
        "evidence": {"type": "array", "items": SOURCE, "maxItems": 64},
    }
)
ASSESSMENT = obj(
    {
        "schema_version": {"const": 1},
        "verdict": {"enum": ["candidate", "not_candidate", "needs_evidence"]},
        "reason": TEXT,
        "source_revision": TEXT,
        "intent_boundary": MAYBE_TEXT,
        "storage_path": MAYBE_TEXT,
        "cpu_screen": MAYBE_TEXT,
        "missing_evidence": {"type": "array", "items": TEXT},
        "recipe_ids": {"type": "array", "items": ID},
        "source_citations": {"type": "array", "items": TEXT, "minItems": 1},
    }
)
WORKFLOW = obj(
    {
        "id": ID,
        "title": TEXT,
        "readiness": {"enum": ["supported", "candidate"]},
        "description": TEXT,
        "intent_definition": TEXT,
        "formats": {"type": "array", "items": TEXT, "minItems": 1},
        "parameters": {"type": "object"},
        "kconfig": obj(
            {
                "defconfig": MAYBE_TEXT,
                "symbols": {"type": "array", "items": TEXT},
                "parameter_symbols": {"type": "object", "additionalProperties": TEXT},
            }
        ),
        "recipe_ids": {"type": "array", "items": ID},
        "sources": {"type": "array", "items": TEXT},
        "limits": {"type": "array", "items": TEXT},
    }
)
PROPOSAL = obj(
    {
        "schema_version": {"const": 1},
        "workflow": WORKFLOW,
        "patch_file": TEXT,
        "test_report_file": TEXT,
        "instrumentation_contract": TEXT,
        "limitations": {"type": "array", "items": TEXT},
    }
)
SCHEMAS = {
    "capture": CAPTURE,
    "candidate": CANDIDATE,
    "assessment": ASSESSMENT,
    "workflow": WORKFLOW,
    "proposal": PROPOSAL,
}


def validate(kind, value):
    from .common import encoded

    encoded(value)
    errors = sorted(
        Draft202012Validator(SCHEMAS[kind]).iter_errors(value),
        key=lambda e: str(e.path),
    )
    if errors:
        error = errors[0]
        where = ".".join(map(str, error.path)) or "root"
        raise ValueError(f"{kind}.{where}: {error.message}")
    return deepcopy(value)


def schema(kind):
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **deepcopy(SCHEMAS[kind]),
    }
