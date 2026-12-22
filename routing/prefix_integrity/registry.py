# SPDX-License-Identifier: GPL-2.0
"""Versioned, operator-owned registrations for PIA adapters.

Loading a registry does not import a candidate. Execution imports only a
registered factory, in a bounded worker. A registry is trusted configuration,
not a sandbox for arbitrary Python supplied by a client.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator

ID_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\Z")
FACTORY_PATTERN = re.compile(r"[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*:[a-zA-Z_]\w*\Z")
EVIDENCE_KINDS = {"synthetic_control", "design_emulation", "implementation"}
OBJECT_ROLES = {"shared_prefix", "request_working_set", "continuation_state"}


def canonical_json(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def checked_id(value: str, label: str = "id") -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f"invalid {label}: use 1-96 letters, digits, '.', '_' or '-'")
    return value


def _schema(properties=None):
    return {
        "type": "object",
        "properties": properties or {},
        "additionalProperties": False,
    }


_COUNT = {"type": "integer", "minimum": 0, "maximum": 4096}
_BOOL = {"type": "boolean"}


def _entry(
    name,
    factory,
    *,
    kind="synthetic_control",
    role="shared_prefix",
    config_schema=None,
    defaults=None,
    inputs=None,
    mode="selector",
    paper=None,
):
    module = factory.split(":")[0]
    source_path = Path(__file__).resolve().parents[2] / (
        module.replace(".", "/") + ".py"
    )
    # Built-in implementations are pinned to the bytes shipped with this registry.
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    return {
        "id": name,
        "version": "1",
        "factory": factory,
        "source": {
            "repository": "https://github.com/mcgrof/knlp",
            "revision": "sha256:" + source_hash,
            "path": module.replace(".", "/") + ".py",
            "paper_url": paper,
        },
        "source_file_sha256": source_hash,
        "evidence_kind": kind,
        "object_role": role,
        "mode": mode,
        "required_inputs": inputs or ["cartridge_metadata", "queries"],
        "supported_operations": ["manifest_contract"],
        "config_schema": config_schema or _schema(),
        "default_config": defaults or {},
        "reference_validation": "not_checked",
    }


def builtin_algorithms() -> list[dict]:
    base = "routing.prefix_integrity.adapters:"
    entries = [
        _entry("full", base + "FullAdapter"),
        _entry("recency", base + "RecencyAdapter"),
        _entry(
            "anchor_recency",
            base + "AnchorRecencyAdapter",
            config_schema=_schema({"anchor": _COUNT, "recent": _COUNT}),
        ),
        _entry(
            "query_aware",
            base + "QueryAwareSelectorAdapter",
            config_schema=_schema(
                {"anchor": _COUNT, "recent": _COUNT, "declare_query_hash": _BOOL}
            ),
        ),
        _entry(
            "query_aware_scoped",
            base + "QueryAwareSelectorAdapter",
            config_schema=_schema(
                {
                    "anchor": _COUNT,
                    "recent": _COUNT,
                    "declare_query_hash": {"const": True},
                }
            ),
            defaults={"declare_query_hash": True},
        ),
    ]
    library = "routing.prefix_integrity.library_adapters:"
    methods = {
        "streaming_llm": ("StreamingLLM", "https://arxiv.org/abs/2309.17453"),
        "knorm": ("Knorm", None),
        "kivi": ("KIVI", "https://arxiv.org/abs/2402.02750"),
        "snapkv": ("SnapKV", "https://arxiv.org/abs/2404.14469"),
        "snapstream": ("SnapStream", None),
        "hisparse": ("HiSparse", "https://arxiv.org/abs/2608.07009"),
        "expected_attention": ("ExpectedAttention", None),
        "tova": ("TOVA", None),
        "h2o": ("H2O", None),
        "pyramidkv": ("PyramidKV", None),
        "adakv": ("AdaKV", None),
        "quest": ("Quest", None),
    }
    for name, (cls, paper) in methods.items():
        entries.append(
            _entry(
                name,
                library + cls,
                kind="design_emulation",
                role="request_working_set" if name == "quest" else "shared_prefix",
                mode="codec" if name == "kivi" else "selector",
                paper=paper,
                config_schema=_schema(
                    {"sink": _COUNT, "recent": _COUNT, "declare_query_hash": _BOOL}
                ),
            )
        )
    entries.append(
        _entry(
            "hisparse_working_set",
            library + "HiSparseWorkingSet",
            kind="design_emulation",
            role="request_working_set",
            inputs=["cartridge_metadata", "queries", "selected_positions"],
            config_schema=_schema({"declare_prefix_cache": _BOOL}),
            paper="https://arxiv.org/abs/2608.07009",
        )
    )
    entries.append(
        _entry(
            "deepseek_swa_replay",
            "routing.prefix_integrity.bounded_replay:BoundedReplay",
            kind="design_emulation",
            inputs=["cartridge_metadata", "queries", "synthetic_range_512"],
            paper="https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2",
            config_schema=_schema({"key": {"enum": ["prefix", "last", "history"]}}),
        )
    )
    return entries


def _reject_refs(value):
    if isinstance(value, dict):
        if "$ref" in value or "$dynamicRef" in value:
            raise ValueError(
                "config_schema must be self-contained (references are unsupported)"
            )
        for child in value.values():
            _reject_refs(child)
    elif isinstance(value, list):
        for child in value:
            _reject_refs(child)


def validate_entry(entry: dict) -> dict:
    required = {
        "id",
        "version",
        "factory",
        "source",
        "source_file_sha256",
        "evidence_kind",
        "object_role",
        "mode",
        "required_inputs",
        "supported_operations",
        "config_schema",
        "default_config",
    }
    if not isinstance(entry, dict) or not required.issubset(entry):
        raise ValueError(f"algorithm registration requires {sorted(required)}")
    allowed = required | {"reference_validation", "description"}
    if set(entry) - allowed:
        raise ValueError(f"unknown registration fields: {sorted(set(entry) - allowed)}")
    checked_id(entry["id"], "algorithm id")
    checked_id(entry["version"], "algorithm version")
    if not isinstance(entry["factory"], str) or not FACTORY_PATTERN.fullmatch(
        entry["factory"]
    ):
        raise ValueError("factory must be an importable module:factory")
    if (
        entry["evidence_kind"] not in EVIDENCE_KINDS
        or entry["object_role"] not in OBJECT_ROLES
    ):
        raise ValueError("unknown evidence_kind or object_role")
    if entry.get("reference_validation", "not_checked") != "not_checked":
        raise ValueError(
            "reference parity must be established by separate evidence, not a registry assertion"
        )
    if entry["mode"] not in {"selector", "codec", "selector+codec"}:
        raise ValueError("unknown mode")
    if not isinstance(entry["source_file_sha256"], str) or not re.fullmatch(
        r"[0-9a-f]{64}", entry["source_file_sha256"]
    ):
        raise ValueError("source_file_sha256 must pin the factory module bytes")
    source = entry["source"]
    if not isinstance(source, dict) or any(
        not isinstance(source.get(k), str) or not source[k]
        for k in ("repository", "revision", "path")
    ):
        raise ValueError("source requires repository, revision and path")
    for key in ("required_inputs", "supported_operations"):
        values = entry[key]
        if (
            not isinstance(values, list)
            or not values
            or any(not isinstance(v, str) or not v for v in values)
        ):
            raise ValueError(f"{key} must be a nonempty list of names")
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate {key}")
    schema = entry["config_schema"]
    if (
        not isinstance(schema, dict)
        or schema.get("type") != "object"
        or schema.get("additionalProperties") is not False
    ):
        raise ValueError(
            "config_schema must describe an object and forbid additional properties"
        )
    _reject_refs(schema)
    Draft202012Validator.check_schema(schema)
    if not isinstance(entry["default_config"], dict):
        raise ValueError("default_config must be an object")
    canonical_json(entry)  # Also reject non-finite numbers.
    return copy.deepcopy(entry)


class AlgorithmRegistry:
    """Load built-ins plus an explicitly configured local candidate manifest."""

    def __init__(self, path=None):
        entries = builtin_algorithms()
        if path is not None:
            path = Path(path)
            if path.stat().st_size > 1024 * 1024:
                raise ValueError("registry exceeds 1 MiB")
            document = json.loads(path.read_text())
            if (
                not isinstance(document, dict)
                or set(document) != {"schema_version", "algorithms"}
                or type(document["schema_version"]) is not int
                or document["schema_version"] != 1
            ):
                raise ValueError(
                    "registry must contain schema_version: 1 and algorithms"
                )
            if (
                not isinstance(document["algorithms"], list)
                or len(document["algorithms"]) > 128
            ):
                raise ValueError("registry supports at most 128 additional algorithms")
            entries.extend(document["algorithms"])
        self._entries = {}
        for entry in entries:
            record = validate_entry(entry)
            if record["id"] in self._entries:
                raise ValueError(f"duplicate algorithm id: {record['id']}")
            self._entries[record["id"]] = record

    def list(self) -> list[dict]:
        return [self.describe(key) for key in sorted(self._entries)]

    def describe(self, algorithm_id: str) -> dict:
        checked_id(algorithm_id, "algorithm id")
        if algorithm_id not in self._entries:
            raise ValueError(f"unknown algorithm: {algorithm_id}")
        return copy.deepcopy(self._entries[algorithm_id])

    def configuration(self, algorithm_id: str, config=None) -> dict:
        entry = self.describe(algorithm_id)
        if config is not None and not isinstance(config, dict):
            raise ValueError("config must be an object")
        merged = {**entry["default_config"], **(config or {})}
        if len(canonical_json(merged)) > 16384:
            raise ValueError("config exceeds 16 KiB")
        errors = sorted(
            Draft202012Validator(entry["config_schema"]).iter_errors(merged),
            key=lambda e: str(e.path),
        )
        if errors:
            raise ValueError(f"invalid algorithm config: {errors[0].message}")
        return merged
