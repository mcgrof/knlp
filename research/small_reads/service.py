# SPDX-License-Identifier: MIT
"""Transport-independent small-read research service."""

from copy import deepcopy
from pathlib import Path
import tempfile

from . import __version__
from .adapters import FORMATS, load_input
from .analysis import analyze, applicability, compare
from .catalog import Catalog
from .common import digest, identifier, locked, read_json
from .configuration import describe
from .demo import run as run_demo
from .jobs import Jobs
from .schema import schema, validate
from .store import Store


class Service:
    def __init__(self, state_root, operator_config=None):
        self.store = Store(state_root)
        config = read_json(operator_config) if operator_config else {}
        if config and (
            config.get("schema_version") != 1
            or config.keys()
            - {
                "schema_version",
                "workflow_registry",
                "inputs",
                "profiles",
                "max_active_jobs",
            }
        ):
            raise ValueError("Unsupported operator configuration")
        self.catalog = Catalog(config.get("workflow_registry"))
        self.inputs = {}
        for item in config.get("inputs", []):
            if not {
                "id",
                "workflow_id",
                "format",
                "path",
            } <= item.keys() or item.keys() - {
                "id",
                "workflow_id",
                "format",
                "path",
                "options",
                "sha256",
            }:
                raise ValueError("Invalid registered input")
            name = identifier(item["id"])
            workflow = self.catalog.workflow(item["workflow_id"])
            if (
                name in self.inputs
                or item["format"] not in FORMATS
                or item["format"] not in workflow["formats"]
            ):
                raise ValueError("Invalid input ID or workflow format")
            self.inputs[name] = item
        self.jobs = Jobs(
            self.store, config.get("profiles"), config.get("max_active_jobs", 1)
        )

    def capabilities(self):
        return {
            "service": "knlp-small-reads",
            "version": __version__,
            "transport": "local stdio; CLI shares the same backend",
            "workflow_count": len(self.catalog.workflows),
            "profiles": [
                {
                    "id": p["id"],
                    "kind": p["kind"],
                    "workflow_ids": p.get("workflow_ids", []),
                    "timeout_seconds": p["timeout_seconds"],
                }
                for p in self.jobs.profiles.values()
            ],
            "max_active_jobs": self.jobs.max_active,
            "llm_required_for_analysis": False,
            "background_agent_enabled": any(
                p["kind"] == "assessment" for p in self.jobs.profiles.values()
            ),
            "automatic_workflow_activation": False,
            "paper_labels": ["kv cache sharing", "small random reads"],
            "paper_ingest_starts_jobs": False,
        }

    def calculate_amplification(self, intent_bytes, device_bytes):
        if (
            type(intent_bytes) is not int
            or type(device_bytes) is not int
            or intent_bytes <= 0
            or device_bytes < 0
        ):
            raise ValueError(
                "Expected positive intent bytes and nonnegative device bytes"
            )
        return {
            "intent_bytes": intent_bytes,
            "device_bytes": device_bytes,
            "amplification": device_bytes / intent_bytes,
            "evidence_kind": "arithmetic_on_supplied_numbers",
        }

    def list_workflows(self):
        result = []
        for workflow in self.catalog.workflows.values():
            item = deepcopy(workflow)
            item["installed_run_profiles"] = [
                p["id"]
                for p in self.jobs.profiles.values()
                if p["kind"] == "experiment" and item["id"] in p["workflow_ids"]
            ]
            item["registration_sha256"] = digest(workflow)
            result.append(item)
        return {"workflows": result}

    def describe_workflow(self, workflow_id):
        result = self.catalog.workflow(workflow_id)
        result["registration_sha256"] = digest(result)
        return result

    def get_config_contract(self, workflow_id):
        return describe(self.catalog.workflow(workflow_id))

    def resolve_config(self, workflow_id, parameters=None):
        values = self.catalog.parameters(workflow_id, parameters)
        result = describe(self.catalog.workflow(workflow_id), parameters=values)
        record_id = self.store.put("configuration", result)
        return {
            "configuration_id": record_id,
            **{k: v for k, v in result.items() if k != "configuration_text"},
        }

    def get_schema(self, name):
        return schema(name)

    def list_inputs(self):
        return {
            "inputs": [
                {k: item[k] for k in ("id", "workflow_id", "format")}
                for item in self.inputs.values()
            ]
        }

    def import_capture(self, input_id):
        identifier(input_id)
        if input_id not in self.inputs:
            raise ValueError("Unknown operator-installed input ID")
        capture = load_input(self.inputs[input_id])
        capture_id = self.store.capture(capture)
        return {"capture_id": capture_id, "analysis": analyze(capture)}

    def list_captures(self):
        return {
            "captures": [
                {
                    "capture_id": key,
                    "workflow_id": item["workflow_id"],
                    "variant": item["variant"],
                    "evidence_kind": item["evidence_kind"],
                }
                for key, item in self.store.list("capture")
            ]
        }

    def analyze_capture(self, capture_id):
        if not capture_id.startswith("capture-"):
            raise ValueError("Expected a capture ID")
        return {"capture_id": capture_id, **analyze(self.store.get(capture_id))}

    def compare_captures(self, baseline_id, candidate_id, recipe_id=None):
        baseline, candidate = self.store.get(baseline_id), self.store.get(candidate_id)
        recipe = self.catalog.recipe(recipe_id) if recipe_id else None
        if (
            recipe
            and recipe_id
            not in self.catalog.workflow(baseline["workflow_id"])["recipe_ids"]
        ):
            raise ValueError("Recipe is not registered for this workflow")
        result = {
            "baseline_id": baseline_id,
            "candidate_id": candidate_id,
            "recipe_id": recipe_id,
            **compare(baseline, candidate, recipe),
        }
        return {"comparison_id": self.store.put("comparison", result), **result}

    def run_cpu_demo(self, parameters=None):
        values = self.catalog.parameters("synthetic", parameters)
        with tempfile.TemporaryDirectory(
            prefix="small-reads-", dir=self.store.root
        ) as work:
            capture = run_demo(values, work)
        capture_id = self.store.capture(capture)
        return {"capture_id": capture_id, "analysis": analyze(capture)}

    def list_recipes(self, workflow_id=None):
        names = (
            self.catalog.workflow(workflow_id)["recipe_ids"]
            if workflow_id
            else list(self.catalog.recipes)
        )
        return {"recipes": [self.catalog.recipe(name) for name in names]}

    def recommend_recipes(self, capture_id):
        capture = self.store.get(capture_id)
        return {
            "capture_id": capture_id,
            "recommendations": [
                applicability(self.catalog.recipe(name), capture["features"])
                for name in self.catalog.workflow(capture["workflow_id"])["recipe_ids"]
            ],
        }

    def plan_experiment(self, workflow_id, recipe_id, parameters=None, capture_id=None):
        workflow = self.catalog.workflow(workflow_id)
        if recipe_id not in workflow["recipe_ids"]:
            raise ValueError("Recipe is not registered for this workflow")
        recipe = self.catalog.recipe(recipe_id)
        features = {}
        if capture_id:
            capture = self.store.get(capture_id)
            if capture["workflow_id"] != workflow_id:
                raise ValueError("Planning capture belongs to another workflow")
            features = capture["features"]
        plan = {
            "schema_version": 1,
            "workflow_id": workflow_id,
            "workflow_sha256": digest(workflow),
            "recipe": recipe,
            "parameters": self.catalog.parameters(workflow_id, parameters),
            "capture_id": capture_id,
            "applicability": applicability(recipe, features),
            "qualification": workflow["readiness"],
            "kconfig": workflow["kconfig"],
            "required_artifacts": [
                "resolved configuration and source revisions",
                "application intent and output digest",
                "file requests and complete attributed device capture",
                "matched cache and total-memory controls",
                "paired repeats and separate timing without tracing",
            ],
            "execution_started": False,
        }
        return {"plan_id": self.store.put("plan", plan), **plan}

    def start_experiment(
        self,
        workflow_id,
        profile_id,
        parameters=None,
        idempotency_key=None,
        candidate_id=None,
    ):
        workflow = self.catalog.workflow(workflow_id)
        if workflow["readiness"] != "supported":
            raise ValueError("Workflow requires adapter qualification before execution")
        profile = self.jobs.profiles.get(profile_id)
        if not profile or workflow_id not in profile.get("workflow_ids", []):
            raise ValueError("Profile is not admitted for this workflow")
        if (
            profile.get("output", {}).get("format", "normalized-v1")
            not in workflow["formats"]
        ):
            raise ValueError("Output adapter is not registered for this workflow")
        request = {
            "schema_version": 1,
            "workflow_id": workflow_id,
            "workflow_sha256": digest(workflow),
            "parameters": self.catalog.parameters(workflow_id, parameters),
            "kconfig": workflow["kconfig"],
        }
        if candidate_id is not None:
            request["candidate_id"] = self._candidate_request(candidate_id)[
                "candidate_id"
            ]
        resolved = self.resolve_config(workflow_id, parameters)
        request["configuration_id"] = resolved["configuration_id"]
        request["resolved_config"] = self.store.get(resolved["configuration_id"])[
            "configuration_text"
        ]
        return self.jobs.start("experiment", profile_id, request, idempotency_key)

    def enqueue_candidate(self, candidate):
        with locked(self.store.root / "candidates.lock"):
            return self._enqueue_candidate(candidate)

    def ingest_paper_queue(self, snapshot, expected_sha256):
        from .papers import ingest

        return ingest(self, snapshot, expected_sha256)

    def advance_paper(
        self,
        routing_id,
        candidate_id,
        policy_id,
        assessment_profile,
        implementation_profile=None,
    ):
        from .papers import advance

        return advance(
            self,
            routing_id,
            candidate_id,
            policy_id,
            assessment_profile,
            implementation_profile,
        )

    def paper_work_report(self, routing_id):
        from .papers import report

        return report(self, routing_id)

    def _enqueue_candidate(self, candidate, index=None):
        value = validate("candidate", candidate)
        if (value["queue"] == "papers") != (value["event_kind"] == "paper"):
            raise ValueError(
                "Paper events belong in papers; repository events belong in ecosystem"
            )
        identity = {
            k: value[k] for k in ("queue", "source_url", "revision", "event_kind")
        }
        key = digest(identity)
        if index is None:
            index = {
                item["source_key"]: (rid, item)
                for rid, item in self.store.list("candidate")
            }
        if key in index:
            record_id, existing = index[key]
            return {
                "candidate_id": record_id,
                "duplicate": True,
                "metadata_differs": existing["candidate"] != value,
            }
        result = {"schema_version": 1, "source_key": key, "candidate": value}
        record_id = self.store.put("candidate", result)
        index[key] = (record_id, result)
        return {
            "candidate_id": record_id,
            "duplicate": False,
            "metadata_differs": False,
        }

    def list_candidates(self, queue=None):
        if queue not in (None, "papers", "ecosystem"):
            raise ValueError("Unknown discovery queue")
        return {
            "candidates": [
                {"candidate_id": key, **item}
                for key, item in self.store.list("candidate")
                if queue is None or item["candidate"]["queue"] == queue
            ]
        }

    def _candidate_request(self, candidate_id):
        value = self.store.get(candidate_id)
        if not candidate_id.startswith("candidate-"):
            raise ValueError("Expected candidate ID")
        return {
            "schema_version": 1,
            "candidate_id": candidate_id,
            "candidate": value["candidate"],
            "workflows": list(self.catalog.workflows.values()),
            "recipes": list(self.catalog.recipes.values()),
            "capture_schema": schema("capture"),
        }

    def start_candidate_assessment(
        self, candidate_id, profile_id, idempotency_key=None
    ):
        return self.jobs.start(
            "assessment",
            profile_id,
            self._candidate_request(candidate_id),
            idempotency_key,
        )

    def start_workflow_implementation(
        self, candidate_id, assessment_job_id, profile_id, idempotency_key=None
    ):
        assessment = self.jobs.get(assessment_job_id)
        if assessment["state"] != "COMPLETED" or assessment["kind"] != "assessment":
            raise ValueError("A completed candidate assessment is required")
        result = assessment["result"]
        if (
            result["candidate_id"] != candidate_id
            or result["assessment"]["verdict"] != "candidate"
        ):
            raise ValueError("Assessment does not admit this candidate")
        request = self._candidate_request(candidate_id)
        request.update(
            assessment_id=assessment["result_id"],
            assessment=result["assessment"],
            workflow_schema=schema("workflow"),
        )
        profile = self.jobs.profiles.get(profile_id, {})
        if not profile.get("repository"):
            raise ValueError("Implementation jobs require an isolated pinned worktree")
        return self.jobs.start("implementation", profile_id, request, idempotency_key)

    def get_job(self, job_id):
        return self.jobs.get(job_id)

    def cancel_job(self, job_id):
        return self.jobs.cancel(job_id)

    def get_evidence(self, record_id):
        if record_id.startswith("job-"):
            record = self.jobs.get(record_id)
            from .common import beneath, file_digest

            for artifact in record.get("artifacts", []):
                if (
                    file_digest(beneath(self.jobs.path(record_id), artifact["name"]))
                    != artifact["sha256"]
                ):
                    raise ValueError("Job artifact digest mismatch")
                if artifact["name"] == "metrics.json" and read_json(
                    self.jobs.path(record_id) / "metrics.json"
                ) != record.get("metrics"):
                    raise ValueError("Job metrics differ from evidence")
            return record
        return self.store.get(record_id)
