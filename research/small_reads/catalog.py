# SPDX-License-Identifier: MIT
"""Declarative workload and intervention contracts, independent of an LLM."""

from copy import deepcopy

from jsonschema import Draft202012Validator

from .common import PACKAGE, identifier, read_json
from .schema import validate


class Catalog:
    def __init__(self, extensions=None):
        self.workflows = {}
        self.recipes = {
            r["id"]: r for r in read_json(PACKAGE / "recipes.json")["recipes"]
        }
        sources = [read_json(PACKAGE / "workflows.json")]
        if extensions:
            sources.append(read_json(extensions))
        for source in sources:
            if source.get("schema_version") != 1 or set(source) != {
                "schema_version",
                "workflows",
            }:
                raise ValueError("Unsupported workflow registry")
            for workflow in source["workflows"]:
                item = validate("workflow", workflow)
                identifier(item["id"])
                if item["id"] in self.workflows:
                    previous = self.workflows[item["id"]]
                    if (
                        previous["readiness"] != "candidate"
                        or item["readiness"] != "supported"
                    ):
                        raise ValueError(
                            "Only an operator extension may qualify a candidate workflow"
                        )
                Draft202012Validator.check_schema(item["parameters"])
                if item["parameters"].get("additionalProperties") is not False:
                    raise ValueError("Workflow parameters must reject unknown fields")
                if set(item["recipe_ids"]) - self.recipes.keys():
                    raise ValueError("Unknown recipe in workflow")
                self.workflows[item["id"]] = item

    def workflow(self, name):
        identifier(name)
        if name not in self.workflows:
            raise ValueError(f"Unknown workflow: {name}")
        return deepcopy(self.workflows[name])

    def recipe(self, name):
        identifier(name)
        if name not in self.recipes:
            raise ValueError(f"Unknown recipe: {name}")
        return deepcopy(self.recipes[name])

    def parameters(self, workflow_id, supplied=None):
        specification = self.workflow(workflow_id)["parameters"]
        if supplied is not None and not isinstance(supplied, dict):
            raise ValueError("Parameters must be an object")
        values = {
            k: deepcopy(v["default"])
            for k, v in specification.get("properties", {}).items()
            if "default" in v
        }
        values.update(supplied or {})
        errors = list(Draft202012Validator(specification).iter_errors(values))
        if errors:
            raise ValueError(errors[0].message)
        return values
