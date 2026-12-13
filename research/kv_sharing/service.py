# SPDX-License-Identifier: MIT
"""Local, operator-admitted jobs. Tool callers never supply paths or executable code."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .catalog import CATALOG, ROOT, SCHEMA, TESTS, adapter, method, entry
from .evidence import board, digest, label, read, write

TOOLS = (
    "list_algorithms",
    "describe_algorithm",
    "list_tests",
    "verify_algorithm",
    "list_profiles",
    "evaluate",
    "get_run",
    "leaderboard",
    "propose_experiment",
)


def validate_profile(profile):
    keys = {"algorithm_id", "knlp_commit", "scope", "timeout_s", "params", "comparison"}
    if not isinstance(profile, dict) or set(profile) != keys:
        raise ValueError("profile fields must be " + str(sorted(keys)))
    algorithm = profile["algorithm_id"]
    method(algorithm)
    if not re.fullmatch("[0-9a-f]{40}", profile["knlp_commit"]):
        raise ValueError("pin a source commit")
    if profile["scope"] not in ("smoke", "development", "held_out"):
        raise ValueError("unknown evaluation scope")
    if type(profile["timeout_s"]) is not int or not 1 <= profile["timeout_s"] <= 86400:
        raise ValueError("timeout_s must be 1..86400")
    c = profile["comparison"]
    if set(c) != {"source", "target", "protocol", "workload_sha256"}:
        raise ValueError("invalid matching information")
    for k in ("source", "target", "protocol"):
        label(c[k])
    if not re.fullmatch("[a-f0-9]{64}", c["workload_sha256"]):
        raise ValueError("pin the comparison manifest")
    if not isinstance(profile["params"], dict):
        raise ValueError("operator parameters must be an object")
    adapter(algorithm).validate(algorithm, profile["params"])
    if (
        method(algorithm)["adapter"] == "maps"
        and profile["params"]["bank_sha256"] != c["workload_sha256"]
    ):
        raise ValueError("comparison must pin the content-map bank")
    digest(profile)


def verify_source(commit):
    if (ROOT / ".git").exists():
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        dirty = subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=normal",
                "--",
                "research",
            ],
            cwd=ROOT,
        )
        if actual != commit or dirty:
            raise ValueError("use a clean checkout of the admitted revision")
    else:
        # A standalone archive has no Git metadata. Its operator pins the manifest externally.
        manifest = read(ROOT / "manifest.json")
        if manifest["schema"] != SCHEMA or sorted(manifest["algorithms"]) != sorted(
            CATALOG
        ):
            raise ValueError("manifest mismatch")
        for path, sha in manifest["files"].items():
            base = ROOT / path
            if (
                not base.resolve().is_relative_to(ROOT)
                or hashlib.sha256(base.read_bytes()).hexdigest() != sha
            ):
                raise ValueError("bundle hash mismatch")


class Service:
    def __init__(self, state, operator=None):
        self.state = Path(state).resolve()
        self.profiles = {}
        if operator:
            config = read(Path(operator))
            if set(config) != {"schema", "profiles"} or config["schema"] != SCHEMA:
                raise ValueError("invalid operator file")
            for key, profile in config["profiles"].items():
                if not re.fullmatch("[a-z0-9_-]{1,64}", key):
                    raise ValueError("invalid profile name")
                validate_profile(profile)
                self.profiles[key] = profile

    def list_algorithms(self) -> dict[str, object]:
        """List installed methods, references and reproduction scope."""
        return {"schema": SCHEMA, "algorithms": list(CATALOG.values())}

    def describe_algorithm(self, algorithm_id: str) -> dict[str, object]:
        """Show implementation, GPU count, coverage and admitted profiles."""
        return {
            **method(algorithm_id),
            "profiles": [
                k for k, p in self.profiles.items() if p["algorithm_id"] == algorithm_id
            ],
        }

    def list_tests(self, algorithm_id: str) -> dict[str, object]:
        """Report tests in the runner and explicitly identify coverage gaps."""
        tests = method(algorithm_id)["tests"]
        return {
            "tests": {
                k: {"description": v, "supported": k in tests} for k, v in TESTS.items()
            },
            "common": [
                "profile validation",
                "GPU availability",
                "finite scores",
                "cohort matching",
                "paired bootstrap when row observations exist",
                "workload wall time",
            ],
        }

    def verify_algorithm(self, algorithm_id: str) -> dict[str, object]:
        """Check installed code and profile syntax offline. No scientific verdict."""
        spec = method(algorithm_id)
        plugin = adapter(algorithm_id)
        if not all(callable(getattr(plugin, key, None)) for key in ("validate", "run")):
            raise ValueError("adapter interface missing")
        runner = entry(spec)
        if (
            runner
            and not ROOT.joinpath(*runner.split(".")).with_suffix(".py").is_file()
        ):
            raise ValueError("runner missing")
        if not set(spec["tests"]) <= TESTS.keys():
            raise ValueError("unknown test")
        profiles = self.describe_algorithm(algorithm_id)["profiles"]
        for key in profiles:
            validate_profile(self.profiles[key])
        if (ROOT / "manifest.json").exists():
            verify_source(None)
        return {
            "algorithm_id": algorithm_id,
            "status": "verified",
            "scope": "adapter and profile syntax only",
            "profiles": profiles,
            "gpu_tested": False,
            "gpus_required": spec["gpus"],
        }

    def list_profiles(self) -> dict[str, object]:
        """List safe profile names, pinned comparison fields and limits."""
        return {
            "profiles": {
                k: {f: v for f, v in p.items() if f != "params"}
                for k, p in self.profiles.items()
            }
        }

    def evaluate(self, algorithm_id: str, profile_id: str) -> dict[str, object]:
        """Request one admitted GPU job. Repeated calls return its existing receipt."""
        spec = method(algorithm_id)
        if profile_id not in self.profiles:
            return {"status": "profile_required", "gpus_required": spec["gpus"]}
        profile = self.profiles[profile_id]
        if profile["algorithm_id"] != algorithm_id:
            raise ValueError("profile is for another algorithm")
        ident = digest([SCHEMA, profile_id, profile])[:32]
        root = self.state / "runs" / ident
        if (root / "run.json").is_file():
            return self.get_run(ident)
        self.state.mkdir(parents=True, mode=0o700, exist_ok=True)
        with (self.state / "gpu.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"status": "busy"}
            if (root / "run.json").is_file():
                return self.get_run(ident)
            verify_source(profile["knlp_commit"])
            root.mkdir(parents=True, mode=0o700, exist_ok=False)
            info = {
                "algorithm_id": algorithm_id,
                "profile_id": profile_id,
                "run_id": ident,
                "status": "starting",
                "profile_sha256": digest(profile),
                "knlp_commit": profile["knlp_commit"],
                "scope": profile["scope"],
                "submitted": time.time(),
            }
            write(root / "profile.json", profile)
            write(root / "run.json", info)
            try:
                with (root / "worker.log").open("wb") as log:
                    # The inherited file description keeps the lock across client disconnects.
                    subprocess.Popen(
                        [sys.executable, "-m", "research.kv_sharing.worker", str(root)],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        pass_fds=(lock.fileno(),),
                        cwd=ROOT,
                        start_new_session=True,
                    )
            except OSError:
                write(
                    root / "run.json",
                    dict(info, status="failed", reason="worker launch"),
                )
                raise
        return info

    def get_run(self, run_id: str) -> dict[str, object]:
        """Read execution state, paired measurements and scoped integrity verdict."""
        if not re.fullmatch("[a-f0-9]{32}", run_id):
            raise ValueError("invalid run ID")
        root = self.state / "runs" / run_id
        if not (root / "run.json").is_file():
            raise ValueError("unknown run")
        run = read(root / "run.json")
        method(run["algorithm_id"])
        if run_id != run["run_id"]:
            raise ValueError("run ID mismatch")
        profile = read(root / "profile.json")
        if (
            digest(profile) != run["profile_sha256"]
            or digest([SCHEMA, run["profile_id"], profile])[:32] != run_id
            or profile["algorithm_id"] != run["algorithm_id"]
            or profile["knlp_commit"] != run["knlp_commit"]
        ):
            raise ValueError("profile integrity failure")
        if run["status"] == "completed":
            from .evidence import analyze

            payload = read(root / "result.json")
            expected = analyze(payload, profile, read(root / "device.json")["device"])
            if (
                any(run.get(key) != v for key, v in expected.items())
                or run["device"] != read(root / "device.json")["device"]
            ):
                raise ValueError("result integrity failure")
        return run

    def leaderboard(self) -> dict[str, object]:
        """Group eligible GPU results by comparison identity. Never pool across cohorts."""
        runs = []
        for path in sorted((self.state / "runs").glob("*/run.json")):
            if read(path)["algorithm_id"] in CATALOG:
                runs.append(self.get_run(path.parent.name))
        return board(runs)

    def propose_experiment(
        self,
        algorithm_id: str,
        hypothesis: str = "",
        change: str = "",
        falsifier: str = "",
    ) -> dict[str, object]:
        """Draft an inert, testable comparison. Text cannot install or start code."""
        spec = method(algorithm_id)
        if hypothesis == change == falsifier == "":
            if "repair" in spec["tests"] or "replay" in spec["tests"]:
                hypothesis = "A small sample of receiver queries can locate the highest-impact repair blocks."
                change = "Compare a query-weighted selection with uniform and key-only ranking. Charge for the sample."
                falsifier = "No held-out quality gain at equal rebuilt tokens, or selection erases the first-token saving."
            elif "switching" in spec["tests"]:
                hypothesis = (
                    "Short native refreshes can limit error after repeated switches."
                )
                change = "Compare refresh after measured drift with a fixed period under the same receiver work."
                falsifier = "The weaker starting order fails its quality margin or refresh costs exceed prefill."
            else:
                hypothesis = "Keys and values need different source layers for the same receiver layer."
                change = "Fit separate layer selectors for K and V under the original total mapper byte budget."
                falsifier = "No reduction in held-out KL or worse task accuracy versus the matched shared selector."
        if not all(
            isinstance(v, str) and 1 <= len(v.strip()) <= 2000
            for v in (hypothesis, change, falsifier)
        ):
            raise ValueError("supply bounded hypothesis, change and falsifier")
        data = {
            "baseline": algorithm_id,
            "hypothesis": hypothesis,
            "change": change,
            "falsifier": falsifier,
        }
        return {
            **data,
            "proposal_id": digest(data),
            "status": "proposal_only",
            "controls": [
                "matched receiver prefill",
                "unchanged baseline",
                "shuffled sender",
                "equal repair budget",
                "native restore",
                "isolated and reused branching prefixes",
            ],
            "tests": spec["tests"],
            "review": "Search prior art and hold the model revisions, split and decoding fixed. Report quality and total work.",
        }
