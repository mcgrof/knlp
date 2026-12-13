# SPDX-License-Identifier: GPL-2.0
"""Small, dependency-free helpers for operator-installed GPU profiles."""

import hashlib
import json
from pathlib import Path
from statistics import fmean


def check(algorithm_id, expected, params, required, optional=()):
    if algorithm_id != expected or not isinstance(params, dict):
        raise ValueError("wrong adapter or invalid parameters")
    missing = set(required) - params.keys()
    extra = params.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(
            f"missing fields {sorted(missing)}, unknown fields {sorted(extra)}"
        )


def path(value):
    if not isinstance(value, str) or "\0" in value or not Path(value).is_absolute():
        raise ValueError("expected an absolute local path")
    return Path(value)


def integer(value, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"expected an integer in [{minimum}, {maximum}]")
    return value


def sha256(file):
    with file.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def jsonl(file):
    with file.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def fraction(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("expected a finite score in [0, 1]")
    return float(value)


def score(task, metric, n, native, candidate):
    return {
        "task": task,
        "metric": metric,
        "unit": "fraction",
        "higher_is_better": True,
        "n": integer(n, 1, 10**9),
        "native": fraction(native),
        "candidate": fraction(candidate),
    }


def row(task, metric, pairs):
    pairs = [[fraction(n), fraction(c)] for n, c in pairs]
    if not pairs:
        raise ValueError("no paired scores")
    native, candidate = zip(*pairs)
    return {
        **score(task, metric, len(pairs), fmean(native), fmean(candidate)),
        "pairs": pairs,
    }
