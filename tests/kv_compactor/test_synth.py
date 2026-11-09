# SPDX-License-Identifier: MIT
"""Paired records: same tokens in both versions, every answer changes,
splits share no people, codes or wordings, and the scorer is strict."""

import collections
import random
import re

from research.kv_compactor import synth as S


def test_versions_hold_the_same_words_and_change_every_answer():
    for i in range(50):
        fam = S.make_family("train", i, random.Random(i))
        a, b = (v.record for v in fam.versions)
        words = lambda t: collections.Counter(re.findall(r"[\w-]+", t))
        assert a != b and words(a) == words(b)
        for p0, p1 in zip(fam.versions[0].probes, fam.versions[1].probes):
            assert p0["question"] == p1["question"] and p0["gold"] != p1["gold"]
            assert p0["gold"] in p1["distractors"] or p0["kind"] == "lookup"


def test_splits_are_disjoint_and_test_wordings_reserved():
    splits = {
        n: S.make_split(n, k, 7) for n, k in (("train", 64), ("dev", 16), ("test", 16))
    }
    seen = {}
    for name, fams in splits.items():
        people = {
            p["gold"]
            for f in fams
            for v in f.versions
            for p in v.probes
            if p["kind"] == "binding"
        }
        codes = {
            q["question"].split("locker ")[1].split()[0].rstrip("?.")
            for f in fams
            for q in f.versions[0].probes
            if q["kind"] == "binding" and "locker " in q["question"]
        }
        for other, (op, oc) in seen.items():
            assert not people & op and not codes & oc, (name, other)
        seen[name] = (people, codes)
    for f in splits["test"]:
        for p in f.versions[0].probes:
            assert p["question"].startswith(
                ("What is the home city", "Name the person")
            )


def test_score_needs_the_gold_and_no_other_value():
    probe = {"gold": "Lisbon", "distractors": ["Oslo", "Porto"]}
    assert S.score("Lisbon", probe) and S.score("Lisbon.\nmore", probe)
    assert not S.score("Lisbon or Oslo", probe) and not S.score("Oslo", probe)
    assert not S.score("", probe) and not S.score("Lisbonne", probe)


def test_manifest_does_not_depend_on_hash_randomization():
    import os
    import subprocess
    import sys

    code = (
        "from research.kv_compactor import synth as S;"
        "print(S.manifest({'dev': S.make_split('dev', 8, 3)}, 3)['digest'])"
    )
    out = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in (1, 2)
    }
    assert len(out) == 1
