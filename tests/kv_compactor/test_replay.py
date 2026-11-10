# SPDX-License-Identifier: MIT
"""Compact-prefix replay acceptance refuses partial, empty, duplicate
and same-process consumers."""

import json
from types import SimpleNamespace

from research.kv_compactor import replay as RP

KEYS = [["a_v0", "p0"], ["a_v0", "p1"], ["a_v1", "p0"]]


def _producer(tmp):
    (tmp / "prod").mkdir()
    (tmp / "prod" / "index.json").write_text(
        json.dumps({"process_id": 1, "expected": KEYS})
    )
    (tmp / "prod" / "live.jsonl").write_text(
        "".join(
            json.dumps({"artifact": a, "probe": p, "reply_ids": [i]}) + "\n"
            for i, (a, p) in enumerate(KEYS)
        )
    )
    return tmp / "prod"


def _consumer(tmp, name, pid, keys, ids=None):
    d = tmp / name
    d.mkdir()
    rows = [
        {
            "artifact": a,
            "probe": p,
            "reply_ids": [ids[i] if ids else KEYS.index([a, p])],
            "source_tokens_processed": 0,
        }
        for i, (a, p) in enumerate(keys)
    ]
    (d / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "consumer.json").write_text(
        json.dumps({"process_id": pid, "answers": len(rows)})
    )
    return d


def _compare(tmp, prod, consumers):
    RP.cmd_compare(
        SimpleNamespace(
            producer=prod,
            consumers=consumers,
            out=tmp / "v.json",
            strict=False,
            tolerance=0.0,
        )
    )
    return json.loads((tmp / "v.json").read_text())


def test_two_full_consumers_pass(tmp_path):
    prod = _producer(tmp_path)
    v = _compare(
        tmp_path,
        prod,
        [_consumer(tmp_path, "a", 2, KEYS), _consumer(tmp_path, "b", 3, KEYS)],
    )
    assert v["pass"], v


def test_partial_empty_and_same_process_fail(tmp_path):
    prod = _producer(tmp_path)
    full = _consumer(tmp_path, "a", 2, KEYS)
    assert not _compare(tmp_path, prod, [full, _consumer(tmp_path, "b", 3, KEYS[:1])])[
        "pass"
    ]
    assert not _compare(tmp_path, prod, [full, _consumer(tmp_path, "c", 4, [])])["pass"]
    assert not _compare(tmp_path, prod, [full, _consumer(tmp_path, "d", 2, KEYS)])[
        "pass"
    ]
    assert not _compare(tmp_path, prod, [full])["pass"]
    assert not _compare(tmp_path, prod, [full, _consumer(tmp_path, "e", 1, KEYS)])[
        "pass"
    ]


def test_different_tokens_fail(tmp_path):
    prod = _producer(tmp_path)
    v = _compare(
        tmp_path,
        prod,
        [
            _consumer(tmp_path, "a", 2, KEYS),
            _consumer(tmp_path, "b", 3, KEYS, ids=[9, 9, 9]),
        ],
    )
    assert not v["pass"] and v["consumers"][1]["token_identical"] == 0
