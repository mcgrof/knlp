# SPDX-License-Identifier: GPL-2.0
"""Optional, CPU-only model check. The registry itself has no torch dependency."""

import json

import pytest

from routing.prefix_integrity.branch_replay import run_replay


@pytest.mark.parametrize("backend", ["torch", "lmcache"])
def test_private_and_stale_replay(tmp_path, backend):
    if backend == "lmcache":
        pytest.importorskip("lmcache.integration.vllm.experimental.prefix_cow")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    directory = tmp_path / "pair"
    report = run_replay(directory, backend=backend)
    assert report["paged_copy_checked"] == (backend == "lmcache")
    assert report["status"] == "PASS"
    assert report["base_unchanged"]
    assert report["kept_tokens"] == 32
    assert report["prefix_tokens"] == 64
    assert len(report["directions"]) == 2
    for case in report["directions"]:
        assert case["fresh_logit_max_abs"] == 0
        assert case["fresh_continuation_max_abs"] == 0
        assert case["stale_logit_max_abs"] > 0
        assert case["selected_kv_equal"]
    policy = json.loads((directory / "pia.json").read_text())
    assert policy["rules"][0]["status"] == "FAIL"
    assert json.loads((directory / "replay.json").read_text()) == report
    with pytest.raises(FileExistsError):
        run_replay(directory)
