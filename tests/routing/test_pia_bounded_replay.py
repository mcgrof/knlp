# SPDX-License-Identifier: GPL-2.0
"""Regression tests for replay-dependent publication keys."""

import pytest
from routing.prefix_integrity.bounded_replay import TOKENS, PATHS, simulate
from routing.prefix_integrity.fixtures import create_synthetic_fixture
from routing.prefix_integrity.service import PIAService


def test_controls():
    cold = simulate(TOKENS, ())
    for path in PATHS:
        assert simulate(TOKENS, path, intact=True) == cold
        assert simulate(TOKENS, path, replay=2560) == cold
        assert simulate(TOKENS, path) == simulate(TOKENS, path)
    for hit in (126, 128):
        assert simulate(TOKENS, (hit,)) == cold
    assert simulate(TOKENS, (130,)) != cold
    assert simulate((123,) + TOKENS[1:], ()) != cold
    for suffix in ((10, 20), (99, 42)):
        extended = simulate(TOKENS + suffix, (130,))
        for layer, values in simulate(TOKENS, (130,)).items():
            assert extended[layer][:256] == values
    with pytest.raises(ValueError):
        simulate(TOKENS, (129,))


def test_first_new_pair_after_a_shared_hit():
    # Pair 192 contains tokens 385 and 386 in the one-based example.
    paths = [(384,), (130, 384), (256, 384)]
    states = [simulate(TOKENS, path) for path in paths]
    assert [state[2][192] for state in states] == [12977203] * 3
    assert [state[8][192] for state in states] == [294020623, 294097230, 293962387]


def test_publication_key(tmp_path):
    root = tmp_path / "fixtures"
    create_synthetic_fixture(root)
    create_synthetic_fixture(root, "range", replay=True)
    svc = PIAService(root, tmp_path / "runs")
    name = "deepseek_swa_replay"
    assert (
        svc.test_prefix_integrity(name, "smoke", 16)["execution_status"]
        == "UNSUPPORTED"
    )
    for key in ("prefix", "last", "history"):
        report = svc.test_prefix_integrity(name, "range", 32, {"key": key})
        assert report["execution_status"] == "COMPLETED", report
        result = report["result"]
        metrics = result["metrics"]
        assert metrics["artifact_stability"] == 1
        assert metrics["payload_variants"] > 1
        assert len(metrics["identity_probe"]) == len(PATHS)
        endings = [r for r in metrics["identity_probe"] if r["hits"][-1:] == [384]]
        assert len({r["final_128"] for r in endings}) == 3
        if key == "history":
            assert metrics["conflicting_keys"] == 0
            assert result["classification"] == "SAFE_ONLY_WITH_EXTENDED_CACHE_KEY"
            assert result["status"] == "PASS"
        else:
            assert metrics["conflicting_keys"] > 0
            assert result["classification"] == "DANGEROUS_FOR_PREFIX_SHARING"
            assert result["status"] == "FAIL"
