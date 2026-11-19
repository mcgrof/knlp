# SPDX-License-Identifier: GPL-2.0
"""Regressions for observations that block-only digests used to hide."""

import json

import pytest

from routing.prefix_integrity.adapters import load_adapter
from routing.prefix_integrity.datatypes import BlockManifest, BlockStatus
from routing.prefix_integrity.harness import _digest, run_validate


def _cartridge(tmp_path):
    path = tmp_path / "prefix"
    path.mkdir()
    (path / "cartridge.pt").touch()
    (path / "meta.json").write_text(
        json.dumps(
            {
                "model": "synthetic/manifest-only",
                "dtype": "float32",
                "budget_tokens": 8,
                "n_layers": 1,
                "n_heads": 1,
                "head_dim": 2,
                "prefix_token_ids_sha256": "0" * 64,
            }
        )
    )
    return str(path)


class TokenSelector:
    name = "token-control"
    policy = "prefix_cache"
    cache_key_fields = ("prefix_hash",)
    has_custom_restore_path = True

    def manifest(self, request, num_blocks, budget_k, block_size):
        return BlockManifest.from_token_mask(
            num_blocks, block_size, [0, 1, 2, 3, request["position"]]
        )


def _run(tmp_path, adapter, queries, repeats=3):
    return run_validate(
        _cartridge(tmp_path),
        "unused-when-instance-is-given",
        queries,
        budget_k=2,
        block_size=4,
        pins="A1R0",
        repeats=repeats,
        adapter=adapter,
    )


def test_different_tokens_in_same_partial_block_are_query_dependent(tmp_path):
    result = _run(
        tmp_path,
        TokenSelector(),
        [{"query": "a", "position": 4}, {"query": "b", "position": 5}],
    )
    assert result["metrics"]["manifest_stability"] == 1  # identical block sets
    assert result["metrics"]["artifact_stability"] == 2  # different exact cuts
    assert result["metrics"]["same_query_artifact_count"] == 1
    assert result["classification"] == "DANGEROUS_FOR_PREFIX_SHARING"
    assert result["observation_granularity"] == "token_positions"


def test_token_nondeterminism_inside_one_partial_block_is_detected(tmp_path):
    class AlternatingSelector(TokenSelector):
        calls = 0

        def manifest(self, request, num_blocks, budget_k, block_size):
            self.calls += 1
            request["position"] = 4 + self.calls % 2
            return super().manifest(request, num_blocks, budget_k, block_size)

    queries = [{"query": "same", "position": 4}]
    result = _run(tmp_path, AlternatingSelector(), queries)
    assert result["metrics"]["same_query_artifact_count"] == 2
    assert result["classification"] == "DANGEROUS_FOR_PREFIX_SHARING"
    assert queries == [{"query": "same", "position": 4}]
    first = result["per_query_manifests"][0]
    assert result["per_query_manifest_digests"][0] == _digest(BlockManifest(**first))
    assert len(result["per_query_observed_manifest_digests"][0]) == 2


def test_reused_manifest_object_does_not_rewrite_earlier_observations(tmp_path):
    class ReusingSelector(TokenSelector):
        stored = BlockManifest.from_token_mask(2, 4, [0, 1, 2, 3, 4])

        def manifest(self, request, num_blocks, budget_k, block_size):
            self.stored.retained_positions[-1] = request["position"]
            return self.stored

    result = _run(
        tmp_path, ReusingSelector(), [{"position": 4}, {"position": 5}], repeats=1
    )
    assert result["per_query_manifests"][0]["retained_positions"][-1] == 4
    assert result["per_query_manifests"][1]["retained_positions"][-1] == 5


def test_block_only_partial_observation_is_explicit(tmp_path):
    class BlockOnlySelector(TokenSelector):
        def manifest(self, request, num_blocks, budget_k, block_size):
            return BlockManifest(
                2, [BlockStatus.INTACT, BlockStatus.PARTIAL], [0, 1], 4
            )

    result = _run(tmp_path, BlockOnlySelector(), [{"query": "a"}])
    assert result["observation_granularity"] == "block_status_only"


def test_equivalent_whole_block_and_token_masks_have_same_digest():
    blocks = BlockManifest.from_selected(3, [0, 2], block_size=4)
    tokens = BlockManifest.from_token_mask(3, 4, [0, 1, 2, 3, 8, 9, 10, 11])
    assert _digest(blocks) == _digest(tokens)


@pytest.mark.parametrize("selection", [[-1], [2], [True], [0.5], ["1"]])
def test_invalid_block_indices_are_rejected(selection):
    with pytest.raises(ValueError):
        BlockManifest.from_selected(2, selection, block_size=4)


@pytest.mark.parametrize("selection", [[-1], [8], [False], [0.5], ["1"]])
def test_invalid_token_indices_are_rejected(selection):
    with pytest.raises(ValueError):
        BlockManifest.from_token_mask(2, 4, selection)


@pytest.mark.parametrize("num_blocks,block_size", [(-1, 4), (True, 4), (2, 0)])
def test_invalid_geometry_is_rejected(num_blocks, block_size):
    with pytest.raises(ValueError):
        BlockManifest.from_selected(num_blocks, [], block_size=block_size)


def test_inconsistent_block_status_is_rejected():
    with pytest.raises(ValueError, match="non-missing"):
        BlockManifest(2, [BlockStatus.INTACT, BlockStatus.MISSING], [1], 4)


def test_inconsistent_token_positions_are_rejected():
    with pytest.raises(ValueError, match="token positions do not match"):
        BlockManifest(2, [BlockStatus.INTACT] * 2, [0, 1], 4, [0, 1, 2, 3, 4])


def test_adapter_cannot_change_prefix_geometry(tmp_path):
    class WrongGeometry(TokenSelector):
        def manifest(self, request, num_blocks, budget_k, block_size):
            return BlockManifest.from_selected(num_blocks, [0], block_size=1)

    with pytest.raises(ValueError, match="geometry differs"):
        _run(tmp_path, WrongGeometry(), [{"query": "a"}])


@pytest.mark.parametrize("algorithm", ["query_aware", "snapkv"])
def test_unknown_configuration_is_not_silently_discarded(algorithm):
    with pytest.raises(TypeError):
        load_adapter(algorithm, {"misspelled_parameter": True})


def test_injected_adapter_cannot_silently_ignore_configuration(tmp_path):
    with pytest.raises(ValueError, match="adapter_config"):
        run_validate(
            _cartridge(tmp_path),
            "ignored",
            [{"position": 4}],
            budget_k=2,
            block_size=4,
            adapter=TokenSelector(),
            adapter_config={"ignored": True},
        )


def test_worker_evidence_reuses_evaluated_observations(tmp_path, monkeypatch):
    from routing.prefix_integrity import service_worker

    class CountingSelector(TokenSelector):
        calls = 0

        def manifest(self, request, num_blocks, budget_k, block_size):
            self.calls += 1
            request["position"] = 4 + self.calls % 2
            return super().manifest(request, num_blocks, budget_k, block_size)

    adapter = CountingSelector()
    monkeypatch.setattr(
        service_worker, "_instantiate", lambda entry, config: (adapter, "0" * 64)
    )
    output = service_worker.execute(
        {
            "operation": "test_prefix_integrity",
            "algorithm": {"factory": "unused:factory"},
            "config": {},
            "fixture_path": _cartridge(tmp_path),
            "queries": [{"id": "a", "query": "a"}, {"id": "b", "query": "b"}],
            "budget_k": 2,
            "block_size": 4,
            "repeats": 3,
        }
    )
    assert adapter.calls == 6  # No extra candidate run to regenerate evidence.
    for observed, stored in zip(
        output["result"]["per_query_manifests"], output["manifests"]
    ):
        assert observed["retained_positions"] == stored["retained_positions"]
