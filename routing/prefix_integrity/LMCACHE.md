# Test private KV branches and export a selector report

A query-specific selection must stay private even if it is deterministic
for a given query. Save the full dense state first. Test whether a second
request behaves as it would on a fresh, independently selected prefix.

The [experimental LMCache branch](https://github.com/mcgrof/LMCache/tree/experimental/pia-prefix-integrity)
implements a connector guard. knlp supplies evidence over a local JSON
interface. Each repository works without importing the other. Only the
optional cross-repository test imports LMCache.

## Reproduce the tensor experiment

Use Python 3.12, a separate environment and a CPU PyTorch wheel. From the
knlp root, the following versions reproduce the reference run.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m pip install -r routing/prefix_integrity/requirements-service.txt transformers==5.27.1
work=$(mktemp -d)
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
python -m routing.prefix_integrity.branch_replay --directory "$work/reference"
```

Read `replay.json` in that new directory. The run creates a smoke fixture,
evidence, `pia.json`, a raw `dense.kv` snapshot and a tensor report. It
refuses to reuse an existing output directory. Treat KV and evidence from
real checkpoints as private. The default model has two Llama layers with
random weights and no download. It uses 64 synthetic prefix tokens,
four tokens per block and eight retained blocks. Two question labels
determine two different sets of positions. Each test suffix has two
fixed token IDs. No language task or answer accuracy is evaluated.

1. Run the registered query-aware control. Its prefix-only reuse verdict
   must fail. Use the first two saved manifests, without rerunning selection.
2. Compute real dense KV. Create two private mappings, select A and
   overwrite A's mapping. Compare B with a fresh model prefill plus B's
   selection. Reopen the file to exercise later reuse. Reverse the order.
3. Require identical base bytes, selected KV, continuation KV and logits
   in both orders. The negative control gives B the rows selected for A.
   Its logits must diverge. A zero difference there is inconclusive.
   Exit 0 means the checks passed. A `CHECK` report exits 1.
4. Record dense versus selected drift separately. It measures the cost of
   selection in this fixture. The private-branch comparison isolates stale
   reuse. Exact parity may need investigation on nondeterministic devices.

For the optional cross-check install the branch including its common
native extensions in the same environment, or put the built checkout
on `PYTHONPATH`. Use the branch's
[build instructions](https://github.com/mcgrof/LMCache/blob/27853ca13e8a8e610a393e550d648b1627be7023/AGENTS.md).
Keep the checkout root for knlp off `PYTHONPATH` because its `kernels`
package can shadow the Transformers dependency. Run from the knlp root.

```sh
python -m routing.prefix_integrity.branch_replay --backend lmcache --directory "$work/fork"
python -m pytest --import-mode=importlib -q tests/routing/test_pia_*.py
```

The second run exercises the actual report reader, OS copy-on-write,
per-head SDK-format gather and disjoint paged copy. It checks both the
unpinned and pinned decisions against the JSON produced by knlp.
It uses no live serving transport, allocator or storage backend. Use
`--model-dir /path/to/local/llama` for a trusted dense Llama safetensors
checkpoint or `--device cuda` on a configured accelerator. Record the
checkpoint revision and file digests separately. The same synthetic
queries test mechanics. Real scoring and task quality need their own run.

## Export a report without PyTorch

The [PIA service](SERVICE.md) needs only the service requirements for
the CLI. Use repeated `--run-id` options to include additional selectors.

```sh
work=$(mktemp -d)
pia_service() {
    python -m routing.prefix_integrity.service_cli \
        --fixtures-root "$work/fixtures" --artifacts-root "$work/runs" "$@"
}
pia_service init-fixture --fixture smoke
pia_service test --algorithm query_aware --fixture smoke --budget 8 > "$work/test.json"
run=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$work/test.json")
pia_service export-lmcache --model test-model --run-id "$run" > "$work/pia.json"
sha256sum "$work/pia.json"
```

With MCP, call `test_prefix_integrity` first. Pass its run ID to
`get_lmcache_policy` with `{"model":"test-model","run_ids":["<run_id>"]}`.
The tool returns JSON. It cannot install a report or change the server.
Hash the exact bytes after saving. Never transport prompts or credentials
in policy fields. The CLI and MCP reader verify registered source identity,
evidence hashes, configuration, block budget and repeated verdicts.
This assumes the operator controls the evidence directory. A checksum
does not authenticate whoever generated the file.

## Run a guarded MP experiment

Use the [connector settings](https://github.com/mcgrof/LMCache/blob/27853ca13e8a8e610a393e550d648b1627be7023/docs/source/developer_guide/prefix_integrity.rst).
Choose a dedicated MP storage namespace. Use the actual vLLM model name
instead of `test-model`. Disable local prefix caching and lazy offload.
The scheduler reads the file once at initialization. CPU evaluation can
run before model loading. It need not run inside vLLM.

| Connector configuration | Ordinary dense request | Declared selector |
| --- | --- | --- |
| No PIA file | Existing behavior | Existing behavior |
| `lmcache.mp.pia_manifest` only | Normal access in a new namespace | Recompute privately |
| File and reviewed `lmcache.mp.pia_restore_sha256` | Same namespace for the same file | Only exact, repeatable matches can read dense KV. Every selection stays private. |

First finish a dense producer's save. A later request passes
`{"lmcache.token_drop":{"algorithm":"query_aware","config":{"budget_k":8}}}`
in `kv_transfer_params`. This illustrative selector tests policy routing.
It does not install a worker algorithm. The config digest covers sorted
compact ASCII JSON of the evaluated options with defaults plus `budget_k`
in **fixture blocks**. Other plugin conventions need an explicit mapping.
Scores omitted by a cache hit, changed RoPE positions, partially transformed
prefill and recurrent state require separate compatibility work.

The operator pin approves a **dense read experiment**. Even a FAIL on
sharing an old selection can be useful when testing a fresh private
selection. A passing metadata screen never grants writeback. Review the
actual algorithm, version, model, loader, deployment boundary and every
rule before pinning. Keep serving binaries and files immutable. Codes
that mutate KV without declaring token dropping are outside this guard.
For rollback remove both options, restart and use a known clean namespace.
