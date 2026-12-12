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

## Preflight and probe one or two engines

Use the [standalone reader](https://github.com/mcgrof/LMCache/blob/324ac9beeae7f09510052672354581256401b24a/docs/design/integration/vllm/experimental/prefix-integrity.md#preflight-before-model-loading)
before launching a private lab engine. It requires only Python. From
the fork root, set `MODEL` to the exact model used in the export and
`REPORT` to its absolute path. The file must remain immutable. Use the
same MP server for two engines. This example prints configuration only.

```sh
python -I -S lmcache/integration/vllm/experimental/prefix_integrity.py \
  "$REPORT" --model "$MODEL" --port 5555
```

Start with no restore pin. Read the generated config and the fork's
launch instructions. After review, an explicit `--restore-sha256` pin
allows a separate read-only experiment. Use the same policy bytes, salt
domain, model revision, dtype and worker implementation across engines.

From knlp, plan ten synthetic requests without sending any. Supply the
actual MP chunk size in tokens. Each prompt has two complete chunks and
two suffix tokens. Use a model with vocabulary size at least 100 and room
for that prompt plus two generated tokens.

```sh
python -m routing.prefix_integrity.mp_probe --model "$MODEL" --chunk-size 256
```

Use `--execute` only against a dedicated local lab. The primary port
defaults to 8000. To send the fresh control and second request to another
engine add `--alternate-port 8001`. The test uses the vLLM completions
API on 127.0.0.1. It does not follow redirects or read proxy settings.

```sh
python -m routing.prefix_integrity.mp_probe --model "$MODEL" --chunk-size 256 \
  --selector '{"algorithm":"query_aware","config":{"budget_k":8}}' \
  --port 8000 --execute > probe.json
```

Each order starts with an independently salted second request, then a
dense producer, two selections and a dense recheck. It checks the exact
prompt IDs, greedy token IDs and chosen-token log probabilities. The
selector envelope declares a route only. Replace it with the actual
installed algorithm and its full evaluated configuration to test that
algorithm. The budget is in fixture blocks, independent of MP chunk size.

Exit 0 means a dry run or equal observed outputs. Exit 1 records a
discrepancy. Exit 2 reports an invalid configuration, transport or response.
Always correlate request and response IDs with the MP traces. Verify
that saving finished before lookup, that the second request retrieved the
expected dense chunks, and that neither selector stored any KV. A delay
via `--settle` is only a scheduling aid. A miss, a skipped plugin and a
successful restore can all produce identical outputs. The probe therefore
always reports `cache_hit_verified: false`. Record worker execution, full
logits, continuation KV and physical device reads separately.

For a dense-hit control, add `--warm-control`. Each order adds a dense
seed and a dense recheck in a separate namespace. With two endpoints,
both dense writers run on the primary and both dense hits run on the
alternate. The probe compares fresh with fresh and warm with warm at
zero tolerance. It also reports the fresh-to-warm difference. On a CPU
Qwen2.5-0.5B-Instruct run, dense reuse changed chosen-token log
probabilities by up to 4.77e-6 with the guard enabled and disabled.
Verify completed transfers separately for both warm requests.

Use `--mp-metrics-port PORT` with the HTTP port of a dedicated local MP
server and the prometheus-client parser installed. Run one probe at a
time. Each response includes changes in lookup, completed store and
completed retrieve counters across that request. The counters cover the
whole server. A second client or a delayed completion can change the
attribution. Require positive dense controls to establish counter
coverage. Absent series contribute zero and cannot establish isolation
on their own.

## Reproduce the Qwen CUDA page-copy comparison

Use a separate CUDA environment with Transformers 5.2.0, KVPress revision
`0c911702741198df6f5120efe9b4302b6969d849`, and the common native extension
built for the LMCache fork at `695b684f9aff1abcaeaf47ee0554fcad79bccf44`.
The RTX 4090 replay used Python 3.11 and Torch 2.8.0.dev20250319+cu128.
Set `MODEL` to the local Qwen2.5-0.5B-Instruct snapshot directory for
revision `7ae557604adf67be50417f59c2c2f167def9a775`. The weight file
`model.safetensors` has SHA-256
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.

Run from a neutral directory with absolute paths to both checkouts.
The script loads local weights, uses a temporary dense snapshot and
prints JSON when every comparison passes.

```sh
for dtype in float32 bfloat16; do
    PYTHONPATH="$LMCACHE" HF_HUB_OFFLINE=1 python \
        "$KNLP/routing/prefix_integrity/knorm_cuda_replay.py" \
        "$MODEL" --dtype "$dtype" > "knorm-$dtype.json" || exit 1
done
```

The replay compares every layer's disjoint GPU pages with a packed
gather, then compares selected KV, continuation KV and all suffix logits
with fresh selection by KVPress. The script owns its pages and does
not enable a serving policy.

## Live dense restore with a private K-norm selection

The [worker experiment](https://github.com/mcgrof/LMCache/pull/1) uses a dedicated dense producer, an isolated MP service and a read-only vLLM consumer. With a shared 256-token prefix and two distinct 254-token suffixes, the consumer kept 136 positions per head. A worker acknowledgment after the CUDA fence publishes the disjoint destination pages only when the original request generation still owns its source allocation.

On an RTX 4090, both engines used Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775`, batch-invariant BF16, eager FlashAttention 2, synchronous scheduling and 256-token prefill steps. Four warm and four L1-evicted comparisons matched fresh selection for every selected layer, continuation KV, both full next-token logit vectors and generated tokens. The filesystem-backed trials each retrieved 256 tokens and produced a process-accounted 3 MiB storage read. The provider's underlying device remained opaque.

The whole-prompt fresh control gave a different suffix KV in 23 layers despite a byte-exact dense prefix. Preserve prefill partitioning when reproducing this result. The fixed-fixture worker route and the [policy PR](https://github.com/LMCache/LMCache/pull/7419) have separate review scopes.
