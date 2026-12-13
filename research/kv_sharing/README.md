# Cross-model KV sharing over MCP

Can a receiver reuse another model's attention cache and keep its answer
quality? Compare each handoff against the same receiver reading the text.
Then measure which costs it saves. A cheap map that drops the answer is
still a negative result.

The [sharing board](../../docs/kv-sharing-leaderboard.html) separates tasks
and model pairs. The [prefix board](../../docs/prefix-integrity-leaderboard.html)
asks a different question. Can two continuations reuse the same prefix
without altering it or changing the result of the same transfer run in
isolation? Neither score alone proves a serving speedup.

## Start locally

Python 3.11 or newer on Linux runs the CLI. The optional Model Context
Protocol (MCP) transport uses the Python SDK in [requirements.txt](requirements.txt).
It does not require a model download. In a clean checkout run

```sh
python -m pip install -r research/kv_sharing/requirements.txt
python -m research.kv_sharing call list_algorithms
python -m research.kv_sharing call list_tests '{"algorithm_id":"cache_bridge"}'
python -m research.kv_sharing call verify_algorithm '{"algorithm_id":"cache_bridge"}'
python -m research.kv_sharing
```

The last command serves JSON-RPC over stdio. Set the MCP client's working
directory to the repository or bundle root and the command to the absolute
path of its Python interpreter. Pass `["-m","research.kv_sharing"]` as the
argument list. Omit the operator file for discovery-only use. No request
can install code, select a path or start a rental. The test suite uses
`python -m pytest -q tests/kv_sharing`. Optional model tests use the
separate environments in [MAPS.md](MAPS.md) and [repair profiles](adapters/DROID_RARE.md).

## Pick the methods to ship

```sh
make defconfig-kv-sharing-cache-bridge
make kv-sharing-build KV_SHARING_OUT=build/bridge
(cd build/bridge && python -m research.kv_sharing call list_algorithms)
make defconfig-kv-sharing
# Optionally refine the selection with make menuconfig.
make kv-sharing-build KV_SHARING_OUT=build/shared
python -m research.kv_sharing.build --algorithm swat --out build/one-paper
```

The first preset selects just CacheBridge. The second selects every
adapter. The last command is the equivalent single-method builder used
by [AI Post Transformers](https://github.com/mcgrof/ai-post-transformers/blob/main/docs/aipt.md).
Repeated `--algorithm` selects a subset. Use a fresh destination when
changing sources or methods. The builder follows local Python imports and
includes the selected catalog, server, adapters, dependent runner code,
licenses and a manifest of file hashes. Two methods can share a solver
or a runner module. Only the selected IDs are callable. The unbuilt
checkout intentionally exposes the full registry. Server bundles omit
the builder, site generator, tests, model weights, data and external
author repositories. Third-party dependencies retain their own terms.
A clean build is a packaging check. It says nothing about GPU quality.

## Run an experiment

Start with [the two-model smoke example](MAPS.md#gpu-smoke-test) for an
actual operator file. For other profiles use [paper adapters](ADAPTERS.md)
or [experimental controls](CONTROLS.md). The evaluator assumes an isolated
operator-managed environment with a pinned interpreter, model snapshots,
datasets, approved checkpoints and accelerator visibility. Check input
hashes out of band before admission. Some historical runners deserialize
trusted artifacts or execute external code. Use no credentials or open
network access in this environment. The offline Hub flags alone are
insufficient for isolation.

```sh
python -m research.kv_sharing --state "$STATE" --operator "$STATE/operator.json" serve
```

| Tool | Arguments | Result |
| --- | --- | --- |
| `list_algorithms` | none | Installed methods, comparisons, dependencies and provenance |
| `describe_algorithm` | `algorithm_id` | One method and its installed profiles |
| `list_tests` | `algorithm_id` | Supported checks and explicit gaps. Optional checks depend on the profile |
| `verify_algorithm` | `algorithm_id` | Local runner, interface, profile syntax and bundle file checks |
| `list_profiles` | none | Admitted IDs, scope, model labels, comparison hash and deadline |
| `evaluate` | `algorithm_id, profile_id` | Submit a GPU job or recover its original receipt |
| `get_run` | `run_id` | Status, metrics, eligibility and evidence digest |
| `leaderboard` | none | Eligible runs in this state directory, grouped by cohort |
| `propose_experiment` | `algorithm_id` and optional `hypothesis, change, falsifier` together | Reviewable experiment idea. No execution |

A profile selects a complete protocol with its required controls. The
client cannot remove hard cases at submission. Schema `knlp.kv-sharing.v1`
contains `profiles` keyed by a short lowercase ID. Each entry binds
`algorithm_id`, `knlp_commit`, `scope`, `timeout_s`, `comparison` and
adapter-specific `params`. The timeout covers the worker's process group
and must be 1–86,400 seconds. Choose `smoke`, `development` or `held_out`.
Set the public `comparison.source`, `target` and `protocol` labels and
the SHA-256 of the frozen comparison manifest in `workload_sha256`.
Include model and tokenizer revisions, example IDs, calibration and test
splits, direction, scorer, seed, context length, precision, generation
settings, repair budget and relevant execution conditions. For the two
fixed-depth maps pin the bank directly and encode revision and conditions
in the labels. Never put a private path or hardware identifier in a label.

Use one local state root per reserved device set. An inherited file lock
allows one active job there. `busy` is retryable. `profile_required`
means no such profile was admitted. Repeat the same request after a lost
reply. The profile ID and contents determine one run ID. Poll during
`starting` and `running`. A client disconnect leaves the worker running.
Terminal states are `completed`, `gpu_required`, `failed` and `timed_out`.
After an interrupted supervisor or power loss, inspect the process group,
reservation and saved logs before admitting a fresh trial ID. Do not
reuse a directory for a different trial. The state root contains raw,
potentially sensitive output. It belongs outside the source tree.

Inspect `runs/RUN_ID/result.json` and `artifacts/` for controls and
diagnostics. GPU-hours are the adapter's elapsed seconds times its device
count divided by 3,600. This includes work on the host inside that
interval. An allocator peak covers only the current process since the last
reset. Subprocess peaks, storage charges, allocation lifetime and serving
latency need independent instrumentation.

## Publish a matched comparison

A hypothesis can fail in a completed run. Verify endpoint competence,
disjoint inputs, native restore, selection constraints and measurement
scope before promotion. The service rejects nonfinite scores and
inconsistent paired means. A paired interval uses 1,000 seeded bootstrap
resamples of the declared independent unit. Aggregate-only reports have
no inferred interval. The cohort hash includes the frozen comparison,
backend, task, metric, unit, direction of improvement, sample count and
native score. Each run stays visible. Timings with different native
measurements stay separate.

Only held-out GPU measurements with paired scores and no failed
restore are eligible. A failed branch check stays visible alongside the
score. A missing check or smoke bank supplies no integrity claim.
A successful job with only a diagnostic receipt supplies no rank.

```sh
python -m research.kv_sharing --state "$STATE" evidence "$RUN_ID" --out "$REVIEW"
python -m research.kv_sharing --state "$STATE" export --out "$STATE/board.json"
python -m research.kv_sharing.render --reviewed "$APPROVED"
```

Keep all three directories outside Git. Review each hash-named JSON
file before copying it into the complete approved set. The renderer
uses only the reviewed files to update the two HTML tables. It refuses
to drop old measurements. A deployment may instead serve the reviewed
aggregate on the same origin and set the boards' `kv-sharing-feed` meta
tag to that path. Keep evidence files outside the source repository.
For a paper package publish the exact reviewed receipt at its own
stable URL. Never publish the private state directory.

## Add a method

1. Compare the paper against [catalog.json](catalog.json). Identify the
   receiver operation, required training, tokenizer boundary, cache ownership
   and actual change. Separate a new method from an ablation or a control.
2. Implement a module under [adapters](adapters/) with
   `validate(algorithm_id, params)` and `run(algorithm_id, params, out)`.
   Keep model imports inside the runner. Return finite JSON with a list
   of `rows` and a `diagnostics` object. Use [common.py](adapters/common.py)
   for fractions and [integrity.py](adapters/integrity.py) for aligned
   branch tests. Never report native prefill as an unmeasured zero.
3. Each row needs `task, metric, unit, higher_is_better, n, native, candidate`.
   Add `pairs` of native and candidate values only for independent paired
   units. Resample at the conversation or document level when applicable.
   Preserve the method-specific adverse controls. Set diagnostics scope
   to `diagnostic` or `oracle` for noncompetitive comparisons.
4. Add the catalog record, Kconfig symbol and all-method preset. Link
   the unversioned arXiv ID to the paper's actual method. Use a new
   `knlp_` ID for local variants and document their differences on a
   dedicated page. Register dependencies as Python imports or the runner
   entry. Test score pairing, failed controls and the isolated build.
5. Compare the paired quality interval to a margin declared before the
   run. Measure both cold and resident paths, including sender work,
   transfer, repair, memory and first-token cost, before claiming savings.
   Present negative results with the same evidence as positive results.
   The queue can start this work before a draft. A later paper package
   reuses the pinned adapter only after GPU evidence and approval.
