# Prefix Integrity Analysis (PIA)

PIA is a preflight harness for any KV-cache compression, pruning, routing,
quantization, or offload algorithm. Before an algorithm is tested inside LMCache
or a distributed KV store, PIA asks a narrower question than a benchmark does:
after the algorithm touches a logical prefix cache entry, is that entry still a
reloadable, reusable, position-compatible, and semantically close cache object?

This is a cache-contract evaluation, not a leaderboard. The failure it is built
to catch is the one that is invisible if you only plot compression ratio against
model accuracy: an algorithm holds next-token accuracy on one prompt while
quietly making two requests that share a prefix disagree on what the prefix
object is. That breaks prefix sharing and KV offloading even though the accuracy
plot looks fine.

PIA uses **Cartridges as deterministic stand-ins for prefix-cached / offloaded
KV blocks**. A cartridge is a fixed precomputed KV cache with stable block
boundaries, so it is a cheap, reproducible prefix object you can run an algorithm
against without rerunning prefill. It does not require LMCache or distributed
serving.

## Algorithm registry and MCP service

The optional [CPU evaluation service](SERVICE.md) adds versioned algorithm
registrations, bounded workers, saved evidence, and a local MCP interface.
New adapters use the same tools without changing the transport. Registrations
distinguish synthetic controls, design emulations and actual implementations.
The service does not turn the existing emulations into paper reproductions or
launch model-quality evaluations.

## Private branches for LMCache

[Reproduce a two-request failure](LMCACHE.md) using real CPU KV tensors,
then export a versioned selector report through the CLI or MCP service.
The reference replay also runs without LMCache.

## What it measures

The harness runs a candidate algorithm against a cartridge in one of three
modes — `selector` (chooses which blocks survive), `codec` (transforms KV
tensors but keeps every logical block), or both — and replays many suffix/query
requests that share the same `prefix_hash`. From that replay it computes:

- **Block survival**: prefix reuse efficiency (PRE), hot-block PRE, anchor and
  recent survival, contiguous-prefix survival, partial-block rate. A partial
  block is *not* intact: it may be usable by a custom kernel but is not reusable
  by ordinary block-hash prefix caching.
- **Determinism / cache-key safety**: how many distinct selected-block sets and
  artifact digests the same `prefix_hash` produces, across re-runs (determinism)
  and across queries (query-dependence). A query-dependent artifact keyed only
  by `prefix_hash` is the silent danger.
- **Storage geometry**: contiguous read ranges, read amplification, and the
  compression-ratio coefficient of variation across requests.
- **Semantic drift** (GPU): next-token KL divergence and top-1 / top-k
  agreement of the candidate against the full-cartridge baseline.

Hard gates turn these into a `PASS` / `WARN` / `FAIL` status, a `danger_score`,
and one of five plain-language classifications: `SAFE_FOR_PREFIX_OFFLOAD`,
`SAFE_ONLY_WITH_EXTENDED_CACHE_KEY`, `SAFE_ONLY_WITH_CUSTOM_CONNECTOR`,
`ROUTING_ONLY_NOT_PREFIX_CACHE_SAFE`, `DANGEROUS_FOR_PREFIX_SHARING`.

The published-method adapters include SnapStream. Its prompt-tail selection
changes the compacted object across suffixes that share an earlier prefix, and
its per-head token layout leaves ordinary cache blocks partial. Under a
prefix-only key it therefore fails as `DANGEROUS_FOR_PREFIX_SHARING`; adding a
query identity still leaves the compact layout dependent on a custom connector.
This CPU result is a cache-contract classification, not a claim about model
quality or throughput.

## CPU path (selector mode, no model)

The block-survival, determinism, and storage metrics need no model and no GPU:

```bash
python -m routing.prefix_integrity.cli validate \
  --cartridge /path/to/cartridge_dir \
  --algorithm query_aware \
  --queries queries.jsonl \
  --budgets 8,16,32 \
  --pins A1R2K13 \
  --out /path/to/report_dir
```

`--algorithm` is a built-in (`full`, `recency`, `random`, `anchor_recency`,
`a1r2k13`, `kri_prior`, `query_aware`) or a `package.module:factory` spec for a
custom adapter. Each K budget writes `result.json`, `result.md`, and
`block_survival.csv`.

## GPU path (semantic drift)

Semantic drift loads a real model and the cartridge tensors and measures how far
the candidate moves the next-token distribution from the full-cartridge
baseline. The query's position ids are pinned to the original prefix offset, so
drift is attributable to the algorithm rather than to re-indexing:

```bash
python -m routing.prefix_integrity.semantic_drift \
  --model Qwen/Qwen2.5-7B-Instruct \
  --cartridge /path/to/cartridge_dir \
  --queries queries.jsonl \
  --algorithm query_aware --mode selector --budget-k 16 \
  --out semantic.json
```

Fold the result back into the verdict with `--semantic-json semantic.json` on
the `validate` call.

## KVPress compression drift

The [KVPress drift runner](kvpress_drift.py) compares actual KVPress compression
methods with an uncompressed model cache. It uses four synthetic questions
over a shared context and writes next-token KL divergence, top-1 agreement,
greedy-answer match, and expected-answer retrieval to JSON.

Install `torch`, `kvpress`, `transformers`, and `accelerate` in the model
environment, then run:

```bash
python -m routing.prefix_integrity.kvpress_drift \
  --model Qwen/Qwen2.5-7B-Instruct \
  --compression-ratio 0.75 \
  --out kvpress.json
```

`--presses adakv,snapkv` runs only the named presses; without it, every press
in the installed KVPress runs. The output records the KVPress, Transformers,
PyTorch and Accelerate versions and the attention implementation, because
press behavior changes between KVPress releases.

AdaKV is not a scorer. KVPress's `AdaKVPress` wraps a scorer press and moves
its budget between heads, so the runner builds it around SnapKV. AdaKV masks
evicted keys at attention time and keeps them in the cache, so the cache
length after an AdaKV press is still the full context.

The default `--attn-implementation eager` matches the published table, and
H2O needs it because it reads attention weights. AdaKV in KVPress 0.5.5
refuses eager attention, so run it on its own:

```bash
python -m routing.prefix_integrity.kvpress_drift \
  --presses adakv --attn-implementation sdpa \
  --out kvpress_adakv.json
```

`--compression-ratio 0.75` removes about 75% of the context cache. Compression
happens before each question is appended, so this measures query-independent
quality loss. Cross-query prefix reuse needs a separate cache-contract replay.
The runner records a per-method error if a press has an incompatible API and
continues with the remaining methods.

## Writing an adapter

Implement `select_blocks(request, num_blocks, budget_k) -> list[int]` (selector)
and/or a `transform_cartridge` step (codec). Declare intent with class
attributes `policy` (`prefix_cache` | `routing` | `offload_codec`),
`cache_key_fields`, and `has_custom_restore_path`; the harness checks those
claims against observed behavior. The verdict is the collision between what the
algorithm claims and what it does.
