# Cross-model transfer controls

The [catalog](catalog.json) lists an experiment once even when its runner
evaluates a matrix of ablations. A local prefix on a method ID identifies
the tested variant. It does not claim invention of the underlying solver.

The existing [translation runners](../kv_translate/) need a compatible
PyTorch and Transformers installation, datasets and matching staged models.
Pin the exact data and revisions before a run. A smoke profile can use
the following `params` for `knlp_affine` after staging the two checkpoints
and WikiText-2 raw test split.

```json
{
  "source": "Qwen/Qwen2.5-0.5B",
  "target": "Qwen/Qwen2.5-1.5B",
  "ctx": 128,
  "cont_len": 32,
  "calib": 8,
  "dev": 2,
  "eval": 4,
  "seed": 0,
  "dtype": "float32"
}
```

Use shared `source`, `target`, `ctx`, `dtype` and the following optional
fields. The original runner defaults apply to omitted options. Keep
negative controls separate from competing algorithms.

| ID | Runner | Additional parameters and readout |
| --- | --- | --- |
| `knlp_controls` | `run_a0` | `seed, cont_len, n_prompts`. Inspect the round trip, wrong prompt and scrambled-position verdicts. |
| `knlp_affine` | `run_a1` | `seed, cont_len, calib, dev, eval`. Ridge support selection and key-only and value-only controls. |
| `knlp_weighted` | `run_a2` | Same plus `k`. Weighted and unweighted fits share a support size. |
| `knlp_residual` | `run_a3` | `seed, cont_len, calib, train, eval, steps, hidden, k`. Three correction arms with different losses or starting maps. |
| `knlp_layer_repair` | `run_a4` | `seed, cont_len, calib, eval, k`. Per-layer oracle and native-depth sweep. |
| `knlp_foldable` | `run_h1` | `seed, cont_len, calib, train, eval, steps, hidden, k_best, k_bytes`. Folded linear versus residual correction. |
| `knlp_probe` | `train_probe_distillation` | Absolute `signal_result` required. Optional `seed, max_steps`. Review `RESULT.json` for task and probe outcomes. |
| `knlp_recovery` | `recovery_runner` | Absolute `manifest` and `conditions`, plus `arm` as a list like `["base=/models/map.pt"]`. Optional `time_docs`. Inspect `RECEIPT.json`, matrix and timing records. |

For `knlp_sparse_repair`, pass only `{"config":"/data/repair.json"}`.
Stage the [fixed-budget workload](../kv_translate/sharing/run_repair_screen.py),
mapper and model snapshots. The runner controls its output and cache
directories. The 4,096-of-16,384 token comparison includes native prefill,
restore, mapping, uniform repair and key deviation. A configured block
comparison also runs uniform and key-ranking controls. The generation
receipt is diagnostic. Score raw answers separately. Never execute
generated code outside the runner's isolated scoring environment.

## External frozen comparisons

Two archived experiments require their matching source trees. They
are available only to operators with those inputs. The adapter never
downloads the implementations. Verify the original source provenance.
Use `adapters.archives.source_digest(Path(checkout))` from
`research.kv_sharing` to fingerprint the reviewed Python tree. Set
`checkout` to its absolute path and `source_sha256` to that digest.
The relevant versioned application modules are listed in
[archives.py](adapters/archives.py).

For `knlp_byte_bridge` add the absolute prepared bank directory in
`prepared` and the registered direction in `pair`. The frozen runner
compares a rotation with ridge and includes an endpoint-aligned transfer
for distinct tokenizers. It runs its self-test first. Read the archived
runner's own score files under the run's artifacts. Its output digest
index stays separate from the public board.

For `knlp_query_ridge` add absolute `bank` and `cache` paths and
`bank_sha256`. Stage the model revisions in the cache. The development
protocol checks native behavior and rotary layout, compares ridge and
rotation, then measures query-weighted keys alone and joint cache
replacement. It reports token-weighted excess loss and KL on each
domain. No held-out ranking follows from that development sweep.
