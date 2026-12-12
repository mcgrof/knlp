# Two workers serving five EMO pools

Start by changing **which weights are resident** with exactly the same
prompts, batches and masks. Then compare scheduling on the two devices.
This directory supplies a placement planner, a single-worker GPU replay,
a parity check and serving integration fixtures. The GPU replay uses
the knlp fused EMO path. The vLLM runner port remains an experiment.

## Prepare one immutable plan

Run from the knlp root. Use a selector run from [batched_union.py](batched_union.py)
and the same five [calibrated pools](calibrate_pool.py). Point TRACE at
batched-union.json, POOLS at a directory of pool-NAME-r32.json files,
and OUT at a new output directory outside the source tree. Use the
original EMO BF16 geometry with 16 layers, 127 routed experts and one
always-active shared expert per layer. The planner uses the Python
standard library.

```bash
S=scripts/emo_ifp
mkdir -p "$OUT"
pools=()
domains=()
for d in arc health psychology history politics; do
    pools+=(--pool "$d" "$POOLS/pool-$d-r32.json")
    domains+=(--domain "$d" "$DATA/$d.json")
done
python3 "$S/hierarchy.py" "$TRACE" "$OUT/plan.json" "${pools[@]}"
python3 -m unittest discover -s "$S" -p test_hierarchy.py -v
```

DATA files have the same items, id and context fields as batched_union.py.
Keep **all five** on each worker because the selector sometimes picks a
different domain. Pass `--assignment oracle` to a separate plan for a
label control. Use `--group-a arc health psychology` to pin the division.
The planner checks the layer union, sizes, trace order and totals, then
records content hashes. It strips model outputs. Verify original input
hashes independently before comparing runs. A union count alone cannot
authenticate membership.

The default minimizes the larger packed routed set, then the total,
then sorts pool names to break ties. It enumerates nonempty disjoint
assignments of pools. The underlying experts may overlap. The JSON
includes all candidate splits. Worker agreement counts predicted and
labeled pools on the same side. It cannot establish answer quality.
Counts exclude shared layers, attention, router weights, embeddings,
workspace, padding, caching and transfer buffers.

## Check one device at a time

Copy the same plan to both devices. Set SIDE to a or b. Use MODEL for
the verified EMO checkpoint directory, REV for the pinned model plus
tokenizer identity, and TILES for the local fused kernel config. The
loader executes the checkpoint's Python code. Use an audited revision.
Provide enough host memory for the full BF16 checkpoint and packing.
The existing Torch, Transformers and Triton environment for EMO is
required. Keep report files outside the source checkout.

```bash
for layout in split mirror; do
    python3 "$S/hierarchy_worker.py" "$OUT/plan.json" "$MODEL" \
        "$OUT/$SIDE-$layout.json" --worker "$SIDE" --layout "$layout" \
        --model-revision "$REV" --configs "$TILES" "${domains[@]}" \
        --batch 1 --decode 16 --mode fixed --limit 8
done
```

Collect the four reports in the same OUT directory, then run

```bash
python3 "$S/hierarchy_check.py" "$OUT/plan.json" \
    "$OUT"/{a,b}-{split,mirror}.json --limit 8
```

Use a new output directory per comparison. Omit both limits to require
complete coverage. Start with batch one. Investigate every difference in
token IDs, candidate mask hashes or prompt hashes. Check logits and ties
before attributing a token difference to numerical rounding. The checker
returns failure on any divergence. Repeat at batches 8 and 16.

- **split** loads the model on CPU, trims expert and gate rows and
  transfers the packed group to the GPU. The shared expert stays last.
- **mirror** keeps the full five-pool union on each worker. It replays
  the same assignment and restricts selection to the same logical group.
  This control isolates layout. A work-conserving pooled queue is a
  separate serving comparison.
- **fixed** uses the chosen domain's 32 calibrated IDs throughout.
- **prompt** keeps the top 24 by calibration probability. At each layer,
  sum gate probabilities for the complete unpadded prompt within the
  worker group. Add eight other IDs with the largest sums. Prefer smaller
  original IDs on ties. Freeze each mask through decode. This can change
  early prompt states using later prompt tokens. Disable prefix reuse,
  chunked prefill and independent chunk selection for this arm.

The token gate still applies a masked softmax and selects seven routed
experts. The 24 anchors are candidates, distinct from the shared branch.
If a group holds exactly 32 IDs, the prompt choice degenerates to fixed.
Mask setup and the extra gate evaluation cost time. The underlying
run_batch timer starts after input packing. Batch wall time also includes
mask setup and input packing. Neither timer includes ingress, network,
selector fitting, waiting or model loading. Reports include greedy output
IDs and memory counters. Protect them like input data. The replay has no
live queue and cannot measure distributed throughput or answer accuracy.

## Test the vLLM boundary

Use the [vLLM Semantic Router v0.5 example](https://github.com/vllm-project/semantic-router/tree/b6f719ab19ddb2c1cce69e9cd250eb96684b12f9/config/recipes/standalone-greetings)
as the schema reference. Run in three terminals on the same loopback
network. A container's loopback is a separate network.

```bash
# First terminal
python3 scripts/emo_ifp/hierarchy_probe.py echo
# Second terminal, using a compatible vllm-sr installation
vllm-sr config validate --config scripts/emo_ifp/hierarchy_vsr.yaml
vllm-sr serve --config scripts/emo_ifp/hierarchy_vsr.yaml
# Third terminal
python3 scripts/emo_ifp/hierarchy_probe.py probe
```

Only synthetic markers are sent. All five must return the expected
backend, alias and unchanged marker. This verifies wiring. Remove the
markers for any quality comparison. Run a real domain signal in shadow
on the unmodified requests and compare it with the mean-embedding
selector. Preserve the actual backend decision in a server-side log.

[hierarchy_vllm.py](hierarchy_vllm.py) is a CPU reference for a custom
gateway and worker integration. Keep a trusted registry of logical masks
and eligible replicas. Pass a fresh server ID and a pinned identity
including weights, tokenizer, adapter, precision, routing policy and
generation of the registry. Strip client-supplied routing metadata.
Bind once, resolve the manifest on the worker, verify its hash and expand
the actual scheduled order for every forward. Release after cancellation
or completion. Never route an in-flight KV cache to another worker.

Stock vLLM cannot implement this experiment by model alias alone.
Validate the [request protocol](https://github.com/vllm-project/vllm/blob/1b13e120aeebc21026c222cd832dc688e8282e9b/vllm/entrypoints/openai/chat_completion/protocol.py)
and implement a compatible [model integration](https://github.com/vllm-project/vllm/blob/1b13e120aeebc21026c222cd832dc688e8282e9b/docs/contributing/model/registration.md).
Test the complete route from ingress through engine IPC to the gate.
Refuse unknown or missing route IDs. The optional fields identify a
previously registered mask. They carry no weights and do not implement
masking. Start with prefix caching off. For fixed masks, only enable
reuse after testing both request orders, route changes and tenant
isolation. Keep adaptive routing uncached until its complete dependency
history is represented before lookup.
