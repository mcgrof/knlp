# Repair profiles

Each example is the `params` object of an operator profile. Pin the current
knlp commit separately. Stage the data, model snapshots and GPU dependencies
before starting the worker. The worker uses the offline Hugging Face cache.

## DroidSpeak

Use `algorithm_id=droidspeak` and install the
[runner dependencies](../../droidspeak/requirements.txt) with a suitable
PyTorch build. Prepare the exact HotpotQA file once in a connected environment.

```sh
python - <<'PY'
from pathlib import Path
from research.droidspeak.data import download_hotpotqa
download_hotpotqa(Path("data/longbench/hotpotqa.jsonl"))
PY
```

The adapter checks the SHA-256 of that file. Use the absolute path and two
distinct model or adapter revisions. For a small smoke test use these Qwen2.5
base and Instruct snapshots.

```json
{
  "dataset": "/data/longbench/hotpotqa.jsonl",
  "sender_revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
  "receiver_revision": "7ae557604adf67be50417f59c2c2f167def9a775",
  "profile_samples": 2,
  "eval_samples": 4,
  "max_context_tokens": 2048,
  "max_new_tokens": 16
}
```

For the [Mistral adapter comparison](../../../docs/droidspeak.html), use the
following pair. The revisions identify the independent knlp run. The paper
did not publish exact revisions.

```json
{
  "dataset": "/data/longbench/hotpotqa.jsonl",
  "sender_model": "mistralai/Mistral-7B-v0.1",
  "receiver_model": "mistralai/Mistral-7B-v0.1",
  "sender_revision": "27d67f1b5f57dc0953326b2601d68371d40ea8da",
  "receiver_revision": "27d67f1b5f57dc0953326b2601d68371d40ea8da",
  "sender_adapter": "predibase/conllpp",
  "sender_adapter_revision": "b9d370f421cb61389e345763ec629e50a58c2676",
  "receiver_adapter": "predibase/glue_sst2",
  "receiver_adapter_revision": "19fb298486384199e1be21caeb0e87ddc2140726",
  "seed": 20261013,
  "profile_samples": 50,
  "eval_samples": 50,
  "max_context_tokens": 2048,
  "max_new_tokens": 32
}
```

The runner first checks full receiver cache parity. It then selects a
contiguous layer interval on the profile split. On disjoint examples the
adapter reports paired answer F1 and local time to first token. It records
direct reuse and sender controls. Timing excludes sender cache creation and
transport. A first-token speedup here cannot establish network serving gains.

To test branch isolation after profiling, add `prefix_bank` and
`prefix_bank_sha256` to either profile, using the [branch bank](../MAPS.md).
The adapter reapplies the selected interval to independently rebuilt
prefixes. If the profiler selected every receiver layer, the result is
inconclusive for sharing because the cache contains no sender layers.
Keep the bank shorter than the model's attention window.

## RaReCache

Use `algorithm_id=rarecache` and `scope=development`. This adapter requires
the external fixed-50% reconstruction and the exact inputs and prior controls
for that experiment. The archive and fitted mapper are not distributed with
the server. Without them the profile cannot run. The pinned study used an
H100 80 GB, PyTorch 2.11.0 with CUDA 12.8, Transformers 5.14.1 and local
Qwen3-0.6B and Qwen3-14B snapshots.

```json
{
  "checkout": "/opt/rarecache/reproduction",
  "campaign": "/data/rarecache/fixed50",
  "reference": "/data/rarecache/matched",
  "mapper": "/data/rarecache/rarecache.safetensors"
}
```

Use a clean checkout at `9b0bfe161094f482c9783850c1a4e174cd54f6d5`.
The campaign directory holds the original admission record, input manifests,
model and scoring checks, and pilot evidence. Preserve the directory layout
in [the adapter](rarecache.py). The reference directory contains native
records and a `treatments/` directory with the prior 30% records. The admission
hash binds all source and input checks, including the mapper. A mismatch
stops the run.

This job runs four serial shards of the rank-selected and uniform 50% arms
on all 1,319 GSM8K examples. It scores them against the archived native
receiver and 30% controls with the frozen explicit-final scorer. Set the
timeout for the full job. The original paired confidence bounds and
three-point quality gate remain in the diagnostic receipt. This cohort has
already informed research decisions and cannot qualify as fresh held-out
evidence.
