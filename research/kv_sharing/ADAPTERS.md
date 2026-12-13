# GPU profiles for cross-model cache experiments

Each JSON block supplies the `params` of an operator profile. Stage the
models, data and checkpoints first. The worker uses the offline Hugging Face
cache. Pin the tokenizer, models, datasets, scorer, seed, calibration hashes
and evaluation IDs in the comparison manifest. Mark examples used for method
selection as development data.

Keep inputs under operator control. Some loaders read pickle files and the
SwaT release builds shell jobs. Verify artifacts before installation and run
in a dedicated environment without credentials. External code and artifacts
have their own license terms. Server builds contain no checkpoints.

| Algorithm | Starting point |
| --- | --- |
| `droidspeak`, `rarecache` | [Layer and token repair](adapters/DROID_RARE.md) |
| `full_head_mapping`, `cache_bridge` | [Aligned cache mapping](#aligned-cache-mapping) |
| `kv_lingo`, `knlp_hybrid` | [Retained and one-hop translation](#retained-and-one-hop-translation) |
| `mot`, `knlp_modified_mot` | [Selected replay](#selected-replay) |
| `swat` | [Cross-tokenizer transfer](#cross-tokenizer-transfer) |
| `knlp_rotation`, `knlp_ridge` | [Fixed-depth maps](MAPS.md) |

## Aligned cache mapping

Install PyTorch, Transformers, Accelerate, NumPy, safetensors and
lm-evaluation-harness. Preload the selected evaluation tasks. Freeze the
version of the harness for both arms. Choose revisions with matching
vocabularies, KV head counts, head widths and compatible rotary embeddings.
Both models, the mapper and evaluation activations must fit on one GPU.

```json
{
  "source": "Qwen/Qwen3-4B",
  "target": "Qwen/Qwen3-8B",
  "source_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
  "target_revision": "b968826d9c46dd6066d109eabc6255188de91218",
  "tokens": "/data/kv/calibration_tokens.npy",
  "tasks": ["hellaswag"],
  "eval_examples": 16,
  "capture_batch": 1,
  "k": 2,
  "stride": 4
}
```

Use the same object in two profiles, one per algorithm. The calibration file
is a NumPy int64 matrix of token IDs with shape `[documents, tokens]`. Freeze
it once from separate calibration documents. This smoke example prepares
16 rows of 1,024 tokens each from a local JSONL file.

```sh
python - <<'PY'
import json
import numpy as np
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218",
    local_files_only=True,
)
rows = []
with open("/data/kv/calibration.jsonl") as source:
    for line in source:
        ids = tokenizer.encode(json.loads(line)["text"], add_special_tokens=False)
        if len(ids) >= 1024:
            rows.append(ids[:1024])
        if len(rows) == 16:
            break
assert len(rows) == 16
np.save("/data/kv/calibration_tokens.npy", np.asarray(rows, dtype=np.int64))
PY
```

Each job captures both models, selects source layers and fits only the
requested map. CacheBridge includes Attn-Repair. If every weight collapses
to uniform, supply more calibration rows. Full-Head Mapping uses all source
heads. The [shared runner](../kv_translate/published/run_pair.py) sets
`k=8`, stride 4, capture batch 8 and 500 evaluation examples by default.
Other supported tasks are `arc_challenge`, `winogrande` and `mmlu`.
MMLU divides the count across subjects and rounds up per subject. Inspect
actual counts and direct-versus-native disagreements. The reported comparison
uses matched examples against native receiver KV.

## Retained and one-hop translation

Follow the [KV-Lingo guide](../kv_translate/published/README.md) to stage
the pinned Qwen3-4B and Qwen3-8B models, both maps and frozen CoQA data.
This `kv_lingo` smoke test checks two turns.

```json
{
  "conversations": "/data/kv/MECHANICS_CONVERSATIONS.json",
  "forward": "/data/kv/4b-to-8b.pt",
  "reverse": "/data/kv/8b-to-4b.pt",
  "turns": 2,
  "limit": 2
}
```

Omit `limit` and `turns` for the full ten-turn protocol. Each model starts
each conversation. One paired unit is one conversation averaged over turns.
The native controls use the shared transcript and a separately generated
trajectory. The full five-domain run also records the original per-domain,
overall, late-turn and answer-health gates in `GATES.json`. Pooled scores
alone cannot determine those gates.

For `knlp_hybrid`, freeze the conversations with
[freeze_kv_lingo_onehop.py](../kv_translate/published/freeze_kv_lingo_onehop.py).
Run one direction and layer budget per profile.

```json
{
  "rows": "/data/kv/ONE_HOP_ROWS.jsonl",
  "translator": "/data/kv/4b-to-8b.pt",
  "direction": "4b-to-8b",
  "layers": 4
}
```

Use `4b-to-8b` or `8b-to-4b` and 2, 4, 8 or 12 layers.
This one-hop reconstruction uses native receiver KV for the requested
bottom layers and frozen translation above. Compare both the hybrid and
unrepaired transfer against full receiver prefill. Native tensors come
from a full forward pass. This quality oracle cannot measure the speed of
partial recomputation or replay the original multi-turn study. Its rows
stay out of the public leaderboard.

### Optional prefix checks

For `full_head_mapping`, `cache_bridge` and `kv_lingo`, add both fields below
to the example parameters. Copy the [example bank](examples/maps-bank.json)
to the indicated location or supply a new bank and its own hash.

```json
{
  "prefix_bank": "/data/kv/maps-bank.json",
  "prefix_bank_sha256": "08570f26d93a8347fcc8a58be869f02112e0ab4c976cb3191bc084a6ced98668"
}
```

The checks compare independent translations with repeated branch queries
on shared tensors. They also test native restoration. The supplied bank
checks mechanics only. For KV-Lingo the scope is the first 4B-to-8B switch.
Later ownership changes fall outside this check. Keep the bank and scope in
the comparison manifest. Without a bank, integrity remains unmeasured.

## Selected replay

See the [MoT guide](../kv_translate/mot_author/README.md) for snapshot and
checkpoint preparation. Use separate clean checkouts for the author and
modified variants. The `mot` adapter verifies the pinned author revision and
runs its evaluator on a supplied GPT-2 to GPT-2-medium checkpoint.

```json
{
  "source": "/opt/MoT",
  "checkpoint": "/data/kv/mot/checkpoint"
}
```

This adapter reads five per-direction scores from the author log. It rejects
missing tasks and multiple edges. The log lacks item-level observations,
so the service cannot compute a new paired bootstrap interval.

For `knlp_modified_mot`, stage the pinned modified code and admitted
500-example manifest. Use the corrected aligned-token checkpoint. This
path checks completeness, unique example IDs and the raw records digest.

```json
{
  "source": "/opt/modified-MoT",
  "checkpoint": "/data/kv/modified-mot/checkpoint",
  "data_manifest": "/data/kv/DIAGNOSTIC_DATA.json"
}
```

Add `anchor_records` with the path to the prior `PAIRED_RECORDS.jsonl`
and `checkpoint_file_sha256` with the 64-character checkpoint file digest
for four-arm attribution. This adds selected replay without injected KV
and selected replay with native receiver injection. The original diagnostic
resamples clusters. Its intervals remain in the private diagnostics. Treat
this previously inspected cohort as development data.

## Cross-tokenizer transfer

Follow the [SwaT guide](../kv_translate/CROSS_MODEL_TRANSFER.md) to install
the pinned release, local models and training sets. The `swat` profile fits
a new mapper on two CUDA devices. This short loop checks mechanics only.

```json
{
  "upstream": "/opt/SwaT",
  "sender": "/models/granite-3.3-8b-instruct",
  "receiver": "/models/SmolLM3-3B",
  "reconstruction_steps": 2,
  "task_steps": 2,
  "samples": 4,
  "tasks": ["hellaswag", "squad"],
  "seed": 44
}
```

The defaults use 1,000 reconstruction steps, 2,000 answer-training steps,
`context=2048`, `eval_context=4096`, seed 44 and 128 examples per task.
The four tasks are HellaSwag, HotpotQA, SQuAD and MuSiQue. Native and
translated scores use matching example IDs and indices. Keep each task
and metric separate. The reduced recipe differs from the full release.
