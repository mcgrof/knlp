# Two fixed-depth cache maps

These adapters ask whether one frozen decoder can continue a prompt from another decoder's translated attention cache. Both fit on the same prefixes. Both use the receiver's own prefill as the reference. They are independent experiments inspired by representation alignment. Plato's Key transfers a hidden state at one token, whereas these adapters replace every attention layer's keys and values.

| Adapter | Fit for centered sender rows X and receiver rows Y |
|---|---|
| `knlp_rotation` | Factor XᵀY = UΣVᵀ. Map by UVᵀ and fit one least-squares scale. With unequal widths this is a rectangular partial isometry. |
| `knlp_ridge` | Solve (XᵀX + nαI)W = XᵀY. Scale XW to match the centered target's total energy. The default α is 0.0001. |

Each receiver layer uses the nearest sender layer at the same fractional depth. Each layer gets two affine maps, one for keys and one for values. The input to each map concatenates all KV heads at one position. Capture includes projection bias and any key normalization. The adapter checks that applying the model's rotary transform to the captured content keys reconstructs its cache exactly. The receiver applies its own rotary transform to predicted keys. Solves use FP64, maps use FP32, and the model defaults to BF16.

## GPU smoke test

Stage two distinct local safetensors snapshots with matching tokenization and full attention. Both models and the temporary cache copies must fit on one GPU. A small Qwen2.5 pair is a practical start. The runner supports full-attention Qwen2, Qwen3 and Llama with standard split-half rotary embeddings. It uses local files only. It requires PyTorch for the selected accelerator, Transformers and safetensors. The offline mechanics tests used PyTorch 2.11, Transformers 5.14.1 and safetensors 0.8.0.

From a clean knlp checkout, point `SENDER` and `RECEIVER` at the snapshots. This creates two operator profiles outside the checkout. Replace the public comparison labels with model IDs and pinned revisions before any held-out evaluation.

```sh
export SENDER=/models/sender RECEIVER=/models/receiver
export STATE="$(mktemp -d)"
python - <<'PY'
import hashlib, json, os, pathlib, subprocess
bank = pathlib.Path("research/kv_sharing/examples/maps-bank.json").resolve()
sha = hashlib.sha256(bank.read_bytes()).hexdigest()
assert sha == "08570f26d93a8347fcc8a58be869f02112e0ab4c976cb3191bc084a6ced98668"
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
profiles = {}
for method in ("knlp_rotation", "knlp_ridge"):
    profiles[method] = {
        "algorithm_id": method,
        "knlp_commit": commit,
        "scope": "smoke",
        "timeout_s": 900,
        "comparison": {
            "source": "sender", "target": "receiver",
            "protocol": "prefix-branches-v1", "workload_sha256": sha
        },
        "params": {
            "sender": os.environ["SENDER"], "receiver": os.environ["RECEIVER"],
            "bank": str(bank), "bank_sha256": sha
        }
    }
config = {"schema": "knlp.kv-sharing.v1", "profiles": profiles}
(pathlib.Path(os.environ["STATE"]) / "operator.json").write_text(json.dumps(config))
PY
python -m research.kv_sharing --state "$STATE" --operator "$STATE/operator.json" \
  call evaluate '{"algorithm_id":"knlp_rotation","profile_id":"knlp_rotation"}'
```

Poll `get_run` with the returned run ID. Read `$STATE/runs/<run_id>/result.json` when complete. Confirm both `diagnostics.native_restore.status` and `diagnostics.prefix_integrity.status` are `pass`. Repeat with `knlp_ridge` in both fields. The [synthetic bank](examples/maps-bank.json) has two prefixes with two branches each. Smoke scores stay in `diagnostics.smoke` and produce no leaderboard rows.

## Held-out evaluation

Create a fresh bank with the same JSON layout and `scope` set to `held_out`. Set the operator profile scope to match. Freeze the model revisions, text, scoring rules, direction, precision and settings before looking at results. Hash the new file for both digest fields. Supply at least two distinct calibration documents. A real fit needs enough diverse calibration tokens to constrain the widest map. All calibration tokens count as rows. The host holds their key and value traces during fitting. Choose a separate development set for selecting the ridge penalty.

Every test prefix has at least two distinct queries, each with an answer. Tokenization disables added special tokens. Both tokenizers must agree exactly on every fragment and concatenation. The runner rejects a merge across a prefix, query or answer boundary. It checks for identical tokenized documents across splits. The operator must screen source overlap and near-duplicates before freezing the bank. The optional `seed` controls a shuffled calibration pairing and defaults to 17. Set `dtype` to `float32` for a higher-precision control.

The receiver sees only the live query and preceding gold answer tokens on top of the supplied prefix cache. The four paired metrics are answer negative log likelihood, forward KL from native to translated logits, token accuracy and all-token exact match. Each query contributes one average, and each prefix contributes one paired observation for resampling. The diagnostics compare the shuffled fit, mapped keys with native values and mapped values with native keys.

Native restore checks tensor and answer-logit equality after a safetensors round trip. Each branch uses a new cache wrapper over the shared translated tensors. The integrity test checks those tensors for mutation and compares the answer logits exactly with an independently regenerated and translated prefix. A failure needs investigation for mutation or numeric drift. Passing covers this local branch protocol only. It gives no guarantee about a distributed store, answer quality or serving cost.

The offline regression uses random tiny models and deliberately injects a mutation. Run it with `python -m unittest discover -s tests/kv_sharing -p test_maps.py -v`. It checks mechanics only. The MCP evaluation path still requires a GPU.

## Reusing the branch test

DroidSpeak, Full-Head Mapping, CacheBridge and KV-Lingo also accept `prefix_bank` and `prefix_bank_sha256` together in their operator parameters. Use the same format and digest rules. Their original fit and task evaluation stay separate. The branch test uses the test rows only and checks the calibration field for exact overlap. Record the bank digest in the experiment manifest and check that these prefixes are independent of the original fitting data.

Full-Head Mapping and CacheBridge call the published scorer's prefix function with the fitted map. KV-Lingo calls the retained-cache implementation for the first 4B to 8B switch. A pass on that switch says nothing about a reverse or later switch. Without a bank these adapters leave prefix integrity unmeasured.

To add a compatible adapter, call `integrity.validate(params)` in its profile validator. Merge `integrity.check(receiver, [sender_tokenizer, receiver_tokenizer], translate, params)` into the diagnostics. The callable `translate(prefix_ids)` must build the prefix afresh from integer IDs and return the receiver's full layer list of key and value tensor pairs. Each tensor has shape `[1, kv_heads, tokens, head_dim]`. Each independent rebuild must match the original translated tensors. The branch test also compares their answer logits and checks for writes to the reused tensors.
