# Measure time to the same cartridge accuracy

This is a new replication protocol for [cartridge training](https://knlp.io/cartridges-optimal-training.html#replicate). The two settings use the same GPU, Qwen3-8B reader, patient, training seed, starting cache, packed sequence length and evaluation questions. Both train keys and values. A single sequence goes through the reader at a time. The batch controls how many sequences contribute to one optimizer update.

| Setting | Control | Candidate |
| --- | ---: | ---: |
| Sequences per update | 128 | 32 |
| Peak learning rate | 0.1 | 0.035 |
| Warmup updates | 200 | 800 |
| Linear schedule horizon in updates | 5,000 | 20,000 |
| Updates per checkpoint | 120 | 480 |
| Short run updates | 360 | 1,440 |

Both schedules warm up over 25,600 sequences. Both use the historical trainer's `legacy` learning-rate timing, which applies the peak rate to the first update before warmup. The comparison tests the settings together. To isolate batch size, run a separate pair with the control learning rate set to 0.035. Keep its results separate.

## Preview without a GPU

Run commands at the root of a clean knlp checkout. Selecting a defconfig replaces the checkout's `.config`. Python 3.12 and GNU Make are sufficient for a preview.

```bash
git clone https://github.com/mcgrof/knlp.git
cd knlp
make defconfig-cas-batch-short
make cas-pair-plan PATIENT=patient_05 SEED=42
python3 research/cartridges_cas/test_batch_pair.py
```

Choose one profile before launching. The short profile caps both runs at 46,080 packed sequences. For the full experiment use `make defconfig-cas-batch-80` to train both for 80 epochs. Budget tens of GPU-hours on an A100 for a full pair, plus data preparation and scoring. A pair runs sequentially. Use a fresh output directory and keep enough space for both sets of checkpoints.

## Prepare a CUDA environment

Use a dedicated Python 3.12 environment with CUDA-enabled PyTorch and access to Qwen/Qwen3-8B. Start with a single 40 GB or larger GPU. The exact memory requirement depends on the software stack. The existing bootstrap script names a historical commit that is unavailable from the public upstream. For a new replication, check out this public revision before running bootstrap. The script patches and installs that checkout. Keep it separate from any existing research tree.

```bash
export PYTHON="$(command -v python3)"
export WORK="$HOME/knlp-pair"
export CART_ROOT="$WORK/cartridges"
export CAS="$PWD/research/cartridges_cas"
mkdir -p "$WORK"
git clone https://github.com/HazyResearch/cartridges.git "$CART_ROOT"
git -C "$CART_ROOT" checkout --detach ef34ba97a06049c34820506e2c283746284ae5f0
bash "$CAS/bootstrap.sh"
export PYTHONPATH="$CART_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CARTRIDGES_DIR="$CART_ROOT"
export CARTRIDGES_OUTPUT_DIR="$WORK/synthesis"
export PATIENT=patient_05
"$PYTHON" "$CAS/scripts/stage_longhealth.py" --out-dir "$WORK" --patients "$PATIENT"
export RECORDS_DIR="$WORK/records"
```

The [LongHealth staging tool](scripts/stage_longhealth.py) writes the record and `$WORK/benchmark_v5.json`. For offline staging add `--json /path/to/benchmark_v5.json`. The runner reads this local benchmark to keep the questions fixed. Set `CAS_PANEL_JSON` if it lives elsewhere. The public revision is a replication environment. Include its commit in any comparison with past results.

## Stage one self-study dataset

Supply the same Qwen3-8B self-study Parquet for both settings. If you already have one for the selected record, set `DATA_PARQUET` to its absolute path and skip generation. The raw LongHealth JSON contains the questions and record, while the Parquet holds the teacher's token distributions.

To generate fresh data, start a local vLLM server in its own environment in a second terminal. The synthesis client expects the OpenAI-compatible API with token IDs and top-20 log probabilities.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-8B --host 127.0.0.1 --port 8000 \
    --max-model-len 32768 --gpu-memory-utilization 0.85 --enforce-eager
```

Once that server is ready, run the following from the knlp terminal. Use a new synthesis directory if there is already an output for this patient.

```bash
mkdir -p "$CARTRIDGES_OUTPUT_DIR"
VLLM_URL=http://127.0.0.1:8000/v1 NUM_SAMPLES=4420 \
    "$PYTHON" "$CAS/scripts/synth_pod.py"
find "$CARTRIDGES_OUTPUT_DIR" -name dataset.parquet
```

Set `DATA_PARQUET` to the displayed file for this record. Stop your local vLLM server with Ctrl-C in its terminal before using the same GPU for training. Generated data may differ between sites. Each summary includes the input hashes.

## Run and report both settings

The default start uses the first tokens of the record. If you already have a trusted fitted cartridge for this record, export the same `CART_INIT` path for the pair. Report fitted and direct starts separately. To use another patient, stage that patient's data and change both `PATIENT` and `DATA_PARQUET`.

```bash
export CUDA_VISIBLE_DEVICES=0
export SEED=42
export OUT_DIR="$WORK/pair-05-$SEED"
export DATA_PARQUET="/absolute/path/to/your/dataset.parquet"
make cas-pair-plan
make cas-pair
```

The plan selects the 75% target before training. Use it for the common comparison. An alternative target supplied through `TARGET` defines a separate experiment. Repeat with `SEED=43` and a fresh `OUT_DIR`. Odd seeds run the small batch first to vary the order. To change from the short to the full profile, select its defconfig and use another output directory.

- **Time.** Score the same 20 questions with three generations each, a 4,096-token answer cap and the same generation seed every 15,360 sequences. Each arm must score at least 75% at two consecutive scheduled checks. Count time at the second check. A missing confirmation is `null`. A final partial interval contributes to final quality only.
- **Quality.** Compare final mean accuracy and inspect all saved checkpoints. The panel is a development measure, distinct from the family-weighted v3 score. An incomplete run is a setup or execution failure, separate from a completed run that misses the target.
- **Timing boundary.** Each clock starts at trainer launch and includes loading and checkpoint writes. Scoring runs separately after training. Synthesis, any prefit and scoring time are excluded. Report both times even if only one arm confirms.
- **Reporting.** Review `$OUT_DIR/summary.json` and [open a knlp issue](https://github.com/mcgrof/knlp/issues/new?title=Cartridge%20training%20comparison) with the summary, software versions, profile, initialization and any deviations. Include misses. Keep record text, model outputs, caches, paths and raw logs private. For a failed run, report the stage and a redacted error.

The CPU tests exercise the schedule, confirmation rule and subprocess outputs with simulated training and evaluation. GPU replication is still needed.
