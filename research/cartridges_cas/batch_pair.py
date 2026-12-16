#!/usr/bin/env python3
"""Run two single-cartridge configurations on one GPU. See BATCH_PAIR.md."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from gen_config_json import parse

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "scripts/cas_train_isolated.py"
EVAL = HERE / "scripts/cas_eval_batched.py"


def plan(cfg):
    if not cfg.get("pair"):
        raise SystemExit("Select make defconfig-cas-batch-short or defconfig-cas-batch-80")
    both = [cfg["global_batch"], cfg["pair_batch"]]
    budget, interval = cfg["pair_budget"], cfg["pair_interval"]
    warmup = cfg["pair_warmup"]
    horizon = cfg["steps"] * both[0]
    target = float(os.getenv("TARGET", cfg["pair_target"]))
    patient = os.getenv("PATIENT", "patient_01")
    if not re.fullmatch(r"patient_[0-9]{2}", patient):
        raise SystemExit("Expected PATIENT=patient_NN")
    if min(both) <= 0 or both[0] <= both[1] or not 0 < target <= 1:
        raise SystemExit("Need a smaller candidate batch and 0 < TARGET <= 1")
    if min(warmup, interval, cfg["pair_repeats"], cfg["pair_cap"], cfg["epochs"]) <= 0:
        raise SystemExit("Warmup, interval, repeats, cap and epochs must be positive")
    if budget < 0 or (budget and (budget < 2 * interval or budget % interval)):
        raise SystemExit("Short budget must span at least two complete intervals")
    arms = []
    for batch, lr in zip(both, (cfg["lr"], cfg["pair_lr"])):
        if any(n % batch for n in (budget, interval, horizon, warmup)):
            raise SystemExit("Use whole updates for both batches")
        arms.append(dict(batch=batch, lr=float(lr), warmup=warmup // batch,
                         horizon=horizon // batch, steps=budget // batch or -1,
                         save_every=interval // batch))
    seed = int(os.getenv("SEED", "42"))
    return dict(model=cfg["model"], patient=patient, training_seed=seed,
                init="provided" if os.getenv("CART_INIT") else "first tokens",
                epochs=cfg["epochs"], sequence_limit=budget or None,
                tokens_per_pack=cfg["pair_pack"], compile_flex=cfg["compile_flex"],
                target=target, interval=interval, max_completion=cfg["pair_cap"],
                eval_runs=cfg["pair_repeats"], eval_seed=0, lr_semantics="legacy",
                arms=arms if seed % 2 == 0 else arms[::-1])


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def revision(path):
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run(script, args, cwd, env, log):
    # Time the same boundary in both arms, including process startup and saves.
    saves = {}
    start = time.monotonic()
    with log.open("w") as stream, subprocess.Popen(
        [sys.executable, "-u", str(script), *args], cwd=cwd, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as proc:
        for line in proc.stdout:
            stream.write(line)
            if match := re.search(r"SAVE_CSV,(\d+)\s*$", line):
                saves[int(match[1])] = round(time.monotonic() - start, 3)
                stream.flush()
                print(line.strip(), flush=True)
        if proc.wait():
            raise SystemExit(f"{script.name} failed. See {log}")
    return saves


def confirmation_time(rows, target):
    # A hit is usable only after the next scheduled check also passes.
    confirmed = next((b["seconds"] for a, b in zip(rows, rows[1:])
                      if min(a["accuracy"], b["accuracy"]) >= target), None)
    return confirmed


def arm_run(spec, arm, root, dest, env):
    out = dest / f'batch-{arm["batch"]}'
    out.mkdir()
    job = dict(env, OUT_DIR=str(out), NAME="pair", MODEL_NAME=spec["model"],
               SEED=str(spec["training_seed"]), STEPS=str(arm["steps"]),
               EPOCHS=str(spec["epochs"]), GLOBAL_BS=str(arm["batch"]),
               SCHED_STEPS=str(arm["horizon"]), SCHEDULE="linear",
               LR=str(arm["lr"]), WARMUP_MIN_LR=str(arm["lr"] * 0.02),
               WARMUP_STEPS=str(arm["warmup"]), ALPHA_F="0.02",
               LR_SEMANTICS=spec["lr_semantics"], KV_TOKENS="auto", KV_DIVISOR="20",
               PACKING_MODE="truncate", PACKED_LEN=str(spec["tokens_per_pack"]),
               MICRO_SEQS="1", SAVE_EVERY=str(arm["save_every"]), KEEP_LAST_N="10000",
               LOAD_BF16="1", SAVE_INIT="0")
    print("Training", arm, flush=True)
    saves = run(TRAIN, [], root, job, out / "train.log")
    if not saves or (arm["steps"] > 0 and max(saves) != arm["steps"]):
        raise SystemExit(f"Missing final checkpoint or insufficient training data in {out}")
    ticks = list(range(arm["save_every"], max(saves) + 1, arm["save_every"]))
    if len(ticks) < 2 or not set(ticks).issubset(saves):
        raise SystemExit(f"Insufficient matched checkpoints in {out}")
    rows = []
    for step, seconds in sorted(saves.items()):
        cart = out / "runs" / "pair" / f"cache-step{step}.pt"
        if not cart.is_file():
            raise SystemExit(f"Missing {cart}")
        report = out / f"score-{step}.json"
        score_env = dict(env, MODEL=spec["model"], CART=str(cart), OUT_JSON=str(report),
                         RUNS=str(spec["eval_runs"]), SEED=str(spec["eval_seed"]),
                         MAX_Q="20", MAX_COMPLETION=str(spec["max_completion"]),
                         BATCH="4", SAVE_RAW="0", SAVE_TOKENS="0")
        run(EVAL, ["panel"], root, score_env, out / f"score-{step}.log")
        scored = json.loads(report.read_text())["summary"]["per_run_counts"]
        if len(scored) != spec["eval_runs"] or any(r["total"] != 20 for r in scored):
            raise SystemExit("Incomplete 20-question evaluation")
        correct = [r["correct"] for r in scored]
        rows.append(dict(updates=step, packs=step * arm["batch"], seconds=seconds,
                         correct_out_of_20=correct, accuracy=sum(correct) / (20 * len(correct))))
    # The last, partial interval counts toward final quality only.
    confirmed = confirmation_time([r for r in rows if r["updates"] in ticks], spec["target"])
    return dict(final_accuracy=rows[-1]["accuracy"], checkpoints=rows,
                confirmed_seconds=confirmed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", action="store_true", help="print the design without using a GPU")
    args = ap.parse_args()
    spec = plan(parse(".config"))
    print(json.dumps(spec, indent=2), flush=True)
    if args.plan:
        return
    for key in ("CART_ROOT", "OUT_DIR", "RECORDS_DIR", "DATA_PARQUET", "CUDA_VISIBLE_DEVICES"):
        if not os.getenv(key):
            raise SystemExit(f"Set {key} first. See research/cartridges_cas/BATCH_PAIR.md")
    root = Path(os.environ["CART_ROOT"]).resolve()
    dest = Path(os.environ["OUT_DIR"]).resolve()
    records = Path(os.environ["RECORDS_DIR"]).resolve()
    parquet = Path(os.environ["DATA_PARQUET"]).resolve()
    panel = Path(os.getenv("CAS_PANEL_JSON", records.parent / "benchmark_v5.json")).resolve()
    inputs = dict(record=records / (spec["patient"] + ".txt"), parquet=parquet, panel=panel)
    if os.getenv("CART_INIT"):
        inputs["init"] = Path(os.environ["CART_INIT"]).resolve()
    for p in [root / "cartridges/train.py", *inputs.values()]:
        if not p.is_file() or not p.stat().st_size:
            raise SystemExit(f"Missing or empty input: {p}")
    if len(json.loads(panel.read_text())[spec["patient"]]["questions"]) < 20:
        raise SystemExit("Need 20 panel questions for this record")
    if dest.exists():
        raise SystemExit("Use a fresh OUT_DIR for each pair")
    import torch

    if torch.cuda.device_count() != 1:
        raise SystemExit("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
    spec.update(knlp=revision(HERE), cartridges=revision(root), gpu=torch.cuda.get_device_name(0),
                torch_version=str(torch.__version__), cuda=torch.version.cuda,
                input_sha256={k: sha(v) for k, v in inputs.items()})
    dest.mkdir(parents=True)
    dump(dest / "plan.json", spec)
    # Avoid inheriting settings for another trainer, e.g. clipping or validation.
    env = {k: v for k, v in os.environ.items() if k in {
        "HOME", "PATH", "USER", "LANG", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
        "TMPDIR", "VIRTUAL_ENV", "CUDA_HOME", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
    } or k.startswith(("HF_", "TRANSFORMERS_", "TORCH_"))}
    env.update(PYTHONPATH=str(root), CARTRIDGES_DIR=str(root),
               CARTRIDGES_OUTPUT_DIR=str(dest), PATIENT=spec["patient"],
               RECORDS_DIR=str(records), DATA_PARQUET=str(parquet), CAS_PANEL_JSON=str(panel),
               CART_INIT=str(inputs.get("init", "")), WANDB_DISABLED="true",
               CARTRIDGES_COMPILE_FLEX=str(int(spec["compile_flex"])),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    results = {}
    for arm in spec["arms"]:
        if any(sha(v) != spec["input_sha256"][k] for k, v in inputs.items()):
            raise SystemExit("Inputs changed during comparison")
        results[str(arm["batch"])] = arm_run(spec, arm, root, dest, env)
    dump(dest / "summary.json", dict(plan=spec, results=results))
    print(f"Review {dest / 'summary.json'}")


if __name__ == "__main__":
    main()
