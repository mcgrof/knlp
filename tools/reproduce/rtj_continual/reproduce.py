# SPDX-License-Identifier: MIT
"""Prepare and run the RelBench Amazon continual RT-J experiment."""

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from embed import ENCODER_REPO, ENCODER_REVISION

HERE = Path(__file__).parent
DB = "rel-amazon"
RAW_REPO = "stanford-star/relbench-v1"
RT_VERSION = "1.11.0"
CHECKPOINT_REPO = "stanford-star/rt-j"
CHECKPOINT_REVISION = "4ee4c583895304cb3529120bf86fc9e04711b4b6"
CHECKPOINT_SHA256 = "67b06ac8483094fdf80e157683edb50e685f752b7e25706dd9f66c100df55be4"
CHECKPOINT_CONFIG_SHA256 = (
    "dedb0a45d65ea043c8861fbdc18daf914f6d80dfd5a57f45d72591b2a86cbe65"
)
ENCODER_SHA256 = "d2d541e5f101695ae495eacd867a8d025ecfe8f9674fb23aa6cf93cdb60a5542"

RAW_PARQUET_SHA256 = {
    "db/customer.parquet": "b45076392619a3e68c8fe32b0b1b71f11d20b4ba9bf496b0226937fe962a333c",
    "db/product.parquet": "5420ce6202d2e3488985b40d83e11b14992cb20462a8e2deadc3a89c0aa95141",
    "db/review.parquet": "47babb4b585bd81d784b39321d06bfd9fdc9083fba56c2580fe6ca15f93c5f92",
    "tasks/user-ltv/train.parquet": "ad59fce7e27365bbc5a4646eb7278117c8304212a6b4fe86494a0cbf77623d23",
    "tasks/user-ltv/val.parquet": "299b5d8c2d5340615f5672dfd374c3569f53bf6fa24de70c205314786f1297d5",
    "tasks/user-ltv/test.parquet": "b229eff8f106352a40539764b0e814a455c4ea78b41cb8affcd1cbd76c78c446",
}
RAW_INPUTS = ("manifest.yaml", "tasks/user-ltv/manifest.yaml", *RAW_PARQUET_SHA256)
ENCODER_INPUTS = (
    "1_Pooling/config.json",
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)
PILOT_ARGS = (
    "--steps",
    "32",
    "--batch-size",
    "8",
    "--query-tokens",
    "256",
    "--context-tokens",
    "128",
    "--context-examples",
    "4",
)


def check_runtime():
    try:
        installed = version("relational-transformer")
    except PackageNotFoundError:
        installed = "missing"
    if installed != RT_VERSION:
        raise SystemExit(
            f"RT {RT_VERSION} required, found {installed}. Install the PyTorch "
            f"build for your device, then run {sys.executable} -m pip install "
            f"relational-transformer=={RT_VERSION}."
        )
    if sys.version_info < (3, 11):
        raise SystemExit("Python 3.11 or newer is required.")
    import torch
    from rt.rustler import Sampler
    from rt.train.muon import Muon

    if not hasattr(Sampler, "batch_for_nodes_py") or not callable(Muon):
        raise RuntimeError("RT runtime lacks explicit-node sampling or Muon")
    print(
        f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, "
        f"relational-transformer {installed}",
        flush=True,
    )


def download(repo, revision, files, *, repo_type=None):
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo,
            revision=revision,
            allow_patterns=list(files),
            repo_type=repo_type,
        )
    )


def verify_file(path, expected_sha256):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(f"{path} SHA-256 {actual}, expected {expected_sha256}")


def verify_source(manifest):
    from prep import SOURCE_REVISION

    if manifest.get("source_revision") != SOURCE_REVISION:
        raise RuntimeError(f"expected RelBench revision {SOURCE_REVISION}")
    files = manifest["source_files"]
    for name, expected in RAW_PARQUET_SHA256.items():
        if files[name]["sha256"] != expected:
            raise RuntimeError(f"{name} differs from the pinned RelBench file")


def invoke(name, *args, output=None):
    command = [sys.executable, str(HERE / name), *(str(arg) for arg in args)]
    print(f"Running {name}", flush=True)
    if output is None:
        subprocess.run(command, check=True)
    else:
        with output.open("x") as stream:
            subprocess.run(command, check=True, stdout=stream)


def prepare(args):
    from prep import SOURCE_REVISION
    from rt.rustler import preprocess

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    bundle = work / "prepared"
    if bundle.exists():
        verify_source(json.loads((bundle / "windows.json").read_text()))
        receipt = json.loads((bundle / "preparation.json").read_text())
        for requested, name in ((args.raw, "raw"), (args.encoder, "encoder")):
            if requested is not None:
                if str(requested.resolve()) != receipt[name]:
                    raise RuntimeError(
                        f"{bundle} used a different {name} path. Use a new --work "
                        f"directory to prepare the requested input."
                    )
        print(f"Reusing {bundle}", flush=True)
        return bundle

    raw = args.raw
    if raw is None:
        raw = (
            download(
                RAW_REPO,
                SOURCE_REVISION,
                [f"{DB}/{name}" for name in RAW_INPUTS],
                repo_type="dataset",
            )
            / DB
        )
    encoder = args.encoder or download(ENCODER_REPO, ENCODER_REVISION, ENCODER_INPUTS)
    verify_file(encoder / "model.safetensors", ENCODER_SHA256)
    stage = Path(mkdtemp(prefix=".prepare-", dir=work))
    print(f"Preparing into {stage}", flush=True)
    induced = stage / "raw" / DB
    pre_dir = stage / "preprocessed"
    plan = stage / "plan.json"
    invoke("prep.py", "prepare", "--source", raw, "--output", induced, "--plan", plan)
    verify_source(json.loads(plan.read_text()))
    preprocess(
        str(induced), str(pre_dir), source=str(bundle / "raw" / DB), skip_tasks=False
    )
    invoke(
        "embed.py",
        pre_dir / DB,
        "--encoder",
        encoder,
        "--device",
        args.embed_device or args.device,
    )
    invoke(
        "prep.py",
        "bind",
        "--plan",
        plan,
        "--preprocessed",
        pre_dir,
        "--output",
        stage / "windows.json",
    )
    (stage / "preparation.json").write_text(
        json.dumps(
            {
                "raw": str(raw.resolve()),
                "raw_revision": SOURCE_REVISION,
                "encoder": str(encoder.resolve()),
                "encoder_revision": ENCODER_REVISION,
            },
            indent=2,
        )
        + "\n"
    )
    stage.rename(bundle)
    print(f"Prepared {bundle}", flush=True)
    return bundle


def run(args):
    checkpoint = args.checkpoint or download(
        CHECKPOINT_REPO,
        CHECKPOINT_REVISION,
        ("config.json", "model.safetensors"),
    )
    verify_file(checkpoint / "model.safetensors", CHECKPOINT_SHA256)
    verify_file(checkpoint / "config.json", CHECKPOINT_CONFIG_SHA256)
    if args.preprocessed is None:
        bundle = prepare(args)
        preprocessed, windows = bundle / "preprocessed", bundle / "windows.json"
        induced, plan = bundle / "raw" / DB, bundle / "plan.json"
    else:
        preprocessed, windows = args.preprocessed, args.windows
        induced, plan = args.induced, args.plan
        verify_source(json.loads(windows.read_text()))

    if args.out is None:
        runs = args.work / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        out = Path(mkdtemp(prefix=f"{args.preset}-", dir=runs))
    else:
        out = args.out
        out.mkdir(parents=True, exist_ok=False)
    print(f"Writing experiment output to {out.resolve()}", flush=True)

    seeds = (42, 2718) if args.preset == "full" else (args.seed,)
    for seed in seeds:
        results = out / f"seed{seed}"
        inputs = (
            "--pre-dir",
            preprocessed,
            "--windows",
            windows,
            "--checkpoint",
            checkpoint,
            "--device",
            args.device,
            "--seed",
            seed,
            "--out",
            results,
        )
        if args.preset == "smoke":
            invoke("run.py", *inputs, "--smoke")
        else:
            invoke(
                "run.py",
                *inputs,
                *PILOT_ARGS,
                "--checkpoint-out",
                out / "checkpoints" / f"seed{seed}",
            )
            invoke(
                "summarize.py", results, windows, output=out / f"seed{seed}-paired.json"
            )
    if args.preset == "full":
        invoke("reference.py", induced, plan, output=out / "references.json")
    print(f"Completed {out.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("doctor", "prepare", "run"))
    parser.add_argument("--work", type=Path, default=Path("build/rtj-continual"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--embed-device")
    parser.add_argument("--preset", choices=("smoke", "pilot", "full"), default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw", type=Path, help="original RelBench Amazon directory")
    parser.add_argument("--encoder", type=Path, help="local pinned encoder snapshot")
    parser.add_argument("--checkpoint", type=Path, help="local pinned RT-J checkpoint")
    parser.add_argument(
        "--preprocessed", type=Path, help="existing parent of rel-amazon graph"
    )
    parser.add_argument(
        "--windows", type=Path, help="existing bound experiment manifest"
    )
    parser.add_argument(
        "--induced", type=Path, help="existing induced raw graph for CPU references"
    )
    parser.add_argument(
        "--plan", type=Path, help="existing induced-data plan for CPU references"
    )
    parser.add_argument("--out", type=Path, help="new output directory for this run")
    args = parser.parse_args()
    if bool(args.preprocessed) != bool(args.windows):
        parser.error("--preprocessed and --windows must be provided together")
    if bool(args.induced) != bool(args.plan):
        parser.error("--induced and --plan must be provided together")
    if (
        args.action == "run"
        and args.preset == "full"
        and args.preprocessed
        and not args.induced
    ):
        parser.error(
            "full reproduction with prepared data requires --induced and --plan for CPU references"
        )
    check_runtime()
    if args.action == "prepare":
        prepare(args)
    elif args.action == "run":
        run(args)


if __name__ == "__main__":
    main()
