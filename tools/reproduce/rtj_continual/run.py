# SPDX-License-Identifier: MIT
"""Compare rolling RT-J context and sequential weight updates on Amazon LTV."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="stanford-star/rt-j")
    parser.add_argument("--checkpoint-revision")
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-out",
        type=Path,
        help="new external directory for last effective weights and config per update arm",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16, help="updates per arm/window")
    parser.add_argument("--query-tokens", type=int, default=128)
    parser.add_argument(
        "--context-tokens", type=int, default=64, help="tokens per labeled exemplar"
    )
    parser.add_argument("--context-examples", type=int, default=2)
    parser.add_argument(
        "--eval-cap", type=int, default=128, help="maximum rows in each holdout"
    )
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--replay-fraction", type=float, default=0.25)
    parser.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="compile full model in addition to upstream attention",
    )
    args = parser.parse_args()
    if args.smoke:
        args.batch_size = 2
        args.steps = 2
        args.eval_cap = 2
        args.query_tokens = 64
        args.context_tokens = 64
        args.context_examples = 1
    for name in (
        "query_tokens",
        "context_tokens",
        "context_examples",
        "steps",
        "eval_cap",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.query_tokens % 16 or args.context_tokens % 16:
        parser.error("token lengths must be multiples of 16")
    if args.batch_size < 2 or not 0 < args.replay_fraction < 1:
        parser.error(
            "use at least two rows per batch and a replay fraction between 0 and 1"
        )
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning rate must be positive and weight decay nonnegative")
    return args


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class Cohorts:
    def __init__(self, manifest):
        self.db = manifest.get("dataset", manifest.get("db", "rel-amazon"))
        self.task = manifest.get("task", "user-ltv")
        require(
            (self.db, self.task) == ("rel-amazon", "user-ltv"),
            "pilot requires Amazon user-LTV",
        )
        self.records = {int(k): v for k, v in manifest["node_records"].items()}
        self.windows = manifest["windows"]
        self.retained = manifest["retained_nodes"]
        require(
            len(self.windows) == 3 and self.retained,
            "three windows and a retained holdout are required",
        )
        require(
            manifest["label_horizon_days"] == 91,
            "expected Amazon's 91-day label horizon",
        )
        self.horizon_s = 91 * 24 * 60 * 60
        self.mean = float(manifest["target_mean"])
        self.std = float(manifest["target_std"])
        self.metric_std = float(
            manifest.get("official_train_normalizer", {}).get("std", self.std)
        )
        require(
            math.isfinite(self.mean) and math.isfinite(self.std) and self.std > 0,
            "invalid preprocessed normalization",
        )
        require(
            math.isfinite(self.metric_std) and self.metric_std > 0,
            "invalid metric denominator",
        )
        self.static = manifest.get(
            "static_context_nodes", self.windows[0]["context_nodes"]
        )
        cuts = [window["cutoff_s"] for window in self.windows]
        require(cuts == sorted(set(cuts)), "window cutoffs must strictly increase")
        holdouts = list(self.retained)
        for window in self.windows:
            holdouts.extend(window["eval_nodes"])
            holdouts.extend(window.get("val_nodes", []))
        self.holdouts = set(holdouts)
        require(len(self.holdouts) == len(holdouts), "holdout nodes overlap")
        previous_train = set()
        for window in self.windows:
            current = set(window["train_nodes"])
            banks = [
                window["train_nodes"],
                window["context_nodes"],
                window["replay_nodes"],
            ]
            require(window["eval_nodes"] and current, f"empty window {window['id']}")
            require(
                not (current & previous_train),
                f"training windows overlap at {window['id']}",
            )
            require(
                set(window["replay_nodes"]) <= previous_train,
                f"replay is outside preceding training windows at {window['id']}",
            )
            require(
                set(window["context_nodes"]) <= previous_train | current,
                f"context is outside training windows at {window['id']}",
            )
            for bank in banks:
                require(
                    len(set(bank)) == len(bank),
                    f"duplicate training or bank nodes at {window['id']}",
                )
                require(
                    not (set(bank) & self.holdouts),
                    "holdout included in a training or context bank",
                )
                require(
                    all(self.maturity(node) <= window["cutoff_s"] for node in bank),
                    f"unmatured label entered a bank at {window['id']}",
                )
            require(
                all(
                    self.seed(node) >= window["cutoff_s"]
                    for node in window["eval_nodes"]
                ),
                f"later holdout precedes {window['id']} cutoff",
            )
            previous_train.update(current)
        require(
            not (set(self.static) & self.holdouts), "holdout included in static context"
        )
        require(
            all(self.maturity(node) <= cuts[0] for node in self.static),
            "static context was not available before first cutoff",
        )
        require(
            all(
                self.maturity(node) - self.seed(node) == self.horizon_s
                for node in self.records
            ),
            "a seed does not have the declared label horizon",
        )
        # Keep target scaling fixed using only a label pool available at the first update.
        calibration = manifest.get("calibration_nodes", self.windows[0]["train_nodes"])
        require(
            calibration
            and set(calibration)
            <= set(self.windows[0]["train_nodes"]) | set(self.static),
            "calibration includes labels outside the first update population",
        )
        labels = [self.raw(node) for node in calibration]
        require(
            len(labels) >= 2 and all(math.isfinite(value) for value in labels),
            "invalid initial calibration labels",
        )
        self.calibration_mean = sum(labels) / len(labels)
        self.calibration_std = math.sqrt(
            sum((x - self.calibration_mean) ** 2 for x in labels) / (len(labels) - 1)
        )
        require(
            self.calibration_std > 0, "initial calibration labels have zero variance"
        )

    def seed(self, node):
        return int(self.records[node]["seed_s"])

    def maturity(self, node):
        return int(self.records[node]["mature_s"])

    def raw(self, node):
        return float(self.records[node]["label"])

    def select_context(self, query, bank, cutoff, size, recent, seed):
        available = min(self.seed(query), cutoff)
        eligible = [
            node for node in bank if node != query and self.maturity(node) <= available
        ]
        random.Random(seed + query).shuffle(eligible)
        if recent:
            # Date orders cohorts. A seeded per-query tie break diversifies entities.
            eligible.sort(key=self.seed, reverse=True)
        return eligible[:size]


class Batches:
    def __init__(self, args, cohorts, config, torch):
        from rt.data import RustlerDataset, get_tasks

        self.args = args
        self.cohorts = cohorts
        self.torch = torch
        self.max_label_alignment_error = 0.0
        (self.task,) = get_tasks(
            str(args.pre_dir), [(cohorts.db, cohorts.task)], ("train",)
        )
        require(
            self.task.task_type == "reg",
            "Amazon user-LTV should resolve to a regression task",
        )
        self.fragment_tokens = max(args.query_tokens, args.context_tokens)
        self.data = RustlerDataset(
            tasks=[self.task],
            pre_dir=str(args.pre_dir),
            global_rank=0,
            local_rank=0,
            world_size=1,
            local_ctx_size_list=[self.fragment_tokens],
            bfs_width_list=[16],
            num_walks=0,
            walk_length=20,
            prefer_latest_list=[False],
            mask_prob_max=0.0,
            embedder=config["embedder"],
            d_text=config["d_text"],
            shuffle_seed=args.seed,
            context_seed=args.seed,
            items_per_task=1,
            quiet=True,
            ignore_data_errors=False,
            mmap_populate=False,
            legacy_boolean=False,
            timeout_per_item=120.0,
            vector_db_path=None,
            db_cutoff=None,
        )
        require(
            hasattr(self.data.sampler, "batch_for_nodes_py"),
            "RT wheel lacks explicit-node sampling",
        )

    def fragments(self, nodes):
        torch = self.torch
        batch = self.data._process_batch(
            self.data.sampler.batch_for_nodes_py(nodes, 0, self.fragment_tokens)
        )
        require(
            bool(batch.pop("batch_mask").all()),
            "sampler returned an invalid explicit row",
        )
        roots = torch.tensor(nodes, dtype=batch["node_idxs"].dtype)
        require(
            bool((batch["is_targets"].sum(dim=1) == 1).all()),
            "each fragment needs exactly one target",
        )
        require(
            torch.equal(roots, batch["node_idxs"][batch["is_targets"]]),
            "sampler returned an unexpected root ID",
        )
        stamps = batch["timestamps"][batch["is_targets"]].long()
        expected_stamps = torch.tensor(
            [self.cohorts.seed(node) for node in nodes], dtype=torch.int64
        )
        require(
            torch.equal(stamps, expected_stamps),
            "sampler and manifest disagree on root timestamp",
        )
        labels = torch.tensor([self.cohorts.raw(node) for node in nodes])
        seen = batch["number_values"].squeeze(-1)[batch["is_targets"]].float()
        preprocessed = (labels - self.cohorts.mean) / self.cohorts.std
        error = float((seen - preprocessed).abs().max())
        self.max_label_alignment_error = max(self.max_label_alignment_error, error)
        require(
            bool(torch.isclose(seen, preprocessed, rtol=0.01, atol=0.02).all()),
            f"sampler and manifest disagree on raw label alignment (max normalized error {error:.3g})",
        )
        self.mask_other_labels(batch)
        normalized = (
            labels - self.cohorts.calibration_mean
        ) / self.cohorts.calibration_std
        batch["number_values"][batch["is_targets"]] = normalized[:, None].to(
            batch["number_values"].dtype
        )
        return batch

    def mask_other_labels(self, batch):
        targets = batch["is_targets"]
        root = batch["node_idxs"][targets][:, None]
        seed = batch["timestamps"][targets][:, None]
        timestamp = batch["timestamps"]
        # Explicit fragments contribute exactly one task row, even if Rust's
        # fallback picked other task rows while filling the feature budget.
        unrelated_task_rows = batch["is_task_nodes"] & (batch["node_idxs"] != root)
        drop = unrelated_task_rows | (timestamp > seed)
        require(
            not bool((drop & targets).any()), "fragment attempted to remove own target"
        )
        batch["is_padding"] |= drop
        for name in ("number_values", "text_values", "datetime_values"):
            batch[name].masked_fill_(drop.unsqueeze(-1), 0)
        require(bool((~batch["is_padding"][targets]).all()), "query target is padded")

    def __call__(self, nodes, bank, cutoff, *, recent=True):
        torch = self.torch
        options = [
            self.cohorts.select_context(
                node, bank, cutoff, self.args.context_examples, recent, self.args.seed
            )
            for node in nodes
        ]
        picked = sorted({node for group in options for node in group})
        query = self.fragments(nodes)
        context = self.fragments(picked) if picked else None
        index = {node: i for i, node in enumerate(picked)}
        if context is not None:
            context["is_targets"].zero_()
        packed = {}
        for name, query_value in query.items():
            shape = (
                len(nodes),
                self.args.context_examples * self.args.context_tokens,
                *query_value.shape[2:],
            )
            extra = torch.zeros(shape, dtype=query_value.dtype)
            if name == "is_padding":
                extra.fill_(True)
            if context is not None:
                for i, group in enumerate(options):
                    for j, support_node in enumerate(group):
                        start = j * self.args.context_tokens
                        end = start + self.args.context_tokens
                        extra[i, start:end] = context[name][
                            index[support_node], : self.args.context_tokens
                        ]
            packed[name] = torch.cat(
                (query_value[:, : self.args.query_tokens], extra), dim=1
            )
        require(
            bool((packed["is_targets"].sum(dim=1) == 1).all()), "packing lost a target"
        )
        visible = (
            packed["is_task_nodes"]
            & ~packed["is_padding"]
            & ~packed["is_targets"]
            & (
                packed["col_name_idxs"]
                == packed["col_name_idxs"][packed["is_targets"]][:, None]
            )
        )
        for i, group in enumerate(options):
            visible_nodes = packed["node_idxs"][i, visible[i]].tolist()
            require(
                sorted(visible_nodes) == sorted(group),
                "visible labeled contexts disagree with allowed roots",
            )
            observed = dict(
                zip(
                    visible_nodes,
                    packed["timestamps"][i, visible[i]].tolist(),
                    strict=True,
                )
            )
            require(
                all(
                    observed[node] + self.cohorts.horizon_s
                    <= min(self.cohorts.seed(nodes[i]), cutoff)
                    for node in group
                ),
                "packed label violates maturity boundary",
            )
        return packed, options


def weight_digest(parameters):
    import torch

    digest = hashlib.sha256()
    for name, value in parameters:
        digest.update(name.encode())
        digest.update(
            value.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
        )
    return digest.hexdigest()


class DeltaTrainer:
    """RT-J's source delta regularization around the same original checkpoint."""

    def __init__(self, model, args, torch):
        from rt.train.muon import Muon

        self.model = model
        self.torch = torch
        self.device = args.device
        self.named = list(model.named_parameters())
        self.master = {
            name: param.detach().float().clone().requires_grad_(True)
            for name, param in self.named
        }
        self.anchor = {
            name: weight.detach().clone()
            for name, weight in self.master.items()
            if weight.ndim >= 2 and min(weight.shape) > 1
        }
        muon = [
            weight
            for name, weight in self.master.items()
            if args.optimizer == "muon"
            and weight.ndim == 2
            and min(weight.shape) > 1
            and not name.startswith(("enc_dict.", "dec_dict."))
        ]
        muon_ids = {id(weight) for weight in muon}
        other = [
            weight for weight in self.master.values() if id(weight) not in muon_ids
        ]
        self.optimizers = [
            torch.optim.AdamW(
                other,
                lr=args.learning_rate,
                weight_decay=0,
                fused=args.device.startswith("cuda"),
            )
        ]
        if muon:
            self.optimizers.append(
                Muon(
                    muon,
                    lr=args.learning_rate,
                    momentum=0.95,
                    weight_decay=0,
                    adjust_lr_fn="match_rms_adamw",
                    ns_steps=5,
                    compile=False,
                )
            )
        self.decay = args.learning_rate * args.weight_decay

    def fit_batch(self, batch):
        torch = self.torch
        self.model.train()
        placed = {key: value.to(self.device) for key, value in batch.items()}
        loss, *_ = self.model(placed, return_embeddings=False)
        require(bool(torch.isfinite(loss)), "nonfinite training loss")
        loss.backward()
        for name, param in self.named:
            self.master[name].grad = None if param.grad is None else param.grad.float()
        norm = torch.nn.utils.clip_grad_norm_(
            list(self.master.values()), 1.0, error_if_nonfinite=True
        )
        require(float(norm) > 0, "training produced no gradient")
        for optimizer in self.optimizers:
            optimizer.step()
        with torch.no_grad():
            for name, param in self.named:
                weight = self.master[name]
                if name in self.anchor:
                    weight.add_(self.anchor[name] - weight, alpha=self.decay)
                param.copy_(weight)
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        self.model.zero_grad(set_to_none=True)
        return {"loss": float(loss.detach()), "grad_norm": float(norm)}


def evaluate(model, batches, cohorts, pool, bank, cutoff, *, recent, args):
    import torch

    model.eval()
    rows = []
    with torch.inference_mode():
        for start in range(0, min(len(pool), args.eval_cap), args.batch_size):
            nodes = pool[start : min(start + args.batch_size, args.eval_cap)]
            batch, context = batches(nodes, bank, cutoff, recent=recent)
            batch["number_values"][batch["is_targets"]] = 0
            length = batch["node_idxs"].size(1)
            preds = (
                model.predict(batch, [length], args.device, batches.task)[length]
                .float()
                .tolist()
            )
            for node, prediction, supports in zip(nodes, preds, context, strict=True):
                raw_prediction = (
                    prediction * cohorts.calibration_std + cohorts.calibration_mean
                )
                require(
                    math.isfinite(raw_prediction), f"nonfinite prediction for {node}"
                )
                rows.append(
                    {
                        "node": node,
                        "seed_s": cohorts.seed(node),
                        "label": cohorts.raw(node),
                        "prediction": raw_prediction,
                        "context_nodes": supports,
                    }
                )
    mae = sum(abs(row["label"] - row["prediction"]) for row in rows) / len(rows)
    return {
        "mae": mae,
        "pilot_nmae": mae / cohorts.metric_std,
        "rows": len(rows),
        "mean_context_labels": sum(len(row["context_nodes"]) for row in rows)
        / len(rows),
    }, rows


def draw(pool, count, seed):
    rng = random.Random(seed)
    if len(pool) >= count:
        return rng.sample(pool, count)
    return rng.choices(pool, k=count)


def main():
    args = parse_args()
    import torch
    from rt.model import load_rt_model, resolve_checkpoint, save_model
    from rt.train._train import seed_everything

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    seed_everything(args.seed)
    manifest = json.loads(args.windows.read_text())
    cohorts = Cohorts(manifest)
    graph_dir = args.pre_dir / cohorts.db
    for filename, recorded in manifest.get("preprocessed_metadata_sha256", {}).items():
        actual = hashlib.sha256((graph_dir / filename).read_bytes()).hexdigest()
        require(
            actual == recorded["sha256"],
            f"preprocessed graph {filename} disagrees with manifest",
        )
    require(
        manifest.get("feature_fit_max_s", cohorts.windows[0]["cutoff_s"])
        <= cohorts.windows[0]["cutoff_s"],
        "feature fit cutoff is later than the first update",
    )
    config, checkpoint = resolve_checkpoint(
        args.checkpoint, revision=args.checkpoint_revision
    )
    model, _config = load_rt_model(
        checkpoint,
        device=args.device,
        compile=args.compile,
        model_kwargs={"loss_fn": "l1"},
    )
    model.to(torch.bfloat16)
    batches = Batches(args, cohorts, config, torch)
    base = {
        name: param.detach().cpu().clone() for name, param in model.named_parameters()
    }
    base_digest = weight_digest(base.items())
    args.out.mkdir(parents=True, exist_ok=False)
    if args.checkpoint_out is not None:
        args.checkpoint_out.mkdir(parents=True, exist_ok=False)
    rows_path = args.out / "predictions.jsonl"
    records_path = args.out / "results.json"
    report = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "torch_version": str(torch.__version__),
        "checkpoint": str(checkpoint),
        "manifest_sha256": hashlib.sha256(args.windows.read_bytes()).hexdigest(),
        "graph_revision": manifest.get("graph_revision"),
        "initial_bf16_weight_sha256": base_digest,
        "calibration_mean": cohorts.calibration_mean,
        "calibration_std": cohorts.calibration_std,
        "source_target_std": cohorts.std,
        "metric_scale_official_train_std": cohorts.metric_std,
        "feature_fit_max_s": manifest.get("feature_fit_max_s"),
        "scope": "Induced Amazon customer/review/product graph with fixed preprocessing and explicit task cohorts",
        "training_recipe": {
            "source": "RT-J L1 with BF16 working weights, FP32 master weights and delta decay toward the original checkpoint",
            "pilot_controls": "Explicit Rustler root sampling, packed mature support rows, fixed step and replay budgets, no SWA or model selection",
        },
        "results": [],
        "updates": [],
        "checkpoints": {},
        "complete": False,
    }
    windows = cohorts.windows[:1] if args.smoke else cohorts.windows

    def publish():
        report["max_source_label_alignment_error_normalized"] = (
            batches.max_label_alignment_error
        )
        tmp = records_path.with_suffix(".json.partial")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(records_path)

    def measure(window, arm, phase, holdout, *, static=False):
        cutoff = window["cutoff_s"]
        bank = (
            cohorts.static
            if static or holdout == "retained"
            else window["context_nodes"]
        )
        pool = cohorts.retained if holdout == "retained" else window["eval_nodes"]
        metrics, rows = evaluate(
            model,
            batches,
            cohorts,
            pool,
            bank,
            cutoff,
            recent=not static and holdout != "retained",
            args=args,
        )
        result = {
            "window": window["id"],
            "arm": arm,
            "phase": phase,
            "holdout": holdout,
            **metrics,
        }
        with rows_path.open("a") as stream:
            for row in rows:
                stream.write(
                    json.dumps(
                        {
                            **row,
                            "window": window["id"],
                            "arm": arm,
                            "phase": phase,
                            "holdout": holdout,
                        }
                    )
                    + "\n"
                )
        report["results"].append(result)
        publish()
        print(json.dumps(result), flush=True)

    for window in windows:
        for holdout in ("later", "retained"):
            measure(window, "frozen-static", "frozen", holdout, static=True)
        measure(window, "frozen-rolling", "frozen", "later")
    require(
        weight_digest(model.named_parameters()) == base_digest, "freeze check failed"
    )

    for arm in ("new-only",) if args.smoke else ("new-only", "bounded-replay"):
        model.load_state_dict(base)
        trainer = DeltaTrainer(model, args, torch)
        for win, window in enumerate(windows):
            start = time.monotonic()
            for holdout in ("later", "retained"):
                measure(window, arm, "before", holdout)
            before = weight_digest(model.named_parameters())
            step_records = []
            for step in range(args.steps):
                pool = window["replay_nodes"] if arm == "bounded-replay" else []
                n_old = (
                    min(
                        args.batch_size - 1,
                        max(1, round(args.batch_size * args.replay_fraction)),
                    )
                    if pool
                    else 0
                )
                seed = args.seed + (win + 1) * 100_000 + step
                new = draw(window["train_nodes"], args.batch_size, seed)[
                    : args.batch_size - n_old
                ]
                old = draw(pool, n_old, seed + 17_021) if n_old else []
                batch, options = batches(
                    new + old, window["context_nodes"], window["cutoff_s"]
                )
                stat = trainer.fit_batch(batch)
                step_records.append(
                    {"new": new, "replay": old, "contexts": options, **stat}
                )
                print(
                    json.dumps(
                        {"window": window["id"], "arm": arm, "step": step + 1, **stat}
                    ),
                    flush=True,
                )
            after = weight_digest(model.named_parameters())
            require(
                before != after,
                f"{arm} {window['id']}: actual BF16 model weights did not change",
            )
            report["updates"].append(
                {
                    "window": window["id"],
                    "arm": arm,
                    "steps": step_records,
                    "before_weight_sha256": before,
                    "after_weight_sha256": after,
                    "elapsed_s": time.monotonic() - start,
                }
            )
            publish()
            for holdout in ("later", "retained"):
                measure(window, arm, "after", holdout)
        if args.checkpoint_out is not None:
            destination = args.checkpoint_out / arm
            destination.mkdir()
            checkpoint_file = destination / "model.safetensors"
            arm_config = {
                **config,
                "checkpoint_file": checkpoint_file.name,
                "model": {**config["model"], "loss_fn": "l1"},
            }
            save_model(
                {
                    name: value.detach().cpu().contiguous()
                    for name, value in model.state_dict().items()
                },
                checkpoint_file,
                metadata={
                    "arm": arm,
                    "step": len(windows) * args.steps,
                    "manifest_sha256": report["manifest_sha256"],
                },
            )
            (destination / "config.json").write_text(
                json.dumps(arm_config, indent=2) + "\n"
            )
            with checkpoint_file.open("rb") as handle:
                checkpoint_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
            report["checkpoints"][arm] = {
                "directory": str(destination.resolve()),
                "sha256": checkpoint_sha256,
                "effective_bf16_weight_sha256": after,
                "contains_optimizer_state": False,
            }
            publish()
        del trainer

    report["complete"] = True
    publish()


if __name__ == "__main__":
    main()
