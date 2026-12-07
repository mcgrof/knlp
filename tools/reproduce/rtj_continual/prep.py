# SPDX-License-Identifier: MIT
"""Prepare an induced RelBench Amazon pilot and bind rows to RT node IDs."""

import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

SOURCE_REVISION = "d8e976fd0a4b78877204bc8dfbcfc9a9f7f48600"
UPSTREAM_REVISION = "cf91f4566c685043fb3db560dd44b237d494a7f3"
HORIZON_DAYS = 91
HORIZON_SECONDS = 86400 * HORIZON_DAYS
UPDATE_ANCHORS = ("2014-07-03", "2015-01-01", "2015-07-02")
EVAL_ANCHORS = ("2015-01-01", "2015-07-02", "2016-01-01")
TASK = "user-ltv"
SPLITS = ("train", "val", "test")
TABLES = ("customer", "product", "review")
LABEL_COLUMNS = ("timestamp", "customer_id", "ltv")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def seconds(iso_date):
    return int(
        datetime.combine(
            date.fromisoformat(iso_date), datetime.min.time(), timezone.utc
        ).timestamp()
    )


def dump_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False, sort_keys=True)
        handle.write("\n")


def load_yaml(path):
    with path.open() as handle:
        value = yaml.safe_load(handle)
    check(isinstance(value, dict), f"Expected a manifest mapping in {path}")
    return value


def source_files(root):
    tasks = root / "tasks" / TASK
    files = [root / "manifest.yaml", tasks / "manifest.yaml"]
    files += [root / "db" / f"{table}.parquet" for table in TABLES]
    files += [tasks / f"{split}.parquet" for split in SPLITS]
    for path in files:
        check(path.is_file(), f"Source missing {path}")
    return files


def source_identity(root, files):
    result = {}
    for path in files:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        result[str(path.relative_to(root))] = {
            "bytes": path.stat().st_size,
            "sha256": digest,
        }
    return result


def label_sources(root):
    sources = {}
    for split in SPLITS:
        p = root / "tasks" / TASK / f"{split}.parquet"
        table = pq.read_table(p, columns=list(LABEL_COLUMNS))
        check(all(col.null_count == 0 for col in table.columns), f"Null labels in {p}")
        check(
            table.schema.field("timestamp").type == pa.timestamp("ns"),
            f"Expected timezone-naive ns timestamps in {p}",
        )
        sources[split] = table
    return sources


def label_stats(table):
    labels = table["ltv"]
    check(pc.all(pc.is_finite(labels)).as_py(), "Non-finite LTV label")
    mean = pc.mean(labels).as_py()
    sd = pc.stddev(labels, ddof=1).as_py() or 1.0
    check(math.isfinite(mean) and math.isfinite(sd) and sd > 0, "Bad LTV normalizer")
    return {"mean": mean, "std": sd, "count": len(labels)}


def select_rows(table, source_split, anchor, assigned, count, rng, role, window):
    timestamp = datetime.combine(date.fromisoformat(anchor), datetime.min.time())
    eligible = table.filter(
        pc.equal(table["timestamp"], pa.scalar(timestamp, pa.timestamp("ns")))
    )
    # The source files and PRNG seed pin the order. Reserve each customer's
    # entire identity for one role so distinct holdouts cannot enter context.
    ids = eligible["customer_id"].to_numpy()
    labels = eligible["ltv"].to_numpy()
    candidates = []
    for i in rng.permutation(len(ids)):
        customer = int(ids[i])
        if customer not in assigned:
            label = float(labels[i])
            check(math.isfinite(label), f"Non-finite candidate LTV for {anchor}")
            assigned.add(customer)
            candidates.append(
                {
                    "customer_id": customer,
                    "seed_s": seconds(anchor),
                    "mature_s": seconds(anchor) + HORIZON_SECONDS,
                    "label": label,
                    "source_split": source_split,
                    "role": role,
                    "window": window,
                }
            )
            if len(candidates) == count:
                break
    check(len(candidates) == count, f"Too few disjoint {role} labels at {anchor}")
    return candidates


def filter_reviews(path, ids):
    reader = pq.ParquetFile(path)
    check(
        reader.schema_arrow.field("review_time").type == pa.timestamp("ns"),
        "Review timestamps must be timezone-naive nanoseconds",
    )
    wanted = pa.array(sorted(ids), type=reader.schema_arrow.field("customer_id").type)
    selected = []
    latest = None
    for batch in reader.iter_batches(batch_size=65_536):
        times = batch.column("review_time")
        stop = pc.max(times).as_py()
        if stop is not None:
            latest = stop if latest is None else max(stop, latest)
        filtered = batch.filter(pc.is_in(batch.column("customer_id"), value_set=wanted))
        if filtered.num_rows:
            selected.append(filtered)
    check(
        bool(selected) and latest is not None, "No reviews found for selected customers"
    )
    reviews = pa.Table.from_batches(selected)
    check(reviews["review_time"].null_count == 0, "Selected review has no timestamp")
    check(
        set(reviews["customer_id"].to_pylist()) == ids,
        "A requested customer has no review history",
    )
    return reviews, latest


def primary_key_subset(path, column, ids):
    table = pq.read_table(path, filters=[(column, "in", sorted(ids))])
    primary_keys = table[column]
    check(primary_keys.null_count == 0, f"Null primary key in {path}")
    check(
        len(primary_keys) == len(ids) and set(primary_keys.to_pylist()) == ids,
        f"Missing or duplicate primary key in {path}",
    )
    return table


def audit_labels(rows, reviews, products, latest):
    prices = dict(
        zip(products["product_id"].to_pylist(), products["price"].to_pylist())
    )
    review_history = defaultdict(list)
    customer_ids = reviews["customer_id"].to_pylist()
    product_ids = reviews["product_id"].to_pylist()
    times = pc.cast(reviews["review_time"], pa.timestamp("s"), safe=False).cast(
        pa.int64()
    )
    for customer, product, when in zip(
        customer_ids, product_ids, times.to_pylist(), strict=True
    ):
        review_history[customer].append((when, prices[product]))

    latest_s = int(latest.replace(tzinfo=timezone.utc).timestamp())
    max_difference = 0.0
    for row in rows:
        seed, mature = row["seed_s"], row["mature_s"]
        check(mature <= latest_s, "Label extends beyond source review coverage")
        history = review_history[row["customer_id"]]
        check(
            any(seed - HORIZON_SECONDS < ts <= seed for ts, _ in history),
            "Selected customer lacks the eligible history period",
        )
        values = [
            price
            for ts, price in history
            if seed < ts <= mature and price is not None and not math.isnan(price)
        ]
        actual = math.fsum(values)
        difference = abs(actual - row["label"])
        max_difference = max(max_difference, difference)
        check(
            math.isclose(actual, row["label"], rel_tol=1e-7, abs_tol=1e-6),
            f"Label differs from the original 91-day review and price calculation: "
            f"customer={row['customer_id']}, seed={seed}, label={row['label']}, actual={actual}",
        )
    return {
        "recomputed_rows": len(rows),
        "max_abs_error": max_difference,
        "latest_review_s": latest_s,
    }


def replace_ids(table, name, new_ids):
    check(new_ids.null_count == 0, f"Unknown foreign key in {name}")
    index = table.schema.get_field_index(name)
    return table.set_column(index, name, pc.cast(new_ids, table[name].type))


def dense_graph_ids(customers, products, reviews, label_rows):
    # The RelBench format encodes FKs as positions in their parent table.
    # Keep the source IDs in the plan, but write dense IDs to all Parquets.
    customer_keys = customers["customer_id"].combine_chunks()
    product_keys = products["product_id"].combine_chunks()
    ids = {key: i for i, key in enumerate(customer_keys.to_pylist())}
    for row in label_rows:
        row["graph_customer_id"] = ids[row["customer_id"]]
    reviews = replace_ids(
        reviews,
        "customer_id",
        pc.index_in(reviews["customer_id"], value_set=customer_keys),
    )
    reviews = replace_ids(
        reviews,
        "product_id",
        pc.index_in(reviews["product_id"], value_set=product_keys),
    )
    customers = replace_ids(
        customers, "customer_id", pa.array(np.arange(len(customers)))
    )
    products = replace_ids(products, "product_id", pa.array(np.arange(len(products))))
    return {"customer": customers, "product": products, "review": reviews}


def label_table(rows):
    dates = [
        datetime.fromtimestamp(row["seed_s"], timezone.utc).replace(tzinfo=None)
        for row in rows
    ]
    return pa.table(
        {
            "timestamp": pa.array(dates, type=pa.timestamp("ns")),
            "customer_id": pa.array(
                [r["graph_customer_id"] for r in rows], type=pa.int64()
            ),
            "ltv": pa.array([r["label"] for r in rows], type=pa.float64()),
        }
    )


def prepare(args):
    source = args.source.resolve()
    files = source_files(source)
    manifest = load_yaml(source / "manifest.yaml")
    task_manifest = load_yaml(source / "tasks" / TASK / "manifest.yaml")
    check(
        manifest["name"] == "rel-amazon"
        and set(manifest["tables"]) == set(TABLES)
        and task_manifest["name"] == TASK
        and task_manifest["task_type"] == "regression"
        and task_manifest["time_col"] == "timestamp"
        and task_manifest["entity_table"] == "customer"
        and task_manifest["entity_col"] == "customer_id"
        and task_manifest["target_col"] == "ltv"
        and task_manifest["timedelta"] == f"{HORIZON_DAYS} days",
        "Unexpected official RelBench manifest or label horizon",
    )
    rng = np.random.default_rng(args.seed)
    labels = label_sources(source)
    official_stats = label_stats(labels["train"])
    assigned = set()
    stage_rows = []
    split_rows = {split: [] for split in SPLITS}
    edges = list(zip(UPDATE_ANCHORS, EVAL_ANCHORS, strict=True))
    for i, (train_time, eval_time) in enumerate(edges):
        cutoff = seconds(train_time) + HORIZON_SECONDS + 1
        check(
            cutoff < seconds(eval_time),
            "Update labels must mature before forward evaluation",
        )
        train = select_rows(
            labels["train"], "train", train_time, assigned, args.train, rng, "train", i
        )
        validation = select_rows(
            labels["train"],
            "train",
            train_time,
            assigned,
            args.val,
            rng,
            "validation",
            i,
        )
        eval_source = "test" if eval_time == manifest["test_timestamp"] else "train"
        holdout = select_rows(
            labels[eval_source],
            eval_source,
            eval_time,
            assigned,
            args.eval,
            rng,
            "eval",
            i,
        )
        # Rustler fits task columns only on Train. Later training rows remain
        # explicit seeds physically encoded in Test and use the same normalizer.
        split_rows["train" if i == 0 else "test"].extend(train)
        split_rows["val"].extend(validation)
        split_rows["test"].extend(holdout)
        stage_rows.append((i, cutoff, train, validation, holdout))
    retained = select_rows(
        labels["train"],
        "train",
        UPDATE_ANCHORS[0],
        assigned,
        args.retained,
        rng,
        "retained",
        None,
    )
    split_rows["test"].extend(retained)

    print(
        f"Reading complete review history for {len(assigned)} selected customers",
        flush=True,
    )
    reviews, latest = filter_reviews(source / "db" / "review.parquet", assigned)
    customers = primary_key_subset(
        source / "db" / "customer.parquet", "customer_id", assigned
    )
    products = primary_key_subset(
        source / "db" / "product.parquet",
        "product_id",
        set(reviews["product_id"].to_pylist()),
    )
    print(
        f"Auditing {len(reviews)} selected reviews against official labels", flush=True
    )
    selected_labels = [r for rows in split_rows.values() for r in rows]
    audit = audit_labels(selected_labels, reviews, products, latest)

    manifest["val_timestamp"] = UPDATE_ANCHORS[0]
    for split, rows in split_rows.items():
        rows.sort(key=lambda row: (row["seed_s"], row["customer_id"]))
        for i, row in enumerate(rows):
            row.update(graph_split=split, row_idx=i)
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    task_dir = destination / "tasks" / TASK
    task_dir.mkdir(parents=True)
    (destination / "db").mkdir()
    datasets = dense_graph_ids(customers, products, reviews, selected_labels)
    for name, table in datasets.items():
        pq.write_table(
            table, destination / "db" / f"{name}.parquet", compression="zstd"
        )
    for split, rows in split_rows.items():
        pq.write_table(
            label_table(rows), task_dir / f"{split}.parquet", compression="zstd"
        )
    (destination / "manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False)
    )
    (task_dir / "manifest.yaml").write_text(
        yaml.safe_dump(task_manifest, sort_keys=False)
    )

    windows = []
    history = []
    for i, cutoff, train, val, forward in stage_rows:
        replay = [history[j] for j in rng.permutation(len(history))[: args.replay]]
        context = history + train
        windows.append(
            {
                "id": f"w{i}",
                "cutoff_s": cutoff,
                "train": train,
                "validation": val,
                "eval": forward,
                "replay": replay,
                "context": context,
            }
        )
        history.extend(train)
    print(f"Hashing pinned source files for {destination}", flush=True)
    plan = {
        "db": manifest["name"],
        "task": TASK,
        "schema": 1,
        "source_revision": SOURCE_REVISION,
        "upstream_revision": UPSTREAM_REVISION,
        "seed": args.seed,
        "label_horizon_days": HORIZON_DAYS,
        "feature_fit_max_s": seconds(UPDATE_ANCHORS[0]),
        "normalizer": label_stats(label_table(split_rows["train"])),
        "official_train_normalizer": official_stats,
        "label_audit": audit,
        "table_rows": {name: data.num_rows for name, data in datasets.items()},
        "split_rows": {key: len(rows) for key, rows in split_rows.items()},
        "source_files": source_identity(source, files),
        "windows": windows,
        "retained": retained,
    }
    dump_json(args.plan, plan)
    print(
        json.dumps({k: plan[k] for k in ("table_rows", "split_rows", "label_audit")}),
        flush=True,
    )


def bind(args):
    plan = json.loads(args.plan.read_text())
    root = args.preprocessed.resolve() / plan["db"]
    info = json.loads((root / "table_info.json").read_text())
    meta = json.loads((root / "meta.json").read_text())
    columns = json.loads((root / "column_index.json").read_text())
    expected_db = plan["db"]
    check(meta["name"] == expected_db, f"Expected RT dataset {expected_db}")
    check("ltv of user-ltv" in columns, "RT graph has no user-LTV target column")
    for table, count in plan["table_rows"].items():
        check(
            info[f"{table}:Db"]["num_nodes"] == count,
            f"Unexpected RT {table} node count",
        )
    for split, count in plan["split_rows"].items():
        check(
            info[f"{TASK}:{split.capitalize()}"]["num_nodes"] == count,
            f"Unexpected RT {split} size",
        )
    node_records = {}

    def resolve(rows):
        ids = []
        for row in rows:
            split = info[f"{TASK}:{row['graph_split'].capitalize()}"]
            gid = split["node_idx_offset"] + row["row_idx"]
            check(
                split["node_idx_offset"]
                <= gid
                < split["node_idx_offset"] + split["num_nodes"],
                "RT node is outside its encoded split",
            )
            prior = node_records.setdefault(str(gid), row)
            check(prior == row, "Two different records resolve to one RT node")
            ids.append(gid)
        return ids

    windows = []
    for window in plan["windows"]:
        cutoff = window["cutoff_s"]
        check(
            all(row["mature_s"] < cutoff for row in window["context"]),
            "A context label has not matured at update cutoff",
        )
        check(
            all(cutoff < row["seed_s"] for row in window["eval"]),
            "A forward-blind row overlaps the update cutoff",
        )
        windows.append(
            {
                "id": window["id"],
                "cutoff_s": cutoff,
                "train_nodes": resolve(window["train"]),
                "val_nodes": resolve(window["validation"]),
                "eval_nodes": resolve(window["eval"]),
                "replay_nodes": resolve(window["replay"]),
                "context_nodes": resolve(window["context"]),
            }
        )
    retained = resolve(plan["retained"])
    train = {gid for window in windows for gid in window["train_nodes"]}
    held_out = set(retained) | {
        gid
        for window in windows
        for key in ("eval_nodes", "val_nodes")
        for gid in window[key]
    }
    check(train.isdisjoint(held_out), "Train and holdout rows overlap")
    for window in windows:
        check(set(window["context_nodes"]) <= train, "Context includes a holdout node")
    norm = plan["normalizer"]
    final = {
        key: value for key, value in plan.items() if key not in ("windows", "retained")
    }
    final.update(
        windows=windows,
        retained_nodes=retained,
        node_records=node_records,
        target_column=columns["ltv of user-ltv"],
        target_mean=norm["mean"],
        target_std=norm["std"],
        calibration_mean=norm["mean"],
        calibration_std=norm["std"],
        graph_revision=UPSTREAM_REVISION,
        preprocessed_metadata_sha256=source_identity(
            root,
            [
                root / filename
                for filename in ("meta.json", "column_index.json", "table_info.json")
            ],
        ),
    )
    dump_json(args.output, final)
    print(
        f"Bound {len(node_records)} task seeds to {expected_db} RT node IDs", flush=True
    )


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare_cmd = commands.add_parser("prepare")
    prepare_cmd.add_argument("--source", type=Path, required=True)
    prepare_cmd.add_argument("--output", type=Path, required=True)
    prepare_cmd.add_argument("--plan", type=Path, required=True)
    prepare_cmd.add_argument("--train", type=int, default=256)
    prepare_cmd.add_argument("--val", type=int, default=64)
    prepare_cmd.add_argument("--eval", type=int, default=128)
    prepare_cmd.add_argument("--retained", type=int, default=128)
    prepare_cmd.add_argument("--replay", type=int, default=128)
    prepare_cmd.add_argument("--seed", type=int, default=524129)
    bind_cmd = commands.add_parser("bind")
    bind_cmd.add_argument("--plan", type=Path, required=True)
    bind_cmd.add_argument("--preprocessed", type=Path, required=True)
    bind_cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        if min(args.train, args.val, args.eval, args.retained, args.replay) < 1:
            parser.error("All sample sizes must be positive")
        prepare(args)
    else:
        bind(args)


if __name__ == "__main__":
    cli()
