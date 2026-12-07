# SPDX-License-Identifier: MIT
"""Score median and tabular references with point-in-time review aggregates."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    frames = args.dataset_root / "db"
    reviews = pd.read_parquet(
        frames / "review.parquet",
        columns=["customer_id", "product_id", "review_time", "rating", "verified"],
    )
    prices = pd.read_parquet(
        frames / "product.parquet", columns=["product_id", "price"]
    )
    reviews = reviews.merge(prices, on="product_id", how="left", validate="many_to_one")
    history = {int(k): group for k, group in reviews.groupby("customer_id", sort=False)}

    def feature_rows(rows):
        features = []
        for row in rows:
            cutoff = pd.Timestamp(row["seed_s"], unit="s")
            reviews = history[row["graph_customer_id"]]
            past = reviews.loc[reviews["review_time"] <= cutoff]
            stats = []
            for days in (30, 91, 365):
                recent = past.loc[
                    past["review_time"] > cutoff - pd.Timedelta(days=days)
                ]
                stats.extend(
                    (len(recent), recent["price"].sum(), recent["rating"].mean())
                )
            stats.extend(
                (
                    len(past),
                    past["price"].sum(),
                    past["rating"].mean(),
                    past["verified"].mean(),
                )
            )
            features.append(stats)
        return np.asarray(features)

    prefix_median = np.median([row["label"] for row in plan["windows"][0]["train"]])
    outcomes = []
    for window in plan["windows"]:
        train = window["train"]
        if any(row["mature_s"] > window["cutoff_s"] for row in train):
            raise RuntimeError("a training label has not matured")
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            l2_regularization=1,
            max_leaf_nodes=8,
            max_iter=80,
            early_stopping=False,
            random_state=42,
        ).fit(feature_rows(train), [row["label"] for row in train])
        for holdout, rows in (
            ("later", window["eval"]),
            ("retained", plan["retained"]),
        ):
            y = np.array([row["label"] for row in rows])
            pred = model.predict(feature_rows(rows))
            outcomes.append(
                {
                    "window": window["id"],
                    "holdout": holdout,
                    "rows": len(y),
                    "zero_fraction": float(np.mean(y == 0)),
                    "trial_cutoff_s": window["cutoff_s"],
                    "prefix_median": float(prefix_median),
                    "prefix_median_mae": float(np.abs(y - prefix_median).mean()),
                    "hist_gradient_boosting_mae": float(np.abs(y - pred).mean()),
                }
            )
    print(json.dumps(outcomes, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
