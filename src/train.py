"""Steps 3-4: evaluate candidates under both split strategies, pick a winner.

    python src/train.py

Writes the comparison tables and the fitted final model to `artifacts/`.
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd

from evaluation import (
    HOLDOUT_DAYS,
    metrics_frame,
    random_split,
    regression_metrics,
    time_based_split,
)
from features import TARGET, build_datasets
from models import LightGBMRateModel, candidate_models
from paths import ARTIFACTS

pd.set_option("display.width", 200)


def evaluate_split(train: pd.DataFrame, split, keep_corrupted_in_holdout: bool = True):
    """Fit every candidate on the split's training block and score the holdout.

    Corrupted labels are always removed from the *training* block -- a label
    scaled by 4x teaches the model nothing true. The holdout is scored twice:
    once on clean rows only (what the model can actually be held to) and once
    including corrupted rows (what a metric computed blind to the corruption
    would report).
    """
    fit_rows = train.loc[split.train_index]
    fit_rows = fit_rows[~fit_rows["is_corrupted"]]
    holdout = train.loc[split.holdout_index]
    clean_holdout = holdout[~holdout["is_corrupted"]]

    clean_results, full_results, timings = {}, {}, {}
    for model in candidate_models():
        started = time.perf_counter()
        model.fit(fit_rows, fit_rows[TARGET])
        timings[model.name] = time.perf_counter() - started

        clean_results[model.name] = regression_metrics(
            clean_holdout[TARGET], model.predict(clean_holdout)
        )
        if keep_corrupted_in_holdout:
            full_results[model.name] = regression_metrics(
                holdout[TARGET], model.predict(holdout)
            )
    return clean_results, full_results, timings, len(fit_rows), len(holdout)


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    data = build_datasets()
    train = data["train"]

    # ------------------------------------------------------------ Step 3
    print("=" * 78)
    print("STEP 3: SPLIT STRATEGY")
    print("=" * 78)
    time_split = time_based_split(train, HOLDOUT_DAYS)
    rand_split = random_split(train, holdout_size=len(time_split.holdout_index))

    dates = pd.to_datetime(train["date"])
    print(f"development data : {dates.min().date()} .. {dates.max().date()} "
          f"({len(train):,} rows)")
    print(f"final eval data  : 2025-11-01 .. 2025-12-31 (starts the day after "
          f"training data ends)")
    for split in (time_split, rand_split):
        print(f"\n{split.name}: {split.description}")
        print(f"  train rows   : {len(split.train_index):,}")
        print(f"  holdout rows : {len(split.holdout_index):,}")
        holdout_dates = dates.loc[split.holdout_index]
        print(f"  holdout dates: {holdout_dates.min().date()} .. "
              f"{holdout_dates.max().date()}")

    corrupted = int(train["is_corrupted"].sum())
    print(f"\ncorrupted labels excluded from every training block: {corrupted} "
          f"({corrupted / len(train) * 100:.2f}%)")

    # ------------------------------------------------------------ Step 4
    print("\n" + "=" * 78)
    print("STEP 4: MODEL COMPARISON")
    print("=" * 78)

    all_clean = {}
    for split in (time_split, rand_split):
        clean, full, timings, n_fit, n_holdout = evaluate_split(train, split)
        all_clean[split.name] = clean

        print(f"\n--- {split.name} split "
              f"(fit on {n_fit:,} clean rows, holdout {n_holdout:,}) ---")
        print("\nholdout, corrupted rows EXCLUDED (headline metric):")
        print(metrics_frame(clean).round(3).to_string())
        print("\nholdout, corrupted rows INCLUDED (metric computed blind):")
        print(metrics_frame(full).round(3).to_string())
        print("\nfit seconds: "
              + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()))

    print("\n--- how much does a random split flatter itself? ---")
    optimism = pd.DataFrame(
        {
            "time_based_MAE": {k: v["MAE"] for k, v in all_clean["time_based"].items()},
            "random_MAE": {k: v["MAE"] for k, v in all_clean["random"].items()},
        }
    )
    optimism["random_understates_by_%"] = (
        (optimism["time_based_MAE"] - optimism["random_MAE"])
        / optimism["time_based_MAE"] * 100
    )
    print(optimism.round(3).to_string())

    # ------------------------------------------- final fit on all clean data
    print("\n" + "=" * 78)
    print("FINAL MODEL")
    print("=" * 78)

    # Boosting rounds are chosen against the time-based holdout, then the model
    # is refit on the full development set so the last six weeks -- the rows
    # closest in time to what we must predict -- are not thrown away.
    tuning = LightGBMRateModel()
    fit_rows = train.loc[time_split.train_index]
    fit_rows = fit_rows[~fit_rows["is_corrupted"]]
    holdout = train.loc[time_split.holdout_index]
    holdout = holdout[~holdout["is_corrupted"]]
    tuning.fit(fit_rows, fit_rows[TARGET], eval_set=(holdout, holdout[TARGET]))
    best_rounds = tuning.best_iteration_
    print(f"early stopping on the time-based holdout: {best_rounds} rounds")

    clean_all = train[~train["is_corrupted"]]
    final = LightGBMRateModel(num_boost_round=best_rounds)
    final.fit(clean_all, clean_all[TARGET])
    print(f"refit on all {len(clean_all):,} clean development rows")

    importance = pd.Series(
        final.booster_.feature_importance("gain"),
        index=final.booster_.feature_name(),
    ).sort_values(ascending=False)
    print("\ntop 15 features by gain:")
    print((importance.head(15) / importance.sum() * 100).round(2).to_string())

    with open(ARTIFACTS / "model.pkl", "wb") as handle:
        pickle.dump({"model": final, "preprocessor": data["preprocessor"],
                     "best_rounds": best_rounds}, handle)
    metrics_frame(all_clean["time_based"]).to_csv(ARTIFACTS / "metrics_time_based.csv")
    metrics_frame(all_clean["random"]).to_csv(ARTIFACTS / "metrics_random.csv")
    importance.to_csv(ARTIFACTS / "feature_importance.csv", header=["gain"])
    print(f"\nsaved -> {ARTIFACTS}/model.pkl, metrics_*.csv, feature_importance.csv")


if __name__ == "__main__":
    main()
