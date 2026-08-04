"""Step 3: splitting strategy and regression metrics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# The final eval set (validation.csv) begins the day after training data ends,
# so the model is always asked to price the future. A holdout that mirrors that
# gap is the only one that measures the right thing.
HOLDOUT_DAYS = 42
RANDOM_SEED = 42


@dataclass
class Split:
    name: str
    train_index: pd.Index
    holdout_index: pd.Index
    description: str


def time_based_split(frame: pd.DataFrame, holdout_days: int = HOLDOUT_DAYS) -> Split:
    """Hold out the most recent `holdout_days` of the development data.

    Primary strategy. Rates drift with the market (monthly mean rate-per-mile
    moves 2.10 -> 2.33 over the year), so a model evaluated on randomly
    interleaved rows gets to see the market conditions it is being tested on.
    A trailing block reproduces the real task: extrapolate forward from a hard
    date boundary.
    """
    dates = pd.to_datetime(frame["date"])
    cutoff = dates.max() - pd.Timedelta(days=holdout_days - 1)
    is_holdout = dates >= cutoff
    return Split(
        name="time_based",
        train_index=frame.index[~is_holdout],
        holdout_index=frame.index[is_holdout],
        description=f"holdout = {cutoff.date()} .. {dates.max().date()} ({holdout_days}d)",
    )


def random_split(frame: pd.DataFrame, holdout_size: int, seed: int = RANDOM_SEED) -> Split:
    """Randomly interleaved holdout of matched size -- the control.

    Not used for model selection. Its only job is to quantify how much a random
    split flatters itself relative to the time-based one; the gap between the
    two is the size of the leak a naive split would have hidden.
    """
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(frame.index.to_numpy())
    holdout = pd.Index(shuffled[:holdout_size])
    return Split(
        name="random",
        train_index=frame.index.difference(holdout),
        holdout_index=holdout,
        description=f"holdout = {holdout_size:,} rows drawn uniformly (seed={seed})",
    )


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """MAE and RMSE in dollars, MAPE/median-APE as scale-free percentages.

    Rates span $57 to $25,533, so an absolute error alone hides whether the
    model is failing on short hauls or long ones -- hence the percentage pair.
    Median APE is reported because mean MAPE is dominated by a handful of
    cheap loads where a small dollar miss is a large ratio.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    ape = np.abs(error) / actual
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAPE_%": float(np.mean(ape) * 100),
        "MedAPE_%": float(np.median(ape) * 100),
        "R2": float(1 - np.sum(error**2) / np.sum((actual - actual.mean()) ** 2)),
        "n": int(len(actual)),
    }


def metrics_frame(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(results).T[["MAE", "RMSE", "MAPE_%", "MedAPE_%", "R2", "n"]]
