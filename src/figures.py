"""Step 7: presentation-quality figures for the written report.

    python src/train.py     # produces artifacts/*.csv
    python src/figures.py

Writes high-resolution PNGs to reports/figures/. Sizing and font sizes assume
embedding in a Word/PDF document at roughly half to full page width, not
on-screen viewing.
"""
from __future__ import annotations

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy.stats import gaussian_kde

from features import TARGET, build_datasets
from paths import ARTIFACTS, DECEMBER_OUT, PREDICTIONS_OUT, ROOT, VALIDATION

FIGURES = ROOT / "reports" / "figures"
DPI = 220

# Deep teal matches the chart score.py generates, so the report reads as one
# document. Amber is reserved exclusively for "this is the thing to look at".
TEAL = "#064A56"
AMBER = "#C2620F"
SLATE = "#7C9296"
LIGHT = "#B9C9CC"
RED = "#9B2226"

MODEL_LABELS = {
    "lane_rate_baseline": "Lane-rate\nbaseline",
    "ridge": "Ridge",
    "random_forest": "Random\nforest",
    "lightgbm": "LightGBM",
}
WINNER = "lightgbm"


def apply_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 12.5,
            "axes.labelcolor": "#2F3E42",
            "axes.edgecolor": "#9DAFB3",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "grid.color": "#DCE5E7",
            "grid.linewidth": 0.8,
            "text.color": "#2F3E42",
            "figure.facecolor": "white",
        }
    )


def finish(fig: plt.Figure, axis: plt.Axes, name: str, subtitle: str | None = None) -> str:
    """Strip chartjunk, add an optional subtitle, save, return the path."""
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    if subtitle:
        # Push the title up first, then seat the subtitle in the gap; writing
        # both at a fixed offset overlaps them.
        axis.set_title(axis.get_title(), pad=34)
        axis.text(
            0, 1.015, subtitle, transform=axis.transAxes,
            fontsize=11, color="#5A6E73", va="bottom",
        )
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    return str(path.relative_to(ROOT))


def dollars(axis: plt.Axes, which: str = "y") -> None:
    fmt = FuncFormatter(lambda v, _: f"${v:,.0f}")
    (axis.yaxis if which == "y" else axis.xaxis).set_major_formatter(fmt)


# --------------------------------------------------------------------------- #
# 1. model comparison on the time-based holdout
# --------------------------------------------------------------------------- #
def figure_model_comparison(time_metrics: pd.DataFrame) -> str:
    order = ["lane_rate_baseline", "ridge", "random_forest", "lightgbm"]
    values = time_metrics.loc[order, "MAE"]
    colors = [AMBER if m == WINNER else SLATE for m in order]

    fig, axis = plt.subplots(figsize=(8.2, 5.0))
    bars = axis.bar(
        [MODEL_LABELS[m] for m in order], values, color=colors, width=0.62,
        edgecolor="white", linewidth=1.2, zorder=3,
    )
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2, value + max(values) * 0.02,
            f"${value:,.2f}", ha="center", va="bottom",
            fontsize=12, fontweight="bold",
            color=AMBER if bar.get_facecolor()[:3] == matplotlib.colors.to_rgb(AMBER) else "#3F5257",
            zorder=4,
        )
    axis.set_title("Model accuracy on the time-based holdout")
    axis.set_ylabel("Mean absolute error")
    axis.set_ylim(0, max(values) * 1.18)
    axis.xaxis.grid(False)
    dollars(axis)
    axis.legend(
        handles=[
            Line2D([], [], marker="s", linestyle="", markersize=11,
                   color=AMBER, label="Selected model"),
            Line2D([], [], marker="s", linestyle="", markersize=11,
                   color=SLATE, label="Candidate"),
        ],
        loc="upper right",
    )
    return finish(
        fig, axis, "01_model_comparison_mae.png",
        "Holdout = 2025-09-20 to 2025-10-31, corrupted labels excluded (n=6,431)",
    )


# --------------------------------------------------------------------------- #
# 2. time-based vs random split
# --------------------------------------------------------------------------- #
def figure_split_comparison(time_metrics: pd.DataFrame, random_metrics: pd.DataFrame) -> str:
    order = ["lane_rate_baseline", "ridge", "random_forest", "lightgbm"]
    time_mae = time_metrics.loc[order, "MAE"]
    random_mae = random_metrics.loc[order, "MAE"]
    positions = np.arange(len(order))
    width = 0.36

    fig, axis = plt.subplots(figsize=(9.2, 5.4))
    axis.bar(positions - width / 2, time_mae, width, label="Time-based split (honest)",
             color=TEAL, edgecolor="white", linewidth=1.2, zorder=3)
    axis.bar(positions + width / 2, random_mae, width, label="Random split (optimistic)",
             color=LIGHT, edgecolor="white", linewidth=1.2, zorder=3)

    headroom = max(time_mae) * 0.02
    for pos, high, low in zip(positions, time_mae, random_mae):
        axis.text(pos - width / 2, high + headroom, f"${high:,.0f}", ha="center",
                  va="bottom", fontsize=11, color="#3F5257", zorder=4)
        axis.text(pos + width / 2, low + headroom, f"${low:,.0f}", ha="center",
                  va="bottom", fontsize=11, color="#5A6E73", zorder=4)
        # Size of the illusion, stacked clear of the value label rather than
        # drawn across the bars.
        shift = (high - low) / high * 100
        axis.text(
            pos + width / 2, low + headroom * 4.6, f"{-shift:+.0f}%",
            ha="center", va="bottom", fontsize=12, fontweight="bold",
            color=AMBER if shift > 0 else SLATE, zorder=5,
        )

    axis.set_xticks(positions, [MODEL_LABELS[m] for m in order])
    axis.set_title("A random split understates error on every learned model")
    axis.set_ylabel("Mean absolute error")
    axis.set_ylim(0, max(time_mae) * 1.2)
    axis.xaxis.grid(False)
    dollars(axis)
    axis.legend(loc="upper right")
    return finish(
        fig, axis, "02_split_strategy_comparison.png",
        "Matched holdout size (6,532 rows). Optimism grows with model flexibility.",
    )


# --------------------------------------------------------------------------- #
# 3. feature importance
# --------------------------------------------------------------------------- #
def figure_feature_importance(importance: pd.Series, top: int = 10) -> str:
    share = (importance / importance.sum() * 100).head(top).sort_values()
    colors = [AMBER if v >= 10 else SLATE for v in share]

    fig, axis = plt.subplots(figsize=(8.6, 5.6))
    axis.barh(share.index, share.values, color=colors, height=0.68,
              edgecolor="white", linewidth=1.0, zorder=3)
    for name, value in share.items():
        axis.text(value + max(share) * 0.012, name, f"{value:.2f}%",
                  va="center", fontsize=11, color="#3F5257", zorder=4)

    axis.set_title(f"Top {top} features by gain")
    axis.set_xlabel("Share of total split gain")
    axis.set_xlim(0, max(share) * 1.16)
    axis.yaxis.grid(False)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    return finish(
        fig, axis, "03_feature_importance.png",
        "Three distance features account for 97.7% of total gain.",
    )


# --------------------------------------------------------------------------- #
# 4. rate per mile decay
# --------------------------------------------------------------------------- #
def figure_rate_per_mile(train: pd.DataFrame) -> str:
    clean = train[~train["is_corrupted"]].copy()
    clean["rate_per_mile"] = clean[TARGET] / clean["distance"]
    edges = [0, 200, 400, 700, 1000, 1500, 2000, 2500, 3500]
    labels = ["0–200", "200–400", "400–700", "700–1k",
              "1k–1.5k", "1.5k–2k", "2k–2.5k", "2.5k–3.5k"]
    clean["band"] = pd.cut(clean["distance"], edges, labels=labels)
    grouped = clean.groupby("band", observed=True)["rate_per_mile"]
    median, count = grouped.median(), grouped.size()
    p25, p75 = grouped.quantile(0.25), grouped.quantile(0.75)

    fig, axis = plt.subplots(figsize=(9.0, 5.2))
    axis.fill_between(range(len(median)), p25, p75, color=TEAL, alpha=0.13,
                      label="Interquartile range", zorder=2)
    axis.plot(range(len(median)), median, color=TEAL, linewidth=2.8,
              marker="o", markersize=8, markerfacecolor="white",
              markeredgewidth=2.4, label="Median rate per mile", zorder=3)
    for i, (value, n) in enumerate(zip(median, count)):
        axis.annotate(f"${value:.2f}", (i, value), textcoords="offset points",
                      xytext=(0, 13), ha="center", fontsize=10.5,
                      fontweight="bold", color=TEAL)
        axis.annotate(f"n={n:,}", (i, value), textcoords="offset points",
                      xytext=(0, -20), ha="center", fontsize=9.5, color=SLATE)

    axis.set_xticks(range(len(median)), labels)
    axis.set_title("Rate per mile decays monotonically with haul length")
    axis.set_xlabel("Distance band (miles)")
    axis.set_ylabel("Rate per mile")
    axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.2f}"))
    axis.set_ylim(median.min() * 0.86, median.max() * 1.10)
    axis.legend(loc="upper right")
    return finish(
        fig, axis, "04_rate_per_mile_by_distance.png",
        "Clean training rows only (n=47,323). Economies of scale motivate log(distance).",
    )


# --------------------------------------------------------------------------- #
# 5. December prediction chart
# --------------------------------------------------------------------------- #
def figure_december(december: pd.DataFrame) -> str:
    frame = december.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["weekday"] = frame["date"].dt.dayofweek
    rate = frame["predicted_rate"]

    fig, axis = plt.subplots(figsize=(11.0, 5.6))
    axis.plot(frame["date"], rate, color=TEAL, linewidth=2.6, zorder=3)
    axis.fill_between(frame["date"], rate, rate.min() - 6, color=TEAL, alpha=0.09, zorder=2)

    thursdays = frame[frame["weekday"] == 3]
    sundays = frame[frame["weekday"] == 6]
    axis.scatter(thursdays["date"], thursdays["predicted_rate"], s=95, color=AMBER,
                 zorder=5, edgecolor="white", linewidth=1.6, label="Thursday (weekly peak)")
    axis.scatter(sundays["date"], sundays["predicted_rate"], s=95, color=SLATE,
                 zorder=5, edgecolor="white", linewidth=1.6, label="Sunday (weekly trough)")

    christmas = frame[frame["date"] == "2025-12-25"].iloc[0]
    axis.annotate(
        "Dec 25 is the monthly high —\ncoincidence: it falls on a Thursday.\n"
        "The model has no holiday feature.",
        xy=(christmas["date"], christmas["predicted_rate"]),
        xytext=(-15, -78), textcoords="offset points",
        fontsize=10.5, color="#3F5257", ha="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FDF6EE",
                  edgecolor=AMBER, linewidth=1.1),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.5,
                        connectionstyle="arc3,rad=0.2"),
        zorder=6,
    )

    axis.set_title("Predicted December 2025 rate — Lexington to Fort Wayne")
    axis.set_ylabel("Predicted rate")
    axis.set_ylim(rate.min() - 6, rate.max() + 9)
    dollars(axis)
    axis.tick_params(axis="x", rotation=35)
    axis.legend(loc="lower right")
    axis.text(
        0, -0.30,
        "Fixed inputs: 360 miles | Dry Van | 32,000 lb | only the date changes. "
        f"Range \\${rate.min():,.2f}–\\${rate.max():,.2f} "
        f"({(rate.max() - rate.min()) / rate.mean() * 100:.1f}% of mean).",
        transform=axis.transAxes, fontsize=10, color="#5A6E73",
    )
    return finish(fig, axis, "05_december_prediction.png")


# --------------------------------------------------------------------------- #
# 6. predicted vs actual distribution
# --------------------------------------------------------------------------- #
def figure_distribution(train: pd.DataFrame, predictions: pd.Series) -> str:
    actual = train.loc[~train["is_corrupted"], TARGET]
    upper = float(np.percentile(np.concatenate([actual, predictions]), 99.5))
    bins = np.linspace(0, upper, 60)
    grid = np.linspace(0, upper, 400)

    fig, axis = plt.subplots(figsize=(9.4, 5.4))
    axis.hist(actual, bins=bins, density=True, color=SLATE, alpha=0.42,
              label=f"Actual — clean training rows (n={len(actual):,})", zorder=2)
    axis.hist(predictions, bins=bins, density=True, color=AMBER, alpha=0.36,
              label=f"Predicted — validation loads (n={len(predictions):,})", zorder=2)
    axis.plot(grid, gaussian_kde(actual)(grid), color="#4B6065", linewidth=2.4, zorder=4)
    axis.plot(grid, gaussian_kde(predictions)(grid), color=AMBER, linewidth=2.4, zorder=4)

    axis.set_title("Predicted rates reproduce the training distribution")
    axis.set_xlabel("Rate")
    axis.set_ylabel("Density")
    axis.set_xlim(0, upper)
    dollars(axis, "x")
    # Densities are ~1e-4, so rescale for legible ticks. Two decimals: the
    # locator picks 0.05-wide steps, which one decimal collapses to duplicates.
    axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 1000:.2f}"))
    axis.set_ylabel("Density (scaled 1,000x)")
    axis.legend(loc="upper right")
    return finish(
        fig, axis, "06_predicted_vs_actual_distribution.png",
        r"Medians differ by 0.5% (\$2,021 predicted vs \$2,032 actual); "
        "no out-of-distribution mass.",
    )


# --------------------------------------------------------------------------- #
# 7. corrupted vs clean labels
# --------------------------------------------------------------------------- #
def figure_corruption(train: pd.DataFrame) -> str:
    frame = train.copy()
    frame["rate_per_mile"] = frame[TARGET] / frame["distance"]
    clean = frame[~frame["is_corrupted"]].sample(12_000, random_state=42)
    corrupted = frame[frame["is_corrupted"]]

    fig, axis = plt.subplots(figsize=(9.6, 5.8))
    axis.scatter(clean["distance"], clean["rate_per_mile"], s=5, color=SLATE,
                 alpha=0.22, linewidths=0, rasterized=True,
                 label=f"Clean (n={(~frame['is_corrupted']).sum():,}, 12k plotted)", zorder=2)
    axis.scatter(corrupted["distance"], corrupted["rate_per_mile"], s=17, color=RED,
                 alpha=0.75, linewidths=0,
                 label=f"Corrupted label (n={len(corrupted):,})", zorder=3)

    axis.axhspan(1.58, 3.57, color=TEAL, alpha=0.07, zorder=1)
    axis.axhline(3.57, color=TEAL, linestyle="--", linewidth=1.4, zorder=4)
    axis.axhline(1.58, color=TEAL, linestyle="--", linewidth=1.4, zorder=4)
    axis.text(3350, 3.75, r"clean band: \$1.58–\$3.57 / mile", ha="right",
              fontsize=10.5, color=TEAL, fontweight="bold")

    axis.set_yscale("log")
    axis.set_yticks([0.5, 1, 2, 3, 5, 10])
    axis.get_yaxis().set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    axis.set_title("Corrupted labels sit at integer multiples of the true rate")
    axis.set_xlabel("Distance (miles)")
    axis.set_ylabel("Rate per mile (log scale)")
    axis.legend(loc="upper right", markerscale=2.4)
    return finish(
        fig, axis, "07_corrupted_vs_clean_labels.png",
        "677 rows (1.41%) scaled by 2×–6× or their reciprocals; excluded from training.",
    )


def main() -> None:
    apply_style()
    FIGURES.mkdir(parents=True, exist_ok=True)

    time_metrics = pd.read_csv(ARTIFACTS / "metrics_time_based.csv", index_col=0)
    random_metrics = pd.read_csv(ARTIFACTS / "metrics_random.csv", index_col=0)
    importance = pd.read_csv(ARTIFACTS / "feature_importance.csv", index_col=0)["gain"]
    importance = importance.sort_values(ascending=False)

    data = build_datasets()
    train = data["train"]
    december = pd.read_csv(DECEMBER_OUT)
    predictions = pd.read_csv(PREDICTIONS_OUT)["predicted_rate"]

    paths = [
        figure_model_comparison(time_metrics),
        figure_split_comparison(time_metrics, random_metrics),
        figure_feature_importance(importance),
        figure_rate_per_mile(train),
        figure_december(december),
        figure_distribution(train, predictions),
        figure_corruption(train),
    ]

    print(f"Wrote {len(paths)} figures at {DPI} dpi:\n")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
