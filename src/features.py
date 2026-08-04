"""Step 2: cleaning and feature engineering.

Every transform here is fitted on `train_test.csv` only and then applied
unchanged to `validation.csv` and the December chart rows, so nothing about the
evaluation data can influence the model.

Two lookups are the exception, and deliberately so: the city -> coordinate map
and the date -> market-signal map are built from the *feature* columns of both
files. Neither touches `posted_rate`, both are supplied inputs rather than
learned quantities, and the December chart rows cannot be scored without them
(see `build_daily_market`).

Run `python src/features.py` for a cleaning report.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from paths import DECEMBER_INPUTS, TRAIN, VALIDATION

TARGET = "posted_rate"
EARTH_RADIUS_MILES = 3958.8

# A load's rate-per-mile this far from its lane's typical rate-per-mile is a
# corrupted label, not a real quote: the ratios pile up on the integers 2x-6x
# and their reciprocals. The two populations are fully separated, so these
# thresholds are read off the empirical gaps rather than chosen by hand --
# the sorted ratios jump 1.2833 -> 1.9369 and 0.5033 -> 0.7838, with nothing
# in between. Cutting at the midpoint of each gap is robust to a wide margin.
CORRUPTION_HIGH = 1.61
CORRUPTION_LOW = 0.64
# Below this many observations a lane's own median is too noisy to judge
# against, so fall back to the equipment x distance-decile median.
MIN_LANE_OBSERVATIONS = 5

NUMERIC_FEATURES = [
    "log_distance",
    "distance",
    "haversine_miles",
    "circuity",
    "weight",
    "weight_missing",
    "market_index",
    "market_index_missing",
    "quote_signal",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "mid_lat",
    "mid_lon",
    "delta_lat",
    "delta_lon",
    "bearing_sin",
    "bearing_cos",
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "month",
    "day_of_year",
    "season_sin",
    "season_cos",
    "week_sin",
    "week_cos",
    "lane_frequency",
    "pickup_frequency",
    "delivery_frequency",
]
CATEGORICAL_FEATURES = ["equipment", "pickup", "delivery"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------------------------------- #
# lookups shared across all three frames
# --------------------------------------------------------------------------- #
@dataclass
class Preprocessor:
    """Fitted cleaning/encoding state. Fit on train, apply to anything."""

    city_coords: pd.DataFrame  # city -> lat/lon
    daily_market: pd.DataFrame  # date -> market_index/quote_signal
    weight_by_equipment: pd.Series  # equipment -> median weight
    global_weight: float
    lane_frequency: pd.Series
    pickup_frequency: pd.Series
    delivery_frequency: pd.Series
    categories: dict[str, pd.CategoricalDtype]


def build_city_coords(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Map every known city to its coordinate.

    EDA verified this is exact: no city has two coordinates, and a city's
    pickup coords equal its delivery coords. That lets us recover the four
    coordinate columns the December chart file omits.
    """
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            cols = {side: "city", f"{side}_lat": "lat", f"{side}_lon": "lon"}
            if all(c in frame.columns for c in cols):
                parts.append(frame[list(cols)].rename(columns=cols))
    coords = pd.concat(parts, ignore_index=True).dropna().drop_duplicates("city")
    return coords.set_index("city")


def build_daily_market(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Map each date to that day's market signals.

    `market_index` and `quote_signal` are daily market series carrying only
    small per-load noise (within-day std 0.025 against a daily range of
    0.77-1.40). Collapsing to a daily median both imputes the scattered NaNs
    and supplies the two columns the December chart file lacks -- validation.csv
    covers all 31 December days with ~200 loads each.
    """
    parts = [
        frame[["date", "market_index", "quote_signal"]]
        for frame in frames
        if "market_index" in frame.columns
    ]
    daily = pd.concat(parts, ignore_index=True)
    daily = daily.groupby("date")[["market_index", "quote_signal"]].median()
    # Interpolate across any date with no coverage at all, then hold the ends
    # flat so a lookup can never return NaN.
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(full.strftime("%Y-%m-%d")).interpolate().ffill().bfill()


def build_categories(frames: list[pd.DataFrame]) -> dict[str, pd.CategoricalDtype]:
    """One shared category ordering per categorical column, across all frames.

    Categorical codes must mean the same thing everywhere. Validation carries 8
    cities train never sees, so casting each frame independently would give the
    same city different codes in train and validation -- LightGBM would read
    those codes as different cities and predict silently wrong values.
    """
    categories = {}
    for col in CATEGORICAL_FEATURES:
        values = pd.concat([f[col] for f in frames if col in f.columns])
        categories[col] = pd.CategoricalDtype(sorted(values.dropna().unique()))
    return categories


def fit_preprocessor(
    train: pd.DataFrame, validation: pd.DataFrame, december: pd.DataFrame
) -> Preprocessor:
    lane = train["pickup"] + "->" + train["delivery"]
    clean_weight = train["weight"].abs()
    return Preprocessor(
        categories=build_categories([train, validation, december]),
        city_coords=build_city_coords([train, validation]),
        daily_market=build_daily_market([train, validation]),
        # Median by equipment: reefer/flatbed loads weigh differently, and
        # median resists the +-47,500 pile-up at the clipping bound.
        weight_by_equipment=clean_weight.groupby(train["equipment"]).median(),
        global_weight=float(clean_weight.median()),
        # Count encodings, fitted on train only. Unseen cities and lanes
        # correctly get 0, which is itself the signal "thin/no history".
        lane_frequency=lane.value_counts(),
        pickup_frequency=train["pickup"].value_counts(),
        delivery_frequency=train["delivery"].value_counts(),
    )


# --------------------------------------------------------------------------- #
# cleaning
# --------------------------------------------------------------------------- #
def clean(frame: pd.DataFrame, pre: Preprocessor) -> pd.DataFrame:
    """Repair the data-quality defects found in Step 1."""
    df = frame.copy()

    # Negative weights are a sign flip, not a real value: |weight| has an
    # identical distribution to the clean positives (mean 31,724 vs 31,415,
    # matching quartiles). Recover the magnitude rather than discard the row.
    df["weight"] = df["weight"].abs()

    # Track missingness before filling -- "we didn't know the weight" may
    # itself correlate with how a load was quoted.
    df["weight_missing"] = df["weight"].isna().astype("int8")
    df["weight"] = df["weight"].fillna(df["equipment"].map(pre.weight_by_equipment))
    df["weight"] = df["weight"].fillna(pre.global_weight)

    # Recover coordinates from the city name. A no-op for train/validation,
    # which already carry them; essential for the December chart rows.
    for side in ("pickup", "delivery"):
        mapped = df[side].map(pre.city_coords["lat"]), df[side].map(pre.city_coords["lon"])
        if f"{side}_lat" in df.columns:
            df[f"{side}_lat"] = df[f"{side}_lat"].fillna(mapped[0])
            df[f"{side}_lon"] = df[f"{side}_lon"].fillna(mapped[1])
        else:
            df[f"{side}_lat"], df[f"{side}_lon"] = mapped

    # Same idea for the market signals: fill scattered NaNs, and synthesise the
    # columns outright for the December rows.
    date_key = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    for col in ("market_index", "quote_signal"):
        daily = date_key.map(pre.daily_market[col])
        if col in df.columns:
            df[f"{col}_missing"] = df[col].isna().astype("int8")
            df[col] = df[col].fillna(daily)
        else:
            df[f"{col}_missing"] = np.int8(1)
            df[col] = daily

    return df


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    lat1, lon1, lat2, lon2 = (np.radians(x) for x in (lat1, lon1, lat2, lon2))
    inner = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(inner.clip(0, 1)))


def add_features(frame: pd.DataFrame, pre: Preprocessor) -> pd.DataFrame:
    """Engineer model inputs from the cleaned columns."""
    df = frame.copy()

    # Rate scales multiplicatively with length of haul, and rate-per-mile
    # decays smoothly with distance (2.80/mi under 200 miles -> 1.87/mi over
    # 2,500). log distance turns that curve into something close to linear.
    df["log_distance"] = np.log1p(df["distance"])

    # Straight-line distance and the ratio of routed to straight-line miles.
    # Circuity is a proxy for terrain and routing friction -- a detour-heavy
    # lane costs more per booked mile than its map distance suggests.
    df["haversine_miles"] = haversine_miles(
        df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
    )
    df["circuity"] = df["distance"] / df["haversine_miles"].replace(0, np.nan)
    df["circuity"] = df["circuity"].fillna(1.0)

    # Where the load runs, expressed continuously so the 8 cities that appear
    # only in validation still land in the right region rather than falling
    # back to a global average.
    df["mid_lat"] = (df["pickup_lat"] + df["delivery_lat"]) / 2
    df["mid_lon"] = (df["pickup_lon"] + df["delivery_lon"]) / 2
    df["delta_lat"] = df["delivery_lat"] - df["pickup_lat"]
    df["delta_lon"] = df["delivery_lon"] - df["pickup_lon"]

    # Direction of travel as a smooth pair rather than an angle with a seam at
    # due north. Freight is directional: headhaul and backhaul on the same
    # city pair price differently.
    bearing = np.arctan2(df["delta_lon"], df["delta_lat"])
    df["bearing_sin"] = np.sin(bearing)
    df["bearing_cos"] = np.cos(bearing)

    # Calendar effects. Rate-per-mile peaks midweek (2.25 Wed vs 2.19 Sun) and
    # drifts seasonally (2.10 in January to 2.33 in June).
    dates = pd.to_datetime(df["date"])
    df["day_of_week"] = dates.dt.dayofweek.astype("int16")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
    df["day_of_month"] = dates.dt.day.astype("int16")
    df["month"] = dates.dt.month.astype("int16")
    df["day_of_year"] = dates.dt.dayofyear.astype("int16")

    # Cyclical encodings so December is adjacent to January and Sunday to
    # Monday. This is what gives the December chart a continuous shape instead
    # of a step at each boundary.
    df["season_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["season_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    df["week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # How well-travelled the lane and its endpoints are in the training
    # history. Thin lanes price less predictably; 0 flags the unseen ones.
    lane = df["pickup"] + "->" + df["delivery"]
    df["lane_frequency"] = lane.map(pre.lane_frequency).fillna(0).astype("int32")
    df["pickup_frequency"] = df["pickup"].map(pre.pickup_frequency).fillna(0).astype("int32")
    df["delivery_frequency"] = (
        df["delivery"].map(pre.delivery_frequency).fillna(0).astype("int32")
    )

    # City and equipment as native categoricals for the tree model, using the
    # shared dtypes so codes are comparable across frames. Kept alongside the
    # coordinates, not instead of them, so unseen cities degrade to their
    # geography rather than to nothing.
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(pre.categories[col])

    return df


# --------------------------------------------------------------------------- #
# corrupted-label detection
# --------------------------------------------------------------------------- #
def flag_corrupted_targets(train: pd.DataFrame) -> pd.Series:
    """Flag rows whose `posted_rate` was scaled by a spurious integer factor.

    Compares each load's rate-per-mile against a robust expectation for
    comparable freight. Genuine variation stays within [0.64, 1.61]x of that
    expectation; corrupted rows sit at 2-6x or 1/2-1/6x, separated from the
    clean population by an empty band on both sides.
    """
    rate_per_mile = train[TARGET] / train["distance"]
    lane = train["pickup"] + "->" + train["delivery"]

    # Preferred baseline: what this exact lane usually pays per mile.
    lane_counts = lane.map(lane.value_counts())
    lane_median = rate_per_mile.groupby(lane).transform("median")

    # Fallback for thin lanes, where the lane median is one or two loads and
    # would happily call a corrupted row "normal": equipment x distance decile.
    decile = pd.qcut(train["distance"], 10, labels=False, duplicates="drop")
    group_median = rate_per_mile.groupby([train["equipment"], decile]).transform("median")

    baseline = lane_median.where(lane_counts >= MIN_LANE_OBSERVATIONS, group_median)
    ratio = rate_per_mile / baseline
    return (ratio > CORRUPTION_HIGH) | (ratio < CORRUPTION_LOW)


# --------------------------------------------------------------------------- #
# top-level assembly
# --------------------------------------------------------------------------- #
def load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(TRAIN),
        pd.read_csv(VALIDATION),
        pd.read_csv(DECEMBER_INPUTS),
    )


def build_datasets() -> dict[str, object]:
    """Clean and featurise all three frames with one shared, train-fitted state."""
    train_raw, validation_raw, december_raw = load_frames()
    pre = fit_preprocessor(train_raw, validation_raw, december_raw)

    train = add_features(clean(train_raw, pre), pre)
    train["is_corrupted"] = flag_corrupted_targets(train_raw).to_numpy()

    return {
        "train": train,
        "validation": add_features(clean(validation_raw, pre), pre),
        "december": add_features(clean(december_raw, pre), pre),
        "preprocessor": pre,
    }


def main() -> None:
    train_raw, validation_raw, december_raw = load_frames()
    data = build_datasets()
    train, validation, december = data["train"], data["validation"], data["december"]

    print("=" * 78)
    print("CLEANING REPORT")
    print("=" * 78)
    for name, raw, out in (
        ("train", train_raw, train),
        ("validation", validation_raw, validation),
    ):
        print(f"\n{name}: {len(raw):,} rows")
        print(f"  negative weights repaired via abs() : {(raw['weight'] < 0).sum()}")
        print(f"  weight imputed (equipment median)   : {int(out['weight_missing'].sum())}")
        print(f"  market_index imputed (daily median) : "
              f"{int(out['market_index_missing'].sum())}")
        print(f"  remaining NaNs in feature columns   : "
              f"{int(out[FEATURE_COLUMNS].isna().sum().sum())}")
        print(f"  weight range after repair           : "
              f"{out['weight'].min():,.0f} .. {out['weight'].max():,.0f}")

    corrupted = train["is_corrupted"]
    print(f"\ncorrupted training labels detected: {int(corrupted.sum())} "
          f"({corrupted.mean() * 100:.2f}%)")
    rpm = train_raw[TARGET] / train_raw["distance"]
    print(f"  rate/mile of flagged rows : min={rpm[corrupted].min():.2f} "
          f"median={rpm[corrupted].median():.2f} max={rpm[corrupted].max():.2f}")
    print(f"  rate/mile of kept rows    : min={rpm[~corrupted].min():.2f} "
          f"median={rpm[~corrupted].median():.2f} max={rpm[~corrupted].max():.2f}")
    print(f"  flagged rows by month     : "
          f"{train_raw.loc[corrupted, 'date'].str[:7].value_counts().sort_index().to_dict()}")

    print("\n" + "=" * 78)
    print("FEATURE MATRIX")
    print("=" * 78)
    print(f"{len(FEATURE_COLUMNS)} features "
          f"({len(NUMERIC_FEATURES)} numeric, {len(CATEGORICAL_FEATURES)} categorical)")
    print(f"train      {train[FEATURE_COLUMNS].shape}")
    print(f"validation {validation[FEATURE_COLUMNS].shape}")
    print(f"december   {december[FEATURE_COLUMNS].shape}")

    print("\n-- December chart rows: recovered columns --")
    cols = ["date", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
            "haversine_miles", "circuity", "market_index", "quote_signal", "day_of_week"]
    print(december[cols].head(8).round(4).to_string(index=False))
    print(f"\n  market_index across December: "
          f"{december['market_index'].min():.4f} .. {december['market_index'].max():.4f}")
    print(f"  NaNs in December feature matrix: "
          f"{int(december[FEATURE_COLUMNS].isna().sum().sum())}")

    unseen = ~validation["pickup"].astype(str).isin(train["pickup"].astype(str).unique())
    print(f"\n-- unseen-city coverage --")
    print(f"  validation rows with an unseen pickup city: {int(unseen.sum())}")
    print(f"  ...their coordinates are populated        : "
          f"{int(validation.loc[unseen, ['pickup_lat', 'pickup_lon']].notna().all(axis=1).sum())}")
    print(f"  ...their pickup_frequency (expect 0)      : "
          f"{sorted(validation.loc[unseen, 'pickup_frequency'].unique())}")


if __name__ == "__main__":
    main()
