"""Step 1: exploratory data analysis for the freight rate assessment.

Run: python src/explore.py
Prints a structured report; writes nothing except stdout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from paths import DECEMBER_INPUTS, TEMPLATE, TRAIN, VALIDATION

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)


def rule(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def frame_report(df: pd.DataFrame, name: str) -> None:
    rule(f"{name}: shape={df.shape}")
    info = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_missing": df.isna().sum(),
            "pct_missing": (df.isna().mean() * 100).round(3),
            "n_unique": df.nunique(),
        }
    )
    print(info.to_string())
    print(f"\n-- head(5) --\n{df.head(5).to_string()}")
    num = df.select_dtypes(include=[np.number])
    if not num.empty:
        print(f"\n-- numeric describe --\n{num.describe().T.to_string()}")
    obj = df.select_dtypes(exclude=[np.number])
    if not obj.empty:
        print("\n-- categorical/object columns --")
        for col in obj.columns:
            vals = df[col].value_counts()
            head = ", ".join(f"{k!r}={v}" for k, v in vals.head(6).items())
            print(f"  {col}: {df[col].nunique()} unique | top: {head}")


def main() -> None:
    train = pd.read_csv(TRAIN)
    valid = pd.read_csv(VALIDATION)
    template = pd.read_csv(TEMPLATE)
    december = pd.read_csv(DECEMBER_INPUTS)

    frame_report(train, "train_test.csv (labeled development data)")
    frame_report(valid, "validation.csv (unlabeled final-eval data)")

    # ---------------------------------------------------------------- schema
    rule("1.2 Schema alignment: validation vs train (minus target)")
    target = "posted_rate"
    train_features = [c for c in train.columns if c != target]
    print(f"train columns      : {list(train.columns)}")
    print(f"validation columns : {list(valid.columns)}")
    print(f"train minus target == validation columns (order too)? "
          f"{train_features == list(valid.columns)}")
    print(f"only in train (excl. target): {sorted(set(train_features) - set(valid.columns))}")
    print(f"only in validation         : {sorted(set(valid.columns) - set(train_features))}")

    print(f"\ndecember-chart-inputs.csv columns: {list(december.columns)}")
    dec_avail = set(december.columns) - {"predicted_rate"}
    print(f"train features NOT available at December scoring time: "
          f"{sorted(set(train_features) - dec_avail - {'load_id'})}")

    print(f"\ntemplate rows={len(template)}; validation rows={len(valid)}")
    print(f"template load_id order identical to validation.csv? "
          f"{template['load_id'].equals(valid['load_id'])}")

    # -------------------------------------------------------- data quality
    rule("1.3 Data quality checks")
    for name, df in (("train", train), ("validation", valid)):
        print(f"\n--- {name} ---")
        print(f"  exact duplicate rows            : {df.duplicated().sum()}")
        print(f"  duplicate load_id               : {df['load_id'].duplicated().sum()}")
        dupe_cols = [c for c in df.columns if c not in ("load_id", target)]
        print(f"  duplicate feature rows (ex id)  : {df.duplicated(subset=dupe_cols).sum()}")
        print(f"  distance <= 0                   : {(df['distance'] <= 0).sum()}")
        print(f"  weight <= 0                     : {(df['weight'] <= 0).sum()}")
        print(f"  weight > 48000 lb (over legal)  : {(df['weight'] > 48000).sum()}")
        dates = pd.to_datetime(df['date'], errors='coerce')
        print(f"  unparseable dates               : {dates.isna().sum()}")
        print(f"  date range                      : {dates.min().date()} .. {dates.max().date()}")
        print(f"  pickup == delivery (zero lane)  : {(df['pickup'] == df['delivery']).sum()}")

    rule("1.3b Categorical consistency (equipment / city spellings)")
    for col in ("equipment", "pickup", "delivery"):
        tr_vals, va_vals = set(train[col].unique()), set(valid[col].unique())
        print(f"\n{col}:")
        print(f"  train n={len(tr_vals)}  validation n={len(va_vals)}")
        print(f"  unseen in train (validation-only): {sorted(va_vals - tr_vals)}")
        raw = sorted(tr_vals | va_vals)
        norm: dict[str, list[str]] = {}
        for v in raw:
            norm.setdefault(str(v).strip().lower(), []).append(v)
        collisions = {k: v for k, v in norm.items() if len(v) > 1}
        print(f"  case/whitespace variants of same value: {collisions or 'none'}")
        if col == "equipment":
            print(f"  values: {raw}")

    rule("1.3c Geographic consistency (are lat/lon fixed per city?)")
    for side in ("pickup", "delivery"):
        g = train.groupby(side)[[f"{side}_lat", f"{side}_lon"]].nunique()
        multi = g[(g > 1).any(axis=1)]
        print(f"{side}: cities with >1 distinct coordinate = {len(multi)}")
        if len(multi):
            print(multi.head(10).to_string())
    # do the pickup coords for a city agree with its delivery coords?
    p = train.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    d = train.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    both = p.join(d, how="inner")
    if len(both):
        dlat = (both["pickup_lat"] - both["delivery_lat"]).abs()
        dlon = (both["pickup_lon"] - both["delivery_lon"]).abs()
        print(f"\ncities appearing as both pickup & delivery: {len(both)}")
        print(f"  max |lat diff| between the two roles: {dlat.max():.4f}")
        print(f"  max |lon diff| between the two roles: {dlon.max():.4f}")
        print("  -> if large, the lat/lon columns are noisy/synthetic, not true geocodes")

    rule("1.3d Does `distance` agree with haversine(lat/lon)?")
    R = 3958.8
    lat1, lon1 = np.radians(train["pickup_lat"]), np.radians(train["pickup_lon"])
    lat2, lon2 = np.radians(train["delivery_lat"]), np.radians(train["delivery_lon"])
    hav = 2 * R * np.arcsin(np.sqrt(
        np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    ))
    ratio = train["distance"] / hav.replace(0, np.nan)
    print(f"  corr(distance, haversine) = {train['distance'].corr(hav):.4f}")
    print(f"  distance/haversine ratio: {ratio.describe().to_string()}")

    rule("1.3e Outliers in the target and key numerics")
    for col in ("posted_rate", "distance", "weight", "market_index", "quote_signal"):
        s = train[col]
        q1, q99 = s.quantile([0.01, 0.99])
        iqr = s.quantile(0.75) - s.quantile(0.25)
        lo, hi = s.quantile(0.25) - 3 * iqr, s.quantile(0.75) + 3 * iqr
        print(f"  {col:14s} min={s.min():12.3f} p1={q1:11.3f} p99={q99:11.3f} "
              f"max={s.max():12.3f} | far-outliers(3*IQR)={int(((s < lo) | (s > hi)).sum())}")

    rpm = train["posted_rate"] / train["distance"]
    print(f"\n  rate-per-mile: {rpm.describe().to_string()}")
    print(f"  rate-per-mile p0.1={rpm.quantile(0.001):.4f} p99.9={rpm.quantile(0.999):.4f}")

    # ------------------------------------------------------------- leakage
    rule("1.4 Leakage risk + correlation with target")
    feat = train.copy()
    feat["dow"] = pd.to_datetime(feat["date"]).dt.dayofweek
    feat["doy"] = pd.to_datetime(feat["date"]).dt.dayofyear
    numeric = ["distance", "weight", "market_index", "quote_signal", "pickup_lat",
               "pickup_lon", "delivery_lat", "delivery_lon", "dow", "doy"]
    corr = feat[numeric + [target]].corr(numeric_only=True)[target].drop(target)
    spear = feat[numeric + [target]].corr(method="spearman", numeric_only=True)[target].drop(target)
    print(pd.DataFrame({"pearson": corr, "spearman": spear})
          .sort_values("pearson", key=abs, ascending=False).round(4).to_string())

    print("\n-- same, against rate-per-mile (removes the distance scale effect) --")
    feat["rpm"] = rpm
    corr2 = feat[numeric + ["rpm"]].corr(numeric_only=True)["rpm"].drop("rpm")
    print(corr2.sort_values(key=abs, ascending=False).round(4).to_string())

    print("\n-- quote_signal: is it a leaked function of the target? --")
    print(f"  corr(quote_signal, rate_per_mile) = {feat['quote_signal'].corr(feat['rpm']):.4f}")
    print(f"  corr(quote_signal, market_index)  = {feat['quote_signal'].corr(feat['market_index']):.4f}")
    print("  quote_signal available in validation.csv? "
          f"{'quote_signal' in valid.columns}")
    print("  quote_signal available in december-chart-inputs.csv? "
          f"{'quote_signal' in december.columns}")

    print("\n-- equipment effect on rate-per-mile --")
    print(feat.groupby("equipment")["rpm"].agg(["count", "mean", "median", "std"]).round(4).to_string())

    print("\n-- monthly trend (are rates time-dependent?) --")
    feat["month"] = pd.to_datetime(feat["date"]).dt.to_period("M").astype(str)
    print(feat.groupby("month").agg(
        n=("posted_rate", "size"),
        mean_rate=("posted_rate", "mean"),
        mean_rpm=("rpm", "mean"),
        mean_market=("market_index", "mean"),
    ).round(4).to_string())

    print("\n-- day-of-week effect on rate-per-mile --")
    print(feat.groupby("dow")["rpm"].agg(["count", "mean"]).round(4).to_string())

    rule("1.4b Lane structure")
    feat["lane"] = feat["pickup"] + " -> " + feat["delivery"]
    valid_lane = valid["pickup"] + " -> " + valid["delivery"]
    tr_lanes, va_lanes = set(feat["lane"]), set(valid_lane)
    print(f"  distinct lanes in train      : {len(tr_lanes)}")
    print(f"  distinct lanes in validation : {len(va_lanes)}")
    print(f"  validation lanes unseen in train: {len(va_lanes - tr_lanes)}")
    print(f"  median rows per train lane   : {feat['lane'].value_counts().median():.0f}")
    print(f"  lane rate-per-mile spread: std of lane means = "
          f"{feat.groupby('lane')['rpm'].mean().std():.4f}")

    rule("1.4c The fixed December lane (Lexington -> Fort Wayne)")
    dec_lane = feat[(feat["pickup"] == "Lexington") & (feat["delivery"] == "Fort Wayne")]
    print(f"  rows in train for this exact lane: {len(dec_lane)}")
    if len(dec_lane):
        print(dec_lane[["date", "distance", "equipment", "weight", "posted_rate"]]
              .head(10).to_string())
        print(f"  distance values on this lane: {sorted(dec_lane['distance'].unique())[:10]}")
        print(f"  rate range: {dec_lane['posted_rate'].min():.2f} .. "
              f"{dec_lane['posted_rate'].max():.2f}")
    print(f"\n  December inputs use distance=360; train lane distances near 360? see above")
    print(f"  Lexington as pickup anywhere in train : "
          f"{(feat['pickup'] == 'Lexington').sum()} rows")
    print(f"  Fort Wayne as delivery anywhere in train: "
          f"{(feat['delivery'] == 'Fort Wayne').sum()} rows")

    rule("1.4d market_index / quote_signal over time (needed for December)")
    daily = feat.groupby("date")[["market_index", "quote_signal"]].mean()
    print("  first 5 days:\n" + daily.head().round(4).to_string())
    print("  last 5 days:\n" + daily.tail().round(4).to_string())
    print(f"\n  within-day std of market_index (mean across days): "
          f"{feat.groupby('date')['market_index'].std().mean():.6f}")
    print(f"  within-day std of quote_signal (mean across days): "
          f"{feat.groupby('date')['quote_signal'].std().mean():.6f}")
    print("  -> near zero means these are per-day market series, not per-load noise")

    vd = valid.copy()
    vdaily = vd.groupby("date")[["market_index", "quote_signal"]].mean()
    print(f"\n  validation.csv also carries them: days={len(vdaily)}, "
          f"range {vd['date'].min()} .. {vd['date'].max()}")
    print(vdaily.head(3).round(4).to_string())
    print(vdaily.tail(3).round(4).to_string())


if __name__ == "__main__":
    main()
