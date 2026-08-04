"""Step 4: candidate models.

All four share one interface -- `fit(features, target)` / `predict(features)`
taking the engineered frame from `features.py` -- so the harness can swap them
without special-casing.

Every model learns log(rate) and exponentiates on the way out. Freight rates
are multiplicative (a long haul and a short haul disagree by a factor, not by a
constant number of dollars) and right-skewed; modelling in log space makes the
errors roughly symmetric and stops the $25k outliers from dominating the fit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import lightgbm as lgb

from evaluation import RANDOM_SEED
from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


class RateModel:
    """Common interface for the candidates."""

    name = "base"

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "RateModel":
        raise NotImplementedError

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class LaneRateBaseline(RateModel):
    """Domain baseline: typical rate-per-mile for the lane, times distance.

    This is what a pricing desk does by hand, and it is the bar a learned model
    has to clear to be worth deploying. Falls back through progressively
    coarser groupings so the 736 unseen validation lanes still get a number.
    """

    name = "lane_rate_baseline"

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "LaneRateBaseline":
        rate_per_mile = target / features["distance"]
        lane = features["pickup"].astype(str) + "->" + features["delivery"].astype(str)
        # Median, not mean: robust to whatever label noise survived cleaning.
        self.by_lane_ = rate_per_mile.groupby(lane).median()
        self.by_lane_counts_ = lane.value_counts()
        self.by_equipment_distance_ = rate_per_mile.groupby(
            [features["equipment"].astype(str), self._distance_band(features)],
            observed=True,
        ).median()
        self.global_ = float(rate_per_mile.median())
        return self

    @staticmethod
    def _distance_band(features: pd.DataFrame) -> pd.Series:
        # Fixed edges (not quantiles) so bands mean the same thing at predict
        # time, tracking the observed rate-per-mile decay with haul length.
        edges = [0, 200, 400, 700, 1000, 1500, 2000, 2500, np.inf]
        return pd.cut(features["distance"], edges, labels=False)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        lane = features["pickup"].astype(str) + "->" + features["delivery"].astype(str)
        # Only trust a lane median backed by enough loads.
        counts = lane.map(self.by_lane_counts_).fillna(0)
        rate_per_mile = lane.map(self.by_lane_).where(counts >= 5)

        fallback_key = pd.MultiIndex.from_arrays(
            [features["equipment"].astype(str), self._distance_band(features)]
        )
        fallback = pd.Series(
            self.by_equipment_distance_.reindex(fallback_key).to_numpy(),
            index=features.index,
        )
        rate_per_mile = rate_per_mile.fillna(fallback).fillna(self.global_)
        return (rate_per_mile * features["distance"]).to_numpy()


class _SklearnRateModel(RateModel):
    """Shared plumbing: one-hot the categoricals, fit on log(rate)."""

    def __init__(self, estimator, scale_numeric: bool) -> None:
        numeric = ("num", StandardScaler() if scale_numeric else "passthrough",
                   NUMERIC_FEATURES)
        self.pipeline_ = Pipeline(
            [
                (
                    "encode",
                    ColumnTransformer(
                        [
                            numeric,
                            # handle_unknown="ignore" is what keeps the 8
                            # validation-only cities from raising; they fall
                            # back to their coordinate features.
                            ("cat", OneHotEncoder(handle_unknown="ignore",
                                                  sparse_output=False),
                             CATEGORICAL_FEATURES),
                        ]
                    ),
                ),
                ("model", estimator),
            ]
        )

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "_SklearnRateModel":
        self.pipeline_.fit(features[FEATURE_COLUMNS], np.log(target))
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.exp(self.pipeline_.predict(features[FEATURE_COLUMNS]))


class RidgeRateModel(_SklearnRateModel):
    """Regularised linear fit -- the statistical baseline.

    Ridge rather than plain OLS because the one-hot city columns are many and
    collinear with the coordinate features.
    """

    name = "ridge"

    def __init__(self) -> None:
        super().__init__(Ridge(alpha=1.0, random_state=RANDOM_SEED), scale_numeric=True)


class RandomForestRateModel(_SklearnRateModel):
    """Bagged trees -- captures interactions without tuning, but no extrapolation."""

    name = "random_forest"

    def __init__(self) -> None:
        super().__init__(
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                max_features=0.5,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            scale_numeric=False,
        )


class LightGBMRateModel(RateModel):
    """Gradient-boosted trees with native categorical handling.

    Expected to win: the target is a smooth nonlinear function of distance with
    interactions (equipment x haul length, geography x season) that a linear
    model cannot express. Native categoricals avoid one-hotting 72 cities, and
    unseen categories are routed down the default branch rather than dropped.
    """

    name = "lightgbm"

    def __init__(self, **overrides) -> None:
        self.params_ = {
            "objective": "regression",
            "metric": "l2",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 40,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "num_boost_round": 1200,
            "verbose": -1,
            "seed": RANDOM_SEED,
            **overrides,
        }

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        eval_set: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> "LightGBMRateModel":
        params = dict(self.params_)
        rounds = params.pop("num_boost_round")
        dataset = lgb.Dataset(
            features[FEATURE_COLUMNS],
            label=np.log(target),
            categorical_feature=CATEGORICAL_FEATURES,
        )
        callbacks, valid_sets = [], None
        if eval_set is not None:
            valid_x, valid_y = eval_set
            valid_sets = [
                lgb.Dataset(
                    valid_x[FEATURE_COLUMNS],
                    label=np.log(valid_y),
                    categorical_feature=CATEGORICAL_FEATURES,
                    reference=dataset,
                )
            ]
            callbacks = [lgb.early_stopping(100, verbose=False)]

        self.booster_ = lgb.train(
            params, dataset, num_boost_round=rounds,
            valid_sets=valid_sets, callbacks=callbacks,
        )
        self.best_iteration_ = self.booster_.best_iteration or rounds
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.exp(
            self.booster_.predict(
                features[FEATURE_COLUMNS], num_iteration=self.best_iteration_
            )
        )


def candidate_models() -> list[RateModel]:
    return [
        LaneRateBaseline(),
        RidgeRateModel(),
        RandomForestRateModel(),
        LightGBMRateModel(),
    ]
