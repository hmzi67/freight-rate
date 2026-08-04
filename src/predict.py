"""Step 5: write the two deliverable files.

    python src/train.py     # must run first, produces artifacts/model.pkl
    python src/predict.py

Both outputs are checked here against the same rules `score.py` enforces, so a
failure surfaces with a readable message instead of a scorer SystemExit.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from features import add_features, clean
from paths import (
    ARTIFACTS,
    DECEMBER_INPUTS,
    DECEMBER_OUT,
    PREDICTIONS_OUT,
    TEMPLATE,
    VALIDATION,
)

EXPECTED_ROWS = 12_000
DECEMBER_COLUMNS = [
    "pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate",
]


def load_model():
    path = ARTIFACTS / "model.pkl"
    if not path.is_file():
        raise SystemExit(f"model not found at {path} -- run `python src/train.py` first")
    with open(path, "rb") as handle:
        bundle = pickle.load(handle)
    return bundle["model"], bundle["preprocessor"]


def predict_validation(model, preprocessor) -> pd.DataFrame:
    """Predict every load, then align to the template's own row order.

    The template's load_id order happens to match validation.csv, but joining
    on load_id rather than trusting position means a reordered template can
    never silently misattribute a prediction to the wrong load.
    """
    validation = pd.read_csv(VALIDATION)
    features = add_features(clean(validation, preprocessor), preprocessor)

    predicted = pd.Series(model.predict(features), index=validation["load_id"])
    template = pd.read_csv(TEMPLATE)
    output = pd.DataFrame(
        {
            "load_id": template["load_id"],
            "predicted_rate": template["load_id"].map(predicted).round(2),
        }
    )
    return output


def predict_december(model, preprocessor) -> pd.DataFrame:
    """Fill `predicted_rate` on the 31 fixed-lane rows, leaving the inputs as-is."""
    december = pd.read_csv(DECEMBER_INPUTS)
    features = add_features(clean(december, preprocessor), preprocessor)

    output = december.copy()
    output["predicted_rate"] = np.round(model.predict(features), 2)
    return output[DECEMBER_COLUMNS]


def check_predictions(frame: pd.DataFrame) -> None:
    """Mirror the checks in score.py::validate_predictions."""
    assert list(frame.columns) == ["load_id", "predicted_rate"], frame.columns
    assert len(frame) == EXPECTED_ROWS, f"{len(frame)} rows, expected {EXPECTED_ROWS}"
    assert not frame["load_id"].duplicated().any(), "duplicate load_id"
    assert not frame["predicted_rate"].isna().any(), "missing predictions"
    assert np.isfinite(frame["predicted_rate"]).all(), "non-finite predictions"
    assert (frame["predicted_rate"] > 0).all(), "non-positive predictions"
    expected = {f"TE-{i:06d}" for i in range(1, EXPECTED_ROWS + 1)}
    assert set(frame["load_id"]) == expected, "load_id set does not match the eval set"


def check_december(frame: pd.DataFrame) -> None:
    """Mirror the checks in score.py::validate_december."""
    assert list(frame.columns) == DECEMBER_COLUMNS, frame.columns
    assert len(frame) == 31, f"{len(frame)} rows, expected 31"
    dates = pd.to_datetime(frame["date"])
    assert not dates.duplicated().any(), "duplicate dates"
    assert set(dates) == set(pd.date_range("2025-12-01", "2025-12-31", freq="D"))
    assert frame["pickup"].eq("Lexington").all()
    assert frame["delivery"].eq("Fort Wayne").all()
    assert np.isclose(frame["distance"], 360.0).all()
    assert frame["equipment"].eq("Dry Van").all()
    assert np.isclose(frame["weight"], 32_000.0).all()
    assert (frame["predicted_rate"] > 0).all(), "non-positive predictions"


def main() -> None:
    model, preprocessor = load_model()

    predictions = predict_validation(model, preprocessor)
    check_predictions(predictions)
    predictions.to_csv(PREDICTIONS_OUT, index=False)

    december = predict_december(model, preprocessor)
    check_december(december)
    december.to_csv(DECEMBER_OUT, index=False)

    rate = predictions["predicted_rate"]
    print(f"wrote {PREDICTIONS_OUT.name}: {len(predictions):,} rows")
    print(f"  predicted_rate  min={rate.min():,.2f}  median={rate.median():,.2f}  "
          f"max={rate.max():,.2f}  mean={rate.mean():,.2f}")
    print(f"  load_id order matches the template: "
          f"{predictions['load_id'].equals(pd.read_csv(TEMPLATE)['load_id'])}")

    dec_rate = december["predicted_rate"]
    print(f"\nwrote {DECEMBER_OUT.name}: {len(december)} rows")
    print(f"  predicted_rate  min={dec_rate.min():,.2f}  max={dec_rate.max():,.2f}  "
          f"range={dec_rate.max() - dec_rate.min():,.2f}")
    print("\nboth files pass the score.py validation rules.")


if __name__ == "__main__":
    main()
