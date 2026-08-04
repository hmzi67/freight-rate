"""Canonical file locations for the freight rate pipeline.

Layout matches the paths quoted in readme.md, so the documented `score.py`
invocation works verbatim:

    project root
    |- data/                            inputs, never written to
    |   |- train_test.csv               labeled development data
    |   |- validation.csv               12,000 unlabeled final-eval loads
    |   |- validation_predictions_template.csv
    |   |- december_chart_inputs.csv    31 fixed-lane rows, one per December day
    |- validation_predictions.csv       deliverable, written by predict step
    |- december_predictions.csv         deliverable, written by predict step
    |- artifacts/                       models, metrics, EDA output
    |- scorer_results/                  written by score.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

TRAIN = DATA / "train_test.csv"
VALIDATION = DATA / "validation.csv"
TEMPLATE = DATA / "validation_predictions_template.csv"
DECEMBER_INPUTS = DATA / "december_chart_inputs.csv"

PREDICTIONS_OUT = ROOT / "validation_predictions.csv"
DECEMBER_OUT = ROOT / "december_predictions.csv"

ARTIFACTS = ROOT / "artifacts"
SCORER_RESULTS = ROOT / "scorer_results"
