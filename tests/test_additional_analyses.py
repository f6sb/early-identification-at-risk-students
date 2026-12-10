"""Sanity checks for sensitivity features and calibration helpers.

Run with: python -m tests.test_additional_analyses
"""

import numpy as np

from src.data import (
    FEATURES,
    SENSITIVE_PROXY_FEATURES,
    SENSITIVITY_CATEGORICAL_FEATURES,
    SENSITIVITY_FEATURES,
    SENSITIVITY_NUMERIC_FEATURES,
)
from src.evaluate import calibration_bins, calibration_metrics


def test_sensitivity_feature_set_excludes_direct_background_attributes():
    required_exclusions = {
        "school",
        "sex",
        "address",
        "guardian",
        "Medu",
        "Fedu",
        "Mjob",
        "Fjob",
    }
    assert required_exclusions.issubset(set(SENSITIVE_PROXY_FEATURES))
    assert set(SENSITIVE_PROXY_FEATURES).isdisjoint(SENSITIVITY_FEATURES)
    assert set(SENSITIVE_PROXY_FEATURES) | set(SENSITIVITY_FEATURES) == set(FEATURES)
    assert set(SENSITIVITY_NUMERIC_FEATURES) | set(
        SENSITIVITY_CATEGORICAL_FEATURES
    ) == set(SENSITIVITY_FEATURES)
    for column in ["G1", "G2", "G3"]:
        assert column not in SENSITIVITY_FEATURES


def test_calibration_bins_cover_every_prediction_once():
    y_true = np.array([0, 0, 1, 0, 1, 1])
    y_proba = np.array([0.0, 0.19, 0.2, 0.55, 0.8, 1.0])
    bins = calibration_bins(y_true, y_proba, n_bins=5)
    assert bins["n"].sum() == len(y_true)
    assert bins.loc[bins["bin"] == 1, "n"].iloc[0] == 2
    assert bins.loc[bins["bin"] == 5, "n"].iloc[0] == 2  # includes p=1.0


def test_calibration_metrics_for_perfect_probabilities():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.0, 0.0, 1.0, 1.0])
    metrics = calibration_metrics(y_true, y_proba, n_bins=5)
    assert metrics["brier_score"] == 0.0
    assert metrics["expected_calibration_error"] == 0.0
    assert metrics["mean_predicted_probability"] == 0.5
    assert metrics["observed_prevalence"] == 0.5


def test_calibration_metrics_detect_systematic_overestimation():
    # Every student is assigned 40% risk, but only 10% are at-risk:
    # ECE should be |0.40 - 0.10| = 0.30 with this single occupied bin.
    y_true = np.array([1] + [0] * 9)
    y_proba = np.full(10, 0.4)
    metrics = calibration_metrics(y_true, y_proba, n_bins=5)
    assert abs(metrics["expected_calibration_error"] - 0.3) < 1e-12
    assert metrics["mean_predicted_probability"] > metrics["observed_prevalence"]


if __name__ == "__main__":
    test_sensitivity_feature_set_excludes_direct_background_attributes()
    test_calibration_bins_cover_every_prediction_once()
    test_calibration_metrics_for_perfect_probabilities()
    test_calibration_metrics_detect_systematic_overestimation()
    print("All additional-analysis sanity checks passed.")
