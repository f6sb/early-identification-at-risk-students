"""Sanity checks for robustness-analysis logic.

Run with: python -m tests.test_robustness
These tests use small synthetic arrays and the fixed selected
configurations; they do not rerun the full robustness suite.
"""

import numpy as np

from src.robustness import (
    ORIGINAL_THRESHOLDS,
    SELECTED_PARAMS,
    choose_cost_threshold,
    choose_recall_target_threshold,
    distribution_summary,
    paired_bootstrap_differences,
    selected_model,
)


def test_selected_configurations_are_the_headline_ones():
    assert SELECTED_PARAMS["Random Forest"] == {
        "model__n_estimators": 500,
        "model__max_depth": 5,
        "model__min_samples_leaf": 5,
    }
    assert SELECTED_PARAMS["MLP Neural Network"]["model__hidden_layer_sizes"] == (16,)
    assert ORIGINAL_THRESHOLDS == {
        "Logistic Regression (baseline)": 0.51,
        "Random Forest": 0.47,
        "MLP Neural Network": 0.43,
    }
    rf = selected_model("Random Forest")
    assert rf.named_steps["model"].max_depth == 5
    rf_grades = selected_model("Random Forest", include_grades=True)
    numeric = rf_grades.named_steps["prep"].transformers[0][2]
    assert numeric[-2:] == ["G1", "G2"]


def test_cost_threshold_penalises_false_negatives_more_as_ratio_rises():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    proba = np.array([0.90, 0.40, 0.20, 0.60, 0.30, 0.10])
    equal_cost = choose_cost_threshold(y_true, proba, 1)
    fn_averse = choose_cost_threshold(y_true, proba, 5)
    assert fn_averse <= equal_cost


def test_recall_target_threshold_is_highest_meeting_target():
    y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0])
    proba = np.array([0.95, 0.85, 0.75, 0.65, 0.10, 0.60, 0.20, 0.05])
    # Recall >= 0.80 requires catching at least 4 of 5 positives; the
    # highest 0.01-grid threshold doing so is 0.65.
    assert choose_recall_target_threshold(y_true, proba, 0.80) == 0.65


def test_paired_bootstrap_uses_fixed_thresholds_and_reports_difference():
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    proba_a = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.3, 0.6, 0.4])
    proba_b = np.array([0.4, 0.8, 0.6, 0.1, 0.3, 0.3, 0.6, 0.4])
    result = paired_bootstrap_differences(
        y_true, proba_a, 0.5, proba_b, 0.5, n_bootstrap=200, seed=7
    )
    assert result["observed_f1_difference"] > 0
    assert result["f1_difference_ci_low"] <= result["f1_difference_ci_high"]
    assert 0 <= result["proportion_f1_difference_gt_0"] <= 1


def test_distribution_summary():
    stats = distribution_summary([1, 2, 3, 4])
    assert stats["mean"] == 2.5
    assert stats["median"] == 2.5
    assert stats["min"] == 1
    assert stats["max"] == 4


if __name__ == "__main__":
    test_selected_configurations_are_the_headline_ones()
    test_cost_threshold_penalises_false_negatives_more_as_ratio_rises()
    test_recall_target_threshold_is_highest_meeting_target()
    test_paired_bootstrap_uses_fixed_thresholds_and_reports_difference()
    test_distribution_summary()
    print("All robustness sanity checks passed.")
