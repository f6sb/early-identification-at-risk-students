"""Sanity checks for the target definition and leakage controls.

Run with: python -m pytest tests/   (or plain python -m tests.test_data
style execution via the __main__ block below if pytest is unavailable).
These tests use synthetic rows, so they need no downloaded data.
"""

import pandas as pd

from src.data import FEATURES, make_xy


def _synthetic_frame() -> pd.DataFrame:
    row = {feature: 1 for feature in FEATURES}
    return pd.DataFrame(
        [
            {**row, "G1": 5, "G2": 6, "G3": 9},    # below pass mark
            {**row, "G1": 15, "G2": 16, "G3": 10},  # exactly at pass mark
            {**row, "G1": 18, "G2": 19, "G3": 17},  # comfortably passing
        ]
    )


def test_at_risk_threshold():
    _, y = make_xy(_synthetic_frame())
    assert y.tolist() == [1, 0, 0]


def test_no_leakage_columns_in_features():
    X, _ = make_xy(_synthetic_frame())
    for column in ["G1", "G2", "G3"]:
        assert column not in X.columns
    assert list(X.columns) == FEATURES


if __name__ == "__main__":
    test_at_risk_threshold()
    test_no_leakage_columns_in_features()
    print("All sanity checks passed.")
