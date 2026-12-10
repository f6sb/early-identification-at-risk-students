"""Loading and preparing the UCI Student Performance data.

The raw CSVs use ';' as the separator. This module is the only place
that knows the column layout, so the rest of the code works with a
clean feature matrix X and a binary at-risk target y.
"""

import pandas as pd

from .config import AT_RISK_THRESHOLD, LEAKAGE_COLUMNS, TARGET_COLUMN

# Columns that are genuinely numeric/ordinal in the UCI codebook.
# Everything else is treated as categorical and one-hot encoded.
NUMERIC_FEATURES = [
    "age",
    "Medu",        # mother's education (0-4)
    "Fedu",        # father's education (0-4)
    "traveltime",  # home-to-school travel time (1-4)
    "studytime",   # weekly study time (1-4)
    "failures",    # number of past class failures
    "famrel",      # quality of family relationships (1-5)
    "freetime",    # free time after school (1-5)
    "goout",       # going out with friends (1-5)
    "Dalc",        # weekday alcohol consumption (1-5)
    "Walc",        # weekend alcohol consumption (1-5)
    "health",      # current health status (1-5)
    "absences",    # number of school absences
]

CATEGORICAL_FEATURES = [
    "school",
    "sex",
    "address",     # urban / rural
    "famsize",
    "Pstatus",     # parents living together or apart
    "Mjob",
    "Fjob",
    "reason",      # reason for choosing this school
    "guardian",
    "schoolsup",   # extra educational support
    "famsup",      # family educational support
    "paid",        # extra paid classes
    "activities",
    "nursery",
    "higher",      # wants higher education
    "internet",
    "romantic",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_raw(csv_path) -> pd.DataFrame:
    """Load one raw UCI CSV and fail loudly if it looks wrong."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run `python -m src.download_data` first "
            "(see data/README.md)."
        )
    df = pd.read_csv(csv_path, sep=";")
    expected = set(FEATURES + LEAKAGE_COLUMNS + [TARGET_COLUMN])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path.name} is missing columns: {sorted(missing)}")
    return df


def make_xy(df: pd.DataFrame):
    """Return (X, y): features without G1/G2, and the at-risk label.

    y = 1 means at-risk (final grade G3 < 10), y = 0 means not at-risk.
    G3 itself is only used to build the label, never as a feature.
    """
    X = df[FEATURES].copy()
    y = (df[TARGET_COLUMN] < AT_RISK_THRESHOLD).astype(int)
    y.name = "at_risk"
    return X, y


def load_dataset(csv_path):
    """Convenience wrapper: raw frame plus (X, y)."""
    df = load_raw(csv_path)
    X, y = make_xy(df)
    return df, X, y
