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

# Sensitivity analysis: remove direct demographic, geographic,
# institutional, and family-background attributes. These variables are
# either not actionable by a school support team, could encode
# socioeconomic status, or could make an early-warning score act as a
# proxy for a student's background rather than their current school
# experience. In particular, `school` dominated permutation importance
# in the full-feature model, while `guardian` and `address` also showed
# non-trivial importance/fairness differences.
SENSITIVE_PROXY_FEATURES = [
    "age",       # demographic; can proxy delayed progression
    "school",    # institution attended; strongest full-model importance
    "sex",       # protected demographic attribute
    "address",   # urban/rural geography and possible SES proxy
    "famsize",   # family structure
    "Pstatus",   # parents living together/apart
    "Medu",      # mother's education (family background / SES proxy)
    "Fedu",      # father's education (family background / SES proxy)
    "Mjob",      # mother's job (family background / SES proxy)
    "Fjob",      # father's job (family background / SES proxy)
    "guardian",  # family structure / caregiving arrangement
    "reason",    # reason for choosing the school; can proxy school/SES
]

SENSITIVE_PROXY_RATIONALE = {
    "age": "demographic attribute; may proxy delayed progression",
    "school": "institution attended; dominant full-model importance",
    "sex": "protected demographic attribute",
    "address": "urban/rural geography; possible socioeconomic proxy",
    "famsize": "family structure",
    "Pstatus": "parents' cohabitation status; family structure",
    "Medu": "mother's education; family-background/socioeconomic proxy",
    "Fedu": "father's education; family-background/socioeconomic proxy",
    "Mjob": "mother's job; family-background/socioeconomic proxy",
    "Fjob": "father's job; family-background/socioeconomic proxy",
    "guardian": "guardian type; family/caregiving arrangement",
    "reason": "reason for choosing school; possible school/SES proxy",
}

# Retained variables are mainly school experience, support, behaviour,
# aspiration, and lifestyle measures. This does NOT make the sensitivity
# model proxy-free: for example `paid`, `internet`, `nursery`, `famsup`,
# `traveltime`, and `higher` can still correlate with socioeconomic
# circumstances or aspirations, while `Dalc`, `Walc`, `health`, and
# `romantic` are sensitive lifestyle variables. The analysis therefore
# tests dependence on the direct background set above; it does not prove
# fairness.
SENSITIVITY_FEATURES = [
    feature for feature in FEATURES if feature not in SENSITIVE_PROXY_FEATURES
]
SENSITIVITY_NUMERIC_FEATURES = [
    feature for feature in NUMERIC_FEATURES if feature in SENSITIVITY_FEATURES
]
SENSITIVITY_CATEGORICAL_FEATURES = [
    feature
    for feature in CATEGORICAL_FEATURES
    if feature in SENSITIVITY_FEATURES
]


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
