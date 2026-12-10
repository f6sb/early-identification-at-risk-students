"""Evaluation helpers: metrics, bootstrap intervals, fairness, errors.

All classification metrics are reported for the at-risk class
(positive label 1), because that is the class an early-warning
system exists to catch. Accuracy alone would look flattering on an
imbalanced problem (most students pass), so recall, F1, AUROC and
AUPRC carry the real comparison.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import RANDOM_SEED


def classification_metrics(y_true, y_pred, y_proba) -> dict:
    """One row of headline metrics for a fitted model."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_at_risk": precision_score(y_true, y_pred, zero_division=0),
        "recall_at_risk": recall_score(y_true, y_pred, zero_division=0),
        "f1_at_risk": f1_score(y_true, y_pred, zero_division=0),
        "auroc": roc_auc_score(y_true, y_proba),
        "auprc": average_precision_score(y_true, y_proba),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_intervals(y_true, y_pred, y_proba, n_bootstrap=2000) -> dict:
    """95% percentile bootstrap CIs for F1 and AUROC on the test set.

    The held-out test set is small (about 130 students), so point
    estimates alone would overstate certainty. Resampling the test
    rows shows how much the headline numbers could plausibly move.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)
    f1_values, auroc_values = [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue  # AUROC undefined for a single-class resample
        f1_values.append(f1_score(y_true[idx], y_pred[idx], zero_division=0))
        auroc_values.append(roc_auc_score(y_true[idx], y_proba[idx]))
    return {
        "f1_ci_low": float(np.percentile(f1_values, 2.5)),
        "f1_ci_high": float(np.percentile(f1_values, 97.5)),
        "auroc_ci_low": float(np.percentile(auroc_values, 2.5)),
        "auroc_ci_high": float(np.percentile(auroc_values, 97.5)),
    }


def fairness_slices(df_test: pd.DataFrame, y_true, y_pred) -> pd.DataFrame:
    """Per-group error rates for the selected model.

    Groups: sex, home address (urban/rural), and parental education
    (highest of Medu/Fedu, split at secondary level). Subgroup counts
    in a 130-row test set are small, so these numbers are a prompt
    for scrutiny, not proof of fairness or bias.
    """
    frame = df_test.copy()
    frame["y_true"] = np.asarray(y_true)
    frame["y_pred"] = np.asarray(y_pred)
    frame["parental_education"] = np.where(
        frame[["Medu", "Fedu"]].max(axis=1) >= 3,
        "higher (>=3)",
        "lower (<3)",
    )

    rows = []
    for column in ["sex", "address", "parental_education"]:
        for group, part in frame.groupby(column):
            tn, fp, fn, tp = confusion_matrix(
                part["y_true"], part["y_pred"], labels=[0, 1]
            ).ravel()
            rows.append(
                {
                    "slice": column,
                    "group": group,
                    "n": len(part),
                    "at_risk_prevalence": part["y_true"].mean(),
                    "predicted_at_risk_rate": part["y_pred"].mean(),
                    "recall_at_risk": tp / (tp + fn) if (tp + fn) else np.nan,
                    "false_positive_rate": fp / (fp + tn) if (fp + tn) else np.nan,
                    "precision_at_risk": tp / (tp + fp) if (tp + fp) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def error_profile(df_test: pd.DataFrame, y_true, y_pred) -> pd.DataFrame:
    """Compare TP / FP / FN / TN students on interpretable variables.

    G3 appears here only to describe the errors after the fact; it is
    never a model input. The point is to see *who* the model misses:
    e.g. are false negatives students with few absences who look fine
    on paper?
    """
    frame = df_test.copy()
    frame["outcome"] = np.select(
        [
            (y_true == 1) & (y_pred == 1),
            (y_true == 0) & (y_pred == 1),
            (y_true == 1) & (y_pred == 0),
        ],
        ["true_positive", "false_positive", "false_negative"],
        default="true_negative",
    )
    columns = ["absences", "failures", "studytime", "age", "G3"]
    profile = frame.groupby("outcome")[columns].mean().round(2)
    profile.insert(0, "n", frame.groupby("outcome").size())
    order = ["true_positive", "false_negative", "false_positive", "true_negative"]
    return profile.reindex([o for o in order if o in profile.index])
