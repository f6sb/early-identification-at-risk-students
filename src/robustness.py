"""Robustness checks that do not alter the headline experiment.

Usage:  python -m src.robustness

The headline split, selected hyperparameters, and original decision
thresholds are fixed throughout.  These analyses ask how stable the
conclusions are to CV partitioning, test-set resampling, asymmetric
error costs, near-target grade information, and MLP initialisation.
They are not a second model-selection exercise: no result here replaces
the headline model or protocol, and the held-out test set is never used
to choose a threshold, seed, or configuration.
"""

import json
import platform
import warnings
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from .config import (
    CV_FOLDS,
    FIGURES_DIR,
    LEAKAGE_COLUMNS,
    PORTUGUESE_CSV,
    RANDOM_SEED,
    RESULTS_DIR,
    TEST_SIZE,
)
from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_dataset
from .evaluate import classification_metrics
from .models import BalancedMLPClassifier, build_models, build_preprocessor
from .train import ACCENT, MODEL_COLORS, NAVY, STEEL, choose_threshold, markdown_table

MODEL_ORDER = [
    "Logistic Regression (baseline)",
    "Random Forest",
    "MLP Neural Network",
]

# Selected in the headline experiment by 5-fold CV on the training set.
SELECTED_PARAMS = {
    "Logistic Regression (baseline)": {"model__alpha": 100.0},
    "Random Forest": {
        "model__n_estimators": 500,
        "model__max_depth": 5,
        "model__min_samples_leaf": 5,
    },
    "MLP Neural Network": {
        "model__hidden_layer_sizes": (16,),
        "model__alpha": 1.0,
        "model__learning_rate_init": 0.001,
    },
}

# Original F1-maximising thresholds from training-set OOF probabilities.
ORIGINAL_THRESHOLDS = {
    "Logistic Regression (baseline)": 0.51,
    "Random Forest": 0.47,
    "MLP Neural Network": 0.43,
}

PREDICTION_COLUMNS = {
    "Logistic Regression (baseline)": "logistic_regression_baseline_proba",
    "Random Forest": "random_forest_proba",
    "MLP Neural Network": "mlp_neural_network_proba",
}

REPEATED_CV_REPEATS = 10
PAIRED_BOOTSTRAP_RESAMPLES = 10_000
MLP_SEEDS = list(range(20))
COST_RATIOS = [1, 2, 3, 5]
RECALL_TARGET = 0.80


def selected_model(name: str, include_grades: bool = False, mlp_seed: int = RANDOM_SEED):
    """Return a fresh pipeline with the headline selected configuration.

    ``include_grades`` is used only for the G1/G2 ablation.  It adds the
    two period grades as numeric inputs while leaving every other part
    of preprocessing and the selected model configuration unchanged.
    """
    if not include_grades:
        pipeline, _ = build_models(feature_set="full")[name]
        pipeline.set_params(**SELECTED_PARAMS[name])
        if name == "MLP Neural Network":
            pipeline.set_params(model__random_state=mlp_seed)
        return pipeline

    numeric_features = NUMERIC_FEATURES + LEAKAGE_COLUMNS
    if name == "Logistic Regression (baseline)":
        return Pipeline(
            [
                (
                    "prep",
                    build_preprocessor(
                        numeric_features=numeric_features,
                        categorical_features=CATEGORICAL_FEATURES,
                    ),
                ),
                (
                    "model",
                    LogisticRegression(
                        alpha=100.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
    if name == "Random Forest":
        return Pipeline(
            [
                (
                    "prep",
                    build_preprocessor(
                        scale_numeric=False,
                        numeric_features=numeric_features,
                        categorical_features=CATEGORICAL_FEATURES,
                    ),
                ),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        max_depth=5,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if name == "MLP Neural Network":
        return Pipeline(
            [
                (
                    "prep",
                    build_preprocessor(
                        numeric_features=numeric_features,
                        categorical_features=CATEGORICAL_FEATURES,
                    ),
                ),
                (
                    "model",
                    BalancedMLPClassifier(
                        hidden_layer_sizes=(16,),
                        alpha=1.0,
                        learning_rate_init=0.001,
                        random_state=mlp_seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model: {name!r}")


def threshold_metrics(y_true, proba, threshold: float) -> dict:
    """Classification metrics plus flagged count at one threshold."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    metrics = classification_metrics(y_true, pred, proba)
    metrics["threshold"] = float(threshold)
    metrics["flagged"] = int(pred.sum())
    return metrics


def distribution_summary(values) -> dict:
    """Mean/SD/median/IQR/range for a one-dimensional distribution."""
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "median": float(np.median(values)),
        "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def repeated_cv_analysis(X_train, y_train, repeats: int = REPEATED_CV_REPEATS):
    """Repeated 5-fold OOF stability with fixed selected hyperparameters.

    Each repeat uses a different stratified partition.  Within a repeat,
    the F1 threshold is selected from that repeat's OOF probabilities,
    mirroring the headline threshold rule.  Because hyperparameters are
    fixed rather than re-tuned in an inner loop, this measures split and
    fitting stability, not full nested-CV generalisation.
    """
    rows = []
    for repeat in range(repeats):
        cv = StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=RANDOM_SEED + repeat,
        )
        for name in MODEL_ORDER:
            print(f"Repeated CV {repeat + 1}/{repeats}: {name}")
            oof_proba = cross_val_predict(
                clone(selected_model(name)),
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
            )[:, 1]
            threshold = choose_threshold(y_train, oof_proba)
            metrics = threshold_metrics(y_train, oof_proba, threshold)
            rows.append(
                {
                    "repeat": repeat + 1,
                    "cv_seed": RANDOM_SEED + repeat,
                    "model": name,
                    "threshold": threshold,
                    "oof_precision_at_risk": metrics["precision_at_risk"],
                    "oof_recall_at_risk": metrics["recall_at_risk"],
                    "oof_f1_at_risk": metrics["f1_at_risk"],
                    "oof_auroc": metrics["auroc"],
                    "oof_auprc": metrics["auprc"],
                    "oof_flagged": metrics["flagged"],
                }
            )

    per_repeat = pd.DataFrame(rows)
    summary_rows = []
    for name in MODEL_ORDER:
        part = per_repeat[per_repeat["model"] == name]
        row = {"model": name, "repeats": repeats}
        for metric in ["threshold", "oof_f1_at_risk", "oof_auroc", "oof_auprc"]:
            stats = distribution_summary(part[metric])
            for stat, value in stats.items():
                row[f"{metric}_{stat}"] = value
        summary_rows.append(row)
    return per_repeat, pd.DataFrame(summary_rows)


def paired_bootstrap_differences(
    y_true,
    proba_a,
    threshold_a: float,
    proba_b,
    threshold_b: float,
    n_bootstrap: int = PAIRED_BOOTSTRAP_RESAMPLES,
    seed: int = 20261212,
) -> dict:
    """Paired bootstrap distribution of metric differences A minus B.

    The same resampled students are used for both models in every
    resample.  Thresholds are fixed at their original values.
    """
    y_true = np.asarray(y_true)
    proba_a = np.asarray(proba_a, dtype=float)
    proba_b = np.asarray(proba_b, dtype=float)
    pred_a = (proba_a >= threshold_a).astype(int)
    pred_b = (proba_b >= threshold_b).astype(int)

    def differences(idx):
        return (
            f1_score(y_true[idx], pred_a[idx], zero_division=0)
            - f1_score(y_true[idx], pred_b[idx], zero_division=0),
            roc_auc_score(y_true[idx], proba_a[idx])
            - roc_auc_score(y_true[idx], proba_b[idx]),
            average_precision_score(y_true[idx], proba_a[idx])
            - average_precision_score(y_true[idx], proba_b[idx]),
        )

    observed = differences(np.arange(len(y_true)))
    rng = np.random.default_rng(seed)
    boot = []
    while len(boot) < n_bootstrap:
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        boot.append(differences(idx))
    boot = np.asarray(boot)

    result = {"n_bootstrap": n_bootstrap}
    for j, metric in enumerate(["f1", "auroc", "auprc"]):
        result[f"observed_{metric}_difference"] = float(observed[j])
        result[f"bootstrap_mean_{metric}_difference"] = float(np.mean(boot[:, j]))
        result[f"bootstrap_median_{metric}_difference"] = float(np.median(boot[:, j]))
        result[f"{metric}_difference_ci_low"] = float(np.percentile(boot[:, j], 2.5))
        result[f"{metric}_difference_ci_high"] = float(np.percentile(boot[:, j], 97.5))
        result[f"proportion_{metric}_difference_gt_0"] = float(np.mean(boot[:, j] > 0))
    return result


def paired_bootstrap_analysis(predictions: pd.DataFrame) -> pd.DataFrame:
    y_test = predictions["y_true_at_risk"].to_numpy()
    rows = []
    for comparator in ["MLP Neural Network", "Logistic Regression (baseline)"]:
        rows.append(
            {
                "comparison": f"Random Forest - {comparator}",
                "model_a": "Random Forest",
                "model_b": comparator,
                "threshold_a": ORIGINAL_THRESHOLDS["Random Forest"],
                "threshold_b": ORIGINAL_THRESHOLDS[comparator],
                **paired_bootstrap_differences(
                    y_test,
                    predictions[PREDICTION_COLUMNS["Random Forest"]],
                    ORIGINAL_THRESHOLDS["Random Forest"],
                    predictions[PREDICTION_COLUMNS[comparator]],
                    ORIGINAL_THRESHOLDS[comparator],
                ),
            }
        )
    return pd.DataFrame(rows)


def _confusion_counts(y_true, proba, threshold):
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def choose_cost_threshold(y_true, proba, fn_cost_ratio: float) -> float:
    """Threshold minimising ratio*FN + FP on training OOF probabilities.

    Candidates are 0.01, 0.02, ..., 0.99.  Ties are resolved in favour
    of the highest threshold, i.e. the rule that flags fewer students
    for the same training cost.
    """
    candidates = np.arange(0.01, 1.00, 0.01)
    costs = []
    for threshold in candidates:
        _, fp, fn, _ = _confusion_counts(y_true, proba, threshold)
        costs.append(fn_cost_ratio * fn + fp)
    best_cost = np.min(costs)
    return float(candidates[np.where(np.isclose(costs, best_cost))[0][-1]])


def choose_recall_target_threshold(
    y_true, proba, recall_target: float = RECALL_TARGET
) -> float:
    """Highest grid threshold whose training OOF recall reaches the target.

    The highest such threshold is the least-flagging rule that still
    meets the recall target on training OOF predictions.  (The smallest
    threshold would trivially maximise recall by flagging almost
    everyone.)  Candidates are 0.01, 0.02, ..., 0.99.
    """
    candidates = np.arange(0.01, 1.00, 0.01)
    eligible = [
        threshold
        for threshold in candidates
        if recall_score(
            y_true,
            (np.asarray(proba) >= threshold).astype(int),
            zero_division=0,
        )
        >= recall_target
    ]
    if not eligible:
        raise ValueError("No candidate threshold reaches the recall target")
    return float(max(eligible))


def cost_threshold_analysis(y_train, rf_oof_proba, y_test, rf_test_proba) -> pd.DataFrame:
    """Random Forest operating points derived only from training OOF data."""
    rules = []
    for ratio in COST_RATIOS:
        rules.append(
            (
                f"cost_fn_fp_{ratio}_to_1",
                f"Minimise {ratio}*FN + FP",
                ratio,
                choose_cost_threshold(y_train, rf_oof_proba, ratio),
            )
        )
    rules.append(
        (
            "recall_target_0.80",
            "Highest threshold with OOF recall >= 0.80",
            np.nan,
            choose_recall_target_threshold(y_train, rf_oof_proba),
        )
    )

    rows = []
    for rule, description, ratio, threshold in rules:
        oof = threshold_metrics(y_train, rf_oof_proba, threshold)
        test = threshold_metrics(y_test, rf_test_proba, threshold)
        rows.append(
            {
                "model": "Random Forest",
                "rule": rule,
                "rule_description": description,
                "fn_fp_cost_ratio": ratio,
                "threshold_from_training_oof": threshold,
                "oof_precision_at_risk": oof["precision_at_risk"],
                "oof_recall_at_risk": oof["recall_at_risk"],
                "oof_f1_at_risk": oof["f1_at_risk"],
                "oof_fp": oof["fp"],
                "oof_fn": oof["fn"],
                "oof_flagged": oof["flagged"],
                "test_precision_at_risk": test["precision_at_risk"],
                "test_recall_at_risk": test["recall_at_risk"],
                "test_f1_at_risk": test["f1_at_risk"],
                "test_fp": test["fp"],
                "test_fn": test["fn"],
                "test_tp": test["tp"],
                "test_tn": test["tn"],
                "test_flagged": test["flagged"],
            }
        )
    return pd.DataFrame(rows)


def grade_ablation_analysis(df, X_train, X_test, y_train, y_test, baseline_oof):
    """Quantify G1/G2 near-target information under the same split/configs.

    The with-grades models are late-forecasting diagnostics, not
    candidate early-warning models.  Their thresholds are selected from
    training OOF probabilities exactly as in the headline protocol;
    hyperparameters remain the selected headline configurations.
    """
    X_all = df[NUMERIC_FEATURES + LEAKAGE_COLUMNS + CATEGORICAL_FEATURES].copy()
    # Use the exact headline partition by index; no new split is drawn.
    Xg_train = X_all.loc[X_train.index]
    Xg_test = X_all.loc[X_test.index]
    yg_train, yg_test = y_train, y_test

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    for name in MODEL_ORDER:
        # No-grades row: OOF recomputed under the original CV partition;
        # test metrics use the original fitted-model probabilities passed
        # through baseline_oof to avoid any drift from the headline run.
        base_oof_proba = baseline_oof[name]["oof_proba"]
        base_threshold = ORIGINAL_THRESHOLDS[name]
        base_oof = threshold_metrics(y_train, base_oof_proba, base_threshold)
        base_test = threshold_metrics(
            y_test, baseline_oof[name]["test_proba"], base_threshold
        )
        rows.append(
            {
                "model": name,
                "feature_set": "without_G1_G2_headline",
                "threshold": base_threshold,
                "oof_precision_at_risk": base_oof["precision_at_risk"],
                "oof_recall_at_risk": base_oof["recall_at_risk"],
                "oof_f1_at_risk": base_oof["f1_at_risk"],
                "oof_auroc": base_oof["auroc"],
                "oof_auprc": base_oof["auprc"],
                "test_precision_at_risk": base_test["precision_at_risk"],
                "test_recall_at_risk": base_test["recall_at_risk"],
                "test_f1_at_risk": base_test["f1_at_risk"],
                "test_auroc": base_test["auroc"],
                "test_auprc": base_test["auprc"],
                "delta_test_f1_vs_without_grades": 0.0,
                "delta_test_auroc_vs_without_grades": 0.0,
                "delta_test_auprc_vs_without_grades": 0.0,
            }
        )

        print(f"G1/G2 ablation: {name}")
        model = selected_model(name, include_grades=True)
        oof_proba = cross_val_predict(
            clone(model), Xg_train, yg_train, cv=cv, method="predict_proba"
        )[:, 1]
        threshold = choose_threshold(yg_train, oof_proba)
        oof = threshold_metrics(yg_train, oof_proba, threshold)
        model.fit(Xg_train, yg_train)
        test_proba = model.predict_proba(Xg_test)[:, 1]
        test = threshold_metrics(yg_test, test_proba, threshold)
        rows.append(
            {
                "model": name,
                "feature_set": "with_G1_G2_late_forecasting_only",
                "threshold": threshold,
                "oof_precision_at_risk": oof["precision_at_risk"],
                "oof_recall_at_risk": oof["recall_at_risk"],
                "oof_f1_at_risk": oof["f1_at_risk"],
                "oof_auroc": oof["auroc"],
                "oof_auprc": oof["auprc"],
                "test_precision_at_risk": test["precision_at_risk"],
                "test_recall_at_risk": test["recall_at_risk"],
                "test_f1_at_risk": test["f1_at_risk"],
                "test_auroc": test["auroc"],
                "test_auprc": test["auprc"],
                "delta_test_f1_vs_without_grades": test["f1_at_risk"] - base_test["f1_at_risk"],
                "delta_test_auroc_vs_without_grades": test["auroc"] - base_test["auroc"],
                "delta_test_auprc_vs_without_grades": test["auprc"] - base_test["auprc"],
            }
        )
    return pd.DataFrame(rows)


def mlp_seed_analysis(X_train, X_test, y_train, y_test, seeds=MLP_SEEDS):
    """Selected MLP configuration across initialisation seeds.

    Every seed is reported; none is selected using test performance.
    The ensemble is the simple mean of the seed probabilities, evaluated
    at the original 0.43 threshold.
    """
    rows = []
    probabilities = []
    threshold = ORIGINAL_THRESHOLDS["MLP Neural Network"]
    for seed in seeds:
        print(f"MLP seed stability: seed {seed}")
        model = selected_model("MLP Neural Network", mlp_seed=seed)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        probabilities.append(proba)
        metrics = threshold_metrics(y_test, proba, threshold)
        rows.append(
            {
                "seed": seed,
                "threshold": threshold,
                "test_precision_at_risk": metrics["precision_at_risk"],
                "test_recall_at_risk": metrics["recall_at_risk"],
                "test_f1_at_risk": metrics["f1_at_risk"],
                "test_auroc": metrics["auroc"],
                "test_auprc": metrics["auprc"],
                "test_flagged": metrics["flagged"],
            }
        )

    per_seed = pd.DataFrame(rows)
    ensemble_proba = np.mean(probabilities, axis=0)
    ensemble = threshold_metrics(y_test, ensemble_proba, threshold)

    summary_rows = []
    for metric in [
        "test_precision_at_risk",
        "test_recall_at_risk",
        "test_f1_at_risk",
        "test_auroc",
        "test_auprc",
        "test_flagged",
    ]:
        summary_rows.append(
            {"metric": metric, "n_seeds": len(seeds), **distribution_summary(per_seed[metric])}
        )
    summary = pd.DataFrame(summary_rows)
    ensemble_row = {
        "seed": "probability_ensemble",
        "threshold": threshold,
        "test_precision_at_risk": ensemble["precision_at_risk"],
        "test_recall_at_risk": ensemble["recall_at_risk"],
        "test_f1_at_risk": ensemble["f1_at_risk"],
        "test_auroc": ensemble["auroc"],
        "test_auprc": ensemble["auprc"],
        "test_flagged": ensemble["flagged"],
    }
    return per_seed, summary, ensemble_row


def plot_robustness(repeated, paired, cost, mlp_seeds, ensemble_row):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    short = {
        "Logistic Regression (baseline)": "Logistic\nRegression",
        "Random Forest": "Random\nForest",
        "MLP Neural Network": "MLP",
    }

    ax = axes[0, 0]
    for i, name in enumerate(MODEL_ORDER):
        values = repeated.loc[repeated["model"] == name, "oof_f1_at_risk"]
        box = ax.boxplot(values, positions=[i], widths=0.45, patch_artist=True)
        for patch in box["boxes"]:
            patch.set_facecolor("#DCE7F0")
            patch.set_edgecolor(MODEL_COLORS[i])
        for median in box["medians"]:
            median.set_color(MODEL_COLORS[i])
        ax.scatter(
            np.random.default_rng(i).normal(i, 0.045, len(values)),
            values,
            s=24,
            zorder=3,
            color=MODEL_COLORS[i],
            edgecolors="white",
        )
    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels([short[name] for name in MODEL_ORDER])
    ax.set_ylabel("OOF F1")
    ax.set_title("Repeated 5-fold CV stability (training set)")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 1]
    labels = ["RF - MLP", "RF - Logistic Regression"]
    y_pos = np.arange(len(paired))
    ax.errorbar(
        paired["observed_f1_difference"],
        y_pos,
        xerr=[
            paired["observed_f1_difference"] - paired["f1_difference_ci_low"],
            paired["f1_difference_ci_high"] - paired["observed_f1_difference"],
        ],
        fmt="o",
        capsize=4,
        color=NAVY,
        ecolor=STEEL,
    )
    ax.axvline(0, color="grey", linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Paired bootstrap F1 difference (95% CI)")
    ax.set_title("Held-out test F1 differences")
    ax.grid(axis="x", alpha=0.25)

    ax = axes[1, 0]
    x = np.arange(len(cost))
    ax.plot(x, cost["test_precision_at_risk"], marker="o", color=STEEL, label="Test precision")
    ax.plot(x, cost["test_recall_at_risk"], marker="s", color=NAVY, label="Test recall")
    ax.plot(x, cost["test_f1_at_risk"], marker="^", color=ACCENT, label="Test F1")
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["1:1", "2:1", "3:1", "5:1", "Recall\ntarget"],
        rotation=0,
    )
    ax.set_xlabel("Training-OOF threshold rule (FN:FP cost)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Random Forest cost-sensitive operating points")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.hist(mlp_seeds["test_f1_at_risk"], bins=8, color=STEEL, edgecolor="white")
    ax.axvline(
        ensemble_row["test_f1_at_risk"],
        color=NAVY,
        linestyle="--",
        label="Probability ensemble",
    )
    ax.set_xlabel("Test F1 at threshold 0.43")
    ax.set_ylabel("Number of seeds")
    ax.set_title("MLP initialisation-seed stability (20 seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("Robustness analyses (headline protocol unchanged)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "robustness_overview.png", dpi=200)
    plt.close(fig)


def _fmt(value, digits=3):
    return f"{float(value):.{digits}f}"


def build_summary(repeated_summary, paired, cost, ablation, mlp_summary, ensemble_row):
    rf_rep = repeated_summary.set_index("model").loc["Random Forest"]
    mlp_rep = repeated_summary.set_index("model").loc["MLP Neural Network"]
    lr_rep = repeated_summary.set_index("model").loc["Logistic Regression (baseline)"]
    paired_mlp = paired.iloc[0]
    paired_lr = paired.iloc[1]
    ablation_rf = ablation[
        (ablation["model"] == "Random Forest")
        & (ablation["feature_set"] == "with_G1_G2_late_forecasting_only")
    ].iloc[0]
    mlp_f1 = mlp_summary.set_index("metric").loc["test_f1_at_risk"]

    return f"""# Robustness summary (generated by `python -m src.robustness`)

These checks leave the headline split, selected hyperparameters,
original thresholds, model choice, and reported headline results
unchanged.  The test set is not used to choose thresholds, seeds, or
configurations.  Selected hyperparameters are fixed, so repeated CV
assesses partition/fitting stability rather than full nested-CV
generalisation; reusing the selected configuration and training OOF
probabilities also carries the mild optimism already disclosed for
threshold selection.

## 1. Repeated stratified CV stability (training set only)

Ten repeats of 5-fold stratified CV.  In each repeat, OOF probabilities
were generated for the fixed selected configuration and the F1
threshold was selected within that repeat's OOF probabilities.

{markdown_table(repeated_summary)}

Random Forest OOF F1 averaged {_fmt(rf_rep['oof_f1_at_risk_mean'])}
(SD {_fmt(rf_rep['oof_f1_at_risk_sd'])}), compared with
{_fmt(mlp_rep['oof_f1_at_risk_mean'])} (SD {_fmt(mlp_rep['oof_f1_at_risk_sd'])})
for the MLP and {_fmt(lr_rep['oof_f1_at_risk_mean'])}
(SD {_fmt(lr_rep['oof_f1_at_risk_sd'])}) for Logistic Regression.
The spread across partitions is part of the result: rankings from one
CV partition should not be treated as exact.

## 2. Paired bootstrap differences (held-out test, fixed thresholds)

{markdown_table(paired)}

For Random Forest minus MLP, the observed F1 difference was
{_fmt(paired_mlp['observed_f1_difference'])} with 95% CI
[{_fmt(paired_mlp['f1_difference_ci_low'])},
{_fmt(paired_mlp['f1_difference_ci_high'])}] and
{_fmt(paired_mlp['proportion_f1_difference_gt_0'])} of resamples above
zero.  For Random Forest minus Logistic Regression, the observed F1
difference was {_fmt(paired_lr['observed_f1_difference'])} with 95% CI
[{_fmt(paired_lr['f1_difference_ci_low'])},
{_fmt(paired_lr['f1_difference_ci_high'])}] and
{_fmt(paired_lr['proportion_f1_difference_gt_0'])} of resamples above
zero.  A confidence interval including zero is not evidence of a
statistically established superiority.

## 3. Cost-sensitive Random Forest thresholds

Thresholds were derived only from Random Forest training OOF
probabilities.  Cost rules minimise ratio*FN + FP on a 0.01 grid
(ties favour the highest threshold).  The recall-target rule is the
highest grid threshold whose OOF recall is at least 0.80, i.e. the
least-flagging rule meeting that training recall target.  Test columns
are descriptive evaluation after applying each threshold unchanged.

{markdown_table(cost)}

## 4. G1/G2 ablation (late forecasting diagnostic only)

The same split and selected configurations were rerun with G1/G2 added
as numeric features.  With-grades thresholds were selected from
training OOF probabilities.  This quantifies near-target information;
it is not a candidate early-warning model because period grades arrive
too late for the intended intervention horizon.

{markdown_table(ablation)}

For Random Forest, adding G1/G2 changed test F1 by
{_fmt(ablation_rf['delta_test_f1_vs_without_grades'])} and test AUROC by
{_fmt(ablation_rf['delta_test_auroc_vs_without_grades'])} relative to
the headline no-grades model.

## 5. MLP seed stability

The selected MLP configuration was trained on the training set with 20
initialisation seeds and evaluated at the fixed original threshold
0.43.  No seed was selected using test results.

{markdown_table(mlp_summary)}

Across seeds, test F1 averaged {_fmt(mlp_f1['mean'])}
(SD {_fmt(mlp_f1['sd'])}, median {_fmt(mlp_f1['median'])},
range {_fmt(mlp_f1['min'])}-{_fmt(mlp_f1['max'])}).  The simple
probability ensemble across all 20 seeds achieved precision
{_fmt(ensemble_row['test_precision_at_risk'])}, recall
{_fmt(ensemble_row['test_recall_at_risk'])}, F1
{_fmt(ensemble_row['test_f1_at_risk'])}, AUROC
{_fmt(ensemble_row['test_auroc'])}, and AUPRC
{_fmt(ensemble_row['test_auprc'])} at threshold 0.43, flagging
{int(ensemble_row['test_flagged'])} test students.  The ensemble is a
stability diagnostic, not a replacement headline model.
"""


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    df, X, y = load_dataset(PORTUGUESE_CSV)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    if len(X_train) != 519 or len(X_test) != 130 or int(y_test.sum()) != 20:
        raise AssertionError("Headline split does not match 519/130 with 20 at-risk test students")

    predictions = pd.read_csv(RESULTS_DIR / "predictions_test.csv")
    if len(predictions) != len(y_test) or not np.array_equal(
        predictions["y_true_at_risk"].to_numpy(), y_test.to_numpy()
    ):
        raise AssertionError("Stored test predictions do not align with the headline split")

    # Recompute original-partition OOF probabilities for cost/ablation
    # baselines.  Test probabilities come from the stored headline run.
    original_cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED
    )
    baseline = {}
    for name in MODEL_ORDER:
        print(f"Original-partition OOF probabilities: {name}")
        oof_proba = cross_val_predict(
            clone(selected_model(name)),
            X_train,
            y_train,
            cv=original_cv,
            method="predict_proba",
        )[:, 1]
        baseline[name] = {
            "oof_proba": oof_proba,
            "test_proba": predictions[PREDICTION_COLUMNS[name]].to_numpy(),
        }

    repeated, repeated_summary = repeated_cv_analysis(X_train, y_train)
    paired = paired_bootstrap_analysis(predictions)
    cost = cost_threshold_analysis(
        y_train,
        baseline["Random Forest"]["oof_proba"],
        y_test,
        baseline["Random Forest"]["test_proba"],
    )
    ablation = grade_ablation_analysis(
        df, X_train, X_test, y_train, y_test, baseline
    )
    mlp_seeds, mlp_summary, ensemble_row = mlp_seed_analysis(
        X_train, X_test, y_train, y_test
    )
    mlp_with_ensemble = pd.concat(
        [mlp_seeds, pd.DataFrame([ensemble_row])], ignore_index=True
    )

    repeated.to_csv(RESULTS_DIR / "robustness_repeated_cv.csv", index=False)
    repeated_summary.to_csv(
        RESULTS_DIR / "robustness_repeated_cv_summary.csv", index=False
    )
    paired.to_csv(RESULTS_DIR / "robustness_paired_bootstrap.csv", index=False)
    cost.to_csv(RESULTS_DIR / "robustness_cost_thresholds.csv", index=False)
    ablation.to_csv(RESULTS_DIR / "robustness_grade_ablation.csv", index=False)
    mlp_with_ensemble.to_csv(RESULTS_DIR / "robustness_mlp_seeds.csv", index=False)
    mlp_summary.to_csv(RESULTS_DIR / "robustness_mlp_seed_summary.csv", index=False)

    plot_robustness(repeated, paired, cost, mlp_seeds, ensemble_row)
    summary = build_summary(
        repeated_summary, paired, cost, ablation, mlp_summary, ensemble_row
    )
    (RESULTS_DIR / "robustness_summary.md").write_text(summary, encoding="utf-8")

    metadata = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "headline_split": {
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "test_at_risk": int(y_test.sum()),
            "seed": RANDOM_SEED,
        },
        "selected_params": {
            name: {k: str(v) for k, v in params.items()}
            for name, params in SELECTED_PARAMS.items()
        },
        "original_thresholds": ORIGINAL_THRESHOLDS,
        "repeated_cv_repeats": REPEATED_CV_REPEATS,
        "paired_bootstrap_resamples": PAIRED_BOOTSTRAP_RESAMPLES,
        "mlp_seeds": MLP_SEEDS,
        "cost_ratios_fn_to_fp": COST_RATIOS,
        "recall_target": RECALL_TARGET,
        "notes": (
            "Fixed selected hyperparameters; repeated CV is stability "
            "analysis, not nested-CV model selection. Test data were not "
            "used to choose thresholds, seeds, or configurations."
        ),
    }
    (RESULTS_DIR / "robustness_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote robustness results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
