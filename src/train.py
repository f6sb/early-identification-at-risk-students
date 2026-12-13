"""End-to-end experiment: tune, evaluate, and write all results.

Usage:  python -m src.train

Protocol (designed to avoid leakage and test-set peeking):
1. Stratified 80/20 train/test split of the Portuguese subset.
2. Hyperparameters tuned by 5-fold cross-validation on the training
   set only, optimising F1 for the at-risk class.
3. The decision threshold is also chosen on training data only: the
   tuned model produces out-of-fold probabilities for the training
   set, and the threshold maximising F1 on those is compared against
   the default 0.5. The test set never influences the threshold.
4. Each tuned model is evaluated on the held-out test set at both
   thresholds, with bootstrap confidence intervals (tuned threshold)
   because the test set is small.
5. The same fitted models are applied to the full Mathematics subset
   as an external / domain-shift validation check (different subject,
   never used for tuning, threshold choice, or model selection).
6. The "selected" model for error/fairness analysis is chosen by
   cross-validation F1, not by test performance.
7. Sensitivity analysis: all three models are rerun under the identical
   split/CV/threshold protocol after removing direct demographic,
   geographic, institutional, and family-background attributes
   (src/data.py). This tests dependence on those attributes; retained
   variables can still act as proxies, so it does not prove fairness.
8. Calibration analysis: Brier score, expected calibration error, and
   reliability bins for the full-feature models on the held-out test
   set. An exploratory Platt (sigmoid) recalibrator is fitted only on
   out-of-fold training probabilities and then applied to the test set;
   it is never fitted or selected using test labels, and it does not
   change the reported classification thresholds.

Outputs land in results/ as CSV tables, PNG figures, summary.md and
run_metadata.json. Every number in the report should come from these
files, never from memory.
"""

import hashlib
import json
import platform
import warnings
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")  # headless: save figures to files, no display needed
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Figure palette: navy academic theme matching the report/slides.
# Series are always labelled and use distinct markers/hatching as well
# as colour, so figures remain readable in greyscale.
NAVY = "#1B3A5C"
STEEL = "#4A7CA5"
ACCENT = "#C17C3E"
MODEL_COLORS = [STEEL, NAVY, ACCENT]
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=MODEL_COLORS)
plt.rcParams["axes.edgecolor"] = "#5A6B7A"
plt.rcParams["axes.labelcolor"] = "#24313D"
plt.rcParams["text.color"] = "#24313D"
plt.rcParams["xtick.color"] = "#40505E"
plt.rcParams["ytick.color"] = "#40505E"
NAVY_CMAP = LinearSegmentedColormap.from_list(
    "navy", ["#EEF3F8", "#7FA3C0", NAVY]
)
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from .config import (
    CV_FOLDS,
    FIGURES_DIR,
    MATH_CSV,
    PORTUGUESE_CSV,
    RANDOM_SEED,
    RESULTS_DIR,
    TEST_SIZE,
)
from .data import (
    SENSITIVE_PROXY_FEATURES,
    SENSITIVE_PROXY_RATIONALE,
    SENSITIVITY_FEATURES,
    load_dataset,
)
from .evaluate import (
    bootstrap_intervals,
    calibration_bins,
    calibration_metrics,
    classification_metrics,
    error_profile,
    fairness_slices,
)
from .models import build_models


def sha256_of(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_threshold(y_true, proba) -> float:
    """Threshold maximising at-risk F1 on out-of-fold training predictions.

    Called only with cross-validated probabilities from the training
    set, so the test set plays no part in threshold selection.
    """
    candidates = np.arange(0.05, 0.96, 0.01)
    scores = [
        f1_score(y_true, (proba >= t).astype(int), zero_division=0)
        for t in candidates
    ]
    return float(candidates[int(np.argmax(scores))])


def _logit(proba) -> np.ndarray:
    """Log-odds of clipped probabilities, for Platt recalibration."""
    clipped = np.clip(np.asarray(proba, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_platt_recalibrator(y_train, oof_proba) -> LogisticRegression:
    """Fit exploratory Platt (sigmoid) recalibration on training OOF data.

    The mapping is learned only from out-of-fold probabilities on the
    training set. Test labels are never used to fit or choose it. No
    class weighting is applied here: the point is to map the
    balanced-weight models' scores back towards the observed training
    prevalence. alpha=1.0 is the scikit-learn >=1.10 spelling of C=1.
    """
    recalibrator = LogisticRegression(
        alpha=1.0, max_iter=1000, random_state=RANDOM_SEED
    )
    recalibrator.fit(_logit(oof_proba), y_train)
    return recalibrator


def apply_platt_recalibrator(recalibrator, proba) -> np.ndarray:
    return recalibrator.predict_proba(_logit(proba))[:, 1]


def markdown_table(frame: pd.DataFrame) -> str:
    """Minimal Markdown table writer (avoids a tabulate dependency)."""
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    lines = [header, divider]
    for _, row in frame.iterrows():
        cells = [
            f"{v:.3f}" if isinstance(v, float) else str(v) for v in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_curves(results: dict, y_test) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for (name, res), color, style in zip(
        results.items(), MODEL_COLORS, ["--", "-", "-."]
    ):
        RocCurveDisplay.from_predictions(
            y_test, res["proba_test"], name=name, ax=axes[0],
            curve_kwargs={"color": color, "linestyle": style, "linewidth": 2},
        )
        PrecisionRecallDisplay.from_predictions(
            y_test, res["proba_test"], name=name, ax=axes[1],
            curve_kwargs={"color": color, "linestyle": style, "linewidth": 2},
        )
    axes[0].set_title("ROC curves (test set)")
    axes[1].set_title("Precision-recall curves (test set)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_pr_curves.png", dpi=200)
    plt.close(fig)


def plot_confusion_matrices(results: dict, y_test) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4))
    for ax, (name, res) in zip(axes, results.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            res["pred_test"],
            display_labels=["not at-risk", "at-risk"],
            ax=ax,
            colorbar=False,
            cmap=NAVY_CMAP,
        )
        ax.set_title(f"{name}\n(threshold {res['threshold']:.2f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=200)
    plt.close(fig)


def plot_model_comparison(metrics: pd.DataFrame) -> None:
    columns = ["precision_at_risk", "recall_at_risk", "f1_at_risk"]
    labels = ["Precision", "Recall", "F1"]
    x = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (column, label) in enumerate(zip(columns, labels)):
        ax.bar(x + (i - 1) * width, metrics[column], width, label=label,
               color=MODEL_COLORS[i], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics["model"], rotation=12, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (at-risk class, test set)")
    ax.set_title("Model comparison on the held-out test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=200)
    plt.close(fig)


def plot_permutation_importance(importance: pd.DataFrame, model_name: str) -> None:
    top = importance.head(12).iloc[::-1]  # largest on top after plotting
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"],
        capsize=3,
        color=NAVY,
        ecolor=STEEL,
    )
    ax.set_xlabel("Drop in test F1 when the feature is shuffled")
    ax.set_title(f"Permutation importance — {model_name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=200)
    plt.close(fig)


def plot_calibration(calibration_bin_frame: pd.DataFrame) -> None:
    """Reliability diagram: observed rate vs mean predicted probability."""
    models = [
        model
        for model in calibration_bin_frame["model"].unique()
        if model != "Prevalence-only reference"
    ]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.2), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
        for variant, marker, linestyle, color in [
            ("raw", "o", "-", NAVY),
            ("platt_recalibrated_oof", "s", "--", ACCENT),
        ]:
            part = calibration_bin_frame[
                (calibration_bin_frame["model"] == model)
                & (calibration_bin_frame["variant"] == variant)
                & (calibration_bin_frame["n"] > 0)
            ]
            ax.plot(
                part["mean_predicted_probability"],
                part["observed_at_risk_rate"],
                marker=marker,
                linestyle=linestyle,
                color=color,
                label=variant,
            )
            for _, row in part.iterrows():
                ax.annotate(
                    f"n={int(row['n'])}",
                    (row["mean_predicted_probability"], row["observed_at_risk_rate"]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=7,
                )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_title(model, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Observed at-risk rate")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Calibration on held-out test set (5 equal-width bins)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_reliability.png", dpi=200)
    plt.close(fig)


def plot_sensitivity_comparison(comparison: pd.DataFrame) -> None:
    """Full-feature vs sensitivity-feature CV/test performance."""
    metrics = [
        ("cv_f1_mean", "CV F1 (training)"),
        ("test_f1_at_risk", "Test F1 (CV-tuned threshold)"),
        ("test_auroc", "Test AUROC"),
    ]
    models = list(dict.fromkeys(comparison["model"]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 4.2), sharey=True)
    x = np.arange(len(models))
    width = 0.36
    for ax, (column, title) in zip(axes, metrics):
        for offset, feature_set, color, hatch in [
            (-width / 2, "full", NAVY, None),
            (width / 2, "sensitivity", STEEL, "//"),
        ]:
            part = comparison[comparison["feature_set"] == feature_set].set_index("model")
            ax.bar(x + offset, [part.loc[model, column] for model in models], width,
                   label=feature_set, color=color, hatch=hatch, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=14, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Score")
    axes[-1].legend()
    fig.suptitle("Sensitivity analysis: removing sensitive/proxy attributes")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sensitivity_comparison.png", dpi=200)
    plt.close(fig)


def build_sensitivity_comparison(
    full_cv: pd.DataFrame,
    full_test: pd.DataFrame,
    sensitivity_cv: pd.DataFrame,
    sensitivity_test: pd.DataFrame,
) -> pd.DataFrame:
    """Long comparison table with sensitivity-minus-full deltas."""
    rows = []
    for feature_set, cv_frame, test_frame in [
        ("full", full_cv, full_test),
        ("sensitivity", sensitivity_cv, sensitivity_test),
    ]:
        tuned_test = test_frame[test_frame["threshold_type"] == "cv_tuned"]
        merged = cv_frame.merge(tuned_test, on="model", suffixes=("", "_test"))
        for _, row in merged.iterrows():
            rows.append(
                {
                    "model": row["model"],
                    "feature_set": feature_set,
                    "best_params": row["best_params"],
                    "cv_f1_mean": row["cv_f1_mean"],
                    "cv_f1_std": row["cv_f1_std"],
                    "cv_auroc_mean": row["cv_auroc_mean"],
                    "cv_auroc_std": row["cv_auroc_std"],
                    "tuned_threshold": row["tuned_threshold"],
                    "test_accuracy": row["accuracy"],
                    "test_precision_at_risk": row["precision_at_risk"],
                    "test_recall_at_risk": row["recall_at_risk"],
                    "test_f1_at_risk": row["f1_at_risk"],
                    "test_auroc": row["auroc"],
                    "test_auprc": row["auprc"],
                }
            )
    comparison = pd.DataFrame(rows)
    delta_columns = [
        "cv_f1_mean",
        "cv_auroc_mean",
        "test_accuracy",
        "test_precision_at_risk",
        "test_recall_at_risk",
        "test_f1_at_risk",
        "test_auroc",
        "test_auprc",
    ]
    full = comparison[comparison["feature_set"] == "full"].set_index("model")
    for column in delta_columns:
        comparison[f"delta_vs_full_{column}"] = [
            0.0
            if row["feature_set"] == "full"
            else row[column] - full.loc[row["model"], column]
            for _, row in comparison.iterrows()
        ]
    return comparison


def build_calibration_outputs(results: dict, y_train, y_test):
    """Raw and training-OOF Platt-recalibrated calibration tables."""
    metric_rows, bin_rows = [], []
    recalibrated = {}

    # A constant training-prevalence reference: what Brier/ECE look like
    # if every test student is assigned the training at-risk rate. This
    # uses no test labels to set the constant.
    reference_proba = np.full(len(y_test), float(np.mean(y_train)))
    variants = [("Prevalence-only reference", "constant_training_prevalence", reference_proba)]
    for name, res in results.items():
        recalibrator = fit_platt_recalibrator(y_train, res["oof_proba"])
        recalibrated_proba = apply_platt_recalibrator(recalibrator, res["proba_test"])
        recalibrated[name] = recalibrated_proba
        variants.extend(
            [
                (name, "raw", res["proba_test"]),
                (name, "platt_recalibrated_oof", recalibrated_proba),
            ]
        )

    for model, variant, proba in variants:
        metric_rows.append(
            {
                "model": model,
                "variant": variant,
                **calibration_metrics(y_test, proba, n_bins=5),
                "auroc": (
                    float(roc_auc_score(y_test, proba))
                    if len(np.unique(proba)) > 1
                    else np.nan
                ),
            }
        )
        bins = calibration_bins(y_test, proba, n_bins=5)
        bins.insert(0, "variant", variant)
        bins.insert(0, "model", model)
        bin_rows.append(bins)
    return pd.DataFrame(metric_rows), pd.concat(bin_rows, ignore_index=True), recalibrated


def run_model_suite(
    feature_set: str,
    X_train,
    X_test,
    y_train,
    y_test,
    cv,
    X_external=None,
    y_external=None,
) -> dict:
    """Tune/evaluate all models under the approved protocol.

    The identical function is used for full and sensitivity feature
    sets so the comparison cannot drift through duplicated code:
    same split (supplied by caller), same 5-fold CV, same grids,
    same OOF threshold selection, same test metrics.
    """
    results = {}
    cv_rows, test_rows, external_rows, bootstrap_rows = [], [], [], []
    predictions = pd.DataFrame({"y_true_at_risk": y_test.values})

    for name, (pipeline, grid) in build_models(feature_set=feature_set).items():
        print(f"\n[{feature_set}] Tuning {name} ...")
        search = GridSearchCV(
            pipeline,
            grid,
            scoring={"f1": "f1", "auroc": "roc_auc"},
            refit="f1",
            cv=cv,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        best = search.best_index_
        cv_f1_mean = search.cv_results_["mean_test_f1"][best]
        cv_f1_std = search.cv_results_["std_test_f1"][best]
        cv_auroc_mean = search.cv_results_["mean_test_auroc"][best]
        cv_auroc_std = search.cv_results_["std_test_auroc"][best]
        print(f"  best params: {search.best_params_}")
        print(
            f"  CV F1 {cv_f1_mean:.3f} +/- {cv_f1_std:.3f}, "
            f"CV AUROC {cv_auroc_mean:.3f} +/- {cv_auroc_std:.3f}"
        )

        # Threshold selection on out-of-fold training predictions only.
        oof_proba = cross_val_predict(
            clone(model), X_train, y_train, cv=cv,
            method="predict_proba", n_jobs=-1,
        )[:, 1]
        threshold = choose_threshold(y_train, oof_proba)
        oof_f1_tuned = f1_score(
            y_train, (oof_proba >= threshold).astype(int), zero_division=0
        )
        oof_f1_default = f1_score(
            y_train, (oof_proba >= 0.5).astype(int), zero_division=0
        )
        print(
            f"  CV-tuned threshold {threshold:.2f} "
            f"(OOF F1 {oof_f1_tuned:.3f} vs {oof_f1_default:.3f} at 0.50)"
        )
        cv_rows.append(
            {
                "model": name,
                "best_params": json.dumps(
                    {k: str(v) for k, v in search.best_params_.items()}
                ),
                "cv_f1_mean": cv_f1_mean,
                "cv_f1_std": cv_f1_std,
                "cv_auroc_mean": cv_auroc_mean,
                "cv_auroc_std": cv_auroc_std,
                "tuned_threshold": threshold,
                "oof_f1_at_tuned_threshold": oof_f1_tuned,
                "oof_f1_at_0.5": oof_f1_default,
            }
        )

        proba_test = model.predict_proba(X_test)[:, 1]
        for label, thr in [("cv_tuned", threshold), ("default_0.5", 0.5)]:
            pred = (proba_test >= thr).astype(int)
            test_rows.append(
                {
                    "model": name,
                    "threshold_type": label,
                    "threshold": thr,
                    **classification_metrics(y_test, pred, proba_test),
                }
            )
        pred_test = (proba_test >= threshold).astype(int)
        test_metrics = classification_metrics(y_test, pred_test, proba_test)
        bootstrap_rows.append(
            {"model": name, **bootstrap_intervals(y_test, pred_test, proba_test)}
        )
        print(
            f"  Test (tuned thr) F1 {test_metrics['f1_at_risk']:.3f}, "
            f"recall {test_metrics['recall_at_risk']:.3f}, "
            f"precision {test_metrics['precision_at_risk']:.3f}, "
            f"AUROC {test_metrics['auroc']:.3f}, AUPRC {test_metrics['auprc']:.3f}"
        )

        if X_external is not None and y_external is not None:
            proba_external = model.predict_proba(X_external)[:, 1]
            for label, thr in [("cv_tuned", threshold), ("default_0.5", 0.5)]:
                pred_external = (proba_external >= thr).astype(int)
                external_rows.append(
                    {
                        "model": name,
                        "threshold_type": label,
                        "threshold": thr,
                        **classification_metrics(
                            y_external, pred_external, proba_external
                        ),
                    }
                )

        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        predictions[f"{slug}_proba"] = proba_test
        predictions[f"{slug}_pred_cv_tuned"] = pred_test
        predictions[f"{slug}_pred_default_0.5"] = (proba_test >= 0.5).astype(int)
        results[name] = {
            "model": model,
            "proba_test": proba_test,
            "pred_test": pred_test,
            "threshold": threshold,
            "cv_f1_mean": cv_f1_mean,
            "oof_proba": oof_proba,
        }

    return {
        "results": results,
        "cv_frame": pd.DataFrame(cv_rows),
        "test_frame": pd.DataFrame(test_rows),
        "external_frame": pd.DataFrame(external_rows),
        "bootstrap_frame": pd.DataFrame(bootstrap_rows),
        "predictions": predictions,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    df_por, X, y = load_dataset(PORTUGUESE_CSV)
    df_mat, X_mat, y_mat = load_dataset(MATH_CSV)
    print(
        f"Portuguese: {len(df_por)} students, at-risk rate {y.mean():.1%}; "
        f"Mathematics (external): {len(df_mat)} students, "
        f"at-risk rate {y_mat.mean():.1%}"
    )

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df_por, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    print(
        f"Train: {len(X_train)} ({y_train.mean():.1%} at-risk), "
        f"Test: {len(X_test)} ({y_test.mean():.1%} at-risk)"
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    full_suite = run_model_suite(
        "full",
        X_train,
        X_test,
        y_train,
        y_test,
        cv,
        X_external=X_mat,
        y_external=y_mat,
    )
    results = full_suite["results"]
    cv_frame = full_suite["cv_frame"]
    test_frame = full_suite["test_frame"]
    external_frame = full_suite["external_frame"]
    bootstrap_frame = full_suite["bootstrap_frame"]
    predictions = full_suite["predictions"]

    # Sensitivity analysis: identical split/CV/grids/threshold protocol,
    # with only the feature set narrowed. Sensitive attributes remain in
    # df_test solely for post-hoc fairness auditing, never as inputs.
    sensitivity_suite = run_model_suite(
        "sensitivity",
        X_train[SENSITIVITY_FEATURES],
        X_test[SENSITIVITY_FEATURES],
        y_train,
        y_test,
        cv,
    )
    sensitivity_results = sensitivity_suite["results"]
    sensitivity_cv_frame = sensitivity_suite["cv_frame"]
    sensitivity_test_frame = sensitivity_suite["test_frame"]
    sensitivity_bootstrap_frame = sensitivity_suite["bootstrap_frame"]
    sensitivity_predictions = sensitivity_suite["predictions"]
    sensitivity_comparison = build_sensitivity_comparison(
        cv_frame,
        test_frame,
        sensitivity_cv_frame,
        sensitivity_test_frame,
    )

    calibration_frame, calibration_bin_frame, _ = build_calibration_outputs(
        results, y_train, y_test
    )

    # Select by cross-validation F1 (training data only), never by test.
    selected_name = cv_frame.loc[cv_frame["cv_f1_mean"].idxmax(), "model"]
    selected = results[selected_name]
    print(f"\nSelected by CV F1: {selected_name}")

    # Score importance by F1 at the selected model's CV-tuned threshold,
    # so it matches the operating point used everywhere else.
    def f1_at_threshold(estimator, X, y_true):
        proba = estimator.predict_proba(X)[:, 1]
        return f1_score(
            y_true,
            (proba >= selected["threshold"]).astype(int),
            zero_division=0,
        )

    importance_result = permutation_importance(
        selected["model"],
        X_test,
        y_test,
        scoring=f1_at_threshold,
        n_repeats=20,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    importance = (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": importance_result.importances_mean,
                "importance_std": importance_result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    fairness = fairness_slices(df_test, y_test, selected["pred_test"])
    errors = error_profile(df_test, y_test.values, selected["pred_test"])

    # Selected sensitivity model, again by CV F1 within its own suite.
    sensitivity_selected_name = sensitivity_cv_frame.loc[
        sensitivity_cv_frame["cv_f1_mean"].idxmax(), "model"
    ]
    sensitivity_selected = sensitivity_results[sensitivity_selected_name]
    sensitivity_fairness = fairness_slices(
        df_test, y_test, sensitivity_selected["pred_test"]
    )
    print(
        f"Selected sensitivity model by CV F1: {sensitivity_selected_name}"
    )

    # ---- write tables ----
    cv_frame.to_csv(RESULTS_DIR / "metrics_cv.csv", index=False)
    test_frame.to_csv(RESULTS_DIR / "metrics_test.csv", index=False)
    external_frame.to_csv(RESULTS_DIR / "metrics_external_mathematics.csv", index=False)
    bootstrap_frame.to_csv(RESULTS_DIR / "bootstrap_ci.csv", index=False)
    importance.to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)
    fairness.to_csv(RESULTS_DIR / "fairness_slices.csv", index=False)
    errors.to_csv(RESULTS_DIR / "error_profile.csv")
    predictions.to_csv(RESULTS_DIR / "predictions_test.csv", index=False)
    sensitivity_cv_frame.to_csv(
        RESULTS_DIR / "sensitivity_metrics_cv.csv", index=False
    )
    sensitivity_test_frame.to_csv(
        RESULTS_DIR / "sensitivity_metrics_test.csv", index=False
    )
    sensitivity_bootstrap_frame.to_csv(
        RESULTS_DIR / "sensitivity_bootstrap_ci.csv", index=False
    )
    sensitivity_comparison.to_csv(
        RESULTS_DIR / "sensitivity_comparison.csv", index=False
    )
    sensitivity_fairness.to_csv(
        RESULTS_DIR / "sensitivity_fairness_slices.csv", index=False
    )
    sensitivity_predictions.to_csv(
        RESULTS_DIR / "sensitivity_predictions_test.csv", index=False
    )
    calibration_frame.to_csv(RESULTS_DIR / "calibration_metrics.csv", index=False)
    calibration_bin_frame.to_csv(RESULTS_DIR / "calibration_bins.csv", index=False)

    # ---- write figures ----
    plot_curves(results, y_test)
    plot_confusion_matrices(results, y_test)
    plot_model_comparison(
        test_frame[test_frame["threshold_type"] == "cv_tuned"].reset_index(drop=True)
    )
    plot_permutation_importance(importance, selected_name)
    plot_sensitivity_comparison(sensitivity_comparison)
    plot_calibration(calibration_bin_frame)

    # ---- run metadata for reproducibility ----
    metadata = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "portuguese_rows": len(df_por),
        "portuguese_at_risk_rate": float(y.mean()),
        "mathematics_rows": len(df_mat),
        "mathematics_at_risk_rate": float(y_mat.mean()),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "selected_model_by_cv_f1": selected_name,
        "sensitivity_excluded_features": SENSITIVE_PROXY_FEATURES,
        "sensitivity_retained_features": SENSITIVITY_FEATURES,
        "sensitivity_selected_model_by_cv_f1": sensitivity_selected_name,
        "calibration": {
            "evaluation_set": "held-out Portuguese test set",
            "binning": "5 equal-width bins on [0, 1]",
            "ece": "count-weighted mean absolute bin calibration gap",
            "recalibration": (
                "exploratory Platt sigmoid fitted only on out-of-fold "
                "training probabilities; not used for thresholds"
            ),
        },
        "data_sha256": {
            PORTUGUESE_CSV.name: sha256_of(PORTUGUESE_CSV),
            MATH_CSV.name: sha256_of(MATH_CSV),
        },
    }
    (RESULTS_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    # ---- human-readable summary ----
    excluded_rationale = pd.DataFrame(
        [
            {
                "excluded_feature": feature,
                "rationale": SENSITIVE_PROXY_RATIONALE[feature],
            }
            for feature in SENSITIVE_PROXY_FEATURES
        ]
    )
    summary = f"""# Results summary (generated by `python -m src.train`)

Dataset: UCI Student Performance, Portuguese subset ({len(df_por)} students,
{y.mean():.1%} at-risk where at-risk = G3 < 10). G1/G2 excluded from features.
Stratified split: {len(X_train)} train / {len(X_test)} test, seed {RANDOM_SEED}.
Hyperparameters and decision thresholds tuned by {CV_FOLDS}-fold CV on the
training set only (F1); the test set is reserved for final evaluation.
Confusion matrices, fairness slices, error profile, and permutation
importance use each model's CV-tuned threshold unless stated otherwise.

## Cross-validation (training set)

{markdown_table(cv_frame)}

## Held-out test set (Portuguese)

{markdown_table(test_frame)}

## Bootstrap 95% confidence intervals (test set at CV-tuned threshold, 2000 resamples)

{markdown_table(bootstrap_frame)}

## External / domain-shift validation (full Mathematics subset, {len(df_mat)} students, {y_mat.mean():.1%} at-risk)

Models were fitted on Portuguese training data only; Mathematics was never
used for tuning, threshold choice, or selection. Expect degradation:
different subject and a much higher at-risk prevalence.

{markdown_table(external_frame)}

### Interpretation: headline model and domain shift

Random Forest is treated as the headline model because it was selected
by cross-validation F1 on the Portuguese training data, not because it
happened to score highest on the small held-out test set. Uncertainty
remains substantial: the test set contains only 20 at-risk students,
bootstrap intervals are wide and overlapping, and the MLP's ranking
performance (AUROC) is close to the Random Forest's.

The weaker Mathematics transfer is retained deliberately as a critical
domain-shift analysis, not hidden and not used for tuning, threshold
choice, or model selection. Its degradation shows that a model fitted
in one subject/context and prevalence regime does not transfer unchanged
to another; local validation, recalibration, and monitoring would be
required before use in a new context.

## Selected model for error/fairness analysis

**{selected_name}** (chosen by CV F1, not test performance).

### Top permutation-importance features (drop in test F1)

{markdown_table(importance.head(10))}

### Fairness slices (selected model, test set — small subgroups, interpret cautiously)

{markdown_table(fairness)}

### Error profile (selected model, test set; group means)

{markdown_table(errors.reset_index())}

## Sensitivity analysis: excluding sensitive/proxy attributes

All three models were rerun with the identical stratified split, 5-fold
CV, tuning grids, balanced weighting, leakage-safe pipelines, and
out-of-fold threshold selection. Only the feature set changed. The
excluded direct demographic, geographic, institutional, and
family-background attributes were:

{markdown_table(excluded_rationale)}

Retained features ({len(SENSITIVITY_FEATURES)}): {", ".join(SENSITIVITY_FEATURES)}.
These are mainly school-experience, support, behaviour, aspiration, and
lifestyle variables, but they are not proxy-free: `paid`, `internet`,
`nursery`, `famsup`, `traveltime`, and `higher` can still correlate with
socioeconomic circumstances or aspirations, and `Dalc`, `Walc`, `health`,
and `romantic` are sensitive lifestyle variables. Removing the direct
background set therefore tests dependence on those attributes; it does
not solve fairness, and proxy leakage through retained variables remains
possible.

### Sensitivity cross-validation (training set)

{markdown_table(sensitivity_cv_frame)}

### Sensitivity held-out test set (Portuguese)

{markdown_table(sensitivity_test_frame)}

### Full vs sensitivity comparison (deltas are sensitivity minus full)

{markdown_table(sensitivity_comparison.drop(columns=["best_params"]))}

### Sensitivity bootstrap 95% confidence intervals (test set at CV-tuned threshold)

{markdown_table(sensitivity_bootstrap_frame)}

### Fairness slices for selected sensitivity model

Selected sensitivity model: **{sensitivity_selected_name}** (chosen by
sensitivity-suite CV F1, not test performance). Sensitive attributes are
used here only to audit errors after prediction; they were not model
inputs. Subgroups are small (130 test students, 20 at-risk), so apparent
improvements or worsening in any one slice may be noise. Compare the
pattern across slices and against the full-feature fairness table above,
and do not claim fairness is solved.

{markdown_table(sensitivity_fairness)}

## Calibration analysis (full-feature models, held-out test set)

Calibration asks whether a predicted probability can be read as an
absolute risk (for example, whether students scored near 0.40 are
at-risk about 40% of the time), which is different from ranking
(AUROC/AUPRC). Brier score and expected calibration error (ECE) use
5 equal-width bins on [0, 1]: [0, 0.2), [0.2, 0.4), [0.4, 0.6),
[0.6, 0.8), [0.8, 1.0]. ECE is the count-weighted mean absolute gap
between mean predicted probability and observed at-risk rate across
bins. Five bins are a compromise for a 130-student test set with only
20 at-risk students; bin counts are reported so unstable bins are
visible.

The `platt_recalibrated_oof` variant is exploratory: a Platt sigmoid
mapping was fitted only on out-of-fold training probabilities and then
applied to test probabilities. It was not fitted or chosen using test
labels, and it does not change the classification thresholds or metrics
reported above. The prevalence-only reference assigns every test student
the training at-risk rate ({y_train.mean():.3f}); it is a calibration
reference, not a triage model.

{markdown_table(calibration_frame)}

### Calibration bins

{markdown_table(calibration_bin_frame)}

Interpretation for triage: use the raw scores primarily for ranking and
threshold-based referral, not as literal individual risk percentages,
unless the reliability table/figure shows close agreement in the
relevant probability range. Balanced class weighting is expected to
inflate absolute probabilities relative to the observed prevalence, so
mean predicted probability should be compared with observed prevalence
before any probability is communicated to staff or students. Any
deployment should recalibrate on representative validation data and
monitor calibration by subgroup; this small test set cannot establish
stable calibration on its own.
"""
    (RESULTS_DIR / "summary.md").write_text(summary, encoding="utf-8")
    print(f"\nWrote results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
