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
from sklearn.metrics import f1_score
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
from .data import load_dataset
from .evaluate import (
    bootstrap_intervals,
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
    for name, res in results.items():
        RocCurveDisplay.from_predictions(
            y_test, res["proba_test"], name=name, ax=axes[0]
        )
        PrecisionRecallDisplay.from_predictions(
            y_test, res["proba_test"], name=name, ax=axes[1]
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
        ax.bar(x + (i - 1) * width, metrics[column], width, label=label)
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
    )
    ax.set_xlabel("Drop in test F1 when the feature is shuffled")
    ax.set_title(f"Permutation importance — {model_name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=200)
    plt.close(fig)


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
    results = {}
    cv_rows, test_rows, external_rows, bootstrap_rows = [], [], [], []
    predictions = pd.DataFrame({"y_true_at_risk": y_test.values})

    for name, (pipeline, grid) in build_models().items():
        print(f"\nTuning {name} ...")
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

        # External / domain-shift validation: same fitted model and the
        # same CV-tuned threshold, applied to a different subject.
        proba_mat = model.predict_proba(X_mat)[:, 1]
        for label, thr in [("cv_tuned", threshold), ("default_0.5", 0.5)]:
            pred_mat = (proba_mat >= thr).astype(int)
            external_rows.append(
                {
                    "model": name,
                    "threshold_type": label,
                    "threshold": thr,
                    **classification_metrics(y_mat, pred_mat, proba_mat),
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
        }

    cv_frame = pd.DataFrame(cv_rows)
    test_frame = pd.DataFrame(test_rows)
    external_frame = pd.DataFrame(external_rows)
    bootstrap_frame = pd.DataFrame(bootstrap_rows)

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

    # ---- write tables ----
    cv_frame.to_csv(RESULTS_DIR / "metrics_cv.csv", index=False)
    test_frame.to_csv(RESULTS_DIR / "metrics_test.csv", index=False)
    external_frame.to_csv(RESULTS_DIR / "metrics_external_mathematics.csv", index=False)
    bootstrap_frame.to_csv(RESULTS_DIR / "bootstrap_ci.csv", index=False)
    importance.to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)
    fairness.to_csv(RESULTS_DIR / "fairness_slices.csv", index=False)
    errors.to_csv(RESULTS_DIR / "error_profile.csv")
    predictions.to_csv(RESULTS_DIR / "predictions_test.csv", index=False)

    # ---- write figures ----
    plot_curves(results, y_test)
    plot_confusion_matrices(results, y_test)
    plot_model_comparison(
        test_frame[test_frame["threshold_type"] == "cv_tuned"].reset_index(drop=True)
    )
    plot_permutation_importance(importance, selected_name)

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
        "data_sha256": {
            PORTUGUESE_CSV.name: sha256_of(PORTUGUESE_CSV),
            MATH_CSV.name: sha256_of(MATH_CSV),
        },
    }
    (RESULTS_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    # ---- human-readable summary ----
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

## Selected model for error/fairness analysis

**{selected_name}** (chosen by CV F1, not test performance).

### Top permutation-importance features (drop in test F1)

{markdown_table(importance.head(10))}

### Fairness slices (selected model, test set — small subgroups, interpret cautiously)

{markdown_table(fairness)}

### Error profile (selected model, test set; group means)

{markdown_table(errors.reset_index())}
"""
    (RESULTS_DIR / "summary.md").write_text(summary, encoding="utf-8")
    print(f"\nWrote results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
