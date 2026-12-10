"""Preprocessing pipeline and the three models being compared.

Design choices worth being able to defend:

* The same preprocessing steps for all models, with one deliberate
  difference: numeric scaling is applied only for Logistic Regression
  and the MLP, which need it; Random Forest splits are scale-invariant
  and receive unscaled ordinal/numeric values.
* Nominal categorical variables are one-hot encoded; ordinal variables
  (e.g. parental education 0-4, study time 1-4) are preserved as
  ordered numeric values rather than exploded into dummy columns.
* Preprocessing lives *inside* the sklearn Pipeline. During
  cross-validation it is refit on each training fold only, which
  prevents information from validation/test rows leaking into
  imputation, scaling, or encoding.
* Logistic Regression is the interpretable baseline; Random Forest
  and an MLP neural network are the two AI algorithms required by
  the assignment brief.
* Hyperparameters are tuned by grid search on the training set only
  (see train.py). The test set is never used for tuning.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .config import RANDOM_SEED
from .data import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SENSITIVITY_CATEGORICAL_FEATURES,
    SENSITIVITY_NUMERIC_FEATURES,
)


class BalancedMLPClassifier(ClassifierMixin, BaseEstimator):
    """MLPClassifier with balanced class weights.

    Unlike Logistic Regression and Random Forest, MLPClassifier has no
    class_weight parameter, so without correction it learns to favour
    the majority (not at-risk) class and recall collapses. This thin
    wrapper computes balanced sample weights from the labels it is
    fitted on — inside cross-validation that means each training fold
    only — and passes them to the underlying MLP. It follows the
    scikit-learn estimator API (get_params/set_params via BaseEstimator)
    so GridSearchCV can clone and tune it like any built-in model.
    """

    def __init__(
        self,
        hidden_layer_sizes=(16,),
        alpha=0.1,
        learning_rate_init=0.001,
        max_iter=500,
        random_state=RANDOM_SEED,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.model_ = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha,
            activation="relu",
            solver="adam",
            learning_rate_init=self.learning_rate_init,
            # No early stopping: its internal validation split is tiny
            # and imbalanced here, so training halted almost immediately
            # in initial experiments. Regularisation (alpha) plus
            # cross-validated size selection controls overfitting instead.
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.model_.fit(
            X, y, sample_weight=compute_sample_weight("balanced", y)
        )
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


def build_preprocessor(
    scale_numeric: bool = True,
    numeric_features=None,
    categorical_features=None,
) -> ColumnTransformer:
    """Impute numerics/ordinals; mode-impute + one-hot nominal categoricals.

    Ordinal variables keep their ordered numeric values. Scaling is
    applied only when scale_numeric=True (Logistic Regression and MLP);
    Random Forest receives unscaled values because its splits do not
    depend on feature scale. Feature lists can be narrowed for the
    sensitive/proxy-attribute sensitivity analysis without changing the
    preprocessing logic.
    """
    numeric_features = NUMERIC_FEATURES if numeric_features is None else numeric_features
    categorical_features = (
        CATEGORICAL_FEATURES if categorical_features is None else categorical_features
    )
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def build_models(feature_set: str = "full") -> dict:
    """Return {name: (pipeline, hyperparameter grid)} for each model.

    Grids are deliberately small: the dataset has only 649 rows, so a
    huge search would overfit the validation folds and take long to
    explain. Balanced class weighting is used for every model because
    at-risk students are the minority class and missing one (false
    negative) is the costly error for an early-warning system.

    feature_set="full" uses every approved feature (G1/G2 already
    excluded). feature_set="sensitivity" removes the direct
    demographic/geographic/institutional/family-background set defined
    in src/data.py, while keeping the same models, grids, and
    preprocessing rules.
    """
    if feature_set == "full":
        numeric_features = NUMERIC_FEATURES
        categorical_features = CATEGORICAL_FEATURES
    elif feature_set == "sensitivity":
        numeric_features = SENSITIVITY_NUMERIC_FEATURES
        categorical_features = SENSITIVITY_CATEGORICAL_FEATURES
    else:
        raise ValueError(f"Unknown feature_set: {feature_set!r}")

    logistic = Pipeline(
        steps=[
            (
                "prep",
                build_preprocessor(
                    numeric_features=numeric_features,
                    categorical_features=categorical_features,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    # Deviation from the classic "tune C" wording, documented: in
    # scikit-learn >= 1.10 the C parameter is deprecated in favour of
    # alpha = 1/C. This grid is exactly C in [10, 1, 0.1, 0.01].
    logistic_grid = {"model__alpha": [0.1, 1.0, 10.0, 100.0]}

    random_forest = Pipeline(
        steps=[
            (
                "prep",
                build_preprocessor(
                    scale_numeric=False,
                    numeric_features=numeric_features,
                    categorical_features=categorical_features,
                ),
            ),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=500,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    random_forest_grid = {
        "model__n_estimators": [300, 500],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_leaf": [1, 2, 5],
    }

    mlp = Pipeline(
        steps=[
            (
                "prep",
                build_preprocessor(
                    numeric_features=numeric_features,
                    categorical_features=categorical_features,
                ),
            ),
            ("model", BalancedMLPClassifier(random_state=RANDOM_SEED)),
        ]
    )
    # Small hidden layers suit 519 training rows; a large network would
    # have far more parameters than the data can support.
    mlp_grid = {
        "model__hidden_layer_sizes": [(8,), (16,), (32,)],
        "model__alpha": [0.01, 0.1, 1.0],
        "model__learning_rate_init": [0.001, 0.01],
    }

    return {
        "Logistic Regression (baseline)": (logistic, logistic_grid),
        "Random Forest": (random_forest, random_forest_grid),
        "MLP Neural Network": (mlp, mlp_grid),
    }
