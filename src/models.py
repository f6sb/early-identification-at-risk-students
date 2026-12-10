"""Preprocessing pipeline and the three models being compared.

Design choices worth being able to defend:

* One shared preprocessing pipeline for all models, so the comparison
  is about the algorithms, not about different data handling.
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
from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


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
        max_iter=500,
        random_state=RANDOM_SEED,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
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


def build_preprocessor() -> ColumnTransformer:
    """Median-impute + scale numerics; mode-impute + one-hot categoricals.

    Scaling is required by Logistic Regression and the MLP; Random
    Forest is scale-invariant, so sharing the scaled features does not
    disadvantage it.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_models() -> dict:
    """Return {name: (pipeline, hyperparameter grid)} for each model.

    Grids are deliberately small: the dataset has only 649 rows, so a
    huge search would overfit the validation folds and take long to
    explain. Balanced class weighting is used for every model because
    at-risk students are the minority class and missing one (false
    negative) is the costly error for an early-warning system.
    """
    logistic = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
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
    # alpha is the L2 regularisation strength (larger = simpler model).
    logistic_grid = {"model__alpha": [0.1, 1.0, 10.0, 100.0]}

    random_forest = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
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
        "model__max_depth": [None, 5, 10],
        "model__min_samples_leaf": [1, 2, 5],
    }

    mlp = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("model", BalancedMLPClassifier(random_state=RANDOM_SEED)),
        ]
    )
    # Small hidden layers suit 519 training rows; a large network would
    # have far more parameters than the data can support.
    mlp_grid = {
        "model__hidden_layer_sizes": [(8,), (16,), (32,)],
        "model__alpha": [0.01, 0.1, 1.0],
    }

    return {
        "Logistic Regression (baseline)": (logistic, logistic_grid),
        "Random Forest": (random_forest, random_forest_grid),
        "MLP Neural Network": (mlp, mlp_grid),
    }
