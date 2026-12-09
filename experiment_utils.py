"""
experiment_utils.py - shared evaluation machinery.

* Repeated K-fold CV:  RepeatedStratifiedKFold (classification) / RepeatedKFold
  (regression), N_SPLITS = 5 folds x N_REPEATS = 2 repetitions, fixed seed.
  Every method is evaluated on exactly the same folds, and all methods share
  the same fitted tree inside a fold (training is identical; only inference
  differs), so differences are caused by the inference procedure alone.
* Metrics: accuracy and (macro one-vs-rest) ROC-AUC for classification;
  MSE, MAE and R^2 for regression.
* Corrected resampled t-test (Nadeau & Bengio, 2003) for paired CV comparisons.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import (KFold, RepeatedKFold, RepeatedStratifiedKFold,
                                     StratifiedKFold)

N_SPLITS, N_REPEATS, SEED = 5, 2, 42
INNER_SPLITS = 3

# Sensitivity-analysis grids (Task 1 / Task 2)
ALPHA_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
N_GRID = [1, 2, 5, 10, 20, 50, 100, 200, 500]
N_MAX = max(N_GRID)
DEFAULT_ALPHA, DEFAULT_N = 0.1, 100
# inner-CV grid for the "tuned alpha" soft tree
ALPHA_TUNE_GRID = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
# Task 3 grids
TAU_GRID = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
LAM_GRID = [0.0, 1.0, 4.0, 16.0]


def outer_cv(task: str):
    if task == "classification":
        return RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    return RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)


def inner_cv(task: str, seed: int):
    if task == "classification":
        return StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed)
    return KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed)


def auc_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Binary: standard ROC-AUC of the positive class.
    Multiclass: macro-average one-vs-rest AUC (= sklearn multi_class='ovr',
    average='macro'), computed over the classes present in y_true."""
    if proba.shape[1] == 2:
        return roc_auc_score(y_true, proba[:, 1])
    aucs = [roc_auc_score(y_true == k, proba[:, k]) for k in range(proba.shape[1])
            if 0 < (y_true == k).sum() < len(y_true)]
    return float(np.mean(aucs))


def classification_metrics(y_true, proba) -> dict:
    return {"Accuracy": accuracy_score(y_true, proba.argmax(1)), "AUC": auc_score(y_true, proba)}


def regression_metrics(y_true, pred) -> dict:
    return {"MSE": mean_squared_error(y_true, pred), "MAE": mean_absolute_error(y_true, pred),
            "R2": r2_score(y_true, pred)}


def selection_score_clf(y_true, proba) -> float:
    """Hyper-parameter selection criterion (inner CV only): the average of the
    two classification metrics, accuracy and AUC (higher is better)."""
    m = classification_metrics(y_true, proba)
    return 0.5 * (m["Accuracy"] + m["AUC"])


def corrected_ttest(diffs: np.ndarray, n_train: int, n_test: int):
    """Nadeau & Bengio corrected resampled t-test for J paired CV differences.
    Returns (t statistic, two-sided p-value)."""
    d = np.asarray(diffs, dtype=float)
    J = d.size
    var = d.var(ddof=1)
    if var == 0:
        return (np.inf if d.mean() != 0 else 0.0), (0.0 if d.mean() != 0 else 1.0)
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(t), float(p)
