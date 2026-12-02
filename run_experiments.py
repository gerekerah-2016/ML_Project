"""
Runs all experiments and writes the per-fold results to ./results.

    python run_experiments.py --task classification   # Tasks 1 and 3
    python run_experiments.py --task regression       # Task 2
    python run_experiments.py --task all

Setup: 5-fold CV repeated twice. In each fold the preprocessing and one tree
are fitted on the training part; all methods use that tree and differ only in
prediction. Methods: Original DT, Soft DT (alpha = 0.1, n = 100),
Soft DT with alpha tuned by inner 3-fold CV, and the Task 3 method with
(tau, lam) tuned by the same inner CV. The alpha/n and tau/lam grids are also
evaluated on every outer test fold for the sensitivity analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import spearmanr
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data_loading import CLASSIFICATION_DATASETS, REGRESSION_DATASETS, FoldPreprocessor
from experiment_utils import (ALPHA_GRID, ALPHA_TUNE_GRID, DEFAULT_ALPHA, DEFAULT_N, LAM_GRID,
                              N_GRID, N_MAX, TAU_GRID, classification_metrics, inner_cv,
                              outer_cv, regression_metrics, selection_score_clf)
from soft_decision_trees import (ProbabilisticRoutingTreeClassifier,
                                 ProbabilisticRoutingTreeRegressor, SoftDecisionTreeClassifier,
                                 SoftDecisionTreeRegressor)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TREE_SEED = 0


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _split(df, y, tr, te):
    """Fit preprocessing on the training rows only; transform both parts."""
    pre = FoldPreprocessor().fit(df.iloc[tr])
    return pre.transform(df.iloc[tr]), y[tr], pre.transform(df.iloc[te]), y[te], pre.n_features_out_


def _fold_hash(te):
    return hashlib.md5(np.sort(te).astype(np.int64).tobytes()).hexdigest()[:12]


def task3_diagnostics(pr, X, max_samples=500, seed=0):
    """Does probabilistic routing give meaningful probability to both branches,
    and does that probability react to boundary distance and node support?"""
    rng = np.random.RandomState(seed)
    if X.shape[0] > max_samples:
        X = X[rng.choice(X.shape[0], max_samples, replace=False)]
    X = pr._validate_X_predict(X, True)
    W, leaves = pr.leaf_weights(X)
    col = {leaf: i for i, leaf in enumerate(leaves)}
    hard = pr.apply(X)
    w_hard = W[np.arange(X.shape[0]), [col[l] for l in hard]]
    t, d = pr.tree_, pr._node_scales()
    rows, nodes = pr.decision_path(X).nonzero()
    keep = t.children_left[nodes] != -1
    rows, nodes = rows[keep], nodes[keep]
    x = X[rows, t.feature[nodes]].astype(np.float64)
    sig = np.maximum(pr.node_feature_std_[nodes], 1e-300)
    u = ndtr(-np.abs(t.threshold[nodes] - x) / np.maximum(d[nodes], 1e-300))  # P(leave hard direction)
    u[d[nodes] <= 0] = 0.0
    dist = np.abs(x - t.threshold[nodes]) / sig
    N = pr.node_n_samples_[nodes]
    return {"EffLeaves_median": float(np.median(1.0 / (W ** 2).sum(1))),
            "HardLeafWeight_mean": float(w_hard.mean()),
            "SplitDecisions": int(u.size),
            "FracUncertainDecisions_u>0.05": float((u > 0.05).mean()),
            "MeanU_N<=20": float(u[N <= 20].mean()) if (N <= 20).any() else np.nan,
            "MeanU_N>=200": float(u[N >= 200].mean()) if (N >= 200).any() else np.nan,
            "Spearman_u_vs_distance": float(spearmanr(u, dist)[0]),
            "Spearman_u_vs_Nj": float(spearmanr(u, N)[0])}


# ============================================================================
# Classification: Programming Task 1 + Programming Task 3
# ============================================================================
def _tune_classification(df, y, seed):
    """3-fold inner CV on the OUTER-TRAINING data only (raw rows ``df``, labels
    ``y``).  Each inner fold fits its own preprocessing on its inner-training
    rows.  Returns best alpha (Soft DT, n=100) and best (tau, lam)."""
    sa = {a: [] for a in ALPHA_TUNE_GRID}
    sp = {(t, l): [] for t in TAU_GRID for l in LAM_GRID}
    for k, (itr, ite) in enumerate(inner_cv("classification", seed).split(df, y)):
        Xa, ya, Xb, yb, _ = _split(df, y, itr, ite)
        soft = SoftDecisionTreeClassifier(n=DEFAULT_N, random_state=TREE_SEED,
                                          inference_random_state=seed + k).fit(Xa, ya)
        for a in ALPHA_TUNE_GRID:
            sa[a].append(selection_score_clf(yb, soft.set_params(alpha=a).predict_proba(Xb)))
        pr = ProbabilisticRoutingTreeClassifier(random_state=TREE_SEED).fit(Xa, ya)
        for (t, l) in sp:
            sp[(t, l)].append(selection_score_clf(yb, pr.set_params(tau=t, lam=l).predict_proba(Xb)))
    best_a = max(sa, key=lambda a: np.mean(sa[a]))
    best_tl = max(sp, key=lambda tl: np.mean(sp[tl]))
    return best_a, best_tl


def run_classification_dataset(name, loader):
    df, y = loader()
    main, sens1, sens3, diag = [], [], [], []
    for i, (tr, te) in enumerate(outer_cv("classification").split(df, y)):
        rep, fold = divmod(i, 5)
        seed = 1000 + i
        Xtr, ytr, Xte, yte, p_out = _split(df, y, tr, te)
        base = dict(Dataset=name, Repeat=rep + 1, Fold=fold + 1, n_train=len(tr), n_test=len(te),
                    n_features=p_out, FoldHash=_fold_hash(te))

        # ---------- Original DT (sklearn) ----------
        dt = DecisionTreeClassifier(random_state=TREE_SEED).fit(Xtr, ytr)
        t0 = time.perf_counter(); P = dt.predict_proba(Xte); tt = time.perf_counter() - t0
        main.append({**base, "Method": "Original DT", "Alpha": np.nan, "n": np.nan,
                     "Tau": np.nan, "Lambda": np.nan, "PredictTime": tt,
                     **classification_metrics(yte, P)})

        # ---------- Task 1: soft DT, sensitivity grid (alpha x n) ----------
        soft = SoftDecisionTreeClassifier(alpha=DEFAULT_ALPHA, n=DEFAULT_N, random_state=TREE_SEED,
                                          inference_random_state=seed).fit(Xtr, ytr)
        assert np.array_equal(soft.tree_.threshold, dt.tree_.threshold)  # same training
        for a in ALPHA_GRID:
            soft.set_params(alpha=a)
            runs = soft.predict_proba_runs(Xte, n=N_MAX)              # (m, 500, K)
            csum = np.cumsum(runs, axis=1)
            for n in N_GRID:
                P = csum[:, n - 1] / n                               # average of first n runs
                sens1.append({**base, "Alpha": a, "n": n, **classification_metrics(yte, P)})
            del runs, csum
            P = soft.predict_proba_exact(Xte)                        # n -> infinity
            sens1.append({**base, "Alpha": a, "n": np.inf, **classification_metrics(yte, P)})
        # Main "Soft DT" result: the literal modified predict_proba with alpha = 0.1, n = 100
        soft.set_params(alpha=DEFAULT_ALPHA, n=DEFAULT_N)
        t0 = time.perf_counter(); P = soft.predict_proba(Xte); tt = time.perf_counter() - t0
        main.append({**base, "Method": "Soft DT", "Alpha": DEFAULT_ALPHA, "n": DEFAULT_N, "Tau": np.nan,
                     "Lambda": np.nan, "PredictTime": tt, **classification_metrics(yte, P)})

        # ---------- inner-CV tuning ----------
        best_a, (best_t, best_l) = _tune_classification(df.iloc[tr].reset_index(drop=True), ytr, seed)

        # ---------- Soft DT with tuned alpha ----------
        soft.set_params(alpha=best_a, n=DEFAULT_N)
        P = soft.predict_proba(Xte)
        main.append({**base, "Method": "Soft DT (tuned alpha)", "Alpha": best_a, "n": DEFAULT_N,
                     "Tau": np.nan, "Lambda": np.nan, "PredictTime": np.nan,
                     **classification_metrics(yte, P)})

        # ---------- Task 3: Improved Soft DT ----------
        pr = ProbabilisticRoutingTreeClassifier(random_state=TREE_SEED).fit(Xtr, ytr)
        for t in TAU_GRID:
            for l in LAM_GRID:
                P = pr.set_params(tau=t, lam=l).predict_proba(Xte)
                sens3.append({**base, "Tau": t, "Lambda": l, **classification_metrics(yte, P)})
        pr.set_params(tau=best_t, lam=best_l)
        t0 = time.perf_counter(); P = pr.predict_proba(Xte); tt = time.perf_counter() - t0
        main.append({**base, "Method": "Improved Soft DT", "Alpha": np.nan, "n": np.nan,
                     "Tau": best_t, "Lambda": best_l, "PredictTime": tt,
                     **classification_metrics(yte, P)})
        diag.append({**base, "Tau": best_t, "Lambda": best_l, **task3_diagnostics(pr, Xte, seed=seed)})
        last = {m["Method"]: (round(m["Accuracy"], 3), round(m["AUC"], 3)) for m in main[-4:]}
        _log(f"[clf] {name} rep{rep+1} fold{fold+1}: {last} alpha*={best_a} tau*={best_t} lam*={best_l}")
    return pd.DataFrame(main), pd.DataFrame(sens1), pd.DataFrame(sens3), pd.DataFrame(diag)


# ============================================================================
# Regression: Programming Task 2 (+ the Task-3 idea applied to regression)
# ============================================================================
def _tune_regression(df, y, seed):
    """Inner 3-fold CV on outer-training rows; per-inner-fold preprocessing."""
    sa = {a: [] for a in ALPHA_TUNE_GRID}
    sp = {(t, l): [] for t in TAU_GRID for l in LAM_GRID}
    for k, (itr, ite) in enumerate(inner_cv("regression", seed).split(df, y)):
        Xa, ya, Xb, yb, _ = _split(df, y, itr, ite)
        soft = SoftDecisionTreeRegressor(n=DEFAULT_N, random_state=TREE_SEED,
                                         inference_random_state=seed + k).fit(Xa, ya)
        for a in ALPHA_TUNE_GRID:
            sa[a].append(regression_metrics(yb, soft.set_params(alpha=a).predict(Xb))["MSE"])
        pr = ProbabilisticRoutingTreeRegressor(random_state=TREE_SEED).fit(Xa, ya)
        for (t, l) in sp:
            sp[(t, l)].append(regression_metrics(yb, pr.set_params(tau=t, lam=l).predict(Xb))["MSE"])
    best_a = min(sa, key=lambda a: np.mean(sa[a]))
    best_tl = min(sp, key=lambda tl: np.mean(sp[tl]))
    return best_a, best_tl


def run_regression_dataset(name, loader):
    df, y = loader()
    main, sens1, sens3 = [], [], []
    for i, (tr, te) in enumerate(outer_cv("regression").split(df, y)):
        rep, fold = divmod(i, 5)
        seed = 2000 + i
        Xtr, ytr, Xte, yte, p_out = _split(df, y, tr, te)
        base = dict(Dataset=name, Repeat=rep + 1, Fold=fold + 1, n_train=len(tr), n_test=len(te),
                    n_features=p_out, FoldHash=_fold_hash(te))

        dt = DecisionTreeRegressor(random_state=TREE_SEED).fit(Xtr, ytr)
        t0 = time.perf_counter(); p = dt.predict(Xte); tt = time.perf_counter() - t0
        main.append({**base, "Method": "Original DT", "Alpha": np.nan, "n": np.nan, "Tau": np.nan,
                     "Lambda": np.nan, "PredictTime": tt, **regression_metrics(yte, p)})

        soft = SoftDecisionTreeRegressor(alpha=DEFAULT_ALPHA, n=DEFAULT_N, random_state=TREE_SEED,
                                         inference_random_state=seed).fit(Xtr, ytr)
        for a in ALPHA_GRID:
            soft.set_params(alpha=a)
            csum = np.cumsum(soft.predict_runs(Xte, n=N_MAX), axis=1)   # (m, 500)
            for n in N_GRID:
                p = csum[:, n - 1] / n
                sens1.append({**base, "Alpha": a, "n": n, **regression_metrics(yte, p)})
            sens1.append({**base, "Alpha": a, "n": np.inf,
                          **regression_metrics(yte, soft.predict_exact(Xte))})
        # Main "Soft DT" result: the literal modified predict with alpha = 0.1, n = 100
        soft.set_params(alpha=DEFAULT_ALPHA, n=DEFAULT_N)
        t0 = time.perf_counter(); p = soft.predict(Xte); tt = time.perf_counter() - t0
        main.append({**base, "Method": "Soft DT", "Alpha": DEFAULT_ALPHA, "n": DEFAULT_N, "Tau": np.nan,
                     "Lambda": np.nan, "PredictTime": tt, **regression_metrics(yte, p)})

        best_a, (best_t, best_l) = _tune_regression(df.iloc[tr].reset_index(drop=True), ytr, seed)
        p = soft.set_params(alpha=best_a).predict(Xte)
        main.append({**base, "Method": "Soft DT (tuned alpha)", "Alpha": best_a, "n": DEFAULT_N,
                     "Tau": np.nan, "Lambda": np.nan, "PredictTime": np.nan, **regression_metrics(yte, p)})

        pr = ProbabilisticRoutingTreeRegressor(random_state=TREE_SEED).fit(Xtr, ytr)
        for t in TAU_GRID:
            for l in LAM_GRID:
                sens3.append({**base, "Tau": t, "Lambda": l,
                              **regression_metrics(yte, pr.set_params(tau=t, lam=l).predict(Xte))})
        pr.set_params(tau=best_t, lam=best_l)
        t0 = time.perf_counter(); p = pr.predict(Xte); tt = time.perf_counter() - t0
        main.append({**base, "Method": "Improved Soft DT", "Alpha": np.nan, "n": np.nan,
                     "Tau": best_t, "Lambda": best_l, "PredictTime": tt, **regression_metrics(yte, p)})
        last = {m["Method"]: round(m["R2"], 3) for m in main[-4:]}
        _log(f"[reg] {name} rep{rep+1} fold{fold+1}: R2 {last} alpha*={best_a} tau*={best_t} lam*={best_l}")
    return pd.DataFrame(main), pd.DataFrame(sens1), pd.DataFrame(sens3), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["classification", "regression", "all"], default="all")
    ap.add_argument("--datasets", nargs="*", default=None, help="subset of dataset names")
    ap.add_argument("--resume", action="store_true", help="skip datasets whose result CSVs already exist")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    jobs = []
    if args.task in ("classification", "all"):
        jobs.append(("clf", CLASSIFICATION_DATASETS, run_classification_dataset))
    if args.task in ("regression", "all"):
        jobs.append(("reg", REGRESSION_DATASETS, run_regression_dataset))
    for prefix, dsets, fn in jobs:
        for name, loader in dsets.items():
            if args.datasets and name not in args.datasets:
                continue
            out_main = os.path.join(RESULTS, f"{prefix}_{name}_main_folds.csv")
            if args.resume and os.path.exists(out_main):
                _log(f"== {prefix} {name}: results exist, skipped (--resume)")
                continue
            t0 = time.time()
            m, s1, s3, dg = fn(name, loader)
            if dg is not None:
                dg.to_csv(os.path.join(RESULTS, f"{prefix}_{name}_task3_diagnostics.csv"), index=False)
            s1.to_csv(os.path.join(RESULTS, f"{prefix}_{name}_sensitivity_alpha_n.csv"), index=False)
            s3.to_csv(os.path.join(RESULTS, f"{prefix}_{name}_sensitivity_tau_lambda.csv"), index=False)
            m.to_csv(out_main, index=False)  # written last: marks the dataset as complete
            _log(f"== {prefix} {name} finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
