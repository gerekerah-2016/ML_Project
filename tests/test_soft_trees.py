"""Correctness tests.  Run:  python -m pytest -q tests/   (or  python tests/test_soft_trees.py)"""
import os
import sys

import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd  # noqa: E402
from scipy.special import ndtr  # noqa: E402

from data_loading import FoldPreprocessor  # noqa: E402
from soft_decision_trees import (ProbabilisticRoutingTreeClassifier,  # noqa: E402
                                 ProbabilisticRoutingTreeRegressor,
                                 SoftDecisionTreeClassifier, SoftDecisionTreeRegressor)


def _clf_data(k=3, seed=0):
    return make_classification(n_samples=600, n_features=12, n_informative=6,
                               n_classes=k, n_clusters_per_class=1, random_state=seed)


def test_training_is_unchanged():
    X, y = _clf_data()
    a = DecisionTreeClassifier(random_state=0).fit(X, y).tree_
    b = SoftDecisionTreeClassifier(random_state=0).fit(X, y).tree_
    c = ProbabilisticRoutingTreeClassifier(random_state=0).fit(X, y).tree_
    for t in (b, c):
        assert np.array_equal(a.feature, t.feature)
        assert np.array_equal(a.threshold, t.threshold)
        assert np.array_equal(a.value, t.value)


def test_alpha_zero_equals_sklearn():
    for k in (2, 3, 10):
        X, y = _clf_data(k)
        ref = DecisionTreeClassifier(random_state=0).fit(X[:400], y[:400])
        soft = SoftDecisionTreeClassifier(alpha=0.0, n=3, random_state=0).fit(X[:400], y[:400])
        assert np.array_equal(ref.predict_proba(X[400:]), soft.predict_proba(X[400:]))
        assert np.array_equal(ref.predict(X[400:]), soft.predict(X[400:]))
    X, y = make_regression(n_samples=500, n_features=12, noise=5, random_state=0)
    ref = DecisionTreeRegressor(random_state=0).fit(X[:400], y[:400])
    soft = SoftDecisionTreeRegressor(alpha=0.0, n=3, random_state=0).fit(X[:400], y[:400])
    assert np.allclose(ref.predict(X[400:]), soft.predict(X[400:]))


def test_probabilities_valid_any_number_of_classes():
    for k in (2, 4, 7):
        X, y = _clf_data(k, seed=k)
        for est in (SoftDecisionTreeClassifier(alpha=0.2, n=50, inference_random_state=0),
                    ProbabilisticRoutingTreeClassifier(tau=0.1)):
            P = est.fit(X, y).predict_proba(X)
            assert P.shape == (len(X), k)
            assert np.allclose(P.sum(1), 1.0) and (P >= 0).all()


def test_flip_rate_equals_alpha():
    """On a single split, the share of runs routed against the condition = alpha."""
    X = np.array([[0.0], [1.0]] * 50)
    y = np.array([0, 1] * 50)
    est = SoftDecisionTreeClassifier(alpha=0.1, n=20000, max_depth=1,
                                     inference_random_state=1).fit(X, y)
    p = est.predict_proba(np.array([[0.0]]))[0]
    assert abs(p[1] - 0.1) < 0.01  # sample satisfies "go left" -> class 1 only by flipping


def test_monte_carlo_converges_to_exact():
    X, y = _clf_data(3)
    est = SoftDecisionTreeClassifier(alpha=0.1, max_depth=6, random_state=0,
                                     inference_random_state=0).fit(X, y)
    exact = est.predict_proba_exact(X[:100])
    err = [np.abs(est.set_params(n=n).predict_proba(X[:100]) - exact).mean()
           for n in (10, 100, 2000)]
    assert err[0] > err[1] > err[2] and err[2] < 0.01


def test_reproducible_and_clonable():
    X, y = _clf_data(3)
    est = SoftDecisionTreeClassifier(alpha=0.1, n=30, inference_random_state=7).fit(X, y)
    assert np.array_equal(est.predict_proba(X), est.predict_proba(X))
    c = clone(est)
    assert c.get_params()["alpha"] == 0.1 and c.get_params()["n"] == 30


def test_probabilistic_routing_limits():
    X, y = _clf_data(3)
    ref = DecisionTreeClassifier(random_state=0).fit(X, y)
    pr = ProbabilisticRoutingTreeClassifier(tau=0.0, lam=0.0, random_state=0).fit(X, y)
    assert np.allclose(ref.predict_proba(X), pr.predict_proba(X))
    W, _ = pr.set_params(tau=0.1).leaf_weights(X[:20])
    assert np.allclose(W.sum(1), 1.0)
    Xr, yr = make_regression(n_samples=400, n_features=12, random_state=0)
    r1 = DecisionTreeRegressor(random_state=0).fit(Xr, yr)
    r2 = ProbabilisticRoutingTreeRegressor(tau=0.0, lam=0.0, random_state=0).fit(Xr, yr)
    assert np.allclose(r1.predict(Xr), r2.predict(Xr))


def test_missing_values_follow_sklearn():
    X, y = _clf_data(2)
    X = X.copy()
    X[::7, 0] = np.nan
    ref = DecisionTreeClassifier(random_state=0).fit(X, y)
    soft = SoftDecisionTreeClassifier(alpha=0.0, n=2, random_state=0).fit(X, y)
    assert np.array_equal(ref.predict_proba(X), soft.predict_proba(X))


# ---------------------------------------------------------------------------
# Additional tests: exact weights, deep trees, regression, preprocessing
# ---------------------------------------------------------------------------
def _brute_force_leaf_weights(est, X, branch):
    """Enumerate every root-to-leaf path explicitly and multiply the branch
    probabilities - an independent reference implementation."""
    t = est.tree_
    parent = {}
    for j in range(t.node_count):
        if t.children_left[j] != -1:
            parent[t.children_left[j]] = (j, "L")
            parent[t.children_right[j]] = (j, "R")
    leaves = np.flatnonzero(t.children_left == -1)
    W = np.ones((X.shape[0], leaves.size))
    for k, leaf in enumerate(leaves):
        node = leaf
        while node in parent:
            p, side = parent[node]
            pl, pr = branch(p, X[:, t.feature[p]].astype(np.float32).astype(np.float64))
            W[:, k] *= pl if side == "L" else pr
            node = p
    return W, leaves


def test_exact_mixture_equals_brute_force_enumeration():
    X, y = _clf_data(3)
    pr = ProbabilisticRoutingTreeClassifier(tau=0.2, lam=4.0, max_depth=7, random_state=0).fit(X, y)
    W, leaves = pr.leaf_weights(X[:50])
    d = pr._node_scales()
    t = pr.tree_

    def branch(node, x):
        z = (t.threshold[node] - x) / d[node]
        return ndtr(z), ndtr(-z)

    Wb, leaves_b = _brute_force_leaf_weights(pr, X[:50], branch)
    assert np.array_equal(leaves, leaves_b)
    assert np.allclose(W, Wb / Wb.sum(1, keepdims=True), rtol=1e-10, atol=1e-14)
    vals = t.value[leaves, 0, :] / t.value[leaves, 0, :].sum(1, keepdims=True)
    assert np.allclose(pr.predict_proba(X[:50]), Wb @ vals / Wb.sum(1, keepdims=True), atol=1e-12)
    # Task-1 exact expectation against brute force as well
    soft = SoftDecisionTreeClassifier(alpha=0.15, max_depth=7, random_state=0).fit(X, y)
    a = 0.15

    def branch1(node, x):
        fl = x <= t.threshold[node]
        return np.where(fl, 1 - a, a), np.where(fl, a, 1 - a)

    Wb1, _ = _brute_force_leaf_weights(soft, X[:50], branch1)
    assert np.allclose(Wb1.sum(1), 1.0)
    assert np.allclose(soft.predict_proba_exact(X[:50]), Wb1 @ vals, atol=1e-12)


def test_deep_tree_and_extremely_small_weights():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(3000, 12))
    y = (rng.rand(3000) < 0.5).astype(int)          # pure noise -> very deep tree
    pr = ProbabilisticRoutingTreeClassifier(tau=0.05, lam=1.0, random_state=0).fit(X, y)
    assert pr.get_depth() > 20
    Xq = np.vstack([X[:20], X[:20] * 50.0])         # includes far-away points
    W, _ = pr.leaf_weights(Xq)
    assert np.isfinite(W).all() and np.allclose(W.sum(1), 1.0)
    positive = W[W > 0]
    assert positive.min() < 1e-30                    # tiny weights are retained (eps=0)
    P = pr.predict_proba(Xq)
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1.0)
    # eps>0 is an approximation whose error is small and bounded
    P6 = pr.set_params(eps=1e-6).predict_proba(Xq)
    assert np.abs(P6 - P).max() < 1e-3
    W6, _ = pr.leaf_weights(Xq)
    assert (W6 > 0).sum() <= (W > 0).sum()


def test_underflow_falls_back_to_normalised_hard_path():
    X, y = _clf_data(2)
    ref = DecisionTreeClassifier(random_state=0).fit(X, y)
    pr = ProbabilisticRoutingTreeClassifier(tau=1e-200, lam=0.0, random_state=0).fit(X, y)
    P = pr.predict_proba(X)                          # routing is numerically hard
    assert np.allclose(P, ref.predict_proba(X)) and np.allclose(P.sum(1), 1.0)


def test_both_branches_receive_meaningful_probability():
    X, y = _clf_data(2)
    pr = ProbabilisticRoutingTreeClassifier(tau=0.3, lam=4.0, random_state=0).fit(X, y)
    t, d = pr.tree_, pr._node_scales()
    branch = pr._p_left_fn()
    internal = np.flatnonzero(t.children_left != -1)
    j = internal[0]
    pl, pr_ = branch(j, np.array([t.threshold[j]]))
    assert np.isclose(pl[0], 0.5) and np.isclose(pr_[0], 0.5)   # on the boundary: 50/50
    far = t.threshold[j] + 10 * d[j]
    pl, pr_ = branch(j, np.array([far]))
    assert pr_[0] > 0.999 and pl[0] > 0.0                       # far: nearly hard, never exactly 0
    # fewer supporting samples -> larger scale (more uncertainty), same local spread
    n = pr.node_n_samples_[internal]
    small, large = internal[np.argmin(n)], internal[np.argmax(n)]
    unit = d / np.where(pr.node_feature_std_ > 0, pr.node_feature_std_, 1.0)
    assert unit[small] > unit[large]


def test_regression_soft_is_weighted_average_of_leaf_values():
    X, y = make_regression(n_samples=600, n_features=12, noise=10, random_state=1)
    est = SoftDecisionTreeRegressor(alpha=0.1, max_depth=6, random_state=0,
                                    inference_random_state=0).fit(X[:500], y[:500])
    leaf_vals = est.tree_.value[est.tree_.children_left == -1, 0, 0]
    p = est.set_params(n=50).predict(X[500:])
    assert (p >= leaf_vals.min() - 1e-9).all() and (p <= leaf_vals.max() + 1e-9).all()
    exact = est.predict_exact(X[500:])
    errs = [np.abs(est.set_params(n=n).predict(X[500:]) - exact).mean() for n in (10, 3000)]
    assert errs[1] < errs[0]
    runs = est.set_params(n=20).predict_runs(X[500:])
    assert np.allclose(runs.mean(1), est.predict(X[500:]))     # same seed -> same runs


def test_preprocessing_is_fitted_on_training_fold_only():
    train = pd.DataFrame({"num": [1.0, 2.0, np.nan, 100.0], "cat": ["a", "b", None, "a"],
                          "mostly_missing": [np.nan, np.nan, np.nan, 1.0]})
    test = pd.DataFrame({"num": [np.nan, 5.0], "cat": ["UNSEEN", "b"], "mostly_missing": [1.0, 2.0]})
    pre = FoldPreprocessor().fit(train)
    assert "mostly_missing" not in pre.kept_columns_            # decided on training data
    Z = pre.transform(test)
    assert Z[0, 0] == np.median([1.0, 2.0, 100.0])              # training median, not test
    names = list(pre.get_feature_names_out())
    cat_cols = [i for i, n in enumerate(names) if n.startswith("cat__")]
    assert np.all(Z[0, cat_cols] == 0.0)                         # unseen category -> all zeros
    assert Z.shape[1] == len(names) and np.isfinite(Z).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASSED", name)
