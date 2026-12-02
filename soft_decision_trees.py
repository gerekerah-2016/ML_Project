"""
Soft-split decision trees built on scikit-learn.

Training is the normal sklearn fit; only prediction is changed.

- SoftDecisionTreeClassifier (Task 1): at each split the sample goes the
  opposite way with probability alpha. The prediction is repeated n times
  and the class-probability vectors are averaged.
- SoftDecisionTreeRegressor (Task 2): same routing, averaging leaf means.
- ProbabilisticRoutingTreeClassifier / Regressor (Task 3): at split j,
  P(left | x) = Phi((t_j - x_f) / d_j) with d_j = sigma_j * sqrt(tau^2 + lam / N_j),
  where N_j is the number of training samples in the node and sigma_j the
  std of the split feature in the node. Each leaf is weighted by the product
  of the branch probabilities on its path (computed exactly, eps = 0).

With alpha = 0 (or tau = lam = 0) the predictions are the same as sklearn's.
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from scipy.special import ndtr  # standard normal CDF
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted

__all__ = [
    "SoftDecisionTreeClassifier",
    "SoftDecisionTreeRegressor",
    "ProbabilisticRoutingTreeClassifier",
    "ProbabilisticRoutingTreeRegressor",
]

_LEAF = -1  # sklearn marks leaves with children_left == -1


# ----------------------------------------------------------------------------
# Low-level helpers operating on a fitted sklearn ``tree_`` object
# ----------------------------------------------------------------------------
def _leaf_values_classifier(tree) -> np.ndarray:
    """(n_nodes, n_classes) class-probability vector stored in every node."""
    v = np.asarray(tree.value[:, 0, :], dtype=np.float64)
    s = v.sum(axis=1, keepdims=True)
    s[s == 0.0] = 1.0
    return v / s  # normalise (sklearn >=1.4 already stores fractions)


def _leaf_values_regressor(tree) -> np.ndarray:
    """(n_nodes, n_outputs) mean target stored in every node."""
    return np.asarray(tree.value[:, :, 0], dtype=np.float64)


def _goes_left(tree, X_rows_feat: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Hard split decision exactly as sklearn: x <= threshold  -> left.
    NaN values follow tree_.missing_go_to_left."""
    go_left = X_rows_feat <= tree.threshold[nodes]
    nan = np.isnan(X_rows_feat)
    if nan.any():
        go_left[nan] = tree.missing_go_to_left[nodes[nan]].astype(bool)
    return go_left


def _monte_carlo_leaves(tree, X: np.ndarray, alpha: float, n: int,
                        rng: np.random.RandomState, chunk_walkers: int = 2_000_000):
    """Route every sample ``n`` times through the tree with flip probability
    ``alpha`` at every split node.  Returns the reached leaf ids, shape (m, n).

    Each of the m*n "walkers" is an independent run of the modified prediction
    algorithm.  All walkers advance one level per loop iteration (vectorised).
    """
    left, right, feat = tree.children_left, tree.children_right, tree.feature
    m = X.shape[0]
    leaves = np.empty((m, n), dtype=np.int64)
    rows_per_chunk = max(1, chunk_walkers // n)
    for start in range(0, m, rows_per_chunk):
        stop = min(m, start + rows_per_chunk)
        Xc = X[start:stop]
        rows = np.repeat(np.arange(stop - start), n)          # walker -> sample
        node = np.zeros(rows.size, dtype=np.int64)            # all start at root
        active = np.flatnonzero(left[node] != _LEAF)
        while active.size:
            nd = node[active]
            go_left = _goes_left(tree, Xc[rows[active], feat[nd]], nd)
            if alpha > 0.0:
                flip = rng.random_sample(active.size) < alpha  # opposite direction
                go_left ^= flip
            node[active] = np.where(go_left, left[nd], right[nd])
            active = active[left[node[active]] != _LEAF]
        leaves[start:stop] = node.reshape(stop - start, n)
    return leaves


def _exact_leaf_mixture(tree, X: np.ndarray, node_values: np.ndarray,
                        branch_prob_fn, eps: float = 0.0) -> np.ndarray:
    """Weighted average of leaf values in which the weight of a leaf is the
    probability of reaching it:  w_leaf(x) = prod over the path of P(branch | x).

    ``branch_prob_fn(node, x_column)`` returns the pair (P(left), P(right)) for
    the samples at ``node``.  Both are returned by the caller (rather than
    computing 1 - P(left) here) so that tiny tail probabilities are not lost to
    cancellation.

    Exactness / numerics
    --------------------
    * eps = 0 (default): EXACT.  Every branch with a strictly positive weight is
      followed, so the result equals the full sum over all leaves up to floating
      point rounding.  Only weights that are exactly 0.0 in float64 (true value
      < ~1e-308, i.e. probability underflow) are dropped; their total
      contribution is below 1e-300 per sample.
    * eps > 0: optional APPROXIMATION.  Branches with weight <= eps are pruned;
      the discarded probability mass is at most eps * (number of pruned branches).
    * In both cases the result is divided by the total weight that reached the
      leaves, so the leaf weights of every sample sum to exactly one.  If (only
      theoretically) all mass underflowed, the sample falls back to the leaf of
      its hard path.
    """
    left, right, feat = tree.children_left, tree.children_right, tree.feature
    m = X.shape[0]
    out = np.zeros((m, node_values.shape[1]), dtype=np.float64)
    wsum = np.zeros(m, dtype=np.float64)
    stack = [(0, np.arange(m), np.ones(m))]
    while stack:
        node, idx, w = stack.pop()
        if left[node] == _LEAF:
            out[idx] += w[:, None] * node_values[node]
            wsum[idx] += w
            continue
        pl, pr = branch_prob_fn(node, X[idx, feat[node]])
        for child, wc in ((right[node], w * pr), (left[node], w * pl)):
            keep = wc > eps
            if keep.all():
                stack.append((child, idx, wc))
            elif keep.any():
                stack.append((child, idx[keep], wc[keep]))
    bad = wsum <= 0.0
    if bad.any():  # numerically impossible in practice; safe fallback
        hard_leaf = tree.apply(np.ascontiguousarray(X[bad], dtype=np.float32))
        out[bad], wsum[bad] = node_values[hard_leaf], 1.0
    return out / wsum[:, None]


def _training_node_statistics(tree, X: np.ndarray):
    """For every node: number of training samples and the standard deviation of
    the node's split feature among the training samples that reached it."""
    indicator = tree.decision_path(X).tocsc().astype(np.float64)  # (N, n_nodes)
    feat = tree.feature
    internal = np.flatnonzero(tree.children_left != _LEAF)
    n_nodes = tree.node_count
    counts = np.asarray(indicator.sum(axis=0)).ravel()
    local_std = np.zeros(n_nodes)
    Xd = np.nan_to_num(np.asarray(X, dtype=np.float64))
    S1 = (indicator.T @ Xd)          # (n_nodes, p) sums
    S2 = (indicator.T @ (Xd * Xd))   # (n_nodes, p) sums of squares
    f = feat[internal]
    cnt = np.maximum(counts[internal], 1.0)
    mean = S1[internal, f] / cnt
    var = np.maximum(S2[internal, f] / cnt - mean ** 2, 0.0)
    local_std[internal] = np.sqrt(var)
    return counts, local_std


def _check_single_output(est):
    if est.n_outputs_ != 1 and isinstance(est, DecisionTreeClassifier):
        raise NotImplementedError("Multi-output classification is not supported.")


# ----------------------------------------------------------------------------
# Programming Task 1 - soft-split classifier
# ----------------------------------------------------------------------------
class SoftDecisionTreeClassifier(DecisionTreeClassifier):
    """sklearn ``DecisionTreeClassifier`` with soft splits during inference.

    Parameters (in addition to all ``DecisionTreeClassifier`` parameters)
    ----------
    alpha : float in [0, 1], default=0.1
        Probability of being routed in the OPPOSITE direction of the split
        condition at each split node (1 - alpha: follow the condition).
    n : int >= 1, default=100
        Number of times the modified prediction is run for each sample; the
        resulting ``n`` probability vectors are averaged.
    inference_random_state : int, RandomState or None, default=None
        Seed of the random routing (kept separate from ``random_state`` that
        controls training, so training stays exactly as in sklearn).
    """

    _parameter_constraints: dict = {
        **DecisionTreeClassifier._parameter_constraints,
        "alpha": [Interval(Real, 0.0, 1.0, closed="both")],
        "n": [Interval(Integral, 1, None, closed="left")],
        "inference_random_state": ["random_state"],
    }

    def __init__(self, *, alpha=0.1, n=100, inference_random_state=None,
                 criterion="gini", splitter="best", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1,
                 min_weight_fraction_leaf=0.0, max_features=None,
                 random_state=None, max_leaf_nodes=None,
                 min_impurity_decrease=0.0, class_weight=None, ccp_alpha=0.0,
                 monotonic_cst=None):
        super().__init__(criterion=criterion, splitter=splitter,
                         max_depth=max_depth, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, random_state=random_state,
                         max_leaf_nodes=max_leaf_nodes,
                         min_impurity_decrease=min_impurity_decrease,
                         class_weight=class_weight, ccp_alpha=ccp_alpha,
                         monotonic_cst=monotonic_cst)
        self.alpha = alpha
        self.n = n
        self.inference_random_state = inference_random_state

    # fit() is inherited unchanged -> identical training procedure.

    def predict_proba_runs(self, X, n=None, check_input=True):
        """Return the per-run probability vectors, shape (m, n, n_classes).
        Useful for sensitivity analysis (mean over the first k runs equals a
        prediction with n = k)."""
        check_is_fitted(self)
        _check_single_output(self)
        X = self._validate_X_predict(X, check_input)
        n = self.n if n is None else int(n)
        rng = check_random_state(self.inference_random_state)
        leaves = _monte_carlo_leaves(self.tree_, X, float(self.alpha), n, rng)
        return _leaf_values_classifier(self.tree_)[leaves]

    def predict_proba(self, X, check_input=True):
        """Soft-split prediction: average of ``n`` randomly routed predictions."""
        check_is_fitted(self)
        _check_single_output(self)
        X = self._validate_X_predict(X, check_input)
        rng = check_random_state(self.inference_random_state)
        values = _leaf_values_classifier(self.tree_)
        leaves = _monte_carlo_leaves(self.tree_, X, float(self.alpha), int(self.n), rng)
        proba = np.zeros((X.shape[0], values.shape[1]))
        for r in range(leaves.shape[1]):          # average the n probability vectors
            proba += values[leaves[:, r]]
        return proba / leaves.shape[1]

    def predict_proba_exact(self, X, check_input=True):
        """Limit n -> infinity of ``predict_proba`` (exact expectation), computed
        analytically.  Used only to verify Monte-Carlo convergence."""
        check_is_fitted(self)
        X = self._validate_X_predict(X, check_input)
        tree, a = self.tree_, float(self.alpha)

        def branch_probs(node, x):
            follow_left = _goes_left(tree, x, np.full(x.shape, node))
            return np.where(follow_left, 1.0 - a, a), np.where(follow_left, a, 1.0 - a)

        return _exact_leaf_mixture(tree, X, _leaf_values_classifier(tree), branch_probs, eps=0.0)

    def predict(self, X, check_input=True):
        """Class with the highest soft-split probability."""
        proba = self.predict_proba(X, check_input)
        return self.classes_.take(np.argmax(proba, axis=1), axis=0)


# ----------------------------------------------------------------------------
# Programming Task 2 - soft-split regressor
# ----------------------------------------------------------------------------
class SoftDecisionTreeRegressor(DecisionTreeRegressor):
    """sklearn ``DecisionTreeRegressor`` with soft splits during inference.

    Each sample is routed ``n`` times; at every split it goes against the
    condition with probability ``alpha``.  The prediction is the mean of the
    ``n`` reached leaf values (leaf means of the training targets).
    """

    _parameter_constraints: dict = {
        **DecisionTreeRegressor._parameter_constraints,
        "alpha": [Interval(Real, 0.0, 1.0, closed="both")],
        "n": [Interval(Integral, 1, None, closed="left")],
        "inference_random_state": ["random_state"],
    }

    def __init__(self, *, alpha=0.1, n=100, inference_random_state=None,
                 criterion="squared_error", splitter="best", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1,
                 min_weight_fraction_leaf=0.0, max_features=None,
                 random_state=None, max_leaf_nodes=None,
                 min_impurity_decrease=0.0, ccp_alpha=0.0, monotonic_cst=None):
        super().__init__(criterion=criterion, splitter=splitter,
                         max_depth=max_depth, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, random_state=random_state,
                         max_leaf_nodes=max_leaf_nodes,
                         min_impurity_decrease=min_impurity_decrease,
                         ccp_alpha=ccp_alpha, monotonic_cst=monotonic_cst)
        self.alpha = alpha
        self.n = n
        self.inference_random_state = inference_random_state

    def predict_runs(self, X, n=None, check_input=True):
        """Per-run predictions, shape (m, n) (single output) or (m, n, n_outputs)."""
        check_is_fitted(self)
        X = self._validate_X_predict(X, check_input)
        n = self.n if n is None else int(n)
        rng = check_random_state(self.inference_random_state)
        leaves = _monte_carlo_leaves(self.tree_, X, float(self.alpha), n, rng)
        vals = _leaf_values_regressor(self.tree_)[leaves]      # (m, n, n_outputs)
        return vals[..., 0] if self.n_outputs_ == 1 else vals

    def predict(self, X, check_input=True):
        """Soft-split prediction: average of ``n`` randomly routed predictions."""
        runs = self.predict_runs(X, check_input=check_input)
        return runs.mean(axis=1)

    def predict_exact(self, X, check_input=True):
        """Analytic n -> infinity limit of ``predict``."""
        check_is_fitted(self)
        X = self._validate_X_predict(X, check_input)
        tree, a = self.tree_, float(self.alpha)

        def branch_probs(node, x):
            follow_left = _goes_left(tree, x, np.full(x.shape, node))
            return np.where(follow_left, 1.0 - a, a), np.where(follow_left, a, 1.0 - a)

        out = _exact_leaf_mixture(tree, X, _leaf_values_regressor(tree), branch_probs, eps=0.0)
        return out[:, 0] if self.n_outputs_ == 1 else out


# ----------------------------------------------------------------------------
# Programming Task 3 - uncertainty-aware leaf weighting
# ----------------------------------------------------------------------------
class _ProbabilisticRoutingMixin:
    """Shared logic: statistics collected after the (unchanged) sklearn fit and
    exact computation of distance- and support-aware leaf weights."""

    def _collect_statistics(self, X):
        """Read-only statistics of the fitted tree on its own training data:
        N_j and sigma_j (std of the split feature inside node j)."""
        X = self._validate_X_predict(X, check_input=True)  # float32, like sklearn
        self.node_n_samples_, self.node_feature_std_ = _training_node_statistics(self.tree_, X)

    def _node_scales(self):
        """d_j = sigma_j * sqrt(tau^2 + lam / N_j) for every split node."""
        tree = self.tree_
        d = self.node_feature_std_ * np.sqrt(
            self.tau ** 2 + self.lam / np.maximum(self.node_n_samples_, 1.0))
        d[tree.children_left == _LEAF] = 0.0
        return d

    def _p_left_fn(self):
        """Returns branch_probs(node, x) -> (P(left), P(right)), both computed
        directly with the normal CDF (accurate in the tails, no 1 - p)."""
        tree, d = self.tree_, self._node_scales()

        def branch_probs(node, x):
            hard = _goes_left(tree, x, np.full(x.shape, node)).astype(np.float64)
            if d[node] <= 0.0:
                return hard, 1.0 - hard
            z = (tree.threshold[node] - x) / d[node]
            pl, pr = ndtr(z), ndtr(-z)
            nan = np.isnan(x)
            if nan.any():  # missing values follow sklearn's learned direction
                pl[nan], pr[nan] = hard[nan], 1.0 - hard[nan]
            return pl, pr

        return branch_probs

    def leaf_weights(self, X):
        """Dense (m, n_leaves) matrix of leaf weights (rows sum to 1) and the
        corresponding leaf node ids.  For analysis/illustration only."""
        check_is_fitted(self)
        X = self._validate_X_predict(X, True)
        leaves = np.flatnonzero(self.tree_.children_left == _LEAF)
        onehot = np.zeros((self.tree_.node_count, leaves.size))
        onehot[leaves, np.arange(leaves.size)] = 1.0
        W = _exact_leaf_mixture(self.tree_, X, onehot, self._p_left_fn(), eps=self.eps)
        return W, leaves


class ProbabilisticRoutingTreeClassifier(_ProbabilisticRoutingMixin, DecisionTreeClassifier):
    """Task 3: decision tree classifier whose prediction weighs ALL leaves by the
    exact probability of reaching them under Gaussian uncertainty of both the
    sample's feature value (std ``tau * sigma_j``, i.e. relative to the node's
    local spread of the split feature) and the split threshold (variance
    ``lam * sigma_j^2 / N_j``: fewer supporting samples -> more uncertainty).

    tau = lam = 0 recovers the standard sklearn tree exactly.
    """

    _parameter_constraints: dict = {
        **DecisionTreeClassifier._parameter_constraints,
        "tau": [Interval(Real, 0.0, None, closed="left")],
        "lam": [Interval(Real, 0.0, None, closed="left")],
        "eps": [Interval(Real, 0.0, 1.0, closed="both")],
    }

    def __init__(self, *, tau=0.1, lam=1.0, eps=0.0,
                 criterion="gini", splitter="best", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1,
                 min_weight_fraction_leaf=0.0, max_features=None,
                 random_state=None, max_leaf_nodes=None,
                 min_impurity_decrease=0.0, class_weight=None, ccp_alpha=0.0,
                 monotonic_cst=None):
        super().__init__(criterion=criterion, splitter=splitter,
                         max_depth=max_depth, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, random_state=random_state,
                         max_leaf_nodes=max_leaf_nodes,
                         min_impurity_decrease=min_impurity_decrease,
                         class_weight=class_weight, ccp_alpha=ccp_alpha,
                         monotonic_cst=monotonic_cst)
        self.tau = tau
        self.lam = lam
        self.eps = eps

    def fit(self, X, y, sample_weight=None, check_input=True):
        super().fit(X, y, sample_weight=sample_weight, check_input=check_input)  # unchanged
        _check_single_output(self)
        self._collect_statistics(X)  # read-only statistics of the fitted tree
        return self

    def predict_proba(self, X, check_input=True):
        check_is_fitted(self)
        X = self._validate_X_predict(X, check_input)
        return _exact_leaf_mixture(self.tree_, X, _leaf_values_classifier(self.tree_),
                                   self._p_left_fn(), eps=self.eps)

    def predict(self, X, check_input=True):
        proba = self.predict_proba(X, check_input)
        return self.classes_.take(np.argmax(proba, axis=1), axis=0)


class ProbabilisticRoutingTreeRegressor(_ProbabilisticRoutingMixin, DecisionTreeRegressor):
    """Regression counterpart of ``ProbabilisticRoutingTreeClassifier`` (bonus)."""

    _parameter_constraints: dict = {
        **DecisionTreeRegressor._parameter_constraints,
        "tau": [Interval(Real, 0.0, None, closed="left")],
        "lam": [Interval(Real, 0.0, None, closed="left")],
        "eps": [Interval(Real, 0.0, 1.0, closed="both")],
    }

    def __init__(self, *, tau=0.1, lam=1.0, eps=0.0,
                 criterion="squared_error", splitter="best", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1,
                 min_weight_fraction_leaf=0.0, max_features=None,
                 random_state=None, max_leaf_nodes=None,
                 min_impurity_decrease=0.0, ccp_alpha=0.0, monotonic_cst=None):
        super().__init__(criterion=criterion, splitter=splitter,
                         max_depth=max_depth, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, random_state=random_state,
                         max_leaf_nodes=max_leaf_nodes,
                         min_impurity_decrease=min_impurity_decrease,
                         ccp_alpha=ccp_alpha, monotonic_cst=monotonic_cst)
        self.tau = tau
        self.lam = lam
        self.eps = eps

    def fit(self, X, y, sample_weight=None, check_input=True):
        super().fit(X, y, sample_weight=sample_weight, check_input=check_input)
        self._collect_statistics(X)
        return self

    def predict(self, X, check_input=True):
        check_is_fitted(self)
        X = self._validate_X_predict(X, check_input)
        out = _exact_leaf_mixture(self.tree_, X, _leaf_values_regressor(self.tree_),
                                  self._p_left_fn(), eps=self.eps)
        return out[:, 0] if self.n_outputs_ == 1 else out
