"""
make_report_assets.py - turns the per-fold CSVs in ./results into
  * results/RESULTS_TABLE_required_format.csv   (Dataset, Method, Alpha, n, Evaluation metric, Evaluation Value)
  * results/SENSITIVITY_required_format.csv      (all alpha x n and tau x lambda settings, same structure)
  * results/summary_mean_std.csv                 (mean and std over the 10 CV folds)
  * results/statistical_tests.csv                (corrected resampled t-tests)
  * results/report_data.json                     (EVERY number used by the report text/tables)
  * results/qa_checks.txt                        (automated methodology checks)
  * figures/*.png
  * with --render, the Word and PDF reports
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm, wilcoxon  # noqa: E402

from data_loading import CLASSIFICATION_DATASETS, REGRESSION_DATASETS  # noqa: E402
from experiment_utils import DEFAULT_ALPHA, DEFAULT_N, corrected_ttest  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="also build the Word and PDF reports")
    args = parser.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
METHODS = ["Original DT", "Soft DT", "Soft DT (tuned alpha)", "Improved Soft DT"]
COLORS = {"Original DT": "#7f7f7f", "Soft DT": "#1f77b4", "Soft DT (tuned alpha)": "#9ecae1",
          "Improved Soft DT": "#d62728"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})


def _load(prefix, kind):
    files = sorted(glob.glob(os.path.join(RES, f"{prefix}_*_{kind}.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _order(df, names):
    df["Dataset"] = pd.Categorical(df["Dataset"], categories=list(names), ordered=True)
    if "Method" in df:
        df["Method"] = pd.Categorical(df["Method"], categories=METHODS, ordered=True)
    return df


clf = _order(_load("clf", "main_folds"), CLASSIFICATION_DATASETS)
reg = _order(_load("reg", "main_folds"), REGRESSION_DATASETS)
clf_s1 = _order(_load("clf", "sensitivity_alpha_n"), CLASSIFICATION_DATASETS)
reg_s1 = _order(_load("reg", "sensitivity_alpha_n"), REGRESSION_DATASETS)
clf_s3 = _order(_load("clf", "sensitivity_tau_lambda"), CLASSIFICATION_DATASETS)
reg_s3 = _order(_load("reg", "sensitivity_tau_lambda"), REGRESSION_DATASETS)
CLF_M, REG_M = ["Accuracy", "AUC"], ["MSE", "MAE", "R2"]


# --------------------------------------------------------------------------
# 1. Summary tables
# --------------------------------------------------------------------------
def _fmt_param(series):
    vals = series.dropna()
    if vals.empty:
        return "NA"
    mode = vals.mode().iloc[0]
    return f"{mode:g}" if vals.nunique() == 1 else f"tuned (mode {mode:g})"


def required_rows(df, metrics):
    rows = []
    for (ds, meth), g in df.groupby(["Dataset", "Method"], observed=True):
        if meth == "Improved Soft DT":
            alpha = f"NA (tau={_fmt_param(g['Tau'])}, lambda={_fmt_param(g['Lambda'])})"
            n = "NA (exact)"
        elif meth == "Original DT":
            alpha, n = "NA", "NA"
        else:
            alpha, n = _fmt_param(g["Alpha"]), _fmt_param(g["n"])
        for m in metrics:
            rows.append({"Dataset": ds, "Method": meth, "Alpha": alpha, "n": n,
                         "Evaluation metric": m, "Evaluation Value": round(g[m].mean(), 4),
                         "Std over folds": round(g[m].std(ddof=1), 4)})
    return rows


req = pd.DataFrame(required_rows(clf, CLF_M) + required_rows(reg, REG_M))
req.drop(columns=["Std over folds"]).to_csv(os.path.join(RES, "RESULTS_TABLE_required_format.csv"), index=False)
req.to_csv(os.path.join(RES, "summary_mean_std.csv"), index=False)

# sensitivity results in the required structure
sens_rows = []
for df, metrics in ((clf_s1, CLF_M), (reg_s1, REG_M)):
    g = df.groupby(["Dataset", "Alpha", "n"], observed=True)[metrics].mean().reset_index()
    for _, r in g.iterrows():
        for m in metrics:
            sens_rows.append({"Dataset": r["Dataset"], "Method": "Soft DT", "Alpha": r["Alpha"],
                              "n": "inf (exact)" if np.isinf(r["n"]) else int(r["n"]),
                              "Evaluation metric": m, "Evaluation Value": round(r[m], 4)})
for df, metrics in ((clf_s3, CLF_M), (reg_s3, REG_M)):
    g = df.groupby(["Dataset", "Tau", "Lambda"], observed=True)[metrics].mean().reset_index()
    for _, r in g.iterrows():
        for m in metrics:
            sens_rows.append({"Dataset": r["Dataset"], "Method": f"Improved Soft DT (tau={r['Tau']:g}, lambda={r['Lambda']:g})",
                              "Alpha": "NA", "n": "NA (exact)", "Evaluation metric": m,
                              "Evaluation Value": round(r[m], 4)})
pd.DataFrame(sens_rows).to_csv(os.path.join(RES, "SENSITIVITY_required_format.csv"), index=False)


# --------------------------------------------------------------------------
# 2. Statistical tests (corrected resampled t-test, 10 paired folds)
# --------------------------------------------------------------------------
def tests(df, metrics, pairs, higher_better):
    out = []
    for ds, g in df.groupby("Dataset", observed=True):
        piv = {m: g.pivot_table(index=["Repeat", "Fold"], columns="Method", values=m, observed=True)
               for m in metrics}
        n_tr, n_te = g["n_train"].iloc[0], g["n_test"].iloc[0]
        for a, b in pairs:
            for m in metrics:
                d = (piv[m][a] - piv[m][b]).to_numpy()
                t, p = corrected_ttest(d, n_tr, n_te)
                better = d.mean() > 0 if higher_better[m] else d.mean() < 0
                out.append({"Dataset": ds, "Comparison": f"{a} vs {b}", "Metric": m,
                            "Mean difference": d.mean(), "t": t, "p-value": p,
                            "Wins (of 10 folds)": int((d > 0).sum() if higher_better[m] else (d < 0).sum()),
                            "A better": bool(better), "Significant (p<0.05)": bool(p < 0.05)})
    return out


PAIRS = [("Soft DT", "Original DT"), ("Improved Soft DT", "Original DT"),
         ("Improved Soft DT", "Soft DT"), ("Improved Soft DT", "Soft DT (tuned alpha)")]
HB = {"Accuracy": True, "AUC": True, "MSE": False, "MAE": False, "R2": True}
st = pd.DataFrame(tests(clf, CLF_M, PAIRS, HB) + tests(reg, ["MSE", "R2"], PAIRS, HB))


def holm(p):
    """Holm-Bonferroni step-down adjustment (controls the family-wise error)."""
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i])); adj[i] = running
    return adj


# family = one comparison x one metric across the 6 datasets of a task
st["Holm-adjusted p"] = np.nan
for (cmp_, met), g in st.groupby(["Comparison", "Metric"]):
    st.loc[g.index, "Holm-adjusted p"] = holm(g["p-value"].to_numpy())
st["Significant after Holm"] = st["Holm-adjusted p"] < 0.05
st.to_csv(os.path.join(RES, "statistical_tests.csv"), index=False)

# across-dataset test (one paired value per dataset; n = 6, so low power:
# the smallest attainable two-sided p-value is 2/64 = 0.031)
across = []
for task, df, metrics in (("classification", clf, CLF_M), ("regression", reg, ["MSE", "R2"])):
    means = df.groupby(["Dataset", "Method"], observed=True)[metrics].mean()
    for a, b in PAIRS:
        for m in metrics:
            d = np.array([means.loc[(ds, a), m] - means.loc[(ds, b), m] for ds in df["Dataset"].cat.categories])
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            better = int((d > 0).sum() if HB[m] else (d < 0).sum())
            across.append({"Task": task, "Comparison": f"{a} vs {b}", "Metric": m,
                           "Datasets where A better": f"{better}/6", "Wilcoxon p (across datasets)": p})
across = pd.DataFrame(across)
across.to_csv(os.path.join(RES, "statistical_tests_across_datasets.csv"), index=False)

# --------------------------------------------------------------------------
# QA checks of the experimental methodology (written to results/qa_checks.txt)
# --------------------------------------------------------------------------
qa = []
for task, df, names in (("clf", clf, CLASSIFICATION_DATASETS), ("reg", reg, REGRESSION_DATASETS)):
    for ds in names:
        g = df[df.Dataset == ds]
        cnt = g.groupby("Method", observed=True).size()
        qa.append((f"{task}/{ds}: every method has 10 outer folds", bool((cnt == 10).all() and len(cnt) == 4)))
        same = g.groupby(["Repeat", "Fold"])["FoldHash"].nunique().max() == 1
        qa.append((f"{task}/{ds}: all methods evaluated on identical outer test folds", bool(same)))
        qa.append((f"{task}/{ds}: > 1000 samples ({int(g.n_train.iloc[0] + g.n_test.iloc[0])})",
                   bool(g.n_train.iloc[0] + g.n_test.iloc[0] > 1000)))
        qa.append((f"{task}/{ds}: > 10 features after preprocessing (min over folds {int(g.n_features.min())})",
                   bool(g.n_features.min() > 10)))
for s1, task in ((clf_s1, "clf"), (reg_s1, "reg")):
    grid = s1.groupby(["Dataset", "Alpha", "n"], observed=True).size()
    qa.append((f"{task}: alpha x n sensitivity complete (10 alphas x 10 n-values x 10 folds per dataset)",
               bool(len(grid) == 6 * 10 * 10 and (grid == 10).all())))
for s3, task in ((clf_s3, "clf"), (reg_s3, "reg")):
    grid = s3.groupby(["Dataset", "Tau", "Lambda"], observed=True).size()
    qa.append((f"{task}: tau x lambda sensitivity complete", bool(len(grid) == 6 * 32 and (grid == 10).all())))
with open(os.path.join(RES, "qa_checks.txt"), "w") as f:
    for msg, ok in qa:
        f.write(f"[{'PASS' if ok else 'FAIL'}] {msg}\n")
assert all(ok for _, ok in qa), "QA check failed - see results/qa_checks.txt"
diag = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, "clf_*_task3_diagnostics.csv")))])


# --------------------------------------------------------------------------
# 3. Figures
# --------------------------------------------------------------------------
def fig_concept():
    """Compare the methods at the same threshold and two node sample sizes."""
    x = np.linspace(-2, 2, 600)
    fig, ax = plt.subplots(figsize=(6.7, 1.85), layout="constrained")
    ax.step(x, (x <= 0).astype(float), where="post", color="#6f777b", lw=1.6, label="Hard tree")
    ax.step(x, np.where(x <= 0, 0.9, 0.1), where="post", color="#bb7624", lw=1.6,
            label="Fixed soft tree")
    for count, style in ((500, "-"), (5, "--")):
        scale = np.sqrt(0.3 ** 2 + 4 / count)
        ax.plot(x, norm.cdf(-x / scale), color="#126473", lw=2.0, ls=style,
                label=f"Adaptive, {count} training cases")
    ax.set(xlabel="Distance from the split (local standard deviations)",
           ylabel="Chance of going left", xlim=(-2, 2), ylim=(-0.03, 1.03),
           xticks=[-2, -1, 0, 1, 2], yticks=[0, 0.5, 1], yticklabels=["0%", "50%", "100%"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    fig.savefig(os.path.join(FIG, "fig0_routing_probability.png"), dpi=200)
    plt.close(fig)


def fig_alpha(s1, main, metrics, prefix, ylabels):
    names = list(s1["Dataset"].cat.categories)
    fig, axes = plt.subplots(len(metrics), len(names), figsize=(2.15 * len(names), 2.0 * len(metrics) + 0.4),
                             squeeze=False)
    for j, ds in enumerate(names):
        g = s1[(s1.Dataset == ds) & (s1.n == DEFAULT_N)].groupby("Alpha")[metrics].agg(["mean", "std"])
        base = main[(main.Dataset == ds) & (main.Method == "Original DT")][metrics].mean()
        for i, m in enumerate(metrics):
            ax = axes[i, j]
            ax.errorbar(g.index, g[(m, "mean")], yerr=g[(m, "std")], color=COLORS["Soft DT"], marker="o",
                        ms=3, lw=1.3, capsize=2, label=f"Soft DT (n={DEFAULT_N})")
            ax.axhline(base[m], color=COLORS["Original DT"], ls="--", lw=1.2, label="Original DT")
            ax.axvline(DEFAULT_ALPHA, color="k", ls=":", lw=0.8)
            if i == 0:
                ax.set_title(ds, fontsize=8.5)
            if j == 0:
                ax.set_ylabel(ylabels[m])
            if i == len(metrics) - 1:
                ax.set_xlabel("alpha")
            ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=6.5, loc="best")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{prefix}_sensitivity_alpha.png")); plt.close(fig)


def fig_n(s1, main, metrics, prefix, ylabels):
    names = list(s1["Dataset"].cat.categories)
    fig, axes = plt.subplots(len(metrics), len(names), figsize=(2.15 * len(names), 2.0 * len(metrics) + 0.4),
                             squeeze=False)
    for j, ds in enumerate(names):
        sub = s1[(s1.Dataset == ds)]
        base = main[(main.Dataset == ds) & (main.Method == "Original DT")][metrics].mean()
        for i, m in enumerate(metrics):
            ax = axes[i, j]
            for a, c in ((0.05, "#6baed6"), (0.1, "#08519c"), (0.2, "#41ab5d")):
                g = sub[(sub.Alpha == a) & np.isfinite(sub.n)].groupby("n")[m].mean()
                ex = sub[(sub.Alpha == a) & np.isinf(sub.n)][m].mean()
                ax.plot(g.index, g.values, marker="o", ms=2.5, color=c, lw=1.2, label=f"alpha={a}")
                ax.axhline(ex, color=c, lw=0.8, ls="-.")
            ax.axhline(base[m], color=COLORS["Original DT"], ls="--", lw=1.2, label="Original DT")
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(ds, fontsize=8.5)
            if j == 0:
                ax.set_ylabel(ylabels[m])
            if i == len(metrics) - 1:
                ax.set_xlabel("n (log scale)")
            ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=6, loc="best")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{prefix}_sensitivity_n.png")); plt.close(fig)


def fig_heat(s1, main, metric, prefix, relative, title):
    """Average over datasets of the change vs Original DT, for each (alpha, n)."""
    base = main[main.Method == "Original DT"].groupby("Dataset", observed=True)[metric].mean()
    g = s1.groupby(["Dataset", "Alpha", "n"], observed=True)[metric].mean().reset_index()
    g["delta"] = g.apply(lambda r: (r[metric] / base[r["Dataset"]] - 1) * 100 if relative
                         else r[metric] - base[r["Dataset"]], axis=1)
    H = g.groupby(["Alpha", "n"])["delta"].mean().unstack("n")
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    vmax = np.nanmax(np.abs(H.values))
    if relative:
        vmax = min(vmax, 50.0)  # keep the informative range visible (extreme alphas saturate)
    im = ax.imshow(H.values, cmap="RdBu_r" if relative else "RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(H.shape[1]), ["inf" if np.isinf(c) else int(c) for c in H.columns])
    ax.set_yticks(range(H.shape[0]), [f"{a:g}" for a in H.index])
    ax.set_xlabel("n"); ax.set_ylabel("alpha"); ax.grid(False)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax.text(j, i, f"{H.values[i, j]:+.1f}" if relative else f"{H.values[i, j]:+.3f}",
                    ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.85)
    ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{prefix}_heatmap_{metric}.png")); plt.close(fig)


def fig_methods(main, metrics, prefix, ylabels, relative_to_original=False):
    names = list(main["Dataset"].cat.categories)
    fig, axes = plt.subplots(1, len(metrics), figsize=(max(3.6 * len(metrics), 6.4), 2.9), squeeze=False)
    w = 0.2
    for i, m in enumerate(metrics):
        ax = axes[0, i]
        for k, meth in enumerate(METHODS):
            vals, errs = [], []
            for ds in names:
                g = main[(main.Dataset == ds) & (main.Method == meth)][m]
                if relative_to_original:
                    b = main[(main.Dataset == ds) & (main.Method == "Original DT")][m].to_numpy()
                    r = g.to_numpy() / b
                    vals.append(r.mean()); errs.append(r.std(ddof=1))
                else:
                    vals.append(g.mean()); errs.append(g.std(ddof=1))
            ax.bar(np.arange(len(names)) + (k - 1.5) * w, vals, w, yerr=errs, capsize=1.5,
                   color=COLORS[meth], label=meth, error_kw={"lw": 0.7})
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(ylabels[m])
        lo = min(p.get_height() for p in ax.patches)
        ax.set_ylim(max(0, lo - 0.08) if not relative_to_original else 0, None)
    axes[0, 0].legend(fontsize=6.5, loc="lower left" if not relative_to_original else "upper left", ncol=1 if not relative_to_original else 2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{prefix}_method_comparison.png")); plt.close(fig)


def fig_tau(s3, main, metrics, prefix, ylabels, relative):
    base = main[main.Method == "Original DT"].groupby("Dataset", observed=True)[metrics].mean()
    fig, axes = plt.subplots(1, len(metrics), figsize=(max(3.4 * len(metrics), 5.0), 2.8), squeeze=False)
    g = s3.groupby(["Dataset", "Tau", "Lambda"], observed=True)[metrics].mean().reset_index()
    for i, m in enumerate(metrics):
        g["d"] = g.apply(lambda r: (r[m] / base.loc[r["Dataset"], m] - 1) * 100 if relative
                         else r[m] - base.loc[r["Dataset"], m], axis=1)
        H = g.groupby(["Lambda", "Tau"])["d"].mean().unstack("Tau")
        ax = axes[0, i]
        for lam, c in zip(H.index, ["#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]):
            ax.plot(H.columns, H.loc[lam], marker="o", ms=3, color=c, label=f"lambda={lam:g}")
        ax.axhline(0, color=COLORS["Original DT"], ls="--", lw=1)
        ax.set_xscale("log"); ax.set_xlabel("tau (log scale)")
        ax.set_ylabel(ylabels[m])
    axes[0, 0].legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{prefix}_sensitivity_tau_lambda.png")); plt.close(fig)


fig_concept()
fig_alpha(clf_s1, clf, CLF_M, "task1", {"Accuracy": "Accuracy", "AUC": "AUC"})
fig_n(clf_s1, clf, CLF_M, "task1", {"Accuracy": "Accuracy", "AUC": "AUC"})
fig_heat(clf_s1, clf, "AUC", "task1", False, "Task 1: mean change in AUC vs Original DT (avg. over 6 datasets)")
fig_heat(clf_s1, clf, "Accuracy", "task1", False, "Task 1: mean change in accuracy vs Original DT (avg. over 6 datasets)")
fig_alpha(reg_s1, reg, ["MSE", "R2"], "task2", {"MSE": "MSE", "R2": "R^2"})
fig_n(reg_s1, reg, ["MSE", "R2"], "task2", {"MSE": "MSE", "R2": "R^2"})
fig_heat(reg_s1, reg, "MSE", "task2", True, "Task 2: mean % change in MSE vs Original DT (negative = better)")
fig_methods(clf, CLF_M, "task3_clf", {"Accuracy": "Accuracy", "AUC": "AUC"})
fig_methods(reg, ["MSE"], "task2_reg", {"MSE": "MSE relative to Original DT"}, relative_to_original=True)
fig_tau(clf_s3, clf, CLF_M, "task3", {"Accuracy": "Change in accuracy vs Original", "AUC": "Change in AUC vs Original"}, False)
fig_tau(reg_s3, reg, ["MSE"], "task3_reg", {"MSE": "% change in MSE vs Original"}, True)


# --------------------------------------------------------------------------
# 4. JSON with everything the report needs
# --------------------------------------------------------------------------
def mean_std(df, metrics):
    g = df.groupby(["Dataset", "Method"], observed=True)[metrics].agg(["mean", "std"])
    out = {}
    for (ds, meth), r in g.iterrows():
        out.setdefault(ds, {})[meth] = {m: [r[(m, "mean")], r[(m, "std")]] for m in metrics}
    return out


def selected(df):
    out = {}
    for ds, g in df.groupby("Dataset", observed=True):
        t = g[g.Method == "Soft DT (tuned alpha)"]["Alpha"]
        i = g[g.Method == "Improved Soft DT"]
        out[ds] = {"alpha": t.value_counts().to_dict(),
                   "tau_lambda": i.groupby(["Tau", "Lambda"]).size().sort_values(ascending=False).to_dict()}
        out[ds] = {"alpha": {f"{k:g}": int(v) for k, v in out[ds]["alpha"].items()},
                   "tau_lambda": {f"tau={k[0]:g}, lambda={k[1]:g}": int(v) for k, v in out[ds]["tau_lambda"].items()}}
    return out


def best_alpha_n(s1, metric, higher):
    g = s1.groupby(["Dataset", "Alpha", "n"], observed=True)[metric].mean().reset_index()
    out = {}
    for ds, gg in g.groupby("Dataset", observed=True):
        r = gg.loc[gg[metric].idxmax() if higher else gg[metric].idxmin()]
        out[ds] = {"alpha": float(r["Alpha"]), "n": "inf" if np.isinf(r["n"]) else int(r["n"]), metric: float(r[metric])}
    return out


def times(df):
    return {m: float(v) for m, v in df.groupby("Method", observed=True)["PredictTime"].mean().dropna().items()}


def info(loaders, task):
    out = {}
    for name, fn in loaders.items():
        X, y = fn()
        out[name] = {"n": int(X.shape[0]), "p_raw": int(X.shape[1])}
        if task == "clf":
            out[name]["classes"] = int(len(np.unique(y)))
            out[name]["minority_share"] = float(np.bincount(y).min() / len(y))
    return out


report = {
    "clf": mean_std(clf, CLF_M), "reg": mean_std(reg, REG_M),
    "clf_selected": selected(clf), "reg_selected": selected(reg),
    "clf_best_auc": best_alpha_n(clf_s1, "AUC", True), "clf_best_acc": best_alpha_n(clf_s1, "Accuracy", True),
    "reg_best_mse": best_alpha_n(reg_s1, "MSE", False),
    "clf_times": times(clf), "reg_times": times(reg),
    "tests": st.to_dict(orient="records"),
    "required_table": req.to_dict(orient="records"),
    "clf_info": info(CLASSIFICATION_DATASETS, "clf"), "reg_info": info(REGRESSION_DATASETS, "reg"),
}
# averaged sensitivity curves (for text)
for key, s1, ms in (("clf_alpha_curve", clf_s1, CLF_M), ("reg_alpha_curve", reg_s1, ["MSE", "R2"])):
    g = s1[s1.n == DEFAULT_N].groupby(["Dataset", "Alpha"], observed=True)[ms].mean()
    report[key] = {f"{ds}|{a:g}": {m: float(g.loc[(ds, a), m]) for m in ms} for ds, a in g.index}
for key, s1, ms in (("clf_n_curve", clf_s1, CLF_M), ("reg_n_curve", reg_s1, ["MSE", "R2"])):
    g = s1[s1.Alpha == DEFAULT_ALPHA].groupby(["Dataset", "n"], observed=True)[ms].mean()
    report[key] = {f"{ds}|{n:g}": {m: float(g.loc[(ds, n), m]) for m in ms} for ds, n in g.index}
# ---------------- facts used by the narrative (all computed from the CSVs) ----------------
F = {}
def _heat(s1, main, metric, rel):
    base = main[main.Method == "Original DT"].groupby("Dataset", observed=True)[metric].mean()
    g = s1.groupby(["Dataset", "Alpha", "n"], observed=True)[metric].mean().reset_index()
    g["d"] = [(r[metric] / base[r["Dataset"]] - 1) * 100 if rel else r[metric] - base[r["Dataset"]] for _, r in g.iterrows()]
    return g.groupby(["Alpha", "n"])["d"].mean()
hA, hC, hM = _heat(clf_s1, clf, "AUC", False), _heat(clf_s1, clf, "Accuracy", False), _heat(reg_s1, reg, "MSE", True)
F["heat_auc_default"] = hA.loc[(0.1, 100)]; F["heat_acc_default"] = hC.loc[(0.1, 100)]
F["heat_auc_best"] = hA.max(); F["heat_auc_best_at"] = "alpha = %g, n = %s" % (hA.idxmax()[0], "∞" if np.isinf(hA.idxmax()[1]) else int(hA.idxmax()[1]))
F["heat_acc_best"] = hC.max(); F["heat_acc_best_at"] = "alpha = %g, n = %s" % (hC.idxmax()[0], "∞" if np.isinf(hC.idxmax()[1]) else int(hC.idxmax()[1]))
F["heat_mse_default"] = hM.loc[(0.1, 100)]; F["heat_mse_best"] = hM.min()
F["heat_mse_best_at"] = "alpha = %g, n = %s" % (hM.idxmin()[0], "∞" if np.isinf(hM.idxmin()[1]) else int(hM.idxmin()[1]))
F["heat_mse_n1_a001"] = hM.loc[(0.01, 1)]; F["heat_mse_n1_a01"] = hM.loc[(0.1, 1)]
F["heat_auc_n1_a01"] = hA.loc[(0.1, 1)]; F["heat_acc_n1_a01"] = hC.loc[(0.1, 1)]
for key, s1, m, hi in (("clf_auc", clf_s1, "AUC", True), ("reg_mse", reg_s1, "MSE", False)):
    g = s1[s1.n == DEFAULT_N].groupby(["Dataset", "Alpha"], observed=True)[m].mean()
    for ds in s1["Dataset"].cat.categories:
        gg = g.loc[ds]
        F[f"best_alpha_n100_{key}|{ds}"] = float(gg.idxmax() if hi else gg.idxmin())
for ds in CLASSIFICATION_DATASETS:
    g = clf_s1[(clf_s1.Dataset == ds) & (clf_s1.Alpha == DEFAULT_ALPHA)].groupby("n")["AUC"].mean()
    F[f"auc_n100|{ds}"], F[f"auc_ninf|{ds}"], F[f"auc_n1|{ds}"] = g.loc[100], g.loc[np.inf], g.loc[1]
g3 = clf_s3.groupby(["Dataset", "Tau", "Lambda"], observed=True)[CLF_M].mean().reset_index()
base = clf[clf.Method == "Original DT"].groupby("Dataset", observed=True)[CLF_M].mean()
for m in CLF_M:
    g3["d_" + m] = [r[m] - base.loc[r["Dataset"], m] for _, r in g3.iterrows()]
T3 = g3.groupby(["Tau", "Lambda"])[["d_Accuracy", "d_AUC"]].mean()
F["t3_auc_gain_lam0_tau002"] = T3.loc[(0.02, 0.0), "d_AUC"]; F["t3_auc_gain_lam16_tau002"] = T3.loc[(0.02, 16.0), "d_AUC"]
F["t3_acc_gain_lam16_tau03"] = T3.loc[(0.3, 16.0), "d_Accuracy"]; F["t3_acc_gain_tau1"] = T3.xs(1.0, level="Tau")["d_Accuracy"].mean()
F["t3_n_settings_both_better"] = int(((T3.d_Accuracy > 0) & (T3.d_AUC > 0)).sum()); F["t3_n_settings"] = int(len(T3))
dmean = diag.groupby("Dataset")[["EffLeaves_median", "HardLeafWeight_mean", "FracUncertainDecisions_u>0.05",
                                 "MeanU_N<=20", "MeanU_N>=200", "Spearman_u_vs_distance", "Spearman_u_vs_Nj"]].mean()
report_diag = {ds: {k: float(v) for k, v in r.items()} for ds, r in dmean.iterrows()}
F["diag_rho_dist_mean"] = dmean["Spearman_u_vs_distance"].mean(); F["diag_rho_N_mean"] = dmean["Spearman_u_vs_Nj"].mean()
F["diag_u_small_mean"] = dmean["MeanU_N<=20"].mean(); F["diag_u_large_mean"] = dmean["MeanU_N>=200"].mean()
F["diag_eff_min"] = dmean["EffLeaves_median"].min(); F["diag_eff_max"] = dmean["EffLeaves_median"].max()
F["diag_hard_min"] = dmean["HardLeafWeight_mean"].min(); F["diag_hard_max"] = dmean["HardLeafWeight_mean"].max()
wdf, _ = CLASSIFICATION_DATASETS["WineQuality-7cls"]()
F["wine_dup_rows"] = int(wdf.duplicated().sum()); F["wine_dup_share"] = float(wdf.duplicated().mean())
for ds in CLASSIFICATION_DATASETS:
    _, yy = CLASSIFICATION_DATASETS[ds]()
    F[f"majority|{ds}"] = float(np.bincount(yy).max() / len(yy))
# worked example used in Section 11.2: Digits, AUC, Improved Soft DT vs Soft DT (naive vs corrected t)
from scipy import stats as _st
_g = clf[clf.Dataset == "Digits-10cls"].pivot_table(index=["Repeat", "Fold"], columns="Method", values="AUC", observed=True)
_d = (_g["Improved Soft DT"] - _g["Soft DT"]).to_numpy()
_g0 = clf[clf.Dataset == "Digits-10cls"]
F["ex_t_naive"] = float(_st.ttest_rel(_g["Improved Soft DT"], _g["Soft DT"]).statistic)
F["ex_t_corrected"] = corrected_ttest(_d, _g0.n_train.iloc[0], _g0.n_test.iloc[0])[0]
report["facts"] = {k: (float(v) if not isinstance(v, str) else v) for k, v in F.items()}
report["diagnostics"] = report_diag
report["across"] = across.to_dict(orient="records")
report["qa"] = [{"check": m, "ok": ok} for m, ok in qa]
report["n_features"] = {ds: int(g.n_features.median()) for ds, g in pd.concat([clf, reg]).groupby("Dataset", observed=True)}
with open(os.path.join(RES, "report_data.json"), "w") as f:
    json.dump(report, f, indent=1, default=float)
print("assets written")

if __name__ == "__main__" and args.render:
    from render_report import render_report
    render_report()
