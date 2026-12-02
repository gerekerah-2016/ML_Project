# Assignment 1 – Soft-Split Decision Trees

Students: **Gebreslassie Teklu Reda (ID: 850170440)** and **Gilad Sarusi (ID: ___________)**  
Ben-Gurion University of the Negev, Faculty of Computer and Information Science - Machine Learning  
GitHub repository: https://github.com/gerekerah-2016/ML_Project

Report: `Report_Gebreslassie_Teklu_Reda_850170440_Gilad_Sarusi.pdf` (also .docx).

## Contents

| File / folder | Purpose |
|---|---|
| `soft_decision_trees.py` | All model code. `SoftDecisionTreeClassifier` (Task 1), `SoftDecisionTreeRegressor` (Task 2), `ProbabilisticRoutingTreeClassifier` (Task 3) and `ProbabilisticRoutingTreeRegressor` (Task-3 idea applied to regression). Each subclasses the corresponding scikit-learn tree, keeps `fit` unchanged and overrides only the inference functions (`predict_proba` / `predict`). |
| `data_loading.py` | Raw loaders (Adult: fixed stratified subsample of 10,000 rows for computational reasons; `load_adult(n_rows=None)` for all rows) for the 6 classification and 6 regression datasets, and `FoldPreprocessor` (missing-rate filter, median imputation, one-hot encoding) which is **fitted on the training part of every outer and inner fold only**. |
| `experiment_utils.py` | Repeated K-fold CV (5 folds x 2 repetitions), metrics, hyper-parameter grids, corrected resampled t-test. |
| `run_experiments.py` | Runs all experiments (main comparison, inner-CV tuning, sensitivity analyses) and writes per-fold CSVs to `results/`. |
| `make_report_assets.py` | Aggregates the CSVs into the results tables, statistical tests (corrected resampled t-test, Holm adjustment, across-dataset Wilcoxon), automated QA checks (`results/qa_checks.txt`) and figures. Writes `results/report_data.json` with all numbers used in the report. |
| `tests/test_soft_trees.py` | 14 correctness tests: training unchanged; alpha = 0 reproduces sklearn exactly; flip rate = alpha; Monte-Carlo converges to the exact expectation; any number of classes; NaN handling; exact leaf weights equal brute-force path enumeration; deep trees with weights < 1e-30; underflow; both branches receive probability; regression = weighted average of leaf values; preprocessing fitted on training data only. |
| `data/` | Cached raw dataset files (so everything runs offline). |
| `results/` | `RESULTS_TABLE_required_format.csv` (the table requested in the assignment), `SENSITIVITY_required_format.csv`, `summary_mean_std.csv`, `statistical_tests.csv`, and all per-fold CSVs. |
| `figures/` | All figures used in the report. |

## Reproduce

```bash
pip install -r requirements.txt
python tests/test_soft_trees.py            # 14 correctness tests (or: python -m pytest tests/)
python run_experiments.py --task all       # ~30-40 minutes on one CPU core (add --resume to continue an interrupted run)
python make_report_assets.py               # tables, statistics, QA checks, figures
```

A single dataset can be run with e.g. `python run_experiments.py --task classification --datasets Digits-10cls`.

## Minimal usage

```python
from soft_decision_trees import SoftDecisionTreeClassifier, ProbabilisticRoutingTreeClassifier

from data_loading import load_cells, FoldPreprocessor
df, y = load_cells()                                  # raw DataFrame + labels
pre = FoldPreprocessor().fit(df.iloc[:1500])          # fit preprocessing on training rows only
X_train, y_train = pre.transform(df.iloc[:1500]), y[:1500]
X_test = pre.transform(df.iloc[1500:])

soft = SoftDecisionTreeClassifier(alpha=0.1, n=100, random_state=0).fit(X_train, y_train)
proba = soft.predict_proba(X_test)          # soft splits, averaged over n runs

improved = ProbabilisticRoutingTreeClassifier(tau=0.3, lam=16.0, random_state=0).fit(X_train, y_train)
proba = improved.predict_proba(X_test)      # Task 3: exact uncertainty-aware leaf weighting (eps=0)
```
# ML_Project
