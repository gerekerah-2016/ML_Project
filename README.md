# Assignment 1 – Soft-Split Decision Trees

Students: **Gebreslassie Teklu Reda (ID: 850170440)** and **Gilad Sarusi (ID: 204757983)**

Ben-Gurion University of the Negev, Faculty of Computer and Information Science - Machine Learning

GitHub repository: https://github.com/gerekerah-2016/ML_Project

## Read or rebuild the report

[PDF report](Report_Gebreslassie_Teklu_Reda_850170440_Gilad_Sarusi_204757983.pdf) · [Editable Word report](Report_Gebreslassie_Teklu_Reda_850170440_Gilad_Sarusi_204757983.docx)

Pages 1–5 present the method, the datasets, the results and the statistical comparisons. The appendix (pages 6–7) gives the predictive performance of every method in a table with the columns Dataset | Method | Alpha | n | Evaluation metric | Evaluation Value.

From the project folder, run the following with Python 3 and Quarto CLI (tested with Quarto 1.9). This reads the saved results and writes both reports. The report-only build uses the Python standard library.

```bash
python3 render_report.py
```

Edit the questions and interpretations in `report/report.md`. The renderer inserts tables, sample sizes, metric values and test summaries from `results/report_data.json`. The full fold-level results, including accuracy, MAE and R², are in `results/`.

## Datasets

We compare six classification and six regression tasks using 11 distinct datasets. White Wine Quality provides both a categorical and a numeric target. Every dataset has more than 1,000 samples and more than 10 features. The raw files are stored in `data/` so the experiments run offline; Digits is loaded directly from scikit-learn.

### Classification (Tasks 1 and 3)

| Dataset | File | Samples | Raw features | Features after preprocessing | Target | Source |
|---|---|---|---|---|---|---|
| Adult (Census Income) | `adult.csv` | 10,000* | 14 | 107 | income > 50K (2 classes, 24% positive) | UCI |
| Caravan (CoIL 2000) | `caravan.csv` | 5,822 | 85 | 85 | buys caravan insurance (2 classes, 6% positive) | UCI / R `ISLR` |
| Churn | `churn.csv` | 5,000 | 19 | 73 | customer churn (2 classes, 14% positive) | R `modeldata` (artificial data) |
| Cells | `cells.csv` | 2,019 | 56 | 56 | cell segmentation quality (2 classes) | Hill et al. (2007), R `modeldata` |
| Wine Quality (white) | `winewhite.csv` | 4,898 | 11 | 11 | quality score 3–9 (7 classes) | UCI |
| Digits | (scikit-learn) | 1,797 | 64 | 64 | handwritten digit 0–9 (10 classes) | UCI, via `sklearn.datasets.load_digits` |

*Adult has 48,842 rows; we use a fixed stratified random sample of 10,000 rows (seed 0, same class proportions) to keep the exact Task 3 computation fast. `load_adult(n_rows=None)` loads all rows.

### Regression (Task 2)

| Dataset | File | Samples | Raw features | Features after preprocessing | Target | Source |
|---|---|---|---|---|---|---|
| Wine Quality (white) | `winewhite.csv` | 4,898 | 11 | 11 | quality score (numeric) | UCI |
| Ames Housing | `ames.csv` | 2,930 | 73 | 299 | log sale price | De Cock (2011), R `modeldata` |
| Communities and Crime | `crime.txt` | 1,994 | 124 | 102 | violent crimes per 100K population | UCI |
| Food Deliveries | `deliveries.csv` | 10,012 | 30 | 36 | delivery time (minutes) | R `modeldata` |
| Saratoga Houses | `saratoga.csv` | 1,728 | 15 | 24 | log house price | R `mosaicData` |
| Chicago Ridership | `chicago.csv` | 5,698 | 52 | 52 | daily train ridership (thousands) | Kuhn & Johnson (2020), R `modeldata` |

### Preprocessing

- The loaders in `data_loading.py` only remove ID columns and columns that leak the target (for Communities and Crime, all other crime counts), remove rows with a missing target, log-transform house prices, and split the Chicago date into year, month, day of week and day of year.
- Everything learned from the data is done by `FoldPreprocessor`, fitted on the training part of each cross-validation fold only: columns with more than 50% missing values are dropped, numeric features get median imputation, and categorical features are one-hot encoded. This is why "features after preprocessing" can be larger than the raw count (one column per category); it is the median over folds.

### Download links

The files in `data/` were downloaded from:

- Adult, Wine Quality: https://github.com/jbrownlee/Datasets
- Communities and Crime: https://github.com/shap/shap (`data/CommViolPredUnnormalizedData.txt`)
- Caravan, Churn, Cells, Ames, Deliveries, Saratoga, Chicago: https://github.com/vincentarelbundock/Rdatasets (CSV copies of the R packages `ISLR`, `modeldata` and `mosaicData`)

## Contents

| File / folder | Purpose |
|---|---|
| `soft_decision_trees.py` | All model code. `SoftDecisionTreeClassifier` (Task 1), `SoftDecisionTreeRegressor` (Task 2), `ProbabilisticRoutingTreeClassifier` (Task 3) and `ProbabilisticRoutingTreeRegressor` (Task-3 idea applied to regression). Each subclasses the corresponding scikit-learn tree, keeps `fit` unchanged and overrides only the inference functions (`predict_proba` / `predict`). |
| `data_loading.py` | Raw loaders (Adult: fixed stratified subsample of 10,000 rows for computational reasons; `load_adult(n_rows=None)` for all rows) for the 6 classification and 6 regression datasets, and `FoldPreprocessor` (missing-rate filter, median imputation, one-hot encoding) which is **fitted on the training part of every outer and inner fold only**. |
| `experiment_utils.py` | Repeated K-fold CV (5 folds x 2 repetitions), metrics, hyper-parameter grids, corrected resampled t-test. |
| `run_experiments.py` | Runs all experiments (main comparison, inner-CV tuning, sensitivity analyses) and writes per-fold CSVs to `results/`. |
| `make_report_assets.py` | Aggregates the CSVs into the results tables, statistical tests (corrected resampled t-test, Holm adjustment, across-dataset Wilcoxon), automated QA checks (`results/qa_checks.txt`) and figures. Writes `results/report_data.json`. Pass `--render` to rebuild the PDF and Word reports in the same run. |
| `tests/test_soft_trees.py` | 14 correctness tests: training unchanged; alpha = 0 reproduces sklearn exactly; flip rate = alpha; Monte-Carlo converges to the exact expectation; any number of classes; NaN handling; exact leaf weights equal brute-force path enumeration; deep trees with weights < 1e-30; underflow; both branches receive probability; regression = weighted average of leaf values; preprocessing fitted on training data only. |
| `data/` | Raw dataset files (see **Datasets** above), so everything runs offline. |
| `results/` | `RESULTS_TABLE.csv` (mean performance of every method: Dataset, Method, Alpha, n, Evaluation metric, Evaluation Value), `SENSITIVITY_TABLE.csv` (the same columns for every alpha, n, tau and lambda setting), `summary_mean_std.csv`, `statistical_tests.csv`, and all per-fold CSVs. |
| `render_report.py` and `report/` | Report builder, editable Markdown source, and Word and PDF styles. |
| `figures/` | Routing illustration and full sensitivity plots. |

## Reproduce

```bash
pip install -r requirements.txt
python tests/test_soft_trees.py            # 14 correctness tests (or: python -m pytest tests/)
python run_experiments.py --task all       # ~30-40 minutes on one CPU core (add --resume to continue an interrupted run)
python make_report_assets.py --render      # tables, statistics, QA checks, figures, Word and PDF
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
