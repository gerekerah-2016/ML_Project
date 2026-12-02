"""
Dataset loaders. Each loader returns the raw data (pandas DataFrame) and the
target. The loaders only drop ID/leakage columns, drop rows with a missing
target and apply fixed target transforms (log of prices).

FoldPreprocessor does the fitted preprocessing (missing-value filter, median
imputation, one-hot encoding). It is fitted on the training part of each fold
only. Raw files are cached in ./data.
"""

from __future__ import annotations

import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_digits
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_RD = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv"

SOURCES = {
    "adult.csv": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv",
    "winewhite.csv": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/winequality-white.csv",
    "caravan.csv": f"{_RD}/ISLR/Caravan.csv",
    "churn.csv": f"{_RD}/modeldata/mlc_churn.csv",
    "cells.csv": f"{_RD}/modeldata/cells.csv",
    "ames.csv": f"{_RD}/modeldata/ames.csv",
    "deliveries.csv": f"{_RD}/modeldata/deliveries.csv",
    "saratoga.csv": f"{_RD}/mosaicData/SaratogaHouses.csv",
    "chicago.csv": f"{_RD}/modeldata/Chicago.csv",
    "crime.txt": "https://raw.githubusercontent.com/shap/shap/master/data/CommViolPredUnnormalizedData.txt",
}


def _path(fname: str) -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    p = os.path.join(DATA_DIR, fname)
    if not os.path.exists(p):
        urllib.request.urlretrieve(SOURCES[fname], p)
    return p


class FoldPreprocessor(BaseEstimator, TransformerMixin):
    """Preprocessing that is FITTED ON TRAINING DATA ONLY.

    fit(X_train_df):
      1. drops columns whose missing rate in the training data exceeds
         ``max_missing`` (decided on the training fold only),
      2. numeric columns  -> SimpleImputer(strategy="median"),
      3. categorical (non-numeric) columns -> SimpleImputer(constant "missing")
         followed by OneHotEncoder(handle_unknown="ignore"), so categories that
         appear only in a test fold are encoded as all-zeros.
    transform(X_df) -> dense float64 array.
    """

    def __init__(self, max_missing=0.5):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        miss = X.isna().mean()
        self.kept_columns_ = list(miss.index[miss <= self.max_missing])
        Xk = X[self.kept_columns_]
        num = [c for c in Xk.columns if pd.api.types.is_numeric_dtype(Xk[c])
               and not pd.api.types.is_bool_dtype(Xk[c])]
        cat = [c for c in Xk.columns if c not in num]
        transformers = []
        if num:
            transformers.append(("num", SimpleImputer(strategy="median"), num))
        if cat:
            transformers.append(("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cat))
        self.numeric_columns_, self.categorical_columns_ = num, cat
        self.column_transformer_ = ColumnTransformer(transformers, remainder="drop",
                                                     sparse_threshold=0.0)
        self.column_transformer_.fit(self._as_str(Xk))
        self.n_features_out_ = len(self.column_transformer_.get_feature_names_out())
        return self

    def _as_str(self, Xk):
        Xk = Xk.copy()
        for c in getattr(self, "categorical_columns_", []):
            Xk[c] = Xk[c].astype(object).where(Xk[c].notna(), np.nan)
            Xk[c] = Xk[c].map(lambda v: v if (isinstance(v, float) and np.isnan(v)) else str(v))
        return Xk

    def transform(self, X):
        X = pd.DataFrame(X)[self.kept_columns_]
        return np.asarray(self.column_transformer_.transform(self._as_str(X)), dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return self.column_transformer_.get_feature_names_out()


def _labels(y) -> np.ndarray:
    return pd.Series(y).astype("category").cat.codes.to_numpy()


# ----------------------------------------------------------------------------
# Classification datasets
# ----------------------------------------------------------------------------
ADULT_SUBSAMPLE = 10_000  # documented computational choice (see docstring / report)


def load_adult(n_rows=ADULT_SUBSAMPLE, seed=0):
    """UCI Adult (Census Income): predict income > 50K. 48,842 x 14, binary.

    For computational reasons a FIXED stratified random subsample of
    ``n_rows`` = 10,000 rows (seed 0) is used.  The exact (eps = 0) Task-3
    inference costs O(test size x tree size), both of which grow linearly with
    the number of rows, and the nested CV evaluates 32 (tau, lambda) settings
    x 3 inner folds per outer fold; on all 48,842 rows this alone took ~7.5 min
    per outer fold.  The subsample is drawn once, before any CV, independently
    of the methods, with the class proportions preserved.
    Pass ``n_rows=None`` to use the full dataset."""
    cols = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
            "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
            "hours_per_week", "native_country", "income"]
    df = pd.read_csv(_path("adult.csv"), header=None, names=cols, skipinitialspace=True)
    y = _labels(df.pop("income").str.replace(".", "", regex=False).str.strip())
    if n_rows is not None and n_rows < len(y):
        from sklearn.model_selection import train_test_split
        keep, _ = train_test_split(np.arange(len(y)), train_size=n_rows, stratify=y, random_state=seed)
        keep = np.sort(keep)
        df, y = df.iloc[keep], y[keep]
    return df.reset_index(drop=True), y


def load_caravan():
    """UCI Insurance Company Benchmark (COIL 2000): caravan-policy purchase.
    5,822 x 85, binary (imbalanced, ~6% positives)."""
    df = pd.read_csv(_path("caravan.csv")).drop(columns=["rownames"])
    y = _labels(df.pop("Purchase"))
    return df.reset_index(drop=True), y


def load_churn():
    """Telecom customer churn (MLC++ / UCI churn data). 5,000 x 19, binary."""
    df = pd.read_csv(_path("churn.csv")).drop(columns=["rownames"])
    y = _labels(df.pop("churn"))
    return df.reset_index(drop=True), y


def load_cells():
    """Cell-body segmentation quality (Hill et al., 2007): well vs poorly
    segmented cells from image features. 2,019 x 56, binary."""
    df = pd.read_csv(_path("cells.csv")).drop(columns=["rownames", "case"])
    y = _labels(df.pop("class"))
    return df.reset_index(drop=True), y


def load_wine_quality_classification():
    """UCI Wine Quality (white): quality score 3..9 as 7 classes. 4,898 x 11."""
    df = pd.read_csv(_path("winewhite.csv"), header=None)
    y = _labels(df.pop(11))
    return df.reset_index(drop=True), y


def load_digits_dataset():
    """UCI Optical Recognition of Handwritten Digits (sklearn copy).
    1,797 x 64, 10 classes."""
    X, y = load_digits(return_X_y=True)
    return pd.DataFrame(X, columns=[f"pixel_{i}" for i in range(X.shape[1])]), y


CLASSIFICATION_DATASETS = {
    "Adult": load_adult,
    "Caravan": load_caravan,
    "Churn": load_churn,
    "Cells": load_cells,
    "WineQuality-7cls": load_wine_quality_classification,
    "Digits-10cls": load_digits_dataset,
}


# ----------------------------------------------------------------------------
# Regression datasets
# ----------------------------------------------------------------------------
def load_wine_quality_regression():
    """UCI Wine Quality (white): quality score as a numeric target. 4,898 x 11."""
    df = pd.read_csv(_path("winewhite.csv"), header=None)
    y = df.pop(11).to_numpy(dtype=float)
    return df.reset_index(drop=True), y


def load_ames():
    """Ames Housing (De Cock, 2011): log(sale price). 2,930 x 73."""
    df = pd.read_csv(_path("ames.csv")).drop(columns=["rownames"])
    y = np.log(df.pop("Sale_Price").to_numpy(dtype=float))
    return df.reset_index(drop=True), y


def load_communities_crime():
    """UCI Communities and Crime (unnormalised): violent crimes per 100K
    population. Identifier columns and all other crime-outcome columns
    (possible target leakage) are removed and rows with a missing target are
    removed.  Columns with > 50% missing values (the police-statistics block)
    are dropped by FoldPreprocessor, decided on each training fold."""
    df = pd.read_csv(_path("crime.txt"), na_values="?")
    target = "ViolentCrimesPerPop"
    outcome_cols = ["murders", "murdPerPop", "rapes", "rapesPerPop", "robberies",
                    "robbbPerPop", "assaults", "assaultPerPop", "burglaries",
                    "burglPerPop", "larcenies", "larcPerPop", "autoTheft",
                    "autoTheftPerPop", "arsons", "arsonsPerPop", "nonViolPerPop"]
    ids = ["communityname", "state", "countyCode", "communityCode", "fold"]
    df = df[df[target].notna()]
    y = df[target].to_numpy(dtype=float)
    df = df.drop(columns=[target] + [c for c in outcome_cols + ids if c in df.columns])
    return df.reset_index(drop=True), y


def load_deliveries():
    """Food delivery time (Kuhn & Johnson, modeldata): minutes to delivery
    from hour, weekday, distance and 27 item counts. 10,012 x 30."""
    df = pd.read_csv(_path("deliveries.csv")).drop(columns=["rownames"])
    y = df.pop("time_to_delivery").to_numpy(dtype=float)
    return df.reset_index(drop=True), y


def load_saratoga():
    """Saratoga County houses (De Veaux, 2006): log(price). 1,728 x 15."""
    df = pd.read_csv(_path("saratoga.csv")).drop(columns=["rownames"])
    y = np.log(df.pop("price").to_numpy(dtype=float))
    return df.reset_index(drop=True), y


def load_chicago():
    """Chicago 'L' train ridership (Kuhn & Johnson, modeldata): daily Clark/Lake
    ridership (thousands) from lagged station ridership, weather and sports
    schedules; the date is expanded into year, month, day-of-week and
    day-of-year. 5,698 x 52."""
    df = pd.read_csv(_path("chicago.csv")).drop(columns=["rownames"])
    y = df.pop("ridership").to_numpy(dtype=float)
    # deterministic, row-level date expansion (nothing is fitted -> no leakage)
    date = pd.to_datetime(df.pop("date"))
    df["year"], df["month"] = date.dt.year, date.dt.month
    df["day_of_week"], df["day_of_year"] = date.dt.dayofweek, date.dt.dayofyear
    return df.reset_index(drop=True), y


REGRESSION_DATASETS = {
    "WineQuality-reg": load_wine_quality_regression,
    "AmesHousing": load_ames,
    "CommunitiesCrime": load_communities_crime,
    "Deliveries": load_deliveries,
    "SaratogaHouses": load_saratoga,
    "ChicagoRidership": load_chicago,
}


if __name__ == "__main__":
    for name, fn in {**CLASSIFICATION_DATASETS, **REGRESSION_DATASETS}.items():
        df, y = fn()
        pre = FoldPreprocessor().fit(df)  # fitted on everything ONLY for this size report
        extra = f"classes={len(np.unique(y))}" if name in CLASSIFICATION_DATASETS else f"y_mean={y.mean():.3f}"
        print(f"{name:20s} raw={df.shape}  after preprocessing p={pre.n_features_out_}  {extra}")
