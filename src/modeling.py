"""Shared modelling code: data partition, preprocessing and evaluation.

Decided in notebooks/02_feature_engineering.ipynb (sections 1 to 5). Every
notebook from 02 on uses these functions, so all models are trained and
compared on the same partition, with the same preprocessing and the same folds.

Usage from a notebook in notebooks/:

    import sys
    sys.path.append("..")
    from src.cleaning import load_clean_data
    from src.modeling import split_data, make_model, evaluate

    df = load_clean_data()
    X_train, X_test, y_train, y_test = split_data(df)

    model = make_model(LogisticRegression(max_iter=1000), scale=True)
    evaluate(model, X_train, y_train)      # cross-validation on train only

Rule: X_test and y_test are not used until notebook 04 (final evaluation).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.cleaning import FEATURES, TARGET

RANDOM_STATE = 42  # one seed for the split, the folds and the models
TEST_SIZE = 0.2    # 30,000 rows for the final test, about 2,000 defaults
N_FOLDS = 5

# Treatments decided in the EDA (01_EDA, sections 5 and 7)
CAP_COLS = ["MonthlyIncome", "DebtRatio"]       # capped at the 99th percentile
LOG_COLS = ["MonthlyIncome"]                    # log(1 + x) after the cap
COUNT_COLS = [                                  # capped only if cap_counts=True
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberRealEstateLoansOrLines",
    "NumberOfDependents",
]


# Partition
def split_data(df, features=None):
    """Stratified 80/20 train/test split. Same seed, same rows: no file to save."""
    features = FEATURES if features is None else features
    X = df[features]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                            random_state=RANDOM_STATE)

# Preprocessing
class Preprocessor(BaseEstimator, TransformerMixin):
    """Caps, median imputation and log of income, as decided in the EDA.

    fit() learns the 99th percentiles and the medians from the data it receives.
    transform() applies those same values to any data. Inside a pipeline this
    means: learned on train, applied to validation and test (no leakage).

    scikit-learn has no ready-made step that caps at a percentile learned in
    fit, so we write this small class. It works on DataFrames, like the EDA.
    """

    def __init__(self, cap_counts=False):
        self.cap_counts = cap_counts    # cap the counts too (for linear models)

    def fit(self, X, y=None):
        cap_cols = CAP_COLS + (COUNT_COLS if self.cap_counts else [])
        cap_cols = [c for c in cap_cols if c in X.columns]

        # 99th percentile of each capped column. pandas skips missing values,
        # so the percentile comes from observed values only, as in the EDA.
        self.caps_ = X[cap_cols].quantile(0.99)

        # Median of every column, used to fill its missing values. Capping
        # above the 99th percentile does not change the median.
        self.medians_ = X.median()
        return self

    def transform(self, X):
        X = X.copy()
        for col, cap in self.caps_.items():
            X[col] = X[col].clip(upper=cap)
        X = X.fillna(self.medians_)
        for col in LOG_COLS:
            if col in X.columns:
                X[col] = np.log1p(X[col])
        return X


def make_model(estimator, scale=False, cap_counts=False, features_step=None):
    """Pipeline: [new features] -> Preprocessor -> [StandardScaler] -> estimator.

    In cross-validation the whole pipeline is refitted on the training folds,
    so medians, caps and scaling never see the validation fold.

    scale:         standardise after preprocessing (logistic regression, kNN...).
    cap_counts:    also cap the count variables at p99.
    features_step: optional step that creates new features from the clean data
                   (for example FunctionTransformer(add_features)). It runs
                   first, so it is also fitted on the training folds only.
    """
    steps = []
    if features_step is not None:
        steps.append(features_step)
    steps.append(Preprocessor(cap_counts=cap_counts))
    if scale:
        steps.append(StandardScaler())
    steps.append(estimator)
    return make_pipeline(*steps)


# 3. Evaluation
def cv_folds():
    """The 5 stratified folds used for every cross-validation on train."""
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def evaluate(model, X, y, name=None):
    """5-fold stratified cross-validation on (X, y), which must be the training set.

    Returns one row: PR-AUC and ROC-AUC on the validation folds (mean and
    standard deviation) and on the training folds (to detect overfitting).
    """
    scores = cross_validate(model, X, y, cv=cv_folds(),
                            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
                            return_train_score=True, n_jobs=-1)
    row = {}
    for metric in ["pr_auc", "roc_auc"]:
        row[metric] = scores["test_" + metric].mean()
        row[metric + "_std"] = scores["test_" + metric].std()
        row[metric + "_train"] = scores["train_" + metric].mean()
    row["fit_seconds"] = scores["fit_time"].mean()
    name = name or type(model[-1]).__name__
    return pd.DataFrame(row, index=[name]).round(4)


def oof_proba(model, X, y):
    """Out-of-fold probabilities on train (same folds), for PR and ROC curves."""
    return cross_val_predict(model, X, y, cv=cv_folds(), method="predict_proba",
                             n_jobs=-1)[:, 1]


# 4. Decision threshold
def threshold_metrics(y, proba, threshold):
    """F1, precision and recall when borrowers with proba >= threshold are flagged."""
    pred = (proba >= threshold).astype(int)
    return {"threshold": threshold,
            "f1": f1_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred)}


def best_f1_threshold(y, proba):
    """Cutoff that maximises F1 on (y, proba), with its F1, precision and recall.

    Choose it on the out-of-fold probabilities of train (oof_proba), never on
    the test set: the cutoff is one more value learned from the data.
    """
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = np.argmax(f1[:-1])    # the last point of the curve has no threshold
    return threshold_metrics(y, proba, thresholds[best])
