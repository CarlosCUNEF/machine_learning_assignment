"""New features tested in notebooks/02_feature_engineering.ipynb, section 6.

Every feature is a fixed formula on the columns of the clean data. Nothing is
learned from the data, so the features can be created inside the pipeline
(make_model(..., features_step=make_features_step(KEPT))) without leakage.
Missing values are kept as missing: the Preprocessor fills them afterwards,
with medians learned on train only.

Usage from a notebook in notebooks/:

    import sys
    sys.path.append("..")
    from src.features import KEPT, make_features_step
    from src.modeling import make_model

    model = make_model(estimator, features_step=make_features_step(KEPT))
"""

import numpy as np
from sklearn.preprocessing import FunctionTransformer

from src.cleaning import LATE_COLS

UTIL = "RevolvingUtilizationOfUnsecuredLines"
L30, L60, L90 = LATE_COLS


def _flag(condition, source):
    """0/1 indicator that stays missing where the source value is missing."""
    return condition.astype(float).where(source.notna())


def log_late(X):
    """log(1 + x) of the three late-payment counters (they are right-skewed)."""
    for col in LATE_COLS:
        X["log_" + col] = np.log1p(X[col])
    return X


def log_util(X):
    """log(1 + x) of the utilization of revolving credit."""
    X["log_utilization"] = np.log1p(X[UTIL])
    return X


def util_bins(X):
    """Utilization above 75% and above 100% (the credit limit is exceeded)."""
    X["util_over_075"] = _flag(X[UTIL] > 0.75, X[UTIL])
    X["util_over_1"] = _flag(X[UTIL] > 1, X[UTIL])
    return X


def late_severity(X):
    """Weighted late payments: 1 x (30-59 days) + 2 x (60-89) + 3 x (90 or more)."""
    X["late_severity"] = X[L30] + 2 * X[L60] + 3 * X[L90]
    return X


# Features that were tested and not kept (see section 6 of the notebook)
def any_late(X):
    X["any_late"] = _flag((X[L30] > 0) | (X[L60] > 0) | (X[L90] > 0), X[LATE_COLS].sum(axis=1, min_count=3))
    return X


def any_90(X):
    X["any_90"] = _flag(X[L90] > 0, X[L90])
    return X


def log_debt_ratio(X):
    X["log_debt_ratio"] = np.log1p(X["DebtRatio"])
    return X


def log_monthly_debt(X):
    X["log_monthly_debt"] = np.log1p(X["DebtRatio"] * X["MonthlyIncome"])
    return X


def log_income_per_person(X):
    X["log_income_per_person"] = np.log1p(X["MonthlyIncome"] / (1 + X["NumberOfDependents"]))
    return X


def util_x_late(X):
    X["util_x_late"] = X[UTIL] * (X[L30] + X[L60] + X[L90])
    return X


def lines_per_year_of_age(X):
    X["lines_per_year_of_age"] = X["NumberOfOpenCreditLinesAndLoans"] / X["age"]
    return X


def age_bins(X):
    X["age_under_30"] = _flag(X["age"] < 30, X["age"])
    X["age_over_60"] = _flag(X["age"] >= 60, X["age"])
    return X


def has_dependents(X):
    X["has_dependents"] = _flag(X["NumberOfDependents"] > 0, X["NumberOfDependents"])
    return X


CANDIDATES = {
    "log_late": log_late,
    "log_util": log_util,
    "util_bins": util_bins,
    "late_severity": late_severity,
    "any_late": any_late,
    "any_90": any_90,
    "log_debt_ratio": log_debt_ratio,
    "log_monthly_debt": log_monthly_debt,
    "log_income_per_person": log_income_per_person,
    "util_x_late": util_x_late,
    "lines_per_year_of_age": lines_per_year_of_age,
    "age_bins": age_bins,
    "has_dependents": has_dependents,
}

# Features kept after the comparison in the notebook
KEPT = ["log_late", "log_util", "util_bins", "late_severity"]


def add_features(X, names):
    """Return a copy of X with the features in `names` added."""
    X = X.copy()
    for name in names:
        X = CANDIDATES[name](X)
    return X


def make_features_step(names):
    """FunctionTransformer for the features_step argument of make_model."""
    return FunctionTransformer(add_features, kw_args={"names": list(names)}, validate=False)
