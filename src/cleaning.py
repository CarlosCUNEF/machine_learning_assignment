"""Cleaning of the Give Me Some Credit data, as decided in notebooks/01_EDA.ipynb.

The function applies only rules with a fixed threshold (age below 18, the codes
96 and 98, utilization above 10, income below 100). Nothing is learned from the
data, so it can run on the whole file before the train/test split without
leaking information from the test set.

The steps that learn a value from the data (median imputation, caps at the 99th
percentile, logarithm of income) are not here. They will be fitted on the
training set only, inside the modelling pipeline of the final submission.

Usage from a notebook in notebooks/:

    import sys
    sys.path.append("..")
    from src.cleaning import load_clean_data

    df = load_clean_data()
"""

import numpy as np
import pandas as pd

TARGET = "SeriousDlqin2yrs"

# The three late-payment counters
LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]

# Thresholds decided in the EDA (sections 4 and 5 of 01_EDA)
LATE_CODES = [96, 98]     # codes of the data source, not counts
MIN_AGE = 18              # a minor cannot sign a loan contract
MAX_UTILIZATION = 10      # above 10 the value is not a ratio
MIN_INCOME = 100          # below 100 a monthly income cannot pay a debt

# Indicators added by clean_data. Each one marks rows whose value is replaced,
# because the replacement would otherwise hide that those rows behave differently.
FLAGS = [
    "income_missing",
    "dependents_missing",
    "late_code_flag",
    "util_error_flag",
    "low_income_flag",
]

# Final feature vector: the 10 original variables plus the 5 indicators
ORIGINAL_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]
FEATURES = ORIGINAL_FEATURES + FLAGS


def load_raw(path="../data/cs-training.csv"):
    """Read the Kaggle file and drop the row-number column it carries."""
    df = pd.read_csv(path)
    return df.drop(columns="Unnamed: 0", errors="ignore")


def clean_data(df):
    """Return a copy of df with the fixed-rule corrections and the 5 indicators."""
    out = df.copy()
    income = out["MonthlyIncome"]
    utilization = out["RevolvingUtilizationOfUnsecuredLines"]

    # 1. Indicators first: once the values are replaced we could not tell
    #    which rows had a code, a missing value or an impossible value.
    out["income_missing"] = income.isna().astype(int)
    out["dependents_missing"] = out["NumberOfDependents"].isna().astype(int)
    out["late_code_flag"] = out[LATE_COLS].isin(LATE_CODES).any(axis=1).astype(int)
    out["util_error_flag"] = (utilization > MAX_UTILIZATION).astype(int)
    # A missing income compares as False, so this flag only marks declared incomes 0-99
    out["low_income_flag"] = (income < MIN_INCOME).astype(int)

    # 2. Impossible age
    out.loc[out["age"] < MIN_AGE, "age"] = np.nan

    # 3. Codes 96 and 98 in the late-payment counters
    for col in LATE_COLS:
        out.loc[out[col].isin(LATE_CODES), col] = np.nan

    # 4. Utilization above 10 is a balance recorded in the wrong field
    out.loc[utilization > MAX_UTILIZATION, "RevolvingUtilizationOfUnsecuredLines"] = np.nan

    # 5. Without a usable income (missing or below 100) DebtRatio holds a debt
    #    amount instead of a ratio. MonthlyIncome itself is kept as declared.
    no_ratio = income.isna() | (income < MIN_INCOME)
    out.loc[no_ratio, "DebtRatio"] = np.nan

    return out


def load_clean_data(path="../data/cs-training.csv"):
    """Read the raw file and apply clean_data. Entry point for the later notebooks."""
    return clean_data(load_raw(path))
