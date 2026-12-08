"""Input schema and descriptive analysis."""
from pathlib import Path

import numpy as np
import pandas as pd

ID = "Id"
TARGET = "Credit Default"
ORDERS = {
    "Employment Profile": ["0-1 years", "2-4 years", "5-9 years", "10+ years"],
    "Term Profile": ["Short Term", "Long Term"],
    "Income Level": ["Unknown", "Lower", "Middle", "Higher"],
    "Credit Score Level": ["Unknown", "Lower", "Middle", "Higher"],
    "Loan Size Level": ["Lower", "Middle", "Higher"],
    "Debt Burden Level": ["Unknown", "Lower", "Middle", "Higher"],
    "Credit History Level": ["Shorter", "Typical", "Longer"],
    "Credit Utilization Level": ["Lower", "Middle", "Higher"],
    "Open Accounts Level": ["Fewer", "Typical", "More"],
    "Income Reporting Profile": ["Often missing", "Mostly reported"],
    "Delinquency Reporting Profile": ["Often missing", "Mixed", "Mostly reported"],
    "Loan Reporting Profile": ["Often capped", "Mixed", "Standard"],
    "Score Anomaly Profile": ["Often inflated", "Mixed", "Standard"],
    "Home Ownership Profile": ["Home Mortgage", "Rent"],
}
FEATURES = list(ORDERS)
EXCLUDED = ["Purpose Profile", "Credit Issue Level"]


def validate(frame: pd.DataFrame, labelled: bool) -> None:
    required = {ID, *FEATURES, *EXCLUDED} | ({TARGET} if labelled else set())
    if set(frame.columns) != required or not frame.columns.is_unique:
        raise ValueError(f"Unexpected columns: missing={required - set(frame.columns)}, extra={set(frame.columns) - required}")
    if frame.empty or frame[ID].isna().any() or not frame[ID].is_unique:
        raise ValueError("Records must have non-missing, unique identifiers.")
    for name, levels in ORDERS.items():
        invalid = frame[name].isna() | ~frame[name].isin(levels)
        if invalid.any():
            raise ValueError(f"Unsupported or missing category in {name}: {int(invalid.sum())} rows")
    if labelled and (frame[TARGET].isna().any() or set(frame[TARGET].unique()) != {0, 1}):
        raise ValueError("Labelled records must contain both binary outcome classes.")


def load_data(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(directory / "train.csv")
    unlabelled = pd.read_csv(directory / "unlabelled.csv")
    validate(train, True)
    validate(unlabelled, False)
    if set(train[ID]) & set(unlabelled[ID]):
        raise ValueError("Labelled and unlabelled identifiers overlap.")
    return train, unlabelled


def profile_groups(frame: pd.DataFrame) -> np.ndarray:
    return pd.factorize(pd.MultiIndex.from_frame(frame[FEATURES]), sort=False)[0]


def profile_summary(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.groupby(FEATURES, dropna=False)[TARGET].agg(
        records="size", defaults="sum", default_rate="mean"
    ).reset_index()
    return result.sort_values("records", ascending=False).reset_index(drop=True)


def feature_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        {"feature": name, "distinct_values": int(frame[name].nunique(dropna=False)),
         "missing": int(frame[name].isna().sum()), "used_by_model": name in FEATURES}
        for name in FEATURES + EXCLUDED
    ])
