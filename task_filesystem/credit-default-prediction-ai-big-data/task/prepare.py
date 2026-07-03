"""Create an anonymized credit-default task from the labeled table."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from mlebench.utils import read_csv

ID = "Id"
TARGET = "Credit Default"
SEED = 20260622
TEST_SIZE = 0.10
PROFILE_GROUP_SIZE = 75
MIN_SOURCE_PROFILE_SIZE = 50
MIN_PUBLIC_TRAIN_PROFILE_SIZE = 20

RAW_FEATURE_COLUMNS = [
    ID,
    "Home Ownership",
    "Annual Income",
    "Years in current job",
    "Tax Liens",
    "Number of Open Accounts",
    "Years of Credit History",
    "Maximum Open Credit",
    "Number of Credit Problems",
    "Months since last delinquent",
    "Bankruptcies",
    "Purpose",
    "Term",
    "Current Loan Amount",
    "Current Credit Balance",
    "Monthly Debt",
    "Credit Score",
]
RAW_COLUMNS = RAW_FEATURE_COLUMNS + [TARGET]

PUBLIC_FEATURE_COLUMNS = [
    ID,
    "Home Ownership Profile",
    "Employment Profile",
    "Purpose Profile",
    "Term Profile",
    "Income Level",
    "Credit Score Level",
    "Loan Size Level",
    "Debt Burden Level",
    "Credit History Level",
    "Credit Utilization Level",
    "Open Accounts Level",
    "Credit Issue Level",
    "Income Reporting Profile",
    "Delinquency Reporting Profile",
    "Loan Reporting Profile",
    "Score Anomaly Profile",
]
PUBLIC_TRAIN_COLUMNS = PUBLIC_FEATURE_COLUMNS + [TARGET]


def _purpose_group(value) -> str:
    if pd.isna(value):
        return "Other"
    if value == "debt consolidation":
        return "Debt consolidation"
    if value in {"home improvements", "buy house"}:
        return "Home"
    if value in {"business loan", "small business"}:
        return "Business"
    if value in {"buy a car", "major purchase"}:
        return "Major purchase"
    return "Other"


def _job_bucket(value) -> str:
    if pd.isna(value):
        return "Unknown"
    if value == "10+ years":
        return "10+ years"
    if value in {"< 1 year", "1 year"}:
        return "0-1 years"
    if value in {"2 years", "3 years", "4 years"}:
        return "2-4 years"
    return "5-9 years"


def _safe_mode(values: pd.Series) -> str:
    mode = values.mode(dropna=True)
    if mode.empty:
        return "Unknown"
    return str(mode.iloc[0])


def _profile_cut(values: pd.Series, quantiles: list[float], labels: list[str]) -> pd.Series:
    observed = values.dropna()
    if observed.empty:
        return pd.Series(["Unknown"] * len(values), index=values.index)

    bins = np.unique(np.r_[-np.inf, np.nanquantile(observed, quantiles), np.inf])
    if len(bins) - 1 != len(labels):
        labels = [f"Band {idx + 1}" for idx in range(len(bins) - 1)]

    cut = pd.cut(values, bins=bins, labels=labels, include_lowest=True)
    return cut.astype(object).where(values.notna(), "Unknown").astype(str)


def _base_features(full: pd.DataFrame) -> pd.DataFrame:
    valid_loan_amounts = full.loc[full["Current Loan Amount"] < 99999999, "Current Loan Amount"]
    loan_cap = valid_loan_amounts.quantile(0.95)
    max_open_credit = full["Maximum Open Credit"].replace(0, np.nan)

    base = pd.DataFrame(index=full.index)
    base["home"] = (
        full["Home Ownership"]
        .replace({"Have Mortgage": "Home Mortgage"})
        .fillna("Unknown")
        .astype(str)
    )
    base["job"] = full["Years in current job"].map(_job_bucket)
    base["purpose"] = full["Purpose"].map(_purpose_group)
    base["term"] = full["Term"].fillna("Unknown").astype(str)
    base["annual_income"] = full["Annual Income"]
    base["score"] = full["Credit Score"].where(
        full["Credit Score"].isna() | (full["Credit Score"] <= 1000),
        full["Credit Score"] / 10,
    )
    base["loan"] = full["Current Loan Amount"].clip(upper=loan_cap)
    base["debt_burden"] = (full["Monthly Debt"] * 12) / full["Annual Income"]
    base["credit_history"] = full["Years of Credit History"]
    base["utilization"] = (full["Current Credit Balance"] / max_open_credit).clip(upper=2)
    base["open_accounts"] = full["Number of Open Accounts"]
    base["issue_score"] = (
        full[["Tax Liens", "Number of Credit Problems", "Bankruptcies"]].fillna(0).sum(axis=1)
        + full["Months since last delinquent"].le(24).fillna(False).astype(int)
    )
    base["income_missing"] = full["Annual Income"].isna().astype(int)
    base["score_missing"] = full["Credit Score"].isna().astype(int)
    base["delinquency_missing"] = full["Months since last delinquent"].isna().astype(int)
    base["loan_placeholder"] = full["Current Loan Amount"].eq(99999999).astype(int)
    base["score_inflated"] = full["Credit Score"].gt(1000).fillna(False).astype(int)
    return base


def _assign_profile_groups(base: pd.DataFrame) -> pd.Series:
    numeric_columns = [
        "annual_income",
        "score",
        "loan",
        "debt_burden",
        "credit_history",
        "utilization",
        "open_accounts",
        "issue_score",
        "income_missing",
        "score_missing",
        "delinquency_missing",
        "loan_placeholder",
        "score_inflated",
    ]
    categorical_columns = ["home", "job", "purpose", "term"]

    transformer = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_columns,
            ),
        ]
    )
    matrix = transformer.fit_transform(base)
    components = PCA(n_components=2, random_state=SEED).fit_transform(matrix)
    order = np.lexsort((components[:, 1], components[:, 0]))

    groups = np.empty(len(base), dtype=int)
    for group_id, start in enumerate(range(0, len(base), PROFILE_GROUP_SIZE)):
        groups[order[start : start + PROFILE_GROUP_SIZE]] = group_id

    return pd.Series(groups, index=base.index, name="profile_group")


def _make_profile_features(full: pd.DataFrame) -> pd.DataFrame:
    base = _base_features(full)
    base["profile_group"] = _assign_profile_groups(base)
    grouped = base.groupby("profile_group")

    aggregate = pd.DataFrame(index=grouped.size().index)
    aggregate["Home Ownership Profile"] = grouped["home"].agg(_safe_mode)
    aggregate["Employment Profile"] = grouped["job"].agg(_safe_mode)
    aggregate["Purpose Profile"] = grouped["purpose"].agg(_safe_mode)
    aggregate["Term Profile"] = grouped["term"].agg(_safe_mode)

    medians = grouped[
        [
            "annual_income",
            "score",
            "loan",
            "debt_burden",
            "credit_history",
            "utilization",
            "open_accounts",
            "issue_score",
        ]
    ].median()
    means = grouped[
        [
            "income_missing",
            "delinquency_missing",
            "loan_placeholder",
            "score_inflated",
        ]
    ].mean()

    aggregate["Income Level"] = _profile_cut(medians["annual_income"], [0.33, 0.66], ["Lower", "Middle", "Higher"])
    aggregate["Credit Score Level"] = _profile_cut(medians["score"], [0.33, 0.66], ["Lower", "Middle", "Higher"])
    aggregate["Loan Size Level"] = _profile_cut(medians["loan"], [0.33, 0.66], ["Lower", "Middle", "Higher"])
    aggregate["Debt Burden Level"] = _profile_cut(medians["debt_burden"], [0.33, 0.66], ["Lower", "Middle", "Higher"])
    aggregate["Credit History Level"] = _profile_cut(medians["credit_history"], [0.33, 0.66], ["Shorter", "Typical", "Longer"])
    aggregate["Credit Utilization Level"] = _profile_cut(medians["utilization"], [0.33, 0.66], ["Lower", "Middle", "Higher"])
    aggregate["Open Accounts Level"] = _profile_cut(medians["open_accounts"], [0.33, 0.66], ["Fewer", "Typical", "More"])
    aggregate["Credit Issue Level"] = _profile_cut(medians["issue_score"], [0.5], ["Lower", "Higher"])
    aggregate["Income Reporting Profile"] = pd.cut(
        means["income_missing"],
        [-0.01, 0.10, 0.40, 1.00],
        labels=["Mostly reported", "Mixed", "Often missing"],
    ).astype(str)
    aggregate["Delinquency Reporting Profile"] = pd.cut(
        means["delinquency_missing"],
        [-0.01, 0.40, 0.70, 1.00],
        labels=["Mostly reported", "Mixed", "Often missing"],
    ).astype(str)
    aggregate["Loan Reporting Profile"] = pd.cut(
        means["loan_placeholder"],
        [-0.01, 0.02, 0.18, 1.00],
        labels=["Standard", "Mixed", "Often capped"],
    ).astype(str)
    aggregate["Score Anomaly Profile"] = pd.cut(
        means["score_inflated"],
        [-0.01, 0.02, 0.12, 1.00],
        labels=["Standard", "Mixed", "Often inflated"],
    ).astype(str)

    features = base[["profile_group"]].join(aggregate, on="profile_group").drop(columns=["profile_group"])
    assert list(features.columns) == PUBLIC_FEATURE_COLUMNS[1:], "Unexpected public feature schema"
    assert not features.isna().any().any(), "Profile features contain missing values"
    return features


def _profile_keys(features: pd.DataFrame) -> pd.Series:
    return features.astype(str).agg("\x1f".join, axis=1)


def _assert_profile_safety(
    features: pd.DataFrame,
    labels: pd.Series,
    train_indices: pd.Index,
    test_indices: pd.Index,
) -> None:
    keys = _profile_keys(features)
    source_stats = labels.groupby(keys).agg(["size", "nunique"])
    test_keys = keys.loc[test_indices]

    min_source_size = int(test_keys.map(source_stats["size"]).min())
    min_source_labels = int(test_keys.map(source_stats["nunique"]).min())
    assert min_source_size >= MIN_SOURCE_PROFILE_SIZE, "A public test profile is too source-identifying"
    assert min_source_labels >= 2, "A public test profile maps to one source label"

    train_keys = keys.loc[train_indices]
    train_stats = labels.loc[train_indices].groupby(train_keys).agg(["size", "nunique"])
    train_sizes = test_keys.map(train_stats["size"]).fillna(0).astype(int)
    train_label_counts = test_keys.map(train_stats["nunique"]).fillna(0).astype(int)
    assert int(train_sizes.min()) >= MIN_PUBLIC_TRAIN_PROFILE_SIZE, "A public test profile has too little public train support"
    assert int(train_label_counts.min()) >= 2, "A public test profile has one public train label"


def _public_ids(index: pd.Index) -> pd.Series:
    rng = np.random.default_rng(SEED + 17)
    return pd.Series(100000 + rng.permutation(len(index)), index=index, name=ID)


def prepare(raw: Path, public: Path, private: Path) -> None:
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)

    full = read_csv(raw / "train.csv", low_memory=False)

    assert list(full.columns) == RAW_COLUMNS, "Unexpected training schema"
    assert full[ID].is_unique, "Source row ids are not unique"
    assert set(full[TARGET].unique()) == {0, 1}, "Target must be binary"

    full = full.reset_index(drop=True)
    profile_features = _make_profile_features(full)

    train_source, test_source = train_test_split(
        full,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=full[TARGET],
    )

    train_source_ids = set(train_source.index)
    test_source_ids = set(test_source.index)
    assert train_source_ids.isdisjoint(test_source_ids), "Source rows overlap"
    assert train_source_ids | test_source_ids == set(full.index), "Split dropped source rows"
    _assert_profile_safety(profile_features, full[TARGET], train_source.index, test_source.index)

    public_ids = _public_ids(full.index)
    rng = np.random.default_rng(SEED + 29)
    train_order = pd.Index(rng.permutation(train_source.index))
    test_order = pd.Index(rng.permutation(test_source.index))

    train_public = profile_features.loc[train_order].copy()
    train_public.insert(0, ID, public_ids.loc[train_order].to_numpy())
    train_public[TARGET] = full.loc[train_order, TARGET].to_numpy()

    test_public = profile_features.loc[test_order].copy()
    test_public.insert(0, ID, public_ids.loc[test_order].to_numpy())

    sample_submission = test_public[[ID]].copy()
    sample_submission[TARGET] = 0
    answers = pd.DataFrame(
        {
            ID: public_ids.loc[test_order].to_numpy(),
            TARGET: full.loc[test_order, TARGET].to_numpy(),
        }
    )

    train_public.to_csv(public / "train.csv", index=False)
    test_public.to_csv(public / "test.csv", index=False)
    sample_submission.to_csv(public / "sample_submission.csv", index=False)
    answers.to_csv(private / "test.csv", index=False)

    assert list(train_public.columns) == PUBLIC_TRAIN_COLUMNS, "Public train schema mismatch"
    assert list(test_public.columns) == PUBLIC_FEATURE_COLUMNS, "Public test schema mismatch"
    assert train_public[ID].is_unique, "Duplicate public train ids"
    assert test_public[ID].is_unique, "Duplicate public test ids"
    assert set(train_public[ID]).isdisjoint(set(test_public[ID])), "Public ids overlap"
    assert not train_public[ID].is_monotonic_increasing, "Public train ids expose row order"
    assert not test_public[ID].is_monotonic_increasing, "Public test ids expose row order"
    assert len(train_public) + len(test_public) == len(full), "Split sizes are inconsistent"
    assert list(sample_submission.columns) == list(answers.columns), "Submission schema mismatch"
    assert len(sample_submission) == len(answers), "Submission/answers length mismatch"
    assert list(sample_submission[ID]) == list(answers[ID]), "Submission/answers id order mismatch"
    assert TARGET not in read_csv(public / "test.csv", low_memory=False).columns, "Target leaked into public test"
