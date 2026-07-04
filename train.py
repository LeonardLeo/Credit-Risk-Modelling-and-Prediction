"""Credit default prediction with hybrid encoding, logistic regression, and an F1 threshold.

Ordered profile bins are ordinal-encoded; the one nominal feature is one-hot encoded.
A balanced logistic model is fit with stratified out-of-fold validation to tune the
decision threshold for positive-class F1, then refit on all training rows for test
predictions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

SEED = 42
N_FOLDS = 5
ID_COL = "Id"
TARGET_COL = "Credit Default"
CONSTANT_COLUMNS = ["Purpose Profile", "Credit Issue Level"]
THRESHOLD_GRID = np.arange(0.05, 0.95, 0.005)
SUBMISSION_PATH = Path("submission/submission.csv")

ORDINAL_ORDERS = {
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
}
NOMINAL_COLUMNS = ["Home Ownership Profile"]


def best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in THRESHOLD_GRID:
        f1 = f1_score(labels, (probabilities >= threshold).astype(np.int64), zero_division=0)
        if f1 > best_f1:
            best_f1, best_threshold = f1, float(threshold)
    return best_threshold, best_f1


def build_encoder(ordinal_columns: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[ORDINAL_ORDERS[c] for c in ordinal_columns],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ordinal_columns,
            ),
            (
                "nominal",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                NOMINAL_COLUMNS,
            ),
        ]
    )


def fit_model(
    features: pd.DataFrame, labels: np.ndarray, ordinal_columns: list[str]
) -> tuple[ColumnTransformer, LogisticRegression]:
    encoder = build_encoder(ordinal_columns).fit(features)
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    model.fit(encoder.transform(features), labels)
    return encoder, model


def run_eda(train: pd.DataFrame, feature_cols: list[str]) -> None:
    labels = train[TARGET_COL]
    positives = int(labels.sum())
    negatives = len(labels) - positives
    constant_cols = [col for col in feature_cols if train[col].nunique(dropna=False) <= 1]
    active_cols = [col for col in feature_cols if col not in constant_cols]
    profile_count = train.groupby(active_cols, dropna=False).ngroups

    print("=== Exploratory summary ===")
    print(f"Train rows: {len(train)}, features: {len(feature_cols)}")
    print(f"Class balance: {negatives} non-default, {positives} default ({labels.mean():.3f} positive rate)")
    print(f"Constant columns dropped: {constant_cols or 'none'}")
    print(f"Distinct profile combinations: {profile_count}")
    print(f"All-ones baseline F1: {f1_score(labels, np.ones(len(labels), dtype=np.int64), zero_division=0):.4f}")


def main() -> None:
    np.random.seed(SEED)

    # 1. Load data
    train = pd.read_csv("public/train.csv")
    test = pd.read_csv("public/test.csv")
    sample_submission = pd.read_csv("public/sample_submission.csv")

    feature_cols = [c for c in train.columns if c not in (ID_COL, TARGET_COL)]

    # 2. Exploratory analysis (printed only; no files written)
    run_eda(train, feature_cols)

    # 3. Drop constant features
    drop_cols = [c for c in CONSTANT_COLUMNS if c in train.columns]
    train = train.drop(columns=drop_cols)
    test = test.drop(columns=drop_cols)
    feature_cols = [c for c in train.columns if c not in (ID_COL, TARGET_COL)]

    # 4. Separate labels and features
    labels = train[TARGET_COL].to_numpy(np.int64)
    ordinal_columns = [c for c in ORDINAL_ORDERS if c in feature_cols]
    X = train[feature_cols].astype(str)
    X_test = test[feature_cols].astype(str)

    # 5. Hybrid encoding: ordinal for ordered bins, one-hot for nominal
    print("\n=== Feature encoding ===")
    print(f"Ordinal columns ({len(ordinal_columns)}): {ordinal_columns}")
    print(f"Nominal columns: {NOMINAL_COLUMNS}")

    # 6. Out-of-fold validation: encoder refit per fold, threshold tuned on OOF probabilities
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    for train_idx, valid_idx in cv.split(X, labels):
        encoder, model = fit_model(X.iloc[train_idx], labels[train_idx], ordinal_columns)
        oof[valid_idx] = model.predict_proba(encoder.transform(X.iloc[valid_idx]))[:, 1]

    threshold, oof_f1 = best_f1_threshold(labels, oof)
    print("\n=== Validation ===")
    print(f"Scheme: {N_FOLDS}-fold stratified CV, encoder refit inside each fold")
    print(f"OOF F1={oof_f1:.4f} at threshold={threshold:.3f}")

    # 7. Final model on all training data
    encoder, model = fit_model(X, labels, ordinal_columns)
    test_probabilities = model.predict_proba(encoder.transform(X_test))[:, 1]
    predictions = (test_probabilities >= threshold).astype(np.int64)

    # 8. Write submission
    submission = sample_submission[[ID_COL]].copy()
    submission[TARGET_COL] = predictions
    SUBMISSION_PATH.parent.mkdir(exist_ok=True)
    submission.to_csv(SUBMISSION_PATH, index=False)
    print("\n=== Submission ===")
    print(f"Wrote {SUBMISSION_PATH}")
    print(f"Test positive rate: {predictions.mean():.4f}")


if __name__ == "__main__":
    main()
