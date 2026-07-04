import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
import os
import warnings

warnings.filterwarnings("ignore")

# Paths
TRAIN_PATH = "./input/train.csv"
TEST_PATH = "./input/test.csv"
SUB_PATH = "./submission/submission.csv"
os.makedirs("./submission", exist_ok=True)

# Load data
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

# Drop constant columns identified in data overview
drop_cols = ["Purpose Profile", "Credit Issue Level"]
train_df = train_df.drop(
    columns=[c for c in drop_cols if c in train_df.columns], errors="ignore"
)
test_df = test_df.drop(
    columns=[c for c in drop_cols if c in test_df.columns], errors="ignore"
)

# Separate target and ID
target_col = "Credit Default"
id_col = "Id"
y = train_df[target_col]
test_ids = test_df[id_col]

X = train_df.drop(columns=[target_col, id_col])
X_test = test_df.drop(columns=[id_col])

# Fill missing values
X = X.fillna("Missing")
X_test = X_test.fillna("Missing")

# Manual ordinal mappings to preserve feature order
ordinal_mappings = {
    "Income Level": {"Lower": 0, "Middle": 1, "Higher": 2, "Unknown": 3},
    "Credit Score Level": {"Lower": 0, "Middle": 1, "Higher": 2, "Unknown": 3},
    "Loan Size Level": {"Lower": 0, "Middle": 1, "Higher": 2},
    "Debt Burden Level": {"Lower": 0, "Middle": 1, "Higher": 2, "Unknown": 3},
    "Credit History Level": {"Shorter": 0, "Typical": 1, "Longer": 2},
    "Credit Utilization Level": {"Lower": 0, "Middle": 1, "Higher": 2},
    "Open Accounts Level": {"Fewer": 0, "Typical": 1, "More": 2},
    "Employment Profile": {
        "0-1 years": 0,
        "2-4 years": 1,
        "5-9 years": 2,
        "10+ years": 3,
    },
    "Term Profile": {"Short Term": 0, "Long Term": 1},
    "Home Ownership Profile": {"Rent": 0, "Home Mortgage": 1},
    "Income Reporting Profile": {"Often missing": 0, "Mostly reported": 1},
    "Delinquency Reporting Profile": {
        "Often missing": 0,
        "Mixed": 1,
        "Mostly reported": 2,
    },
    "Loan Reporting Profile": {"Often capped": 0, "Mixed": 1, "Standard": 2},
    "Score Anomaly Profile": {"Standard": 0, "Mixed": 1, "Often inflated": 2},
}


def apply_mappings(df, mappings):
    df = df.copy()
    for col, mapping in mappings.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
            if df[col].isna().any():
                max_val = max(mapping.values())
                df[col] = df[col].fillna(max_val + 1)
    return df


X = apply_mappings(X, ordinal_mappings)
X_test = apply_mappings(X_test, ordinal_mappings)

# Label encode remaining categorical columns
cat_cols = X.select_dtypes(include=["object"]).columns
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([X[col], X_test[col]], axis=0).astype(str)
    le.fit(combined)
    X[col] = le.transform(X[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))
    le_dict[col] = le

# Convert to numeric
X = X.astype(float)
X_test = X_test.astype(float)

# Cross-Validation for threshold optimization
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
best_iterations = []

params = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "is_unbalance": True,
    "seed": 42,
}

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    train_data = lgb.Dataset(X_tr, label=y_tr)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        num_boost_round=2000,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)],
    )

    oof_preds[val_idx] = model.predict(X_val)

    bi = getattr(model, "best_iteration", None)
    if bi is None:
        bi = 2000
    best_iterations.append(bi)
    print(f"Fold {fold+1} completed. Best iteration: {bi}")

# Find optimal threshold for F1
best_thresh = 0.5
best_f1 = 0
for t in np.arange(0.1, 0.9, 0.005):
    preds_binary = (oof_preds >= t).astype(int)
    f1 = f1_score(y, preds_binary, pos_label=1)
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = t

print(f"Best CV F1: {best_f1:.4f} at threshold: {best_thresh:.2f}")

# Train final model on full data
avg_best_iter = int(np.mean(best_iterations))
print(f"Training final model with {avg_best_iter} iterations...")

final_train_data = lgb.Dataset(X, label=y)
final_model = lgb.train(params, final_train_data, num_boost_round=avg_best_iter)

# Predict test set
test_probs = final_model.predict(X_test)
test_preds = (test_probs >= best_thresh).astype(int)

# Create submission
sub_df = pd.DataFrame({"Id": test_ids, "Credit Default": test_preds})
sub_df.to_csv(SUB_PATH, index=False)
print(f"Submission saved to {SUB_PATH}")
print(sub_df.head())
