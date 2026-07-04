"""Barcode-statistics (persistent homology) pipeline for credit default, bag level.

Follows the source flow: hybrid-encode the features (ordinal for the ranked bins,
one-hot for the nominal one), MinMax-scale, reduce with PCA, split into the default
and non-default point clouds, balance by undersampling the majority, then draw many
random landmark subsamples per class. Each subsample is summarized by twelve barcode
statistics of its H0 and H1 persistence diagrams, and classifiers are trained to
label a subsample by its class. This is the method's native task; turning it into a
per-applicant predictor is handled separately.
"""

import numpy as np
import pandas as pd
from ripser import ripser
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.svm import SVC
from xgboost import XGBClassifier

SEED = 42
N_FOLDS = 5
PCA_VARIANCE = 0.90
LANDMARK_PERCENTAGE = 60
N_LANDMARK_FILES = 500
MAX_HOMOLOGY_DIM = 1
ID_COL = "Id"
TARGET_COL = "Credit Default"
CONSTANT_COLUMNS = ["Purpose Profile", "Credit Issue Level"]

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
            ("nominal", OneHotEncoder(drop="first", handle_unknown="ignore"), NOMINAL_COLUMNS),
        ]
    )


def compute_barcode_statistics(diagram: np.ndarray) -> list[float]:
    """Twelve summary statistics of one persistence diagram (birth/death pairs)."""
    if len(diagram) == 0:
        return [0.0] * 12
    diagram = np.asarray(diagram, dtype=float)
    birth, death = diagram[:, 0], diagram[:, 1]
    persistence = death - birth
    valid = np.isfinite(birth) & np.isfinite(death) & (persistence >= 0)
    birth, death, persistence = birth[valid], death[valid], persistence[valid]
    if len(birth) == 0:
        return [0.0] * 12
    gap = np.max(death) - death
    return [
        np.mean(birth), np.mean(death), np.mean(persistence), np.mean(gap),
        np.median(birth), np.median(death), np.median(persistence), np.median(gap),
        np.std(birth), np.std(death), np.std(persistence), np.std(gap),
    ]


def barcode_vector(cloud: np.ndarray) -> list[float]:
    diagrams = ripser(cloud, maxdim=MAX_HOMOLOGY_DIM)["dgms"]
    vector: list[float] = []
    for dim in range(MAX_HOMOLOGY_DIM + 1):
        vector.extend(compute_barcode_statistics(diagrams[dim]))
    return vector


def landmark_bag_features(class_points: np.ndarray, label: int, seed: int) -> tuple[list, list]:
    """N_LANDMARK_FILES random subsamples of one class at LANDMARK_PERCENTAGE, each
    turned into a barcode-statistics row."""
    rng = np.random.default_rng(seed)
    size = max(int(len(class_points) * LANDMARK_PERCENTAGE / 100), MAX_HOMOLOGY_DIM + 2)
    rows = [barcode_vector(class_points[rng.choice(len(class_points), size, replace=False)])
            for _ in range(N_LANDMARK_FILES)]
    return rows, [label] * len(rows)


def bag_models() -> dict:
    return {
        "svm": SVC(random_state=SEED),
        "knn": KNeighborsClassifier(),
        "xgb": XGBClassifier(eval_metric="logloss", random_state=SEED),
        "logistic": LogisticRegression(max_iter=1000, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    }


def main() -> None:
    np.random.seed(SEED)

    train = pd.read_csv("public/train.csv")
    drop_cols = [c for c in CONSTANT_COLUMNS if c in train.columns]
    train = train.drop(columns=drop_cols)

    labels = train[TARGET_COL].to_numpy(np.int64)
    feature_cols = [c for c in train.columns if c not in (ID_COL, TARGET_COL)]
    ordinal_columns = [c for c in ORDINAL_ORDERS if c in feature_cols]
    features = train[feature_cols].astype(str)

    # Steps 1: hybrid encode, scale, PCA, then split the class point clouds.
    encoder = build_encoder(ordinal_columns).fit(features)
    scaler = MinMaxScaler().fit(encoder.transform(features))
    encoded_scaled = scaler.transform(encoder.transform(features))
    pca = PCA(n_components=PCA_VARIANCE, random_state=SEED).fit(encoded_scaled)
    points = pca.transform(encoded_scaled)
    print(f"PCA components: {pca.n_components_} retaining {pca.explained_variance_ratio_.sum():.2%}")

    default_points = points[labels == 1]
    non_default_points = points[labels == 0]

    # Step 2: undersample the majority (non-default) to the minority count.
    rng = np.random.default_rng(SEED)
    n = min(len(default_points), len(non_default_points))
    non_default_bal = non_default_points[rng.choice(len(non_default_points), n, replace=False)]
    print(f"Balanced classes to {n} rows each")

    # Steps 3-6: landmark subsamples -> barcodes -> combined dataset (both classes).
    pos_rows, pos_labels = landmark_bag_features(default_points, 1, seed=1)
    neg_rows, neg_labels = landmark_bag_features(non_default_bal, 0, seed=2)
    barcode_columns = [f"g{i}_{j}" for j in range(MAX_HOMOLOGY_DIM + 1) for i in range(1, 13)]
    barcode_data = pd.DataFrame(pos_rows + neg_rows, columns=barcode_columns)
    barcode_data["label"] = pos_labels + neg_labels
    barcode_data = barcode_data.sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(
        f"Barcode dataset: {barcode_data.shape[0]} landmark sets (L{LANDMARK_PERCENTAGE}%), "
        f"{len(barcode_columns)} features, shuffled"
    )

    bag_X = barcode_data.drop(columns=["label"]).to_numpy(dtype=float)
    bag_y = barcode_data["label"].to_numpy(dtype=np.int64)

    # Step 7: train and score classifiers on the shuffled barcode dataset.
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    print("\nBarcode-level classification (F1 on held-out landmark sets, chance ~0.5):")
    for name, model in bag_models().items():
        scores = cross_val_score(model, bag_X, bag_y, cv=cv, scoring="f1", n_jobs=-1)
        print(f"  {name:14s} F1 {scores.mean():.4f} +/- {scores.std():.4f}")


if __name__ == "__main__":
    main()
