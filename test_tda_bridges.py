"""Compare three per-applicant bridges from TDA barcode features (5-fold OOF)."""

import time

import numpy as np
import pandas as pd
from ripser import ripser
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

SEED = 42
N_FOLDS = 5
PCA_VARIANCE = 0.90
K_NEIGHBORS = 40
MAX_HOMOLOGY_DIM = 1
THRESHOLD_GRID = np.arange(0.05, 0.95, 0.005)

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
CONSTANT_COLUMNS = ["Purpose Profile", "Credit Issue Level"]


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


def barcode_stats(diagram: np.ndarray) -> list[float]:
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


def barcode_from_cloud(cloud: np.ndarray) -> np.ndarray:
    diagrams = ripser(cloud, maxdim=MAX_HOMOLOGY_DIM)["dgms"]
    row: list[float] = []
    for dim in range(MAX_HOMOLOGY_DIM + 1):
        row.extend(barcode_stats(diagrams[dim]))
    return np.asarray(row, dtype=float)


def local_barcodes(reference: np.ndarray, queries: np.ndarray) -> np.ndarray:
    k = min(K_NEIGHBORS, len(reference))
    neighbor_ids = NearestNeighbors(n_neighbors=k).fit(reference).kneighbors(queries, return_distance=False)
    return np.vstack([barcode_from_cloud(reference[ids]) for ids in neighbor_ids])


def best_f1(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    best_threshold, best_score = 0.5, -1.0
    for threshold in THRESHOLD_GRID:
        f1 = f1_score(labels, (scores >= threshold).astype(np.int64), zero_division=0)
        if f1 > best_score:
            best_score, best_threshold = f1, float(threshold)
    return best_threshold, best_score


def row_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )


def main() -> None:
    np.random.seed(SEED)
    train = pd.read_csv("public/train.csv")
    train = train.drop(columns=[c for c in CONSTANT_COLUMNS if c in train.columns])

    labels = train["Credit Default"].to_numpy(np.int64)
    feature_cols = [c for c in train.columns if c not in ("Id", "Credit Default")]
    ordinal_columns = [c for c in ORDINAL_ORDERS if c in feature_cols]
    features = train[feature_cols].astype(str)

    oof_a = np.zeros(len(train))
    oof_b = np.zeros(len(train))
    oof_c = np.zeros(len(train))
    oof_base = np.zeros(len(train))

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (train_idx, val_idx) in enumerate(cv.split(features, labels), start=1):
        t0 = time.time()
        encoder = build_encoder(ordinal_columns).fit(features.iloc[train_idx])
        scaler = MinMaxScaler().fit(encoder.transform(features.iloc[train_idx]))
        train_enc = scaler.transform(encoder.transform(features.iloc[train_idx]))
        val_enc = scaler.transform(encoder.transform(features.iloc[val_idx]))
        pca = PCA(n_components=PCA_VARIANCE, random_state=SEED).fit(train_enc)
        train_pts = pca.transform(train_enc)
        val_pts = pca.transform(val_enc)

        train_bc = local_barcodes(train_pts, train_pts)
        val_bc = local_barcodes(train_pts, val_pts)
        y_train = labels[train_idx]

        model_a = row_model().fit(train_bc, y_train)
        oof_a[val_idx] = model_a.predict_proba(val_bc)[:, 1]

        train_hybrid = np.hstack([train_pts, train_bc])
        val_hybrid = np.hstack([val_pts, val_bc])
        model_b = row_model().fit(train_hybrid, y_train)
        oof_b[val_idx] = model_b.predict_proba(val_hybrid)[:, 1]

        proto_def = train_bc[y_train == 1].mean(axis=0)
        proto_non = train_bc[y_train == 0].mean(axis=0)
        dist_def = np.linalg.norm(val_bc - proto_def, axis=1)
        dist_non = np.linalg.norm(val_bc - proto_non, axis=1)
        oof_c[val_idx] = dist_non - dist_def

        model_base = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
        model_base.fit(train_enc, y_train)
        oof_base[val_idx] = model_base.predict_proba(val_enc)[:, 1]

        print(f"Fold {fold}/{N_FOLDS} done in {time.time() - t0:.0f}s")

    results = []
    for name, oof in [
        ("A: local-cloud barcode classifier", oof_a),
        ("B: PCA + local barcode features", oof_b),
        ("C: prototype distance in barcode space", oof_c),
        ("Baseline: hybrid logistic (no TDA)", oof_base),
        ("Reference: train_2 hybrid logistic OOF", None),
    ]:
        if oof is None:
            results.append((name, 0.4641, 0.400))
            continue
        threshold, f1 = best_f1(labels, oof)
        results.append((name, f1, threshold))

    print("\nPer-applicant OOF F1 (5-fold, honest CV):")
    print(f"{'Option':<42} {'OOF F1':>8} {'Threshold':>10}")
    print("-" * 62)
    for name, f1, threshold in results:
        print(f"{name:<42} {f1:8.4f} {threshold:10.3f}")


if __name__ == "__main__":
    main()
