"""Credit default prediction via out-of-fold profile default rates and an F1 threshold."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
N_FOLDS = 10
ID_COL = "Id"
TARGET_COL = "Credit Default"
THRESHOLD_GRID = np.arange(0.01, 0.99, 0.005)


def active_features(frame: pd.DataFrame) -> list[str]:
    feature_cols = [col for col in frame.columns if col not in (ID_COL, TARGET_COL)]
    return [col for col in feature_cols if frame[col].nunique(dropna=False) > 1]


def pattern_default_probabilities(
    rows: pd.DataFrame,
    reference: pd.DataFrame,
    features: list[str],
    global_mean: float,
) -> np.ndarray:
    rates = reference.groupby(features, dropna=False)[TARGET_COL].mean()
    mapped = rows.set_index(features).index.map(rates).to_numpy(dtype=float)
    return np.where(pd.isna(mapped), global_mean, mapped)


def best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    best_threshold = 0.5
    best_score = -1.0
    for threshold in THRESHOLD_GRID:
        predictions = (probabilities >= threshold).astype(np.int64)
        score = f1_score(labels, predictions, pos_label=1, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, best_score


def main() -> None:
    np.random.seed(SEED)

    train = pd.read_csv("public/train.csv")
    test = pd.read_csv("public/test.csv")
    sample_submission = pd.read_csv("public/sample_submission.csv")

    features = active_features(train)
    labels = train[TARGET_COL].to_numpy(dtype=np.int64)
    global_mean = float(labels.mean())

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_probabilities = np.zeros(len(train), dtype=float)

    for train_idx, valid_idx in cv.split(train, labels):
        fold_train = train.iloc[train_idx]
        fold_valid = train.iloc[valid_idx]
        oof_probabilities[valid_idx] = pattern_default_probabilities(
            fold_valid,
            fold_train,
            features,
            global_mean,
        )

    threshold, oof_f1 = best_f1_threshold(labels, oof_probabilities)
    print(f"OOF F1={oof_f1:.4f} at threshold={threshold:.3f}")

    test_probabilities = pattern_default_probabilities(test, train, features, global_mean)
    predictions = (test_probabilities >= threshold).astype(np.int64)

    submission = sample_submission[[ID_COL]].copy()
    submission[TARGET_COL] = predictions

    submission_dir = Path("submission")
    submission_dir.mkdir(exist_ok=True)
    submission.to_csv(submission_dir / "submission.csv", index=False)


if __name__ == "__main__":
    main()
