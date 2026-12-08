"""Nested validation and final model fitting."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder

from .calibration import fit_calibrator, calibrate, probability_metrics
from .data import FEATURES, ORDERS, profile_groups

SEED = 42
THRESHOLDS = np.arange(10, 190) / 200


def make_model(kind: str = "ordinal", features=None) -> Pipeline:
    features = list(FEATURES if features is None else features)
    if not features or len(set(features)) != len(features) or not set(features) <= set(FEATURES):
        raise ValueError("Invalid feature subset.")
    if kind not in {"ordinal", "categorical", "topology"}:
        raise ValueError(f"Unknown model: {kind}")
    encoder = (OneHotEncoder(handle_unknown="ignore") if kind == "categorical" else
               OrdinalEncoder(categories=[ORDERS[c] for c in features]))
    steps = [("encode", ColumnTransformer([("features", encoder, features)]))]
    if kind == "topology":
        from research.topology import LocalTopology
        steps.extend([
            ("scale", MinMaxScaler()),
            ("geometry", FeatureUnion([
                ("original", FunctionTransformer(feature_names_out="one-to-one")),
                ("topology", LocalTopology()),
            ])),
        ])
    steps.append(("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)))
    return Pipeline(steps)


def select_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    y, scores = np.asarray(y), np.asarray(scores)
    if y.shape != scores.shape or y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Threshold selection requires aligned scores and both classes.")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Scores must be finite and lie in [0, 1].")
    return float(max(THRESHOLDS, key=lambda t: (f1_score(y, scores >= t, zero_division=0), t)))


def splits(X, y, groups, folds, seed):
    splitter = (StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed) if groups is None
                else StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed))
    for tr, va in splitter.split(X, y, groups):
        if len(np.unique(y[tr])) != 2 or len(np.unique(y[va])) != 2:
            raise ValueError("A validation split lacks one outcome class.")
        if groups is not None and set(groups[tr]) & set(groups[va]):
            raise RuntimeError("Identical profile leaked across folds.")
        yield tr, va


def out_of_fold_scores(X, y, kind, groups=None, folds=4, seed=SEED):
    scores = np.full(len(y), np.nan)
    for tr, va in splits(X, y, groups, folds, seed):
        model = make_model(kind).fit(X.iloc[tr], y[tr])
        scores[va] = model.predict_proba(X.iloc[va])[:, 1]
    if not np.isfinite(scores).all():
        raise RuntimeError("Incomplete validation scores.")
    return scores


def diagnostics(y, scores, decisions):
    tn, fp, fn, tp = confusion_matrix(y, decisions, labels=[0, 1]).ravel()
    return {
        "records": int(len(y)), "defaults": int(np.sum(y)),
        "f1": float(f1_score(y, decisions, zero_division=0)),
        "precision": float(precision_score(y, decisions, zero_division=0)),
        "recall": float(recall_score(y, decisions, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, decisions)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def evaluate(X: pd.DataFrame, y: np.ndarray, kind: str, grouped: bool = False):
    groups = profile_groups(X) if grouped else None
    scores = np.full(len(y), np.nan)
    thresholds = np.full(len(y), np.nan)
    probabilities = np.full(len(y), np.nan)
    reference = np.full(len(y), np.nan)
    fold_ids = np.zeros(len(y), dtype=int)
    fold_metrics = []
    for number, (tr, va) in enumerate(splits(X, y, groups, 5, SEED), 1):
        X_tr, y_tr = X.iloc[tr], y[tr]
        inner_groups = None if groups is None else groups[tr]
        inner = out_of_fold_scores(X_tr, y_tr, kind, inner_groups, seed=SEED + number)
        threshold = select_threshold(y_tr, inner)
        calibrator = fit_calibrator(inner, y_tr)
        model = make_model(kind).fit(X_tr, y_tr)
        score = model.predict_proba(X.iloc[va])[:, 1]
        scores[va], thresholds[va], fold_ids[va] = score, threshold, number
        probabilities[va] = calibrate(calibrator, score)
        reference[va] = float(y_tr.mean())
        fold_metrics.append({"fold": number, "threshold": threshold,
                             **diagnostics(y[va], score, score >= threshold),
                             **probability_metrics(y[va], score, probabilities[va], reference[va])})
    if not np.isfinite(scores).all() or not np.isfinite(thresholds).all() or not (fold_ids > 0).all():
        raise RuntimeError("Incomplete outer validation.")
    decisions = (scores >= thresholds).astype(int)
    if not np.isfinite(probabilities).all() or not np.isfinite(reference).all():
        raise RuntimeError("Incomplete probability estimates.")
    summary = {"pooled": {**diagnostics(y, scores, decisions),
                          **probability_metrics(y, scores, probabilities, reference)}, "folds": fold_metrics}
    return summary, pd.DataFrame({"fold": fold_ids, "observed_default": y, "risk_score": scores,
                                  "estimated_probability": probabilities,
                                  "reference_probability": reference,
                                  "threshold": thresholds, "predicted_default": decisions})


def fit_final(X, y, kind):
    scores = out_of_fold_scores(X, y, kind, folds=5)
    threshold = select_threshold(y, scores)
    return make_model(kind).fit(X, y), threshold, fit_calibrator(scores, y)


def feature_effects(model, kind):
    names = list(model.named_steps["encode"].get_feature_names_out())
    if kind == "topology":
        names += list(model.named_steps["geometry"].transformer_list[1][1].get_feature_names_out())
    values = model.named_steps["classifier"].coef_[0]
    return pd.DataFrame({"encoded_feature": names, "coefficient": values}).sort_values("coefficient")
