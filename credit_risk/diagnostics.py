"""Descriptive diagnostics derived exclusively from held-out predictions."""
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve, f1_score, precision_score, recall_score


def reliability(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    ids = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        mask = ids == i
        rows.append({"lower": i / bins, "upper": (i + 1) / bins, "records": int(mask.sum()),
                     "mean_probability": float(p[mask].mean()) if mask.any() else None,
                     "observed_rate": float(y[mask].mean()) if mask.any() else None})
    return rows


def curve_data(frame):
    y = frame.observed_default.to_numpy()
    s = frame.risk_score.to_numpy()
    p = frame.estimated_probability.to_numpy()
    fpr, tpr, _ = roc_curve(y, s)
    precision, recall, _ = precision_recall_curve(y, s)
    edges = np.linspace(0, 1, 21)
    thresholds = []
    for t in np.linspace(0, 1, 101):
        decisions = s >= t
        thresholds.append({"threshold": float(t), "flagged": float(decisions.mean()),
                           "f1": float(f1_score(y, decisions, zero_division=0)),
                           "precision": float(precision_score(y, decisions, zero_division=0)),
                           "recall": float(recall_score(y, decisions, zero_division=0))})
    return {
        "roc": {"x": fpr.tolist(), "y": tpr.tolist()},
        "precision_recall": {"x": recall[::-1].tolist(), "y": precision[::-1].tolist()},
        "raw_reliability": reliability(y, s),
        "calibrated_reliability": reliability(y, p),
        "score_histogram": {"edges": edges.tolist(),
                            "non_default": (np.histogram(s[y == 0], edges)[0] / (y == 0).sum()).tolist(),
                            "default": (np.histogram(s[y == 1], edges)[0] / (y == 1).sum()).tolist()},
        "thresholds": thresholds,
    }
