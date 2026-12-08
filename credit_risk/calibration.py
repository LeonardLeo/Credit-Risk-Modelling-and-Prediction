"""Fold-local sigmoid calibration for weighted classifier scores."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def logit_column(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Scores must be a finite one-dimensional array in [0, 1].")
    clipped = np.clip(scores, 1e-7, 1 - 1e-7)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_calibrator(scores, y):
    """Fit only to predictions generated without their corresponding labels."""
    return LogisticRegression(C=1.0, max_iter=1000).fit(logit_column(scores), y)


def calibrate(calibrator, scores):
    return calibrator.predict_proba(logit_column(scores))[:, 1]


def probability_metrics(y, raw, calibrated, reference):
    return {
        "brier_raw": float(brier_score_loss(y, raw)),
        "brier_calibrated": float(brier_score_loss(y, calibrated)),
        "brier_reference": float(brier_score_loss(y, reference)),
        "log_loss_raw": float(log_loss(y, raw, labels=[0, 1])),
        "log_loss_calibrated": float(log_loss(y, calibrated, labels=[0, 1])),
        "log_loss_reference": float(log_loss(y, reference, labels=[0, 1])),
        "mean_estimated_probability": float(np.mean(calibrated)),
    }
