"""Classification and calibration metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


def ks_statistic(y_true, y_prob) -> float:
    """Return the maximum Kolmogorov-Smirnov separation."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    thresholds = np.linspace(0, 1, 101)
    positive = y_true == 1
    negative = y_true == 0
    if not positive.any() or not negative.any():
        return float("nan")
    tpr = np.asarray([(y_prob[positive] >= threshold).mean() for threshold in thresholds])
    fpr = np.asarray([(y_prob[negative] >= threshold).mean() for threshold in thresholds])
    return float(np.max(np.abs(tpr - fpr)))


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Compute weighted equal-width calibration error."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    edges = np.linspace(0, 1, n_bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= low) & (y_prob < high if high < 1 else y_prob <= high)
        if mask.any():
            error += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(error)


def calculate_metrics(y_true, y_prob) -> dict[str, float]:
    """Calculate the report metrics for one out-of-fold prediction vector."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    return {
        "AUROC": float(roc_auc_score(y_true, y_prob)),
        "PR-AUC": float(average_precision_score(y_true, y_prob)),
        "Brier": float(brier_score_loss(y_true, y_prob)),
        "KS": ks_statistic(y_true, y_prob),
        "ECE": expected_calibration_error(y_true, y_prob),
    }
