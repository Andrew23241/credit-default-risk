"""Classification, calibration, threshold and significance metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true, y_prob) -> float:
    """Legacy KS on a fixed 101-point threshold grid (kept for comparison as ``KS_grid``).

    It under-estimates the exact KS when scores are compressed (audit R3.2-7); the
    reported ``KS`` is :func:`ks_exact`.
    """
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


def ks_exact(y_true, y_prob) -> float:
    """Exact two-sample KS = max |TPR - FPR| over every distinct score threshold."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, np.asarray(y_prob))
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
    """Threshold-free metrics for one prediction vector.

    Keys kept from the original version: AUROC, PR-AUC, Brier, KS, ECE. ``KS`` is now the
    exact max|TPR-FPR| (previously a 101-point grid, still available as ``KS_grid``).
    Added: ``Gini`` = 2*AUROC - 1.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    auroc = float(roc_auc_score(y_true, y_prob))
    return {
        "AUROC": auroc,
        "Gini": 2.0 * auroc - 1.0,
        "PR-AUC": float(average_precision_score(y_true, y_prob)),
        "Brier": float(brier_score_loss(y_true, y_prob)),
        "KS": ks_exact(y_true, y_prob),
        "KS_grid": ks_statistic(y_true, y_prob),
        "ECE": expected_calibration_error(y_true, y_prob),
    }


def choose_threshold(y_inner, p_inner, rule: str = "f1") -> float:
    """Pick a decision threshold on (inner, training-fold) OOF predictions.

    ``rule='f1'`` maximises F1; ``rule='youden'`` maximises TPR - FPR. A case is predicted
    positive when ``p >= threshold``.
    """
    y_inner = np.asarray(y_inner).astype(int)
    p_inner = np.asarray(p_inner, dtype=np.float64)
    if len(np.unique(y_inner)) < 2:
        raise ValueError("threshold selection needs both classes")
    if rule == "f1":
        precision, recall, thresholds = precision_recall_curve(y_inner, p_inner)
        precision, recall = precision[:-1], recall[:-1]
        denominator = precision + recall
        f1 = np.divide(2 * precision * recall, denominator,
                       out=np.zeros_like(denominator), where=denominator > 0)
        return float(thresholds[int(np.argmax(f1))])
    if rule == "youden":
        fpr, tpr, thresholds = roc_curve(y_inner, p_inner)
        finite = np.isfinite(thresholds)
        index = int(np.argmax((tpr - fpr)[finite]))
        return float(thresholds[finite][index])
    raise ValueError(f"unknown threshold rule: {rule}")


def threshold_metrics(y, p, threshold: float) -> dict[str, float]:
    """F1, sensitivity, specificity, precision and confusion counts at ``p >= threshold``."""
    y = np.asarray(y).astype(int)
    predicted = np.asarray(p) >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = int(np.sum(~predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    nan = float("nan")
    return {
        "threshold": float(threshold),
        "F1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else nan,
        "Sensitivity": tp / (tp + fn) if (tp + fn) else nan,
        "Specificity": tn / (tn + fp) if (tn + fp) else nan,
        "Precision": tp / (tp + fp) if (tp + fp) else nan,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


def _midrank(x: np.ndarray) -> np.ndarray:
    """1-based midranks (ties share their average rank)."""
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    n = len(x)
    ranks_sorted = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks_sorted[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _delong_components(y, scores):
    """Fast DeLong (Sun & Xu, 2014): AUCs and the structural-component covariance."""
    y = np.asarray(y).astype(int)
    positive = scores[:, y == 1]
    negative = scores[:, y == 0]
    m, n = positive.shape[1], negative.shape[1]
    if m == 0 or n == 0:
        raise ValueError("DeLong test needs both classes")
    k = scores.shape[0]
    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(positive[r])
        ty[r] = _midrank(negative[r])
        tz[r] = _midrank(np.concatenate([positive[r], negative[r]]))
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n          # per positive: P(score_pos > score_neg)
    v10 = 1.0 - (tz[:, m:] - ty) / m    # per negative: P(score_pos > score_neg)
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    covariance = sx / m + sy / n
    return aucs, covariance


def delong_test(y, p1, p2, alpha: float = 0.05) -> dict[str, float]:
    """Paired DeLong test for AUC(p1) - AUC(p2) on the same rows.

    Returns auc1, auc2, delta, se, z, two-sided p and a (1-alpha) CI for delta.
    Complexity O(n log n) per model (sorting); ties handled by midranks.
    """
    scores = np.vstack([np.asarray(p1, dtype=np.float64), np.asarray(p2, dtype=np.float64)])
    aucs, cov = _delong_components(y, scores)
    delta = float(aucs[0] - aucs[1])
    variance = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    se = float(np.sqrt(max(variance, 0.0)))
    if se > 0:
        z = delta / se
        p_value = float(2 * norm.sf(abs(z)))
    else:
        z = 0.0 if delta == 0 else float(np.sign(delta) * np.inf)
        p_value = 1.0 if delta == 0 else 0.0
    critical = float(norm.ppf(1 - alpha / 2))
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "delta": delta, "se": se,
            "z": float(z), "p": p_value,
            "ci_low": delta - critical * se, "ci_high": delta + critical * se}


def subgroup_metrics(y_true, y_prob, groups, fold_ids=None) -> list[dict]:
    """AUROC, n and default rate per subgroup (e.g. NAME_CONTRACT_TYPE) of pooled OOF scores.

    ``groups`` is aligned row-by-row with ``y_true``/``y_prob``; missing groups are labelled
    ``"<missing>"``. With ``fold_ids`` the per-fold AUROC mean/std inside each subgroup is
    added (folds where the subgroup has only one class are skipped). AUROC is NaN for a
    subgroup containing a single class.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    groups = np.asarray([("<missing>" if g is None or (isinstance(g, float) and np.isnan(g))
                          else str(g)) for g in groups], dtype=object)
    if not (len(y_true) == len(y_prob) == len(groups)):
        raise ValueError("y_true, y_prob and groups must have the same length")
    rows = []
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        yg, pg = y_true[mask], y_prob[mask]
        two_classes = len(np.unique(yg)) == 2
        row = {"subgroup": group, "n": int(mask.sum()), "n_default": int(yg.sum()),
               "default_rate": float(yg.mean()) if mask.any() else float("nan"),
               "AUROC": float(roc_auc_score(yg, pg)) if two_classes else float("nan")}
        if fold_ids is not None:
            fold_ids_arr = np.asarray(fold_ids)
            per_fold = []
            for fold in np.unique(fold_ids_arr[mask]):
                fm = mask & (fold_ids_arr == fold)
                if len(np.unique(y_true[fm])) == 2:
                    per_fold.append(roc_auc_score(y_true[fm], y_prob[fm]))
            per_fold = np.asarray(per_fold, dtype=np.float64)
            row["AUROC_fold_mean"] = float(per_fold.mean()) if len(per_fold) else float("nan")
            row["AUROC_fold_std"] = (float(per_fold.std(ddof=1)) if len(per_fold) > 1
                                     else float("nan"))
            row["n_folds_scored"] = int(len(per_fold))
        rows.append(row)
    return rows
