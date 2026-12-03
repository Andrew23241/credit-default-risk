import numpy as np
import pytest
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from src.metrics import (
    calculate_metrics,
    choose_threshold,
    delong_test,
    ks_exact,
    threshold_metrics,
)


def _data(n=400, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    p1 = 1 / (1 + np.exp(-(1.2 * y + rng.normal(size=n))))
    p2 = 1 / (1 + np.exp(-(0.6 * y + rng.normal(size=n))))
    if ties:
        p1, p2 = np.round(p1, 1), np.round(p2, 1)
    return y, p1, p2


def test_backward_compatible_keys_and_gini():
    y, p1, _ = _data()
    metrics = calculate_metrics(y, p1)
    for key in ("AUROC", "PR-AUC", "Brier", "KS", "ECE", "Gini", "KS_grid"):
        assert key in metrics
    assert metrics["Gini"] == pytest.approx(2 * roc_auc_score(y, p1) - 1)


@pytest.mark.parametrize("ties", [False, True])
def test_exact_ks_matches_brute_force(ties):
    y, p1, _ = _data(seed=3, ties=ties)
    brute = max(abs((p1[y == 1] >= t).mean() - (p1[y == 0] >= t).mean())
                for t in np.unique(np.concatenate([p1, [np.inf]])))
    assert ks_exact(y, p1) == pytest.approx(brute, abs=1e-12)
    assert calculate_metrics(y, p1)["KS"] >= calculate_metrics(y, p1)["KS_grid"] - 1e-12


def _brute_delong(y, p1, p2):
    def psi(a, b):
        return (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])
    comps = []
    for p in (p1, p2):
        matrix = psi(p[y == 1], p[y == 0])
        comps.append((matrix.mean(), matrix.mean(axis=1), matrix.mean(axis=0)))
    m, n = (y == 1).sum(), (y == 0).sum()
    v10 = np.vstack([c[1] for c in comps])
    v01 = np.vstack([c[2] for c in comps])
    s = np.cov(v10) / m + np.cov(v01) / n
    delta = comps[0][0] - comps[1][0]
    se = np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    return comps[0][0], comps[1][0], delta, se


@pytest.mark.parametrize("ties", [False, True])
def test_delong_matches_brute_force(ties):
    y, p1, p2 = _data(n=300, seed=7, ties=ties)
    result = delong_test(y, p1, p2)
    auc1, auc2, delta, se = _brute_delong(y, p1, p2)
    assert result["auc1"] == pytest.approx(auc1, abs=1e-12)
    assert result["auc1"] == pytest.approx(roc_auc_score(y, p1), abs=1e-12)
    assert result["auc2"] == pytest.approx(auc2, abs=1e-12)
    assert result["delta"] == pytest.approx(delta, abs=1e-12)
    assert result["se"] == pytest.approx(se, rel=1e-9)
    z = delta / se
    assert result["z"] == pytest.approx(z, rel=1e-9)
    assert result["p"] == pytest.approx(2 * norm.sf(abs(z)), rel=1e-9)
    assert result["ci_low"] == pytest.approx(delta - 1.959963984540054 * se, rel=1e-9)


def test_delong_identical_predictions():
    y, p1, _ = _data()
    result = delong_test(y, p1, p1)
    assert result["delta"] == 0 and result["p"] == 1.0


def test_threshold_metrics_confusion_counts():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1, 0.7, 0.3])
    out = threshold_metrics(y, p, 0.5)
    assert (out["TP"], out["FP"], out["TN"], out["FN"]) == (2, 1, 2, 1)
    assert out["Sensitivity"] == pytest.approx(2 / 3)
    assert out["Specificity"] == pytest.approx(2 / 3)
    assert out["Precision"] == pytest.approx(2 / 3)
    assert out["F1"] == pytest.approx(2 / 3)


def test_choose_threshold_rules_are_optimal_on_grid():
    y, p1, _ = _data(seed=11)
    thr_f1 = choose_threshold(y, p1, "f1")
    best_f1 = max(threshold_metrics(y, p1, t)["F1"] for t in np.unique(p1))
    assert threshold_metrics(y, p1, thr_f1)["F1"] == pytest.approx(best_f1)
    thr_j = choose_threshold(y, p1, "youden")
    j = lambda t: (threshold_metrics(y, p1, t)["Sensitivity"]
                   + threshold_metrics(y, p1, t)["Specificity"] - 1)
    assert j(thr_j) == pytest.approx(max(j(t) for t in np.unique(p1)))
    with pytest.raises(ValueError):
        choose_threshold(y, p1, "nope")
