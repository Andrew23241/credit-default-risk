import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "n2", Path(__file__).resolve().parents[1] / "scripts/findings/n2_topk_curve.py")
n2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n2)

FAST = {"n_estimators": 30}


def _synthetic(n=1500, p=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logit = 2.0 * X[:, 3] - 1.5 * X[:, 7] + 0.5 * X[:, 0] - 2.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int32)
    return X, y


def test_parse_ks_clips_dedups_and_appends_all():
    assert n2.parse_ks("5,10,all", 8) == [5, 8]
    assert n2.parse_ks("3,1,3", 10) == [1, 3, 10]


def test_inner_split_is_disjoint_stratified_cover():
    y = np.r_[np.zeros(900, int), np.ones(100, int)]
    fit_i, hold_i = n2.inner_split(y, 0.2)
    assert len(np.intersect1d(fit_i, hold_i)) == 0
    assert len(fit_i) + len(hold_i) == len(y)
    assert y[hold_i].sum() == 20


def test_ranking_finds_signal_and_curve_runs():
    X, y = _synthetic()
    Xtr, ytr, Xva, yva = X[:1000], y[:1000], X[1000:], y[1000:]
    fit_i, hold_i = n2.inner_split(ytr)
    order, gain = n2.rank_features(Xtr[fit_i], ytr[fit_i], n_jobs=1, **FAST)
    assert set(order[:2]) == {3, 7}
    ks = n2.parse_ks("1,2,all", X.shape[1])
    curve, preds = n2.topk_curve(Xtr, ytr, Xva, yva, order, ks, fit_i, hold_i, n_jobs=1, **FAST)
    assert list(curve["k"]) == [1, 2, 12]
    row_all = curve.set_index("k").loc[12]
    assert abs(row_all["delta_vs_all"]) < 1e-12
    assert curve.set_index("k").loc[2, "auroc_valid"] > curve.set_index("k").loc[1, "auroc_valid"]
    assert curve["auroc_inner_holdout"].between(0, 1).all()
    k_star = n2.pick_k_inner(curve, tolerance=0.02)
    assert k_star in ks


def test_pick_k_inner_smallest_within_tolerance():
    curve = pd.DataFrame({"k": [5, 10, 50], "auroc_inner_holdout": [0.70, 0.745, 0.75]})
    assert n2.pick_k_inner(curve, 0.01) == 10
    assert n2.pick_k_inner(curve, 0.1) == 5


def test_woe_topk_numeric_only():
    X, y = _synthetic()
    names = [f"f{j}" for j in range(X.shape[1])]
    p, variables, _ = n2.woe_topk(X[:1000], y[:1000], X[1000:], names, [3, 7, 0])
    assert len(p) == 500 and np.all((p > 0) & (p < 1))
    assert variables == ["encoded:f3", "encoded:f7", "encoded:f0"]
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y[1000:], p) > 0.75
