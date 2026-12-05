import importlib.util
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

spec = importlib.util.spec_from_file_location(
    "s3", Path(__file__).resolve().parents[1] / "scripts/findings/s3_label_propagation.py")
s3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s3)


def _clusters(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    X = rng.normal(size=(n, 5)) + y[:, None] * 2.5
    return X, y


def test_graph_symmetric_no_self():
    X, _ = _clusters(100)
    W, sigma = s3.knn_graph(X, k=5, n_jobs=1)
    assert sigma > 0
    assert abs(W - W.T).max() < 1e-12
    assert W.diagonal().sum() == 0
    P = s3.row_stochastic(W)
    np.testing.assert_allclose(np.asarray(P.sum(axis=1)).ravel(), 1.0)


def test_propagation_separates_clusters():
    X, y = _clusters()
    W, _ = s3.knn_graph(X, k=10, n_jobs=1)
    P = s3.row_stochastic(W)
    mask = np.arange(len(y)) % 2 == 0
    f = s3.propagate(P, mask, y)
    assert f.min() >= 0 and f.max() <= 1
    assert roc_auc_score(y[~mask], f[~mask]) > 0.9


def test_crossfit_own_label_unused_and_valid_labels_absent():
    X, y = _clusters(300, seed=1)
    Xtr, ytr, Xva = X[:200], y[:200], X[200:]
    tr, va, info = s3.lp_crossfit(Xtr, ytr, Xva, k=10, n_jobs=1)
    assert tr.shape == (200,) and va.shape == (100,)
    assert np.isfinite(tr).all() and np.isfinite(va).all()
    assert info["n_nodes"] == 300
    # a row held out of the seed mask: flipping its label must not change its own score
    i = int(np.flatnonzero(ytr == 1)[0])
    W, _ = s3.knn_graph(np.vstack([Xtr, Xva]), k=10, n_jobs=1)
    P = s3.row_stochastic(W)
    mask = np.ones(300, dtype=bool)
    mask[200:] = False
    mask[i] = False
    ya = np.concatenate([ytr, np.zeros(100)])
    yb = ya.copy()
    yb[i] = 1 - yb[i]
    assert s3.propagate(P, mask, ya)[i] == s3.propagate(P, mask, yb)[i]
    assert roc_auc_score(ytr, tr) > 0.9


def test_select_graph_features_excludes_target_and_duplicates():
    names = ["a", "neighbors_target_mean_500", "b", "a", "X_target_mean", "c", "d"]
    gain = np.array([10, 99, 8, 9, 50, 0, 1.0])
    assert s3.select_graph_features(names, gain, top_k=3) == [0, 2, 6]


def test_corr_pair():
    a = np.array([1, 2, 3, np.nan, 5.0])
    r = s3.corr_pair(a, a * 2)
    assert abs(r["pearson"] - 1) < 1e-9 and r["n"] == 4
