"""Tests for the few-shot push members (scripts/push/run_ricl.py, run_proto.py) on synthetic data."""
import numpy as np
from scripts.push import run_proto as rpr
from scripts.push import run_ricl as rr


def _data(n=3000, d=40, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[rng.random((n, d)) < 0.1] = np.nan
    logit = 1.5 * np.nan_to_num(X[:, 0]) - 1.0 * np.nan_to_num(X[:, 1]) - 2.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int32)
    return X, y


def test_nearest_matches_bruteforce():
    rng = np.random.default_rng(1)
    pool, cen = rng.normal(size=(500, 5)), rng.normal(size=(7, 5))
    idx = rr._nearest(pool, cen, 20)
    d = ((cen[:, None, :] - pool[None]) ** 2).sum(-1)
    for i in range(7):
        assert set(idx[i]) == set(np.argsort(d[i])[:20])


def test_ricl_fit_predict_learns_signal():
    X, y = _data()
    m = rr.RICLMember(seed=1, fold=1, n_jobs=2, top_k=20, n_ctx=512, q_batch=128, diag_rows=200)
    m.fit(X[:2500], y[:2500])
    p = m.predict(X[2500:])
    assert p.shape == (500,) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y[2500:], p) > 0.7
    assert m.Z_pool_.shape[0] == 2500  # support pool = fit rows only


def test_proto_fit_predict_learns_signal():
    X, y = _data()
    m = rpr.ProtoMember(seed=1, fold=1, n_jobs=2, max_rounds=3, patience=2, n_episodes_pred=4)
    m.fit(X[:2500], y[:2500])
    p = m.predict(X[2500:])
    assert p.shape == (500,) and np.isfinite(p).all()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y[2500:], p) > 0.7
    assert len(m.y_pool_) == 2500
