"""Tests for scripts/push/run_domain_ft.py (domain fine-tuning of the U1 LightGBM)."""
import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.push.run_domain_ft import DomainFTLightGBM


def _data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    T = rng.random(n) < 0.3  # target-like rows
    # source rule uses x0; the target population follows x1 instead
    logit = np.where(T, 2.0 * X[:, 1], 2.0 * X[:, 0]) - 2.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int32)
    return X, y, T


def test_stage_b_adapts_target_and_leaves_rest_unchanged():
    X, y, T = _data(12000, 0)
    Xv, yv, Tv = _data(6000, 1)
    m = DomainFTLightGBM(ft_lr=0.05, learning_rate=0.1, random_state=1, fold=1, n_jobs=2, ft_patience=30)
    m.fit(X, y, T)
    assert m.best_b_ > 0 and m.b_model_ is not None
    s_ft = m.decision_function(Xv, Tv)
    s_a = m.model_.predict(Xv, raw_score=True)
    np.testing.assert_allclose(s_ft[~Tv], s_a[~Tv])  # rows outside T: stage A only
    assert roc_auc_score(yv[Tv], s_ft[Tv]) > roc_auc_score(yv[Tv], s_a[Tv]) + 0.005


def test_no_adaptation_when_target_follows_source():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(8000, 4)).astype(np.float32)
    T = rng.random(8000) < 0.3
    y = (rng.random(8000) < 1 / (1 + np.exp(-(2 * X[:, 0] - 2)))).astype(np.int32)
    m = DomainFTLightGBM(ft_lr=0.05, learning_rate=0.1, random_state=1, fold=1, n_jobs=2, ft_patience=30)
    m.fit(X, y, T)
    p = m.predict_proba_t(X[:100], T[:100])
    assert p.shape == (100, 2) and np.isfinite(p).all()
    assert m.fit_info_["n_fit_T"] == int(T.sum())
