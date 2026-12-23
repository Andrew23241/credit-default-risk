"""Regression-calibration weights of scripts/push/stack_eiv.py on synthetic data."""
import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.push.stack_eiv import eiv_beta, fit_raw, noise_cov, recentre, score


def _ols(Z, y):
    Zc = Z - Z.mean(0)
    return np.linalg.solve(Zc.T @ Zc, Zc.T @ (y - y.mean()))


def test_eiv_beta_matches_ols_on_less_noisy_inputs():
    rng = np.random.default_rng(0)
    n, J = 400_000, 3
    L = np.array([[1.0, 0, 0], [0.7, 0.7, 0], [0.5, 0.3, 0.8]])
    t = rng.standard_normal((n, J)) @ L.T
    y = t @ np.array([0.5, 0.3, 0.6]) + rng.standard_normal(n)
    S = np.diag([0.05, 0.2, 1.0])
    z1 = t + rng.standard_normal((n, J)) * np.sqrt(np.diag(S))
    r = 0.2
    zr = t + rng.standard_normal((n, J)) * np.sqrt(r * np.diag(S))
    b_fit = _ols(z1, y)
    b_r, ev = eiv_beta(np.cov(z1, rowvar=False), S, b_fit, r)
    np.testing.assert_allclose(b_r, _ols(zr, y), atol=0.01)
    assert ev > 0


def test_noise_cov_recovers_replicate_noise():
    rng = np.random.default_rng(1)
    K, n, J = 5, 100_000, 2
    c = rng.standard_normal((n, J))
    noise_sd = np.array([0.1, 0.5])
    units = c[None] + rng.standard_normal((K, n, J)) * noise_sd
    S = noise_cov(units)
    np.testing.assert_allclose(np.diag(S), noise_sd ** 2, rtol=0.02)
    assert abs(S[0, 1]) < 0.002


def test_logistic_eiv_upweights_noisy_member_and_helps_on_bagged_inputs():
    rng = np.random.default_rng(2)
    n = 300_000
    t = rng.standard_normal((n, 2)) @ np.array([[1.0, 0.0], [0.6, 0.8]]).T
    p = 1 / (1 + np.exp(-(-2.5 + 0.8 * t[:, 0] + 0.8 * t[:, 1])))
    y = (rng.random(n) < p).astype(int)
    S = np.diag([0.02, 1.5])  # member 2 is very noisy as a single model
    z1 = t + rng.standard_normal((n, 2)) * np.sqrt(np.diag(S))
    zb = t + rng.standard_normal((n, 2)) * np.sqrt(np.diag(S) / 5)
    h = np.arange(n) < n // 2
    b, a0 = fit_raw(z1[h], y[h])
    be, _ = eiv_beta(np.cov(z1[h], rowvar=False), S, b, 0.2)
    ae = recentre(a0, b, be, z1[h].mean(0))
    assert be[1] / be[0] > b[1] / b[0]  # the noisy member gains relative weight
    auc_naive = roc_auc_score(y[~h], score(zb[~h], b, a0))
    auc_eiv = roc_auc_score(y[~h], score(zb[~h], be, ae))
    bo, ao = fit_raw(zb[h], y[h])
    auc_oracle = roc_auc_score(y[~h], score(zb[~h], bo, ao))
    assert auc_eiv > auc_naive
    assert auc_oracle - auc_eiv < (auc_oracle - auc_naive) / 2
