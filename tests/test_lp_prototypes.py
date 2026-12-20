import numpy as np

from src.lp_prototypes import (OutlierLPClassifier, TunedFLMedianClassifier, greedy_fl_path,
                               k_for_lambda, lp_fill, solve_kmedian_outlier_lp)


def _blobs(seed=0, n=120):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, size=(n, 4))
    b = rng.normal(3, 1, size=(n // 4, 4))
    return a, b


def test_greedy_gains_non_increasing_and_lambda_monotone():
    a, _ = _blobs()
    D = np.linalg.norm(a[:, None, :] - a[None, :40, :], axis=2)
    order, gains = greedy_fl_path(D, 30)
    assert np.all(np.diff(gains[1:]) <= 1e-12)
    ks = [k_for_lambda(gains, lam) for lam in (1.0, 0.1, 0.01, 0.001)]
    assert ks == sorted(ks) and ks[0] >= 1


def test_lp_fill_reproduces_lp_outliers_on_training_rows():
    a, b = _blobs()
    X = np.vstack([a, b[:6]])  # 6 far points should become outliers
    C = X[::3]
    D = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
    sol = solve_kmedian_outlier_lp(D, K=4, rho=6 / len(X))
    assert abs(sol["y"].sum() - 4) < 1e-6
    assert sol["z"].sum() <= 6 + 1e-6
    z_fill, cost, _ = lp_fill(D, sol["y"], sol["price"])
    assert np.mean(np.abs(z_fill - sol["z"])) < 0.05
    # the far blob carries most of the outlier mass
    assert sol["z"][-6:].sum() > 0.5 * sol["z"].sum()
    # objective = assignment cost of the LP x
    assert abs((sol["x"] * D).sum() / len(X) - sol["objective"]) < 1e-6


def test_rho_zero_is_pure_kmedian():
    a, _ = _blobs()
    C = a[::4]
    D = np.linalg.norm(a[:, None, :] - C[None, :, :], axis=2)
    sol = solve_kmedian_outlier_lp(D, K=3, rho=0.0)
    assert np.allclose(sol["z"], 0) and np.isinf(sol["price"])
    z, cost, filled = lp_fill(D, sol["y"], np.inf)
    assert np.allclose(filled, 1) and np.allclose(z, 0)
    assert cost.mean() <= sol["objective"] + 1e-6  # fill is optimal per row given y


def test_classifiers_fit_and_predict():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 5)).astype(np.float32)
    y = (X[:, 0] + 0.5 * rng.normal(size=500) > 1.0).astype(int)
    X[rng.random(X.shape) < 0.1] = np.nan
    fl = TunedFLMedianClassifier(lambdas=(0.1, 0.01, 0.001), max_medoids=20, n_candidates=80).fit(X, y)
    p = fl.predict_proba(X)[:, 1]
    assert p.shape == (500,) and np.all((p >= 0) & (p <= 1))
    lp = OutlierLPClassifier(Ks=(3, 6), rhos=(0.1,), fit_rows=150, n_candidates=40).fit(X, y)
    probs, raw = lp.predict_all(X)
    for v in probs.values():
        assert v.shape == (500,) and np.all(np.isfinite(v))
    assert "margin|3" in raw and "outlier|6|0.1|z" in raw
