"""P0-01: observed-value robust scaling must keep sparse columns bounded."""
import numpy as np

from src.preprocessing import LeakFreePreprocessor


def _data(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    dense = rng.normal(50_000, 20_000, n)
    sparse = np.full(n, np.nan)               # 95% missing, large currency amounts
    idx = rng.choice(n, n // 20, replace=False)
    sparse[idx] = rng.lognormal(13, 1, len(idx))
    constant = np.full(n, 7.0)
    X = np.column_stack([dense, sparse, constant]).astype(np.float32)
    y = (rng.random(n) < 0.1).astype(int)
    return X, y


def test_sparse_column_is_bounded():
    X, y = _data()
    pre = LeakFreePreprocessor(feature_selection="all_equal").fit(X, y)
    Z = pre.transform(X)
    assert np.isfinite(Z).all()
    assert np.abs(Z).max() <= pre.scaled_clip + 1e-6
    # the sparse column's observed values must not pass through at raw magnitude
    assert np.nanmax(np.abs(Z[:, 1])) < 50
    # missing entries are imputed at the (centred) median = 0
    assert np.all(Z[np.isnan(X[:, 1]), 1] == 0)


def test_transform_consistent_between_train_and_new_rows():
    X, y = _data()
    pre = LeakFreePreprocessor(feature_selection="all_equal").fit(X[:1500], y[:1500])
    a = pre.transform(X[1500:])
    b = np.vstack([pre.transform(X[1500:1700]), pre.transform(X[1700:])])
    np.testing.assert_array_equal(a, b)


def test_scaling_does_not_depend_on_labels():
    X, y = _data()
    a = LeakFreePreprocessor(feature_selection="all_equal").fit(X, y).transform(X)
    b = LeakFreePreprocessor(feature_selection="all_equal").fit(X, 1 - y).transform(X)
    np.testing.assert_array_equal(a, b)


def test_weights_mean_one_and_capped():
    X, y = _data()
    pre = LeakFreePreprocessor(feature_selection="importance_weighted", weight_cap=2.0).fit(X, y)
    assert pre.weights_.max() <= 2.0 + 1e-6
    assert abs(float(pre.weights_.mean()) - 1.0) < 0.35
