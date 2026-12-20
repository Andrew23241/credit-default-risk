import numpy as np
from scipy.spatial.distance import cdist

from src.cluster_methods import (ALGORITHMS, FeatureSpace, class_score, kcenter_outliers,
                                 kmedian_trim, msr_greedy)


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [6, 0], [0, 6]], float)
    X = np.vstack([c + rng.normal(scale=0.5, size=(60, 2)) for c in centres])
    far = rng.uniform(20, 30, size=(18, 2))  # 9% far outliers
    return np.vstack([X, far]), len(X)


def test_all_objectives_flag_far_rows_with_count_rule():
    X, n_in = _blobs()
    D = cdist(X, X).astype(np.float32)
    for name, alg in ALGORITHMS.items():
        sol = alg(D, 3, ("count", 0.1))
        s, f, _ = class_score(D, sol)
        assert f[n_in:].mean() >= 0.8, name
        assert f[:n_in].mean() <= 0.05, name
        assert sol["train_outlier_share"] <= 0.1 + 1e-9, name


def test_no_outlier_rule_covers_everything():
    X, _ = _blobs(1)
    D = cdist(X, X).astype(np.float32)
    assert kmedian_trim(D, 3)["train_outlier_share"] == 0
    assert kcenter_outliers(D, 3)["train_outlier_share"] == 0
    assert msr_greedy(D, 10)["train_outlier_share"] == 0


def test_penalty_rule_drops_some_far_rows():
    X, n_in = _blobs(2)
    D = cdist(X, X).astype(np.float32)
    sol = kcenter_outliers(D, 3, ("penalty", 1.0))
    assert 0 < sol["train_outlier_share"] < 0.3
    sol = kmedian_trim(D, 3, ("penalty", 2.0))
    _, f, _ = class_score(D, sol)
    assert f[n_in:].mean() > f[:n_in].mean()


def test_feature_spaces_fit_and_distance_shapes():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 6)).astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan
    y = (np.nan_to_num(X[:, 0]) + rng.normal(scale=0.5, size=400) > 0.8).astype(int)
    for name in ("overlap", "pca", "nca", "leaf_top", "leaf_all"):
        sp = FeatureSpace(name, feature_weights=np.ones(6, np.float32), n_components=3,
                          nca_rows=100, n_trees=20).fit(X, X, y)
        Z = sp.transform(X, X)
        D = sp.dist(Z[:50], Z[:20])
        assert D.shape == (50, 20) and np.isfinite(D).all(), name
        assert np.allclose(np.diag(D[:20, :20]), 0, atol=1e-3), name
