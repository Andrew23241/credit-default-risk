import numpy as np
from sklearn.linear_model import LogisticRegression

from scripts.findings.u5_seed_bag import bag_predictions, compare


def _factory(random_state, fold, n_jobs):
    return LogisticRegression(C=1.0 / (1 + random_state), max_iter=200)


def test_bag_shapes_and_compare():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4)); y = (X[:, 0] + rng.normal(size=400) > 0).astype(int)
    P, infos = bag_predictions(X[:300], y[:300], X[300:], [0, 1, 2], 1, 1, _factory)
    assert P.shape == (3, 100) and len(infos) == 3
    r = compare(y[300:], P[0], P.mean(0))
    assert 0.5 < r["auroc_bag"] <= 1 and r["n"] == 100
    same = compare(y[300:], P[0], P[0])
    assert same["delta_bag_minus_single"] == 0 and same["p"] == 1.0
