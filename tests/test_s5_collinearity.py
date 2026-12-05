import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from scripts.findings.s5_collinearity import (compare, find_triplets, fit_score,
                                              missing_agreement, pairwise_corr, select_drops)


def test_find_triplets_requires_all_three_and_skips_flags():
    names = ["A_AVG", "A_MODE", "A_MEDI", "B_AVG", "B_MODE", "TOTALAREA_MODE",
             "is_missing_C_AVG", "is_missing_C_MODE", "is_missing_C_MEDI"]
    assert find_triplets(names) == [("A", 0, 1, 2)]


def test_pairwise_corr_matches_pandas_with_nans():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 5))
    X[:, 1] = 2 * X[:, 0] + 0.1 * rng.normal(size=500) + 100.0
    X[rng.random(500) < 0.3, 2] = np.nan
    X[rng.random(500) < 0.2, 0] = np.nan
    X[:, 4] = 7.0  # constant
    r, n = pairwise_corr(X)
    ref = pd.DataFrame(X).corr(min_periods=3).to_numpy()
    mask = np.isfinite(ref) & ~np.eye(5, dtype=bool)
    assert np.allclose(r[mask], ref[mask], atol=1e-8)
    assert np.isnan(r[4, 0]) and n[0, 2] == (np.isfinite(X[:, 0]) & np.isfinite(X[:, 2])).sum()
    agree = missing_agreement(X)
    assert agree[1, 3] == 1.0 and agree[0, 2] < 1.0


def test_select_drops_triplets_duplicates_and_missing_pattern():
    rng = np.random.default_rng(1)
    n = 2000
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    c = rng.normal(size=n)
    d = c + 1e-3 * rng.normal(size=n)
    d_holes = d.copy(); d_holes[rng.random(n) < 0.3] = np.nan     # r~1 but NaN pattern differs
    X = np.column_stack([a, a + 0.5 * rng.normal(size=n), a, b, b, c, d_holes, c * 3 + 1])
    names = ["A_AVG", "A_MODE", "A_MEDI", "dupB", "dupB", "C", "C_holes", "C_lin"]
    drop, recs = select_drops(X, names, threshold=0.98, missing_agree=0.99)
    # triplet drops MODE and MEDI regardless of r; duplicate 'dupB' -> one dropped;
    # C vs C_lin (r=1, same pattern) -> one dropped; C_holes kept (pattern differs)
    assert 1 in drop and 2 in drop
    assert (3 in drop) ^ (4 in drop)
    assert (5 in drop) ^ (7 in drop)
    assert 6 not in drop and 0 not in drop
    rules = {r["dropped_pos"]: r["rule"] for r in recs}
    assert rules[1] == "triplet" and rules[2] == "triplet"
    drop_nt, _ = select_drops(X, names, use_triplets=False)
    assert 1 not in drop_nt and 2 in drop_nt  # A_MEDI == A_AVG exactly -> corr rule


def test_reduced_model_same_auc_on_redundant_data():
    rng = np.random.default_rng(2)
    n = 3000
    base = rng.normal(size=(n, 4))
    X = np.hstack([base, base * 2 + 1, base[:, :2]]).astype(np.float32)
    y = (base[:, 0] - base[:, 1] + rng.normal(size=n) > 0).astype(int)
    names = [f"f{i}" for i in range(X.shape[1])]
    drop, _ = select_drops(X[:2000], names)
    assert len(drop) == 6
    keep = np.setdiff1d(np.arange(X.shape[1]), drop)
    mk = lambda: LGBMClassifier(n_estimators=50, verbosity=-1, n_jobs=1, random_state=0)
    _, pf, sf = fit_score(mk(), X[:2000], y[:2000], X[2000:])
    _, pr, sr = fit_score(mk(), X[:2000, keep], y[:2000], X[2000:, keep])
    res = compare(y[2000:], pf, pr)
    assert res["n"] == 1000 and abs(res["delta_reduced_minus_full"]) < 0.02 and sf > 0 and sr > 0
