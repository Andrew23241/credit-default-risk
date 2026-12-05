import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

spec = importlib.util.spec_from_file_location(
    "c2", Path(__file__).resolve().parents[1] / "scripts" / "findings" / "c2_defaulter_archetypes.py")
c2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c2)


def _blobs(n_per=150, d=6, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.eye(3, d) * 8
    Z = np.vstack([c + rng.normal(size=(n_per, d)) for c in centers])
    return Z, np.repeat(np.arange(3), n_per)


def test_builtin_louvain_recovers_blobs():
    Z, truth = _blobs()
    A = c2.knn_graph(Z, k=10, n_jobs=1)
    labels = c2.louvain_builtin(A, seed=1)
    assert adjusted_rand_score(truth, c2.merge_small(Z, labels, 30)) > 0.95
    assert c2.modularity(A, labels) > 0.5


def test_pivot_correlation_clustering_blobs():
    Z, truth = _blobs()
    cc = c2.pivot_correlation_clustering(Z, tau=0.5, seed=3)
    assert adjusted_rand_score(truth, cc) > 0.9


def test_merge_small_and_relabel():
    Z = np.vstack([np.zeros((50, 2)), np.ones((40, 2)) * 10, np.ones((3, 2)) * 9.5])
    labels = np.array([5] * 50 + [2] * 40 + [7] * 3)
    merged = c2.merge_small(Z, labels, 10)
    assert merged.max() == 1 and (merged[:50] == 0).all() and (merged[50:] == 1).all()


def test_build_features_sentinel_and_ratios():
    raw = pd.DataFrame({
        "DAYS_BIRTH": [-365.25 * 30, -365.25 * 60], "AMT_INCOME_TOTAL": [100.0, 200.0],
        "AMT_CREDIT": [300.0, 200.0], "AMT_ANNUITY": [10.0, 20.0],
        "DAYS_EMPLOYED": [-365.25 * 2, 365243], "EXT_SOURCE_1": [np.nan, 0.5],
        "EXT_SOURCE_2": [0.3, np.nan], "EXT_SOURCE_3": [np.nan, 0.1],
        "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
        "NAME_EDUCATION_TYPE": ["Higher education", "Lower secondary"],
        "NAME_FAMILY_STATUS": ["Married", "Single / not married"],
        "FLAG_OWN_CAR": ["Y", "N"], "FLAG_OWN_REALTY": ["N", "Y"],
        "REGION_RATING_CLIENT_W_CITY": [2, 3], "has_bureau": [True, False],
        "has_previous_application": [False, True]})
    f = c2.build_features(raw)
    assert list(f.columns) == c2.FEATURES
    assert np.allclose(f["age_years"], [30, 60])
    assert np.allclose(f["credit_income"], [3, 1]) and np.allclose(f["annuity_income"], [0.1, 0.1])
    assert np.allclose(f["employed_years"], [2, 0]) and list(f["employed_sentinel"]) == [0, 1]
    assert list(f["ext_missing_count"]) == [2, 1]
    assert list(f["education"]) == [3, 0] and list(f["cash_loan"]) == [1, 0]


def test_archetype_metrics_recall_and_auc():
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0, 0, 0])
    p = np.array([.9, .1, .2, .3, .95, .85, .1, .2, .3, .4])
    arch = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    t = c2.global_threshold(p, 0.8)  # quantile -> rows above ~0.86 rejected
    met = c2.archetype_metrics(y, p, arch, t, 2)
    assert met.loc[0, "recall_at_threshold"] == 0.5
    assert met.loc[1, "recall_at_threshold"] == 0.5  # 0.95 caught, 0.85 not
    assert met.loc[1, "auroc_mapped"] == 1.0
    lo, hi = c2.wilson(5, 10)
    assert lo < 0.5 < hi


def test_run_end_to_end_synthetic():
    rng = np.random.default_rng(0)
    n = 1200
    raw = pd.DataFrame({
        "SK_ID_CURR": np.arange(n), "DAYS_BIRTH": -365.25 * rng.uniform(21, 68, n),
        "AMT_INCOME_TOTAL": rng.lognormal(11.8, 0.5, n), "AMT_CREDIT": rng.lognormal(13, 0.6, n),
        "AMT_ANNUITY": rng.lognormal(10, 0.5, n),
        "DAYS_EMPLOYED": np.where(rng.random(n) < 0.15, 365243, -rng.uniform(0, 7000, n)),
        "EXT_SOURCE_1": np.where(rng.random(n) < 0.5, np.nan, rng.random(n)),
        "EXT_SOURCE_2": rng.random(n), "EXT_SOURCE_3": np.where(rng.random(n) < 0.2, np.nan, rng.random(n)),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[.9, .1]),
        "NAME_EDUCATION_TYPE": rng.choice(list(c2.EDUCATION_ORDER), n),
        "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Widow"], n),
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n), "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n),
        "REGION_RATING_CLIENT_W_CITY": rng.choice([1, 2, 3], n), "CODE_GENDER": rng.choice(["F", "M"], n),
        "has_bureau": rng.random(n) < 0.85, "has_previous_application": rng.random(n) < 0.95})
    y = (rng.random(n) < 0.25).astype(int)
    p = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
    oof = pd.DataFrame({"SK_ID_CURR": np.arange(n), "y": y, "p": p})
    table, assign, cc, summary = c2.run(raw, oof, k=10, method="builtin", n_jobs=1, min_size=20)
    assert summary["n_defaulters"] == y.sum() == len(assign)
    assert table["n_defaulters"].sum() == y.sum()
    assert table["n_all_mapped"].sum() == n
    assert table["name"].str.len().gt(0).all()
    assert 0 <= summary["overall_recall_at_threshold"] <= 1
    assert cc["size"].sum() == y.sum()
