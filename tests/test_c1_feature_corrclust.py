import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr

from scripts.findings.c1_feature_corrclust import (canonical, cc_cost, cluster_composition,
                                                   grouped_importance, hierarchical_cluster,
                                                   pivot_cluster, representatives, run_pivot,
                                                   similarity, spearman_corr,
                                                   summarize_partition)


def _blocks(n=1500, seed=0):
    """3 correlated blocks (sizes 3, 2, 1) + one negatively correlated copy of block 0."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 3))
    X = np.column_stack([
        z[:, 0], z[:, 0] + 0.05 * rng.normal(size=n), np.exp(z[:, 0]),     # block A (monotone)
        z[:, 1], z[:, 1] * 3 + 0.05 * rng.normal(size=n),                  # block B
        z[:, 2],                                                           # singleton
        -z[:, 0] + 0.05 * rng.normal(size=n),                              # anti-correlated A
    ])
    return X, z, rng


def test_spearman_matches_scipy_without_nans_and_handles_nans():
    X, _, rng = _blocks()
    r, _ = spearman_corr(X)
    ref = spearmanr(X).correlation
    assert np.allclose(r, ref, atol=1e-8)
    X[rng.random(len(X)) < 0.2, 3] = np.nan
    X[:, 5] = 1.0  # constant -> NaN correlation -> similarity 0
    r2, _ = spearman_corr(X)
    assert r2[3, 4] > 0.95 and np.isnan(r2[0, 5])
    s = similarity(r2, "abs")
    assert s[0, 5] == 0.0 and s[0, 6] > 0.95 and s[5, 5] == 1.0
    assert similarity(r2, "signed")[0, 6] < -0.95


def test_pivot_recovers_blocks_for_any_seed_and_cost_zero():
    X, _, _ = _blocks()
    adj = similarity(spearman_corr(X)[0], "abs") > 0.8
    np.fill_diagonal(adj, True)
    truth = canonical([0, 0, 0, 1, 1, 2, 0])
    for s in range(10):
        lab = pivot_cluster(adj, np.random.default_rng(s))
        assert np.array_equal(lab, truth)
    assert cc_cost(adj, truth) == 0
    best, stats = run_pivot(adj, 5, 0)
    assert stats["cost_best"] == 0 and stats["seed_stability_mean_ari"] == 1.0
    # signed graph separates the anti-correlated copy
    sadj = similarity(spearman_corr(X)[0], "signed") > 0.8
    np.fill_diagonal(sadj, True)
    assert pivot_cluster(sadj, np.random.default_rng(0))[6] == 3


def test_cc_cost_counts_disagreements():
    adj = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=bool)  # path a-b-c
    assert cc_cost(adj, [0, 0, 0]) == 1      # a,c joined but '-'
    assert cc_cost(adj, [0, 0, 1]) == 1      # b,c split but '+'
    assert cc_cost(adj, [0, 1, 2]) == 2


def test_hierarchical_complete_matches_blocks_and_threshold_is_strict():
    X, _, _ = _blocks()
    sim = similarity(spearman_corr(X)[0], "abs")
    lab = hierarchical_cluster(sim, 0.8, "complete")
    assert np.array_equal(lab, canonical([0, 0, 0, 1, 1, 2, 0]))
    sim2 = np.array([[1.0, 0.8], [0.8, 1.0]])
    assert hierarchical_cluster(sim2, 0.8)[1] == 1           # |r| == tau -> not merged
    assert hierarchical_cluster(sim2, 0.79)[1] == 0


def test_composition_and_summary_flags():
    names = ["X_AVG", "X_MODE", "X_MEDI", "is_missing_a", "is_missing_b", "solo"]
    lab = np.array([0, 0, 0, 1, 1, 2])
    adj = lab[:, None] == lab[None, :]
    comp = cluster_composition(lab, names)
    assert list(comp["size"]) == [3, 2, 1]
    s = summarize_partition(lab, adj, names)
    assert s["n_clusters"] == 3 and s["n_singletons"] == 1 and s["cc_cost"] == 0
    assert s["multi_all_is_missing"] == 1 and s["multi_all_avg_mode_medi"] == 1


def test_representatives_pick_max_gain_with_ties():
    lab = np.array([0, 0, 0, 1, 1, 2])
    gain = np.array([1.0, 5.0, 5.0, 0.0, 0.0, 0.0])
    nonmiss = np.array([10, 8, 9, 5, 5, 1])
    assert list(representatives(lab, gain, nonmiss)) == [2, 3, 5]


def test_grouped_importance_joint_exceeds_members_for_duplicates():
    rng = np.random.default_rng(3)
    n = 4000
    z = rng.normal(size=(n, 2))
    X = np.column_stack([z[:, 0], z[:, 0], z[:, 0], z[:, 1]]).astype(np.float32)
    y = (z[:, 0] + 0.3 * z[:, 1] + 0.5 * rng.normal(size=n) > 0).astype(int)
    m = LGBMClassifier(n_estimators=60, colsample_bytree=0.5, verbosity=-1, n_jobs=1,
                       random_state=0).fit(X[:3000], y[:3000])
    gain = m.booster_.feature_importance(importance_type="gain").astype(float)
    lab = np.array([0, 0, 0, 1])
    gi, members, base = grouped_importance(m, lab, ["a", "a2", "a3", "b"], X[3000:], y[3000:],
                                           gain, repeats=2, seed=0)
    g0 = gi.set_index("cluster").loc[0]
    assert base > 0.75
    assert g0["perm_auc_drop_joint"] > 0.15
    assert g0["perm_auc_drop_joint"] > g0["perm_auc_drop_max_member"]
    assert len(members) == 3 and abs(gi["gain_share"].sum() - 1) < 1e-9
    assert gi.iloc[0]["cluster"] == 0
