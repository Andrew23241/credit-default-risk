"""Tests for src/knn_spaces.py (block 'knn2') on small synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src import knn_spaces as ks
from src.crossfit import inner_groups


def _data(n=1500, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    p = 1 / (1 + np.exp(-(2.0 * X[:, 0] - 1.5)))
    y = (rng.random(n) < p).astype(np.int32)
    return X, y


def _brute(Xr, yr, Q, k, kd):
    D = np.sqrt(((Q[:, None, :].astype(np.float64) - Xr[None, :, :]) ** 2).sum(-1))
    o = np.argsort(D, axis=1, kind="stable")
    return yr[o[:, :k]].mean(1), np.take_along_axis(D, o, 1)[:, kd - 1]


def test_fit_rows_match_brute_force_and_exclude_own_group():
    X, y = _data()
    ids = np.arange(100000, 100000 + len(X))
    g = inner_groups(ids, seed=43)
    Xh = [X[:200] + 0.01, np.empty((0, X.shape[1]), np.float32)]
    F, H, info = ks.crossfit_knn(X, y, g, Xh, ks=(5, 50), n_jobs=1)
    assert F.shape == (len(X), 4) and np.isfinite(F).all()
    for grp in range(5):
        q, r = g == grp, g != grp
        m5, d5 = _brute(X[r], y[r], X[q], 5, 5)
        m50, d50 = _brute(X[r], y[r], X[q], 50, 50)
        np.testing.assert_allclose(F[q, 0], m5, atol=1e-6)
        np.testing.assert_allclose(F[q, 1], m50, atol=1e-6)
        np.testing.assert_allclose(F[q, 2], d5, rtol=1e-4)
        np.testing.assert_allclose(F[q, 3], d50, rtol=1e-4)
    assert info["ref_sizes_fit"] == [int((g != i).sum()) for i in range(5)]
    assert H[1].shape == (0, 4)


def test_own_and_group_labels_never_enter_fit_value():
    X, y = _data(seed=1)
    g = inner_groups(np.arange(len(X)) + 7, seed=44)
    F0, H0, _ = ks.crossfit_knn(X, y, g, [X[:100]], ks=(10, 100), n_jobs=1)
    for grp in range(5):
        y2 = y.copy()
        y2[g == grp] = 1 - y2[g == grp]           # flip every label of one inner group
        F1, _, _ = ks.crossfit_knn(X, y2, g, [X[:100]], ks=(10, 100), n_jobs=1)
        np.testing.assert_array_equal(F0[g == grp], F1[g == grp])
        assert not np.array_equal(F0[g != grp, :2], F1[g != grp, :2])


def test_held_all_mode_uses_all_fit_rows_and_rank_matched_distance():
    X, y = _data(n=1000, seed=2)
    rng = np.random.default_rng(3)
    Q = rng.standard_normal((150, X.shape[1])).astype(np.float32)
    g = inner_groups(np.arange(len(X)), seed=45)
    F, (H,), info = ks.crossfit_knn(X, y, g, [Q], ks=(8, 40), n_jobs=1)
    mean_ref = np.mean(info["ref_sizes_fit"])
    kd = [int(round(k * len(X) / mean_ref)) for k in (8, 40)]
    assert info["held_distance_ranks"] == kd and kd[0] > 8 and kd[1] > 40
    m8, d8 = _brute(X, y, Q, 8, kd[0])
    m40, d40 = _brute(X, y, Q, 40, kd[1])
    np.testing.assert_allclose(H[:, 0], m8, atol=1e-6)
    np.testing.assert_allclose(H[:, 1], m40, atol=1e-6)
    np.testing.assert_allclose(H[:, 2], d8, rtol=1e-4)
    np.testing.assert_allclose(H[:, 3], d40, rtol=1e-4)
    # rank matching keeps held distances on the fit rows' scale (same query distribution)
    Fq, (Hq,), _ = ks.crossfit_knn(X, y, g, [X + 1e-4], ks=(8, 40), n_jobs=1)
    assert abs(np.log(Hq[:, 3].mean() / Fq[:, 3].mean())) < 0.05


def test_complement_mode_parity_and_isolation():
    X, y = _data(n=1200, seed=4)
    g = inner_groups(np.arange(len(X)), seed=46)
    Q = X[:300] + 1e-3
    hg = np.random.default_rng(0).integers(0, 5, len(Q))
    with pytest.raises(ValueError):
        ks.crossfit_knn(X, y, g, [Q], ks=(10,), held_ref="complement")
    F, (H,), _ = ks.crossfit_knn(X, y, g, [Q], ks=(10,), n_jobs=1, held_ref="complement",
                                 held_groups=[hg])
    for grp in range(5):
        r, m = g != grp, hg == grp
        mm, dd = _brute(X[r], y[r], Q[m], 10, 10)
        np.testing.assert_allclose(H[m, 0], mm, atol=1e-6)
        np.testing.assert_allclose(H[m, 1], dd, rtol=1e-4)


def test_max_ref_subsample_is_seeded_and_bounded():
    X, y = _data(n=2000, seed=5)
    g = inner_groups(np.arange(len(X)), seed=47)
    a = ks.crossfit_knn(X, y, g, [X[:50]], ks=(10,), n_jobs=1, max_ref=600, seed=9)
    b = ks.crossfit_knn(X, y, g, [X[:50]], ks=(10,), n_jobs=1, max_ref=600, seed=9)
    assert a[2]["ref_sizes_fit"] == [600] * 5 and a[2]["held_ref_size"] == 600
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1][0], b[1][0])


def test_signal_recovered_on_synthetic_risk_surface():
    from sklearn.metrics import roc_auc_score
    X, y = _data(n=4000, seed=6)
    g = inner_groups(np.arange(len(X)), seed=48)
    F, _, _ = ks.crossfit_knn(X, y, g, [X[:10]], ks=(50,), n_jobs=1)
    assert roc_auc_score(y, F[:, 0]) > 0.70
    # pure-noise labels: cross-fitted value carries no signal (no self-leak)
    yn = np.random.default_rng(1).integers(0, 2, len(X))
    Fn, _, _ = ks.crossfit_knn(X, yn, g, [X[:10]], ks=(50,), n_jobs=1)
    assert abs(roc_auc_score(yn, Fn[:, 0]) - 0.5) < 0.04


def test_scaler_fitted_on_fit_rows_only():
    rng = np.random.default_rng(7)
    fit = pd.DataFrame({"a": rng.normal(5, 2, 500), "c": rng.poisson(3, 500).astype(float),
                        "f": (rng.random(500) < 0.2).astype(float),
                        "r": rng.lognormal(0, 1, 500)})
    fit.loc[:49, "a"] = np.nan
    fit.loc[:99, "r"] = np.nan
    kinds = {"a": "z", "c": "cnt", "f": "flag", "r": "rg"}
    s = ks.SpaceScaler(kinds).fit(fit)
    Z = s.transform(fit)
    assert Z.dtype == np.float32 and np.isfinite(Z).all() and np.abs(Z).max() <= ks.CLIP
    np.testing.assert_allclose(Z[:, [1, 2]].mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(Z[50:, 0].mean(), (fit["a"][50:].mean() - s.mean_["a"]) / s.sd_["a"],
                               rtol=1e-5)
    assert np.all(Z[:100, 3] == 0)                    # rank-gauss NaN -> 0 (median)
    held = pd.DataFrame({"a": [1e9, np.nan], "c": [np.nan, 1e6], "f": [1, 0], "r": [1e9, -1e9]})
    H = s.transform(held)
    assert H[0, 0] == ks.CLIP and H[1, 0] == pytest.approx(Z[0, 0])   # median impute
    assert H[0, 1] == pytest.approx(float(((0 - s.mean_["c"]) / s.sd_["c"])))  # NaN count -> 0
    # held rows never change the fitted statistics
    s2 = ks.SpaceScaler(kinds).fit(fit)
    np.testing.assert_array_equal(s2.transform(fit), Z)


def test_select_hb_is_label_free_top_coverage_stable_order():
    v = pd.DataFrame({c: np.nan for c in ks.HB_CANDIDATES}, index=range(10))
    cov = np.linspace(1.0, 0.1, len(ks.HB_CANDIDATES))
    for c, p in zip(ks.HB_CANDIDATES, cov):
        v.loc[: int(round(p * 10)) - 1, c] = 1.0
    keep, c = ks.select_hb(v)
    assert len(keep) == ks.HB_N and keep == [x for x in ks.HB_CANDIDATES if x in keep]
    assert min(c[x] for x in keep) >= max(c[x] for x in ks.HB_CANDIDATES if x not in keep)
    assert set(ks.HB_COUNTS) <= set(keep)


def test_space_frames_and_names():
    ids = [np.array([1, 2, 3]), np.array([4]), np.array([5, 6])]
    app_raw = pd.DataFrame({"SK_ID_CURR": np.arange(1, 7), "AMT_CREDIT": [1e5, 2e5, 3e5, 4e5, 0, 6e5],
                            "AMT_ANNUITY": [1e4] * 6, "AMT_GOODS_PRICE": [9e4] * 6,
                            "DAYS_BIRTH": [-10000] * 6, "EXT_SOURCE_1": [np.nan, .2, .3, .4, .5, .6],
                            "EXT_SOURCE_2": [.5] * 6, "EXT_SOURCE_3": [.5] * 6})
    app = ks.app_frame(app_raw)
    assert np.isnan(app.loc[5, "log_credit"]) and app.loc[1, "age"] == pytest.approx(10000 / 365.25)
    lpd = [pd.DataFrame(np.full((len(i), 4), 1.0), columns=ks.LPD_COLS) for i in ids]
    lpd[0].iloc[0] = np.nan
    fr, kinds = ks.space_frames("pp", ids, app=app, lpd=lpd)
    assert [len(f) for f in fr] == [3, 1, 2] and len(kinds) == 13 and kinds["lpd_undefined"] == "flag"
    assert fr[0]["lpd_undefined"].tolist() == [1.0, 0.0, 0.0]
    assert fr[2]["log_credit"].isna().tolist() == [True, False]
    v2 = pd.DataFrame({c: 1.0 for c in ks.V2_COLS}, index=pd.Index(np.arange(1, 7), name="SK_ID_CURR"))
    v2.loc[6, "p2_count"] = np.nan
    v2 = ks.v2_frame(v2)
    assert v2.loc[6, "p2_count"] == 0 and v2.loc[6, "p2_n_approved"] == 0
    ll = [pd.DataFrame(np.full((len(i), 12), np.nan), columns=ks.LL_COLS) for i in ids]
    fr, kinds = ks.space_frames("ls", ids, v2=v2, ll=ll)
    assert len(kinds) == 15 and (fr[0]["ll_prev_count"] == 0).all()
    assert len(ks.names_for("pp")) == 4 and len(set(ks.names_for("pp") + ks.names_for("hb"))) == 8
