import numpy as np
import pandas as pd

from src import person_match as pm


def _world(n=400, n_rep=30, seed=0):
    rng = np.random.default_rng(seed)
    birth = -rng.integers(8000, 25000, n)
    app = pd.DataFrame({
        "SK_ID_CURR": np.arange(100000, 100000 + n),
        "CODE_GENDER": rng.choice(["F", "M"], n),
        "DAYS_BIRTH": birth,
        "DAYS_ID_PUBLISH": -rng.integers(0, 6000, n),
        "DAYS_REGISTRATION": -rng.integers(0, 15000, n).astype(float),
        "DAYS_EMPLOYED": -rng.integers(0, 8000, n),
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(0, 3000, n).astype(float),
        "AMT_CREDIT": rng.choice([135000.0, 270000.0, 450000.0, 900000.0], n),
        "AMT_GOODS_PRICE": rng.choice([135000.0, 225000.0, 450000.0], n),
        "AMT_INCOME_TOTAL": rng.choice([90000.0, 135000.0, 180000.0], n),
        "WEEKDAY_APPR_PROCESS_START": rng.choice(["MONDAY", "FRIDAY"], n),
        "HOUR_APPR_PROCESS_START": rng.integers(8, 18, n),
        "NAME_EDUCATION_TYPE": rng.choice(["a", "b"], n), "NAME_FAMILY_STATUS": rng.choice(["x", "y"], n),
        "CNT_CHILDREN": rng.integers(0, 3, n), "OCCUPATION_TYPE": rng.choice(["o1", "o2", None], n),
        "REGION_POPULATION_RELATIVE": rng.choice([0.01, 0.02, 0.03], n), "EXT_SOURCE_1": np.nan})
    # planted repeats: row n + i is row i re-applying `lag` days later (all durations kept)
    src = rng.choice(n, n_rep, replace=False)
    lag = rng.integers(40, 300, n_rep)
    rep = app.iloc[src].copy()
    rep["SK_ID_CURR"] = np.arange(200000, 200000 + n_rep)
    for c in ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION", "DAYS_EMPLOYED", "DAYS_LAST_PHONE_CHANGE"):
        rep[c] = rep[c] - lag
    app = pd.concat([app, rep], ignore_index=True)
    empty_prev = pd.DataFrame({c: pd.Series(dtype=float) for c in
                               ["SK_ID_CURR", "DAYS_DECISION", "AMT_APPLICATION", "AMT_CREDIT", "AMT_GOODS_PRICE",
                                "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START"]})
    empty_bur = pd.DataFrame({c: pd.Series(dtype=float) for c in ["SK_ID_CURR", "DAYS_CREDIT", "AMT_CREDIT_SUM", "CREDIT_TYPE"]})
    planted = set(zip(app.SK_ID_CURR.iloc[src], rep.SK_ID_CURR))
    return pm.load(app=app, prev=empty_prev, bureau=empty_bur), planted, dict(zip(rep.SK_ID_CURR, lag))


def test_candidates_find_planted_pairs_and_decoy_does_not():
    t, planted, lags = _world()
    ids = t["a"].id.to_numpy()
    real = pm.candidates(t, 0)
    got = {(ids[l], ids[r]) for l, r in zip(real.r_l, real.r_r)}
    assert planted <= got
    hit = real[[(ids[l], ids[r]) in planted for l, r in zip(real.r_l, real.r_r)]]
    assert (hit.k1 == 1).all() and (hit.k2 == 1).all() and (hit.k3 == 1).all()
    # lag_signed = birth_l - birth_r > 0: the planted (later) row is r
    assert all(hit.lag_signed.to_numpy() == [lags[ids[r]] for r in hit.r_r])
    dec = pm.candidates(t, 2)
    both = dec[(dec.k1 == 1) & (dec.k2 == 1)]
    dgot = {(ids[l], ids[r]) for l, r in zip(both.r_l, both.r_r)} | {(ids[r], ids[l]) for l, r in zip(both.r_l, both.r_r)}
    assert not (planted & dgot)


def _fields(n, rng, match):
    f = {}
    for k in pm.FIELDS:
        L = pm.N_LEVELS[k]
        if match:
            p = np.full(L, 0.02)
            p[{"prev": 2, "bur": 2, "dir": 2, "lag": 2}.get(k, 1)] = 1.0
        else:
            p = np.full(L, 1.0)
            p[0] = 20.0
        f[k] = rng.choice(L, n, p=p / p.sum()).astype(np.int8)
    df = pd.DataFrame(f)
    if not match:        # every candidate agrees on at least one blocking field
        df.loc[df[pm.BLOCK_FIELDS].eq(0).all(axis=1), "k1"] = 1
    return df


def test_fs_em_separates_matches():
    rng = np.random.default_rng(1)
    M, U = _fields(500, rng, True), _fields(20000, rng, False)
    real = pd.concat([M, U], ignore_index=True)
    decoy = _fields(80000, rng, False)               # 4 decoy draws per non-match -> scale 1/4
    model = pm.fit_fs(real, decoy, 0.25)
    w = pm.posterior(model, real)
    assert abs(model["pi"] - 500 / 20500) < 0.01
    from sklearn.metrics import roc_auc_score
    truth = np.r_[np.ones(500), np.zeros(20000)]
    assert roc_auc_score(truth, w) > 0.99
    assert (w[:500] > 0.5).mean() > 0.95 and (w[500:] > 0.5).mean() < 0.01


def test_features_time_directed_and_label_pool():
    pairs = pd.DataFrame({"id_l": [1, 3, 5, 7], "id_r": [2, 4, 6, 8], "w": [0.99, 0.95, 0.9, 0.3],
                          "lag_signed": [100, -50, 0, 200]})
    d = pm.directed(pairs)
    # 1 -> 2 (2 later), 4 -> 3 (3 later), 5 <-> 6 same day, 7 -> 8
    assert set(zip(d.src, d.tgt)) == {(1, 2), (4, 3), (5, 6), (6, 5), (7, 8)}
    pool = pd.Series({1: 1.0, 4: 0.0, 5: 1.0, 2: 1.0, 3: 1.0})   # 6, 7, 8 unlabelled here
    f = pm.features(d, pool)
    assert f.loc[2, "pm_y"] == 1.0 and f.loc[2, "pm_y_near_lag"] == 100
    assert f.loc[3, "pm_y"] == 0.0                     # partner 4's label, not its own (1.0)
    assert f.loc[6, "pm_y"] == 1.0 and f.loc[6, "pm_dup"] > 0
    assert np.isnan(f.loc[5, "pm_y"])                  # partner 6 unlabelled; own label unused
    assert np.isnan(f.loc[8, "pm_y"]) and np.isnan(f.loc[8, "pm_lag_near"])   # w < 0.5, unlabelled
    assert 1 not in f.index and 4 not in f.index       # earlier rows get nothing from later ones


def test_chunked_decoy_equals_unchunked():
    t, _, _ = _world(n=300, n_rep=20, seed=3)
    full = pm._patterns(pm.candidates(t, 2)).set_index(pm.FIELDS).n.sort_index()
    chunked = pm.decoy_patterns(t, (2,), chunks=3).set_index(pm.FIELDS).n.sort_index()
    assert full.sum() > 0
    pd.testing.assert_series_equal(full, chunked)


def test_direct_contract_levels():
    t, _, _ = _world(n=50, n_rep=0, seed=4)
    a = t["a"]
    j = 7                                        # row j's application appears in row 0's history
    con = pd.DataFrame({"r": [0, 0], "g": [a.g[j]] * 2, "age": [-a.birth[j]] * 2, "credit": [a.credit[j]] * 2,
                        "goods": [a.goods[j], a.goods[j] + 4500.0], "wk": [a.wk[j]] * 2,
                        "hr": [a.hour[j], a.hour[j]]})
    d = pm._direct(con.iloc[[0]], a)
    assert d[(d.r_l == 0) & (d.r_r == j)].lvl.iloc[0] == 2
    d = pm._direct(con.iloc[[1]], a)               # goods price differs -> weak
    assert d[(d.r_l == 0) & (d.r_r == j)].lvl.iloc[0] == 1
