"""Synthetic tests for src/seller_graph.py (SELL block)."""
import numpy as np
import pandas as pd
import pytest

import src.seller_graph as sg


def _synthetic(n_app=1200, seed=0, node_effect=0.0):
    rng = np.random.default_rng(seed)
    ids = np.arange(100000, 100000 + n_app)
    X = pd.DataFrame({"x1": rng.normal(size=n_app), "x2": rng.normal(size=n_app),
                      "c1": rng.integers(0, 3, n_app)}, index=pd.Index(ids, name=sg.KEY))
    n_loans = rng.integers(0, 5, n_app)                       # some applicants without loans
    lid = np.repeat(ids, n_loans)
    n = len(lid)
    area = rng.integers(-1, 30, n)
    prev = pd.DataFrame({
        sg.KEY: lid,
        "NAME_CONTRACT_STATUS": rng.choice(["Approved", "Refused", "Canceled"], n),
        "NAME_CLIENT_TYPE": rng.choice(["New", "Repeater"], n),
        "SELLERPLACE_AREA": area,
        "NAME_SELLER_INDUSTRY": rng.choice(["XNA", "Auto", "Mobile"], n),
        "PRODUCT_COMBINATION": rng.choice(["Cash", "POS", None], n),
        "NAME_YIELD_GROUP": rng.choice(["low", "high"], n),
        "CNT_PAYMENT": np.where(rng.random(n) < 0.2, np.nan, rng.integers(0, 60, n)),
        "CHANNEL_TYPE": rng.choice(["Stone", "Country"], n),
        "NAME_PORTFOLIO": rng.choice(["POS", "Cash"], n),
        "NAME_GOODS_CATEGORY": rng.choice(["XNA", "Mobile"], n),
        "DAYS_DECISION": -rng.integers(1, 2000, n),
    })
    beh = pd.DataFrame({"i_dpd_max": np.where(rng.random(n) < 0.3, np.nan, rng.integers(0, 60, n)),
                        "s_dpd_def_max": np.where(rng.random(n) < 0.3, np.nan, rng.integers(0, 2, n))})
    loans = sg.build_loans(prev, beh)
    # label: application signal + optional seller effect (area < 5 is risky)
    risky = pd.Series(area < 5).groupby(lid).max().reindex(ids, fill_value=False).to_numpy()
    logit = -2 + X["x1"].to_numpy() + node_effect * risky
    y = (rng.random(n_app) < 1 / (1 + np.exp(-logit))).astype(int)
    return ids, X.astype(np.float32), loans, y


def _split(ids, seed=1):
    rng = np.random.default_rng(seed)
    u = rng.random(len(ids))
    return ids[u < 0.6], ids[(u >= 0.6) & (u < 0.8)], ids[u >= 0.8]


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(sg, "APP_ROUNDS", 20)


def test_node_codes_missing_and_terms():
    p = pd.DataFrame({"SELLERPLACE_AREA": [1, 1, -1, 2], "NAME_SELLER_INDUSTRY": ["a", "a", "b", None],
                      "PRODUCT_COMBINATION": [None, None, "x", "x"], "NAME_YIELD_GROUP": ["l"] * 4,
                      "CNT_PAYMENT": [6, 12, np.nan, 48], "CHANNEL_TYPE": ["s"] * 4,
                      "NAME_PORTFOLIO": ["p"] * 4, "NAME_GOODS_CATEGORY": ["g"] * 4})
    c = sg.node_codes(p)
    assert c["node_area"].tolist()[0] == c["node_area"].tolist()[1]
    assert c["node_areaind"].nunique() == 3
    assert c["node_prod"].nunique() == 4         # NaN product is a node, terms 6 / 12 differ
    assert (c >= 0).all().all()


def test_inner_groups_match_loan_level():
    loan_ids = np.array([5, 3, 3, 9, 7, 1, 5])
    train_ids = np.array([1, 3, 5, 7, 8])
    g = sg.inner_groups(loan_ids, train_ids, seed=43)
    uniq = np.unique(loan_ids[np.isin(loan_ids, train_ids)])
    ref = np.random.default_rng(43).integers(0, 5, len(uniq))
    assert g.index.tolist() == uniq.tolist() and (g.to_numpy() == ref).all()


def test_node_stats_leave_group_out_and_mean():
    rng = np.random.default_rng(3)
    n, n_app, n_nodes = 400, 120, 7
    a_idx = rng.integers(0, n_app, n)
    agrp = rng.integers(0, 5, n_app)
    lgrp = agrp[a_idx]
    node = rng.integers(0, n_nodes, n)
    R = rng.normal(size=(n_app, 5)).astype(np.float32)
    beh = {k: (rng.random(n) < 0.3).astype(float) for k in ("observed", "bad", "refused", "new")}
    st = sg.node_stats(node, lgrp, a_idx, R, beh, n_nodes, m=50.0)
    for g in range(5):
        for j in range(n_nodes):
            apps = np.unique(a_idx[(node == j) & (lgrp != g)])
            want = R[apps, g].sum() / (len(apps) + 50.0)
            assert st["L"][g, j] == pytest.approx(want, abs=1e-5)
            assert st["S"][g, j] == pytest.approx(np.log1p(len(apps)), abs=1e-5)
    for k in st:
        assert np.allclose(st[k][5], st[k][:5].mean(axis=0))


def test_fold_features_shapes_and_coverage():
    ids, X, loans, y = _synthetic()
    tr, va, te = _split(ids)
    yb = pd.Series(y, index=ids).loc[tr]
    F_fit, F_va, F_te, names, diag = sg.fold_features(loans, X, ["c1"], yb, tr, va, te,
                                                      seed=43, n_jobs=1)
    assert F_fit.shape == (len(tr), len(names)) and F_va.shape[0] == len(va)
    assert F_te.shape[0] == len(te) and len(set(names)) == len(names)
    assert all(nm.startswith("sl_") for nm in names) and len(names) == 45
    has = set(loans[sg.KEY])
    j = names.index("sl_L_area_mean")
    for F, part in ((F_fit, tr), (F_va, va), (F_te, te)):
        assert (np.isnan(F[:, j]) == ~np.isin(part, list(has))).all()
    assert diag["n_pair_models"] == 10


def test_own_label_never_enters_own_features():
    """Changing the labels of applicants in inner group g leaves every fit row of group g
    unchanged (pairwise-excluded p_hat and leave-group-out node sums)."""
    ids, X, loans, y = _synthetic(seed=5)
    tr, va, te = _split(ids, seed=6)
    grp = sg.inner_groups(loans[sg.KEY].to_numpy(), tr, seed=43)
    g = 2
    in_g = grp.index[grp.to_numpy() == g]
    yb = pd.Series(y, index=ids).loc[tr]
    y2 = yb.copy()
    y2.loc[in_g] = 1 - y2.loc[in_g]
    A = sg.fold_features(loans, X, ["c1"], yb, tr, va, te, seed=43, n_jobs=1)
    B = sg.fold_features(loans, X, ["c1"], y2, tr, va, te, seed=43, n_jobs=1)
    rows = np.isin(tr, in_g)
    assert rows.sum() > 20
    np.testing.assert_array_equal(A[0][rows], B[0][rows])
    # other rows do depend on group g's labels (the test is not vacuous)
    Lcols = [i for i, n in enumerate(A[3]) if n.startswith("sl_L_")]
    assert not np.allclose(np.nan_to_num(A[1][:, Lcols]), np.nan_to_num(B[1][:, Lcols]))
    # valid / test features never depend on valid labels (not passed) - label-free parts equal
    Bcols = [i for i, n in enumerate(A[3]) if not n.startswith("sl_L_")]
    np.testing.assert_array_equal(A[2][:, Bcols], B[2][:, Bcols])


def test_dispersion_null_vs_effect():
    rng = np.random.default_rng(0)
    n_app, n_nodes = 20000, 40
    a_idx = np.repeat(np.arange(n_app), 2)
    node = rng.integers(0, n_nodes, len(a_idx))
    p = np.full(n_app, 0.08)
    y0 = (rng.random(n_app) < p).astype(float)
    d0, _ = sg.dispersion(node, a_idx, y0, p)
    assert 0.6 < d0 < 1.5
    risky = np.zeros(n_app, bool)
    risky[a_idx[node < 8]] = True
    y1 = (rng.random(n_app) < np.where(risky, 0.16, 0.06)).astype(float)
    d1, _ = sg.dispersion(node, a_idx, y1, p)
    assert d1 > 3 * d0


def test_pairwise_residuals_centered_and_complete():
    rng = np.random.default_rng(11)
    n = 1500
    X = rng.normal(size=(n, 3)).astype(np.float32)
    y = (rng.random(n) < 1 / (1 + np.exp(2 - X[:, 0]))).astype(np.float32)
    agrp = rng.integers(-1, 5, n)
    R, aucs = sg.pairwise_residuals(X, y, agrp, [], seed=1, n_jobs=1)
    assert len(aucs) == 10
    for g in range(5):
        own = agrp == g
        assert np.isnan(R[own, g]).all()                      # never a residual for own group
        assert np.isnan(R[agrp == -1]).all()
        for h in range(5):
            if h != g:
                blk = R[agrp == h, g]
                assert not np.isnan(blk).any()
                assert abs(float(blk.mean())) < 1e-5          # per-(g, h) bias removed


def test_node_codes_categorical_equals_object():
    p = pd.DataFrame({"SELLERPLACE_AREA": [1, 1, -1, 2, 2], "NAME_SELLER_INDUSTRY": ["a", "a", "b", None, "b"],
                      "PRODUCT_COMBINATION": [None, None, "x", "x", "y"], "NAME_YIELD_GROUP": ["l"] * 5,
                      "CNT_PAYMENT": [6, 12, np.nan, 48, 6], "CHANNEL_TYPE": ["s", "t", "s", None, "t"],
                      "NAME_PORTFOLIO": ["p"] * 5, "NAME_GOODS_CATEGORY": ["g", "h", "g", "g", None]})
    a = sg.node_codes(p)
    q = p.copy()
    for c in sg.STR_COLS:
        if c in q:
            q[c] = q[c].astype("category")
    b = sg.node_codes(q)
    for c in a.columns:   # same partition of loans (codes may be permuted)
        assert pd.crosstab(a[c], b[c]).gt(0).sum(axis=1).eq(1).all()
        assert a[c].nunique() == b[c].nunique()
