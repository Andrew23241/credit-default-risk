"""Tests for src/lender_policy2.py (block 'lpd2') on small synthetic raw tables."""
import numpy as np
import pandas as pd
import pytest

from src import lender_policy as lp
from src import lender_policy2 as lp2
from src.crossfit import annuity_payment, inner_groups

KEY = "SK_ID_CURR"


def _apps(ids, rng):
    n = len(ids)
    C = rng.uniform(5e4, 1e6, n).round()
    return pd.DataFrame({
        KEY: ids, "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[.9, .1]),
        "CODE_GENDER": rng.choice(["F", "M"], n), "AMT_CREDIT": C,
        "AMT_ANNUITY": annuity_payment(C, 0.02, rng.choice([12, 24, 36], n)),
        "AMT_GOODS_PRICE": (C * 0.9).round(), "NAME_TYPE_SUITE": rng.choice(lp.SUITE[:3], n),
        "WEEKDAY_APPR_PROCESS_START": rng.choice(lp.WEEKDAY, n),
        "HOUR_APPR_PROCESS_START": rng.integers(8, 20, n), "DAYS_BIRTH": -rng.integers(8000, 25000, n)})


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(11)
    tr_ids, te_ids = np.arange(100000, 102400), np.arange(200000, 200400)
    tr = _apps(tr_ids, rng)
    tr.insert(1, "TARGET", rng.integers(0, 2, len(tr)))
    tr.to_csv(d / "application_train.csv", index=False)
    _apps(te_ids, rng).to_csv(d / "application_test.csv", index=False)

    owners = rng.choice(np.concatenate([tr_ids, te_ids]), 16000)
    n = len(owners)
    ctype = rng.choice(["Cash loans", "Consumer loans", "Revolving loans", "XNA"], n,
                       p=[.55, .25, .19, .01])
    C = rng.uniform(2e4, 8e5, n).round()
    A = annuity_payment(C, 0.02, rng.choice([12, 24, 36], n))
    status = rng.choice(["Approved", "Refused", "Canceled"], n, p=[.8, .12, .08])
    big = C > 3e5
    ins = (rng.random(n) < np.where(big, 0.9, 0.2)).astype(float)
    ins[rng.random(n) < 0.05] = np.nan
    chan = np.where(big, rng.choice(["Credit and cash offices", "Contact center", "Car dealer"], n),
                    rng.choice(["Country-wide", "Stone", "AP+ (Cash loan)"], n))
    dec = -rng.integers(1, 2500, n)
    first_due = dec + np.where(ctype == "Revolving loans", rng.integers(20, 200, n), 30)
    first_due = np.where(rng.random(n) < 0.05, 365243, first_due).astype(float)
    prev = pd.DataFrame({
        "SK_ID_PREV": np.arange(n) + 1_000_000, KEY: owners, "NAME_CONTRACT_TYPE": ctype,
        "AMT_ANNUITY": np.where(rng.random(n) < 0.03, np.nan, A), "AMT_APPLICATION": C,
        "AMT_CREDIT": np.where(rng.random(n) < 0.03, 0.0, C),
        "AMT_GOODS_PRICE": np.where(ctype == "Consumer loans", C, np.nan),
        "NAME_TYPE_SUITE": rng.choice(lp.SUITE + [np.nan], n),
        "WEEKDAY_APPR_PROCESS_START": rng.choice(lp.WEEKDAY, n),
        "HOUR_APPR_PROCESS_START": rng.integers(8, 20, n), "NAME_CONTRACT_STATUS": status,
        "DAYS_DECISION": dec, "CNT_PAYMENT": 12.0, "NAME_YIELD_GROUP": "middle",
        "NFLAG_INSURED_ON_APPROVAL": ins,
        "NAME_PRODUCT_TYPE": np.where(big, rng.choice(["x-sell", "walk-in"], n, p=[.8, .2]),
                                      rng.choice(["x-sell", "walk-in", "XNA"], n, p=[.3, .6, .1])),
        "CHANNEL_TYPE": chan,
        "NAME_SELLER_INDUSTRY": rng.choice(["XNA", "Connectivity", "Furniture"], n),
        "PRODUCT_COMBINATION": np.where(ctype == "Revolving loans",
                                        rng.choice(["Card Street", "Card X-Sell"], n),
                                        rng.choice(["Cash X-Sell: low", "Cash Street: high",
                                                    "Cash"], n)),
        "DAYS_FIRST_DUE": first_due})
    prev.to_csv(d / "previous_application.csv", index=False)
    return d, prev


@pytest.fixture(scope="module")
def tables(raw):
    d, _ = raw
    apps = lp.load_applications(d)
    rows, cur = lp2.build_tables(apps, d)
    return rows, cur, lp2.past_profile(rows)


def test_no_target_columns():
    assert "TARGET" not in lp.APP_COLS and "TARGET" not in lp2.PREV_COLS


def test_names_fixed_and_unique():
    assert len(lp2.NAMES) == len(set(lp2.NAMES)) and all(n.startswith("lpd2_") for n in lp2.NAMES)
    assert "lpd2_sell_p_other" in lp2.NAMES and "lpd2_comb_p_card_x_sell" in lp2.NAMES
    assert "lpd2_chan_p_other" not in lp2.NAMES and "lpd2_comb_p_other" not in lp2.NAMES
    assert len(lp2.NAMES) == 34


def test_build_tables_population_and_targets(raw, tables):
    _, prev = raw
    rows, cur, _ = tables
    keep = (prev["NAME_CONTRACT_TYPE"].isin(lp2.CUR_TYPES) & (prev["NAME_CONTRACT_STATUS"] == "Approved")
            & (prev["AMT_CREDIT"] > 0) & (prev["AMT_ANNUITY"] > 0))
    assert len(rows) == int(keep.sum())
    assert set(rows["ctype"].unique()) <= {0.0, 2.0}  # Cash, Revolving
    p = prev[keep].reset_index(drop=True)
    np.testing.assert_array_equal(rows[KEY].to_numpy(), p[KEY].to_numpy())
    # x-sell encoding, XNA -> NaN
    xs = p["NAME_PRODUCT_TYPE"].map({"x-sell": 1.0, "walk-in": 0.0}).to_numpy()
    np.testing.assert_array_equal(rows["xsell"].to_numpy(), xs.astype(np.float32))
    # 'Car dealer' (outside the fixed vocabulary) -> other; 'Cash' -> other in comb
    other = len(lp2.VOCAB["chan"])
    assert (rows.loc[(p["CHANNEL_TYPE"] == "Car dealer").to_numpy(), "chan"] == other).all()
    assert (rows.loc[(p["PRODUCT_COMBINATION"] == "Cash").to_numpy(), "comb"]
            == len(lp2.VOCAB["comb"])).all()
    # gap: sentinel -> NaN, otherwise first_due - decision within [0, 365]
    sent = (p["DAYS_FIRST_DUE"] > 365000).to_numpy()
    assert rows["gap"].isna().to_numpy()[sent].all()
    g = rows["gap"].to_numpy()[~sent]
    np.testing.assert_allclose(g, np.clip((p["DAYS_FIRST_DUE"] - p["DAYS_DECISION"]).to_numpy()[~sent], 0, 365))
    assert list(cur.columns) == lp2.FEATS and cur.index.is_unique


def test_past_profile_hand_case():
    rows = pd.DataFrame({KEY: [1, 1, 1, 2], "t": [-300.0, -10.0, -100.0, -5.0],
                         "ins": [1.0, 0.0, np.nan, 1.0], "xsell": [1.0, 1.0, 0.0, np.nan],
                         "chan": [0.0, 3.0, 3.0, np.nan], "sell": [0.0, 0.0, 0.0, 1.0],
                         "comb": [6.0, 7.0, 6.0, 0.0], "gap": [30.0, 60.0, np.nan, 30.0]})
    pa = lp2.past_profile(rows)
    assert pa.loc[1, "past_ins"] == 0.5 and pa.loc[2, "past_ins"] == 1.0
    assert pa.loc[1, "past_chan_q3"] == pytest.approx(2 / 3)
    assert pa.loc[1, "past_chan_last"] == 3.0  # most recent row t = -10
    assert np.isnan(pa.loc[2, "past_chan_last"])
    assert pa.loc[1, "past_comb_last"] == 7.0 and pa.loc[1, "past_gap"] == 45.0


def _parts(cur, rng):
    ids = cur.index.to_numpy()
    tr = ids[ids < 200000]
    va = rng.choice(tr, len(tr) // 5, replace=False)
    return np.setdiff1d(tr, va), va, ids[ids >= 200000]


def test_fold_features_shapes_leakage_and_signal(tables):
    rows, cur, past = tables
    fit, va, te = _parts(cur, np.random.default_rng(3))
    F_fit, F_va, F_te, diag = lp2.fold_features(rows, cur, past, fit, va, te, seed=5, n_jobs=1)
    assert F_fit.shape == (len(fit), len(lp2.NAMES)) and F_va.shape[0] == len(va)
    assert F_te.shape[0] == len(te) and F_fit.dtype == np.float32
    assert diag["train_ids_outside_fit"] == 0 and diag["train_ids_in_valid_or_test"] == 0
    assert all(x["own_rows_in_training"] == 0 for x in diag["inner"])
    # insurance and channel depend on credit size -> heads must learn it (label-free sanity)
    assert diag["ins"]["holdout_auroc"] > 0.7
    assert diag["chan"]["logloss"] < diag["chan"]["prior_logloss"]
    # multiclass probabilities sum to one; prediction columns fully covered
    for h in lp2.MULTI:
        cols = [lp2.NAMES.index(f"lpd2_{h}_p_{c}") for c in lp2.out_class_names(h)]
        for F in (F_va, F_fit):
            s = F[:, cols].sum(1)
            if h in lp2.NO_OTHER_COL:  # 'other' column not emitted
                assert (s <= 1 + 1e-5).all()
            else:
                np.testing.assert_allclose(s, 1.0, atol=1e-5)
    assert np.isfinite(F_fit[:, lp2.NAMES.index("lpd2_ins_p")]).all()
    # contrast is NaN exactly where the applicant has no insured-flag history
    j = lp2.NAMES.index("lpd2_ins_d_past")
    has = past["past_ins"].reindex(va).notna().to_numpy()
    assert np.array_equal(np.isfinite(F_va[:, j]), has)


def _perturb(rows, ids):
    r2 = rows.copy()
    m = r2[KEY].isin(ids).to_numpy()
    r2.loc[m, "ins"] = 1.0 - r2.loc[m, "ins"]
    r2.loc[m, "xsell"] = 1.0
    r2.loc[m, "chan"] = 0.0
    r2.loc[m, "gap"] = 365.0
    return r2


def test_inner_crossfit_own_rows_never_used(tables):
    """Changing a fit applicant's own previous-contract targets leaves its fit-row
    predictions unchanged (inner cross-fit) but moves other fit rows and the valid rows;
    changing valid / test applicants' targets changes nothing (never in training)."""
    rows, cur, past = tables
    fit, va, te = _parts(cur, np.random.default_rng(4))
    victims = fit[inner_groups(fit, seed=7, n_inner=3) == 2]
    pred_cols = [i for i, n in enumerate(lp2.NAMES)
                 if not n.endswith(("_d_past", "_tv_past", "_p_last"))]
    a = lp2.fold_features(rows, cur, past, fit, va, te, seed=7, n_jobs=1, n_inner=3)
    b = lp2.fold_features(_perturb(rows, victims), cur, past, fit, va, te, seed=7, n_jobs=1, n_inner=3)
    sel = np.isin(fit, victims)
    np.testing.assert_array_equal(a[0][sel][:, pred_cols], b[0][sel][:, pred_cols])
    assert not np.array_equal(a[0][~sel][:, pred_cols], b[0][~sel][:, pred_cols])
    assert not np.array_equal(a[1][:, pred_cols], b[1][:, pred_cols])  # full-fold heads
    c = lp2.fold_features(_perturb(rows, np.concatenate([va, te])), cur, past, fit, va, te,
                          seed=7, n_jobs=1, n_inner=3)
    for x, y in zip(a[:3], c[:3]):
        np.testing.assert_array_equal(x[:, pred_cols], y[:, pred_cols])
