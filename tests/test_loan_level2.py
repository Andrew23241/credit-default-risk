"""Tests for src/loan_level2.py (block 'll2') on small synthetic tables."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import loan_level2 as l2
from src.crossfit import inner_groups

KEY, PREV = l2.KEY, l2.PREV


# ----------------------------------------------------------------------------- group algebra

def test_groups_streaks_slope_head_tail():
    codes = np.array([0, 0, 0, 0, 0, 1, 1, 2])
    G = l2.Groups(codes)
    flag = np.array([0, 1, 1, 0, 1, 1, 1, 0], dtype=bool)
    longest, trail = G.streaks(flag)
    np.testing.assert_array_equal(longest, [2, 2, 0])
    np.testing.assert_array_equal(trail, [1, 2, 0])
    x = np.array([1, 2, 3, 4, 5, 10, 20, np.nan])
    t = np.arange(8, dtype=float)
    s = G.slope(t, x, min_n=2)
    assert s[0] == pytest.approx(1.0) and s[1] == pytest.approx(10.0) and np.isnan(s[2])
    np.testing.assert_allclose(G.head_mean(x, 3)[:2], [2.0, 15.0])
    np.testing.assert_allclose(G.tail_mean(x, 3)[:2], [4.0, 15.0])
    assert np.isnan(G.mean(x)[2])
    np.testing.assert_allclose(G.last_valid(np.array([1, 2, np.nan, 4, np.nan, 7, np.nan, 3.0])),
                               [4, 7, 3])
    lim = np.array([10, 10, 20, 20, 15, 5, 5, 1.0])
    np.testing.assert_array_equal(G.changes(lim), [2, 0, 0])
    up, dn = G.ups_downs(lim)
    np.testing.assert_array_equal(up, [1, 0, 0])
    np.testing.assert_array_equal(dn, [1, 0, 0])
    np.testing.assert_allclose(G.std(x)[:2], [np.std([1, 2, 3, 4, 5], ddof=1),
                                              np.std([10, 20], ddof=1)])


# ----------------------------------------------------------------------------- per-contract shapes

def test_collapse_and_instalment_shape():
    # contract 1: 5 instalments, delays -2, 3, 5, -1, 4 ; instalment 2 paid in two parts
    rows = []
    delays = [-2, 3, 5, -1, 4]
    for j, d in enumerate(delays, start=1):
        day = -300 + 30 * j
        if j == 2:
            rows += [(1, 10, 1, j, day, day + 1, 100.0, 40.0), (1, 10, 1, j, day, day + d, 100.0, 60.0)]
        elif j == 5:
            rows.append((1, 10, 2, j, day, day + d, 100.0, 50.0))  # shortfall
        else:
            rows.append((1, 10, 1, j, day, day + d, 100.0, 100.0))
    rows.append((2, 11, 0, 1, -60, np.nan, 50.0, np.nan))  # unpaid
    i = pd.DataFrame(rows, columns=l2.INST_COLS).sample(frac=1, random_state=0)
    ic = l2.collapse_instalments(i)
    assert len(ic) == 6
    r2 = ic[(ic[PREV] == 1) & (ic["num"] == 2)].iloc[0]
    assert r2["paid"] == 100.0 and r2["n_rows"] == 2 and r2["entry_last"] - r2["days"] == 3
    f = l2.instalment_sequence_features(ic)
    a = f.loc[1]
    assert a[KEY] == 10 and a["i_n"] == 5
    assert a["i_late_share"] == pytest.approx(3 / 5)
    assert a["i_late_first3"] == pytest.approx(2 / 3) and a["i_late_last3"] == pytest.approx(2 / 3)
    assert a["i_late_streak"] == 2 and a["i_late_trail"] == 1
    assert a["i_delay_first3"] == pytest.approx(2.0) and a["i_delay_last3"] == pytest.approx(8 / 3)
    assert a["i_short_share"] == pytest.approx(1 / 5) and a["i_short_last3"] == pytest.approx(1 / 3)
    assert a["i_short_amt_share"] == pytest.approx(50 / 500)
    assert a["i_ver_changes"] == 1 and a["i_rows_per"] == pytest.approx(6 / 5)
    assert a["i_spacing"] == pytest.approx(30.0)
    b = f.loc[2]
    assert b["i_unpaid_share"] == 1.0 and np.isnan(b["i_late_share"]) and b["i_ver0_share"] == 1.0


def _card_rows():
    rows = []
    # contract 7: 4 months, limit 1000 -> 2000 at month -2, min payment only twice, ATM draws
    lims = [1000, 1000, 2000, 2000]
    bal = [500, 900, 1500, 1900]
    minreg = [50, 50, 100, 100]
    pay = [50, 200, 100, 0]
    dpd = [0, 0, 5, 6]
    for j, mb in enumerate([-4, -3, -2, -1]):
        rows.append(dict(SK_ID_PREV=7, SK_ID_CURR=70, MONTHS_BALANCE=mb, AMT_BALANCE=bal[j],
                         AMT_CREDIT_LIMIT_ACTUAL=lims[j], AMT_DRAWINGS_ATM_CURRENT=100.0 * (j % 2),
                         AMT_DRAWINGS_CURRENT=100.0, AMT_INST_MIN_REGULARITY=minreg[j],
                         AMT_PAYMENT_TOTAL_CURRENT=pay[j], AMT_RECEIVABLE_PRINCIPAL=bal[j] - 10,
                         AMT_TOTAL_RECEIVABLE=bal[j], CNT_DRAWINGS_ATM_CURRENT=j % 2,
                         CNT_DRAWINGS_CURRENT=1, CNT_INSTALMENT_MATURE_CUM=j,
                         NAME_CONTRACT_STATUS="Active", SK_DPD=dpd[j], SK_DPD_DEF=0))
    return pd.DataFrame(rows)[l2.CARD_COLS]


def test_card_shape():
    f = l2.card_sequence_features(_card_rows().iloc[::-1])
    a = f.loc[7]
    assert a[KEY] == 70 and a["c_months"] == 4 and a["c_gaps"] == 0
    assert a["c_util_last"] == pytest.approx(0.95) and a["c_util_max"] == pytest.approx(0.95)
    assert a["c_util_slope"] == pytest.approx(np.polyfit([-4, -3, -2, -1], [.5, .9, .75, .95], 1)[0],
                                              rel=1e-5)
    assert a["c_minonly_share"] == pytest.approx(0.5) and a["c_nopay_share"] == pytest.approx(0.25)
    assert a["c_atm_share"] == pytest.approx(0.5) and a["c_atm_cnt_share"] == pytest.approx(0.5)
    assert a["c_lim_changes"] == 1 and a["c_lim_up"] == 1 and a["c_lim_ratio"] == pytest.approx(2.0)
    assert a["c_dpd_streak"] == 2 and a["c_dpd_trail"] == 2 and a["c_dpd_last"] == 6
    assert a["c_status_last"] == l2.CARD_STATUS.index("Active")


# ----------------------------------------------------------------------------- synthetic raw dir

@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(3)
    apps = np.arange(100000, 100600)
    prev_rows, inst_rows, pos_rows, card_rows = [], [], [], []
    pid = 1_000_000
    for a in apps:
        for _ in range(rng.integers(1, 4)):
            pid += 1
            n = int(rng.choice([6, 12, 24]))
            ann = float(rng.uniform(1e3, 1e4))
            ctype = rng.choice(["Cash loans", "Consumer loans", "Revolving loans"])
            dec = int(-rng.integers(100, 2000))
            prev_rows.append({PREV: pid, KEY: a, "AMT_ANNUITY": ann, "AMT_APPLICATION": ann * n * .8,
                              "AMT_CREDIT": ann * n * .85, "AMT_DOWN_PAYMENT": 0.0,
                              "AMT_GOODS_PRICE": ann * n * .8, "RATE_DOWN_PAYMENT": 0.0,
                              "CNT_PAYMENT": n, "DAYS_DECISION": dec,
                              "NFLAG_INSURED_ON_APPROVAL": rng.integers(0, 2),
                              "SELLERPLACE_AREA": rng.integers(-1, 50),
                              "NAME_CONTRACT_TYPE": ctype, "NAME_CONTRACT_STATUS": "Approved",
                              "NAME_YIELD_GROUP": rng.choice(["high", "middle", "XNA"]),
                              "NAME_PRODUCT_TYPE": "XNA", "NAME_PORTFOLIO": "POS",
                              "NAME_CLIENT_TYPE": "Repeater", "CHANNEL_TYPE": "Stone",
                              "NAME_GOODS_CATEGORY": "Mobile", "PRODUCT_COMBINATION": "POS",
                              "NAME_PAYMENT_TYPE": "XNA", "NAME_CASH_LOAN_PURPOSE": "XAP"})
            if ctype == "Revolving loans":
                for mb in range(-int(rng.integers(2, 10)), 0):
                    card_rows.append({PREV: pid, KEY: a, "MONTHS_BALANCE": mb,
                                      "AMT_BALANCE": rng.uniform(0, 1e5),
                                      "AMT_CREDIT_LIMIT_ACTUAL": 1e5,
                                      "AMT_DRAWINGS_ATM_CURRENT": rng.uniform(0, 1e3),
                                      "AMT_DRAWINGS_CURRENT": 1e3, "AMT_INST_MIN_REGULARITY": 500.0,
                                      "AMT_PAYMENT_TOTAL_CURRENT": rng.uniform(0, 2e3),
                                      "AMT_RECEIVABLE_PRINCIPAL": 1.0, "AMT_TOTAL_RECEIVABLE": 2.0,
                                      "CNT_DRAWINGS_ATM_CURRENT": 1, "CNT_DRAWINGS_CURRENT": 2,
                                      "CNT_INSTALMENT_MATURE_CUM": 1, "NAME_CONTRACT_STATUS": "Active",
                                      "SK_DPD": int(rng.integers(0, 3)), "SK_DPD_DEF": 0})
            for j in range(1, n + 1):
                day = dec + 30 * j
                inst_rows.append({PREV: pid, KEY: a, "NUM_INSTALMENT_VERSION": 1.0,
                                  "NUM_INSTALMENT_NUMBER": j, "DAYS_INSTALMENT": day,
                                  "DAYS_ENTRY_PAYMENT": day + int(rng.integers(-5, 6)),
                                  "AMT_INSTALMENT": ann, "AMT_PAYMENT": ann})
            if ctype != "Revolving loans":
                for j, mb in enumerate(range(dec // 30, dec // 30 + n)):
                    pos_rows.append({PREV: pid, KEY: a, "MONTHS_BALANCE": mb, "CNT_INSTALMENT": n,
                                     "CNT_INSTALMENT_FUTURE": n - j, "NAME_CONTRACT_STATUS": "Active",
                                     "SK_DPD": 0, "SK_DPD_DEF": 0})
    pd.DataFrame(prev_rows).to_csv(d / "previous_application.csv", index=False)
    pd.DataFrame(inst_rows)[l2.INST_COLS].to_csv(d / "installments_payments.csv", index=False)
    pd.DataFrame(pos_rows)[l2.POS_COLS].to_csv(d / "POS_CASH_balance.csv", index=False)
    pd.DataFrame(card_rows)[l2.CARD_COLS].to_csv(d / "credit_card_balance.csv", index=False)
    return d, apps, pd.DataFrame(prev_rows), pd.DataFrame(card_rows), pd.DataFrame(inst_rows)


def test_build_tables(raw):
    d, apps, prev, card, inst = raw
    terms = l2.prev_terms(d)
    ct = l2.build_card_table(d, terms=terms)
    it = l2.build_inst_table(d, terms=terms)
    assert len(ct) == card[PREV].nunique() and len(it) == inst[PREV].nunique()
    assert ct["t_found"].min() == 1 and it["t_found"].min() == 1
    assert np.isfinite(ct["order_time"]).all() and np.isfinite(it["order_time"]).all()
    # order_time = DAYS_DECISION of the matching previous application
    m = prev.set_index(PREV)["DAYS_DECISION"]
    assert (ct["t_days_decision"].to_numpy() == ct["order_time"].to_numpy()).all()
    assert set(np.unique(it["t_days_decision"])) <= set(m.to_numpy().astype(np.float32))
    # applicant filter (smoke path) keeps only the requested applicants
    sub = apps[::7]
    it_s = l2.build_inst_table(d, ids=sub)
    assert set(it_s[KEY]) <= set(sub) and len(it_s) == inst[inst[KEY].isin(sub)][PREV].nunique()
    assert it["p_future_last"].min() >= 1 and it["has_pos"].sum() < len(it)


# ----------------------------------------------------------------------------- leakage protocol

def _toy_table(n_app=3000, per=4, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.repeat(np.arange(200000, 200000 + n_app), per)
    y = pd.Series(rng.integers(0, 2, n_app), index=np.arange(200000, 200000 + n_app))
    # applicant-specific feature: memorisable, carries no generalisable signal
    t = pd.DataFrame({KEY: ids, "x": ids + rng.normal(0, 0.01, len(ids)),
                      "z": rng.normal(size=len(ids)), "order_time": rng.normal(size=len(ids))})
    return t, y


def test_crossfit_no_own_label_and_no_heldout_rows(monkeypatch):
    t, y = _toy_table(1200, 3)
    ids = np.unique(t[KEY])
    fit_ids, valid_ids, test_ids = ids[:800], ids[800:1000], ids[1000:]
    y_fit = y.loc[fit_ids]
    calls = []
    real = l2._fit

    def spy(X, yy, seed, n_jobs, params=None, rounds=None):
        calls.append((set(X.index), seed))
        return real(X, yy, seed, n_jobs, params, rounds=20)

    monkeypatch.setattr(l2, "_fit", spy)
    F_fit, F_va, F_te, names, diag = l2.fold_features(t, "inst", y_fit, fit_ids, valid_ids,
                                                      test_ids, seed=43, n_jobs=1)
    assert names == [f"ll2_inst_{s}" for s in l2.STATS]
    held_rows = set(t.index[t[KEY].isin(np.r_[valid_ids, test_ids])])
    fit_rows = t.index[t[KEY].isin(fit_ids)]
    assert len(calls) == 6
    for rows, _ in calls:
        assert not rows & held_rows
    g = inner_groups(t.loc[fit_rows, KEY].to_numpy(), seed=43)
    for k, (rows, seed) in enumerate(calls[:5]):
        assert seed == 43 + k
        assert rows == set(fit_rows[g != k])      # inner model k never saw group k
    assert calls[5][0] == set(fit_rows) and calls[5][1] == 43 + 99
    assert diag["fit_contract_applicants_outside_fit"] == 0
    assert F_fit.shape == (800, 6) and F_va.shape == (200, 6) and F_te.shape == (200, 6)
    np.testing.assert_array_equal(F_fit[:, names.index("ll2_inst_count")], 3)
    # labels outside the fit set are never needed
    with pytest.raises(ValueError):
        l2.fold_features(t, "inst", y_fit.iloc[:-1], fit_ids, valid_ids, test_ids, n_jobs=1)


def test_crossfit_blocks_memorisation():
    t, y = _toy_table(3000, 4)
    ids = np.unique(t[KEY])
    fit_ids = ids[:2400]
    y_fit = y.loc[fit_ids]
    params = {"min_child_samples": 4, "num_leaves": 255, "colsample_bytree": 1.0, "max_bin": 4095}
    F_fit, F_va, _, names, diag = l2.fold_features(t, "card", y_fit, fit_ids, ids[2400:], ids[:0],
                                                   seed=42, n_jobs=2, params=params, rounds=150)
    j = names.index("ll2_card_mean")
    auc_xfit = roc_auc_score(y_fit.to_numpy(), F_fit[:, j])
    # the full model memorises its own labels (what a non-cross-fitted fit row would see)
    feats = ["x", "z"]
    full = l2._fit(t[t[KEY].isin(fit_ids)][feats], t[t[KEY].isin(fit_ids)][KEY].map(y_fit).to_numpy(),
                   1, 2, params, 150)
    ins = full.predict(t[t[KEY].isin(fit_ids)][feats], raw_score=True)
    auc_in = roc_auc_score(t[t[KEY].isin(fit_ids)][KEY].map(y_fit), ins)
    assert auc_in > 0.75
    assert abs(auc_xfit - 0.5) < 0.05
    assert abs(diag["inner_oof_contract_auroc"] - 0.5) < 0.05


def test_aggregate_last_by_order_time():
    ids = np.array([5, 5, 5, 6])
    F, names = l2.aggregate(ids, np.array([-10., -1., -5., 0.]), np.array([1., 2., 3., 4.]),
                            "ll2_card", np.array([6, 5, 9]))
    r = dict(zip(names, F[1]))
    assert r["ll2_card_last"] == 2 and r["ll2_card_count"] == 3 and r["ll2_card_max"] == 3
    assert r["ll2_card_mean"] == pytest.approx(2.0) and r["ll2_card_min"] == 1
    assert np.isnan(F[2]).all() and F[0][names.index("ll2_card_count")] == 1
