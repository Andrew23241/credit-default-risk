"""Tests for the point-in-time history (src/pit_history.py) and replay cross-fit (src/replay.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import pit_history as ph
from src import replay as rp


# ----------------------------------------------------------------- as-of engine vs brute force
def test_asof_matches_brute_force_and_is_strict():
    rng = np.random.default_rng(0)
    n_ev, n_q = 3000, 800
    ev_c = rng.integers(100000, 100040, n_ev)
    ev_t = rng.integers(-1500, 50, n_ev).astype(float)
    ev_t[rng.random(n_ev) < 0.05] = np.nan  # events without a time never count
    v = rng.normal(size=n_ev)
    q_c = rng.integers(100000, 100045, n_q)  # some applicants without events
    q_t = rng.integers(-1600, 60, n_q)
    q_t[:50] = ev_t[np.isfinite(ev_t)][:50].astype(int)  # exact ties: t == d must be excluded
    q_c[:50] = ev_c[np.isfinite(ev_t)][:50]
    a = ph.AsOf(ev_c, ev_t, q_c, q_t, windows=(365,))
    cnt, cnt_w = a.count(), a.count(365)
    s, s_w = a.sums(v, (None, 365))
    mx, last = a.max(v), a.last_t()
    for i in range(n_q):
        m = (ev_c == q_c[i]) & np.isfinite(ev_t) & (ev_t < q_t[i])
        mw = m & (ev_t >= q_t[i] - 365)
        assert cnt[i] == m.sum() and cnt_w[i] == mw.sum()
        assert s[i] == pytest.approx(v[m].sum(), abs=1e-9)
        assert s_w[i] == pytest.approx(v[mw].sum(), abs=1e-9)
        if m.any():
            assert mx[i] == pytest.approx(v[m].max())
            assert last[i] == ev_t[m].max()
        else:
            assert np.isnan(mx[i]) and np.isnan(last[i])


def test_month_end_event_time():
    # month -1 ends on day -1 (counts for d = 0); month 0 is not over at d = 0
    t = ph.month_end_t(np.array([-1, 0, -2]))
    assert t[0] == -1 and t[1] > 0 and t[2] < -30


# ----------------------------------------------------------------- loan label rule + censoring
def _inst(rows):
    return pd.DataFrame(rows, columns=ph.INST_COLS)


def test_loan_label_rule_and_censoring():
    prev = pd.DataFrame({
        "SK_ID_PREV": [1, 2, 3, 4, 5, 6, 7, 8],
        "NAME_CONTRACT_STATUS": ["Approved"] * 6 + ["Refused", "Approved"],
        "CNT_PAYMENT": [12, 12, 6, 12, 12, 0, 12, 12],
        "DAYS_FIRST_DUE": [-1000, -1000, -1000, -1000, -200, -1000, np.nan, -1000]})
    rows = []
    for k in range(1, 13):  # loan 1: instalment 5 paid 31 days late -> y = 1
        due = -1000 + 30 * (k - 1)
        rows.append([1, 10, k, due, due + (31 if k == 5 else 0), 100.0, 100.0])
    for k in range(1, 13):  # loan 2: exactly 30 days late, paid in two parts (96%) -> y = 0
        due = -1000 + 30 * (k - 1)
        rows.append([2, 10, k, due, due - 5, 100.0, 50.0])
        rows.append([2, 10, k, due, due + 30, 100.0, 46.0])
    for k in range(1, 7):  # loan 3: 6 instalments, instalment 3 never paid -> y = 1
        due = -1000 + 30 * (k - 1)
        rows.append([3, 11, k, due, np.nan if k == 3 else due, 100.0, np.nan if k == 3 else 100.0])
    rows.append([3, 11, 9, -700, -100, 100.0, 100.0])  # number > H: outside the window, ignored
    for k in range(1, 13):  # loan 4: on time, but a POS SK_DPD_DEF month in window -> y = 1
        due = -1000 + 30 * (k - 1)
        rows.append([4, 12, k, due, due, 100.0, 100.0])
    for k in range(1, 7):  # loan 5: window not closed (first due -200) -> running, unlabelled
        rows.append([5, 12, k, -200 + 30 * (k - 1), -200 + 30 * (k - 1), 100.0, 100.0])
    for k in range(1, 13):  # loan 8: late 200 days but only at instalment 13+ -> y = 0
        due = -1000 + 30 * (k - 1)
        rows.append([8, 13, k, due, due, 100.0, 100.0])
    rows.append([8, 13, 13, -640, -440, 100.0, 100.0])
    inst = _inst(rows)
    pos_def = pd.DataFrame({"SK_ID_PREV": [4, 8], "MONTHS_BALANCE": [-30, -2],
                            "SK_DPD_DEF": [3, 3]})  # loan 8's DPD month is long after its window
    lab = ph.loan_labels(prev, inst, pos_def).set_index("SK_ID_PREV")
    assert lab.loc[1, "y"] == 1 and lab.loc[2, "y"] == 0 and lab.loc[3, "y"] == 1
    assert lab.loc[4, "y"] == 1 and lab.loc[8, "y"] == 0
    assert np.isnan(lab.loc[5, "y"]) and lab.loc[5, "running"] and not lab.loc[5, "labelled"]
    for i in (6, 7):  # revolving (CNT 0) and refused loans are never labelled
        assert np.isnan(lab.loc[i, "y"]) and not lab.loc[i, "running"]
    assert lab.loc[3, "close"] == pytest.approx(-1000 + 6 * ph.MONTH + 30)


def test_overdue_at_d_and_strict_payment_events():
    inst = _inst([[1, 10, 1, -100, -50, 100.0, 100.0],    # outstanding on [-100, -50)
                  [1, 10, 2, -70, -75, 100.0, 100.0],     # paid early: never outstanding
                  [1, 10, 3, -40, np.nan, 100.0, np.nan]])  # never paid
    q_c = np.array([10] * 5)
    q_d = np.array([-100, -60, -50, -49, 0])
    f = ph.instalment_features(q_c, q_d, inst)
    assert list(f["h_od_n"]) == [0, 1, 1, 0, 1]
    assert list(f["h_ip_n"]) == [0, 1, 1, 2, 2]  # payment at -50 is seen only for d > -50
    assert f["h_ip_late30_n"][-1] == 1 and f["h_ip_dpd_max"][-1] == 50


# ----------------------------------------------------------------- cross-fit protocol
class _Rec:
    def __init__(self, ids):
        self.ids = ids

    def predict(self, X, raw_score=True):
        return np.zeros(len(X))


def test_crossfit_never_scores_own_group_and_holdout_uses_full_model():
    rng = np.random.default_rng(1)
    n = 4000
    cur = rng.integers(0, 600, n)
    train_ids = np.arange(0, 400)  # 400..599 are valid/test applicants
    grp = rp.inner_groups(train_ids, seed=43)
    row_group = grp.reindex(cur).fillna(-1).to_numpy(np.int64)
    y = rng.integers(0, 2, n).astype(float)
    y[rng.random(n) < 0.3] = np.nan
    X = np.c_[cur.astype(np.float32)]
    fits = []

    def fit_fn(Xf, yf, seed):
        fits.append(set(Xf[:, 0].astype(int)))
        assert not np.isnan(yf).any()
        return _Rec(fits[-1])

    score = np.ones(n, bool)
    logit, info = rp.crossfit_logits(X, y, row_group, score, seed=43, n_jobs=1, fit_fn=fit_fn)
    assert len(fits) == rp.N_INNER + 1
    for g in range(rp.N_INNER):
        own = set(cur[row_group == g])
        assert not (fits[g] & own)
    assert fits[-1] <= set(train_ids)  # full model: outer-train applicants only
    assert not (fits[-1] & set(range(400, 600)))
    assert not np.isnan(logit).any()


def test_inner_groups_rule_matches_loan_level():
    ids = np.array([5, 3, 9, 3, 1])
    g = rp.inner_groups(ids, seed=44)
    uniq = np.unique(ids)
    assert list(g.index) == list(uniq)
    assert list(g.values) == list(np.random.default_rng(44).integers(0, 5, len(uniq)))


# ----------------------------------------------------------------- end-to-end on synthetic raw CSVs
def _write_raw(tmp, rng, n_app=300):
    ids = np.arange(100001, 100001 + n_app)
    cat = lambda vals, n: rng.choice(vals, n)  # noqa: E731
    app = pd.DataFrame({"SK_ID_CURR": ids, "NAME_CONTRACT_TYPE": cat(["Cash loans", "Revolving loans"], n_app),
                        "CODE_GENDER": cat(["M", "F"], n_app), "AMT_CREDIT": rng.uniform(1e5, 1e6, n_app),
                        "AMT_ANNUITY": rng.uniform(5e3, 5e4, n_app), "AMT_GOODS_PRICE": rng.uniform(1e5, 1e6, n_app),
                        "NAME_TYPE_SUITE": cat(["Family", "Unaccompanied"], n_app),
                        "NAME_INCOME_TYPE": cat(["Working", "Pensioner"], n_app),
                        "NAME_EDUCATION_TYPE": cat(["Higher", "Secondary"], n_app),
                        "DAYS_BIRTH": rng.integers(-25000, -7000, n_app),
                        "DAYS_EMPLOYED": np.where(rng.random(n_app) < 0.1, ph.SENT, rng.integers(-5000, -10, n_app)),
                        "WEEKDAY_APPR_PROCESS_START": cat(["MONDAY", "TUESDAY"], n_app),
                        "HOUR_APPR_PROCESS_START": rng.integers(8, 20, n_app)})
    app.iloc[:240].assign(TARGET=rng.integers(0, 2, 240)).to_csv(tmp / "application_train.csv", index=False)
    app.iloc[240:].to_csv(tmp / "application_test.csv", index=False)
    n_p = 1200
    pcur = rng.choice(ids, n_p)
    st = cat(["Approved", "Approved", "Refused", "Canceled"], n_p)
    dec = rng.integers(-2800, -5, n_p)
    cnt = np.where(st == "Approved", rng.choice([6, 12, 24], n_p), np.nan)
    fd = np.where(st == "Approved", dec + 30, np.nan)
    prev = pd.DataFrame({"SK_ID_PREV": np.arange(2000001, 2000001 + n_p), "SK_ID_CURR": pcur,
                         "NAME_CONTRACT_STATUS": st, "DAYS_DECISION": dec, "DAYS_FIRST_DUE": fd,
                         "DAYS_LAST_DUE_1ST_VERSION": fd + 30 * (cnt - 1)})
    for c in ph.PREV_NUM_TERMS:
        prev[c] = rng.uniform(0, 1e5, n_p)
    prev["CNT_PAYMENT"] = cnt
    for c in ph.PREV_CAT_TERMS:
        prev[c] = cat(["A", "B", "XNA"], n_p)
    prev.to_csv(tmp / "previous_application.csv", index=False)
    rows = []
    risky = rng.random(n_p) < 0.3
    for i in np.flatnonzero(st == "Approved"):
        for k in range(1, int(cnt[i]) + 1):
            due = fd[i] + 30 * (k - 1)
            if due >= 0:
                break
            late = rng.integers(0, 60) if risky[i] else rng.integers(-5, 3)
            rows.append([prev.SK_ID_PREV[i], pcur[i], 1, k, due, min(due + late, -1), 100.0, 100.0])
    pd.DataFrame(rows, columns=["SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_VERSION"] + ph.INST_COLS[2:]
                 ).to_csv(tmp / "installments_payments.csv", index=False)
    pos = pd.DataFrame({"SK_ID_PREV": prev.SK_ID_PREV[:400], "SK_ID_CURR": pcur[:400],
                        "MONTHS_BALANCE": rng.integers(-90, -1, 400), "CNT_INSTALMENT": 12,
                        "CNT_INSTALMENT_FUTURE": 3, "NAME_CONTRACT_STATUS": "Active",
                        "SK_DPD": rng.integers(0, 3, 400), "SK_DPD_DEF": rng.integers(0, 2, 400)})
    pos.to_csv(tmp / "POS_CASH_balance.csv", index=False)
    pd.DataFrame({"SK_ID_PREV": 1, "SK_ID_CURR": rng.choice(ids, 200), "MONTHS_BALANCE": rng.integers(-60, -1, 200),
                  "SK_DPD": rng.integers(0, 3, 200)}).to_csv(tmp / "credit_card_balance.csv", index=False)
    nb = 600
    dcred = rng.integers(-3000, -1, nb)
    pd.DataFrame({"SK_ID_CURR": rng.choice(ids, nb), "SK_ID_BUREAU": np.arange(5000001, 5000001 + nb),
                  "DAYS_CREDIT": dcred, "DAYS_ENDDATE_FACT": np.where(rng.random(nb) < 0.5, dcred + 300, np.nan),
                  "AMT_CREDIT_SUM": rng.uniform(1e4, 1e6, nb)}).to_csv(tmp / "bureau.csv", index=False)
    pd.DataFrame({"SK_ID_BUREAU": rng.choice(np.arange(5000001, 5000001 + nb), 2000),
                  "MONTHS_BALANCE": rng.integers(-90, 0, 2000), "STATUS": cat(list("0C1X2"), 2000)}
                 ).to_csv(tmp / "bureau_balance.csv", index=False)
    return ids


def test_end_to_end_synthetic(tmp_path):
    rng = np.random.default_rng(7)
    ids = _write_raw(tmp_path, rng)
    pit, meta = ph.load_or_build(tmp_path / "pit", raw=tmp_path, log=lambda s: None)
    assert (pit["is_app"] == 1).sum() == len(ids) and (pit["is_app"] == 0).sum() == 1200
    assert meta["n_labelled"] > 50 and 0 < meta["loan_label_prevalence"] < 1
    assert all(c[:2] in ("h_", "g_", "t_") for c in meta["features"])
    assert not any("EXT_SOURCE" in c or "INCOME_TOTAL" in c for c in meta["features"])
    # labelled loans' windows closed before day 0 and before any later decision that sees them
    assert pit.loc[pit.is_app == 1, "y_loan"].isna().all()
    # d = 0 history counts are >= any past-loan counts of the same applicant (monotone in d)
    g = pit.groupby("SK_ID_CURR")["h_pa_n"]
    assert (pit.loc[pit.is_app == 1].set_index("SK_ID_CURR")["h_pa_n"] >= g.max().reindex(
        pit.loc[pit.is_app == 1, "SK_ID_CURR"]).to_numpy()).all()
    # d = 0 head features exist on the current application; term imputed label-free
    d0f = meta["features_d0"]
    assert set(d0f) <= set(meta["features"]) and "t_CNT_PAYMENT" in d0f
    assert not ({"t_NAME_YIELD_GROUP", "t_AMT_APPLICATION", "t_SELLERPLACE_AREA"} & set(d0f))
    app_rows = pit[pit.is_app == 1]
    assert app_rows["t_CNT_PAYMENT"].notna().all() and (app_rows["t_CNT_PAYMENT"] >= 0).all()
    assert app_rows[[c for c in d0f if c.startswith("t_") and c != "t_NAME_TYPE_SUITE"]].notna().mean().min() > 0.9
    train_ids = ids[:200]
    for arm in ("rp", "dec"):
        feats = [f for f in meta["features"] if arm == "rp" or f not in set(meta["dec_drop"])]
        f0 = [f for f in d0f if arm == "rp" or f not in set(meta["dec_drop"])]
        frame, info = rp.fold_block(pit, feats, arm, train_ids, seed=43, n_jobs=1, rounds=5, feats_d0=f0)
        assert info["d0head_inner_oof_auc"] is not None
        assert frame.index.is_unique and set(frame.index) == set(ids)
        assert frame.iloc[:, 0].notna().all()  # d = 0 score for every applicant
        assert len(set(frame.columns)) == len(frame.columns)
        assert all(c.startswith("rp_" if arm == "rp" else "dc_") for c in frame.columns)
        assert frame.dtypes.eq(np.float32).all()


def test_d0_head_scores_app_rows_and_full_head_scores_loans():
    n_app, n_loan = 60, 300
    rng = np.random.default_rng(3)
    cur = np.r_[rng.integers(0, n_app, n_loan), np.arange(n_app)]
    pit = pd.DataFrame({"SK_ID_CURR": cur, "is_app": np.r_[np.zeros(n_loan), np.ones(n_app)].astype(np.int8),
                        "d": np.r_[-rng.integers(1, 2000, n_loan), np.zeros(n_app)].astype(np.float32),
                        "y_loan": np.r_[rng.integers(0, 2, n_loan), np.full(n_app, np.nan)].astype(np.float32),
                        "running": np.zeros(n_loan + n_app, np.int8), "status": np.zeros(n_loan + n_app, np.int8),
                        "a": 1.0, "b": 2.0})

    class _Const:
        def __init__(self, v):
            self.v = v

        def predict(self, X, raw_score=True):
            return np.full(len(X), self.v)

    fit_fn = lambda X, y, s: _Const(float(X.shape[1]))  # noqa: E731  (score = number of features)
    frame, info = rp.fold_block(pit, ["a", "b"], "rp", np.arange(40), seed=43, n_jobs=1,
                                fit_fn=fit_fn, feats_d0=["a"])
    assert (frame["rp_d0_logit"] == 1.0).all()      # d = 0 rows: d0 head (1 feature)
    assert np.allclose(frame["rp_p_mean"].dropna(), 1 / (1 + np.exp(-2.0)))  # loans: full head


# ----------------------------------------------------------------- review guards (label window, imputer)
def test_label_window_is_pit_for_short_and_rescheduled_loans():
    prev = pd.DataFrame({"SK_ID_PREV": [1, 2], "NAME_CONTRACT_STATUS": ["Approved"] * 2,
                         "CNT_PAYMENT": [6, 6], "DAYS_FIRST_DUE": [-1000, -1000]})
    rows = []
    for k in range(1, 7):
        due = -1000 + 30 * (k - 1)
        rows.append([1, 10, k, due, due, 100.0, 100.0])  # loan 1: on time
        # loan 2: instalment 6 rescheduled to day -500 (after the nominal close ~ -787)
        d2 = -500 if k == 6 else due
        rows.append([2, 11, k, d2, d2, 100.0, 100.0])
    # loan 1: POS DPD_DEF 9 months after first due, beyond its H = 6 window -> must not label it
    pos_def = pd.DataFrame({"SK_ID_PREV": [1], "MONTHS_BALANCE": [int((-1000 + 9 * ph.MONTH) // ph.MONTH)],
                            "SK_DPD_DEF": [2]})
    lab = ph.loan_labels(prev, _inst(rows), pos_def).set_index("SK_ID_PREV")
    assert lab.loc[1, "y"] == 0 and lab.loc[1, "close"] == pytest.approx(-1000 + 6 * ph.MONTH + 30)
    assert lab.loc[2, "close"] == pytest.approx(-500 + ph.LATE_DAYS + 1)


def test_term_imputer_never_uses_own_prev_rows():
    rng = np.random.default_rng(0)
    n_app, n_p = 200, 2000
    cur = np.r_[rng.integers(0, n_app, n_p), np.arange(n_app)]
    feats = {c: rng.random(n_p + n_app).astype(np.float32) for c in
             ["t_" + c for c in ph.SHARED_NUM + ph.SHARED_CAT] + ["t_credit_annuity", "t_goods_credit", "g_age",
                                                                  "g_emp_years", "g_CODE_GENDER",
                                                                  "g_NAME_EDUCATION_TYPE", "g_NAME_INCOME_TYPE"]}
    cnt = np.r_[rng.choice([6.0, 12.0, 24.0], n_p), np.full(n_app, np.nan)].astype(np.float32)
    feats["t_CNT_PAYMENT"] = cnt
    train_prev = cur[:n_p] < 150  # applicants >= 150 play Kaggle-test: never fitted on
    ok = np.ones(n_p, bool)
    base, mae = ph.impute_term(feats, n_p, train_prev, ok, cur, n_jobs=1)
    assert mae is not None and np.isfinite(base).all()
    # changing applicant 7's own past terms leaves its own d = 0 term unchanged
    c2 = cnt.copy()
    c2[:n_p][cur[:n_p] == 7] = 60.0
    out, _ = ph.impute_term({**feats, "t_CNT_PAYMENT": c2}, n_p, train_prev, ok, cur, n_jobs=1)
    assert out[7] == pytest.approx(base[7]) and not np.allclose(out, base)
    # test applicants' prev rows are never fitted on: changing them changes nothing at all
    c3 = cnt.copy()
    c3[:n_p][cur[:n_p] >= 150] = 60.0
    out, _ = ph.impute_term({**feats, "t_CNT_PAYMENT": c3}, n_p, train_prev, ok, cur, n_jobs=1)
    assert np.allclose(out, base)
