"""Tests for src/crossfit.py, src/lender_policy.py (block 'lpd') and src/affordability.py
(block 'aff') on small synthetic raw tables."""
import json

import numpy as np
import pandas as pd
import pytest

from src import affordability as aff
from src import lender_policy as lp
from src.crossfit import annuity_payment, inner_groups, save_block, smoke_ids, solve_rate

RATES = {"high": 0.035, "middle": 0.022, "low_normal": 0.015, "low_action": 0.008}


# ----------------------------------------------------------------------------- crossfit

def test_solve_rate_round_trip():
    rng = np.random.default_rng(0)
    C = rng.uniform(1e4, 1e6, 5000)
    r = rng.uniform(0.001, 0.06, 5000)
    n = rng.choice(lp.MENU, 5000)
    A = annuity_payment(C, r, n)
    np.testing.assert_allclose(solve_rate(C, A, n), r, rtol=1e-7)
    # no positive rate: annuity * n <= credit, and invalid inputs
    out = solve_rate([1000, 1000, 0, np.nan, 1000], [50, 100, 10, 10, -1], [20, 10, 12, 12, 12])
    assert np.isnan(out).all()


def test_inner_groups_matches_loan_level():
    rng = np.random.default_rng(1)
    ids = rng.choice(np.arange(100000, 100500), 2000)
    g = inner_groups(ids, seed=43)
    uniq = np.unique(ids)
    ref = pd.Series(np.random.default_rng(43).integers(0, 5, len(uniq)), index=uniq)
    np.testing.assert_array_equal(g, pd.Series(ids).map(ref).to_numpy())
    # an applicant's rows share one group
    assert pd.Series(g).groupby(ids).nunique().max() == 1


def test_save_block_and_smoke_ids(tmp_path):
    F = [np.ones((3, 2)), np.zeros((2, 2)), np.full((4, 2), np.nan)]
    d = save_block("blk", 2, *F, ["x_a", "x_b"], push=tmp_path)
    assert np.load(d / "fold2_test.npy").dtype == np.float32
    assert np.load(d / "fold2_fit.npy").shape == (3, 2)
    assert json.loads((d / "fold2_names.json").read_text()) == ["x_a", "x_b"]
    with pytest.raises(ValueError):
        save_block("blk", 1, *F, ["x", "x"], push=tmp_path)
    with pytest.raises(ValueError):
        save_block("blk", 1, *F, ["x"], push=tmp_path)
    ids = np.arange(100000, 110000)
    s = smoke_ids(ids)
    assert 0.03 < len(s) / len(ids) < 0.05 and np.array_equal(s, smoke_ids(ids))


# ----------------------------------------------------------------------------- synthetic raw

def _app_frame(ids, rng, ctype):
    n = len(ids)
    C = rng.uniform(5e4, 1e6, n).round()
    return pd.DataFrame({
        "SK_ID_CURR": ids, "NAME_CONTRACT_TYPE": ctype, "CODE_GENDER": rng.choice(["F", "M"], n),
        "AMT_CREDIT": C, "AMT_ANNUITY": annuity_payment(C, 0.02, rng.choice([12, 24, 36], n)),
        "AMT_GOODS_PRICE": (C * 0.9).round(), "NAME_TYPE_SUITE": rng.choice(lp.SUITE[:3], n),
        "WEEKDAY_APPR_PROCESS_START": rng.choice(lp.WEEKDAY, n),
        "HOUR_APPR_PROCESS_START": rng.integers(8, 20, n),
        "DAYS_BIRTH": -rng.integers(8000, 25000, n), "AMT_INCOME_TOTAL": rng.uniform(5e4, 5e5, n),
        "CNT_FAM_MEMBERS": rng.integers(1, 5, n).astype(float)})


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(7)
    tr_ids, te_ids = np.arange(100000, 101500), np.arange(200000, 200300)
    tr = _app_frame(tr_ids, rng, rng.choice(["Cash loans", "Revolving loans"], 1500, p=[.9, .1]))
    tr.insert(1, "TARGET", rng.integers(0, 2, 1500))
    te = _app_frame(te_ids, rng, rng.choice(["Cash loans", "Revolving loans"], 300, p=[.9, .1]))
    tr.to_csv(d / "application_train.csv", index=False)
    te.to_csv(d / "application_test.csv", index=False)

    owners = rng.choice(np.concatenate([tr_ids, te_ids]), 9000)
    n = len(owners)
    ctype = rng.choice(["Cash loans", "Consumer loans", "Revolving loans", "XNA"], n,
                       p=[.45, .43, .11, .01])
    yg = rng.choice(list(RATES), n)
    C = rng.uniform(2e4, 8e5, n).round()
    term = np.where(C > 3e5, rng.choice([24, 36, 48, 60], n), rng.choice([6, 10, 12, 18], n))
    A = annuity_payment(C, pd.Series(yg).map(RATES).to_numpy(), term)
    rev = ctype == "Revolving loans"
    status = np.where(rng.random(n) < np.where(C > 5e5, 0.5, 0.1), "Refused",
                      rng.choice(["Approved", "Canceled"], n, p=[.85, .15]))
    prev = pd.DataFrame({
        "SK_ID_PREV": np.arange(n) + 1_000_000, "SK_ID_CURR": owners, "NAME_CONTRACT_TYPE": ctype,
        "AMT_ANNUITY": np.where(rev, 2250.0, A), "AMT_APPLICATION": C, "AMT_CREDIT": C,
        "AMT_GOODS_PRICE": np.where(ctype == "Consumer loans", C, np.nan),
        "NAME_TYPE_SUITE": rng.choice(lp.SUITE + [np.nan], n),
        "WEEKDAY_APPR_PROCESS_START": rng.choice(lp.WEEKDAY, n),
        "HOUR_APPR_PROCESS_START": rng.integers(8, 20, n), "NAME_CONTRACT_STATUS": status,
        "DAYS_DECISION": -rng.integers(1, 2500, n), "CNT_PAYMENT": np.where(rev, 0.0, term),
        "NAME_YIELD_GROUP": np.where(rev, "XNA", yg)})
    prev.to_csv(d / "previous_application.csv", index=False)

    # POS: loan 1 running+recent, loan 2 stale 'Active', loan 3 completed; all of applicant 100000
    pos = pd.DataFrame({
        "SK_ID_PREV": [1, 1, 2, 2, 3, 3], "SK_ID_CURR": [100000] * 6,
        "MONTHS_BALANCE": [-2, -1, -50, -49, -2, -1], "CNT_INSTALMENT": [12] * 6,
        "CNT_INSTALMENT_FUTURE": [5, 4, 9, 8, 1, 0],
        "NAME_CONTRACT_STATUS": ["Active", "Active", "Active", "Active", "Active", "Completed"],
        "SK_DPD": 0, "SK_DPD_DEF": 0})
    pos.to_csv(d / "POS_CASH_balance.csv", index=False)
    ins = pd.DataFrame({
        "SK_ID_PREV": [1, 1, 1, 2, 3], "SK_ID_CURR": [100000] * 5, "NUM_INSTALMENT_VERSION": 1,
        "NUM_INSTALMENT_NUMBER": [7, 8, 8, 4, 12], "DAYS_INSTALMENT": [-60, -30, -30, -1500, -30],
        "DAYS_ENTRY_PAYMENT": [-60, -30, -30, -1500, -30],
        "AMT_INSTALMENT": [1000.0, 1200.0, 1100.0, 777.0, 500.0], "AMT_PAYMENT": 1000.0})
    ins.to_csv(d / "installments_payments.csv", index=False)
    cc = pd.DataFrame({"SK_ID_PREV": [9, 9], "SK_ID_CURR": [100000, 100000],
                       "MONTHS_BALANCE": [-2, -1], "AMT_BALANCE": [5000.0, 6000.0],
                       "AMT_INST_MIN_REGULARITY": [300.0, 350.0]})
    cc.to_csv(d / "credit_card_balance.csv", index=False)

    m = 3000
    bown = rng.choice(np.concatenate([tr_ids, te_ids]), m)
    bt = rng.choice(["Consumer credit", "Car loan", "Credit card"], m)
    bC = rng.uniform(1e4, 5e5, m)
    bn = rng.integers(6, 60, m)
    bdays = -rng.integers(30, 3000, m)
    bA = annuity_payment(bC, np.where(bt == "Car loan", 0.01, 0.02), bn)
    bA[rng.random(m) < 0.5] = np.nan
    bureau = pd.DataFrame({
        "SK_ID_CURR": bown, "SK_ID_BUREAU": np.arange(m), "CREDIT_ACTIVE":
        rng.choice(["Active", "Closed"], m), "DAYS_CREDIT": bdays,
        "DAYS_CREDIT_ENDDATE": bdays + bn * aff.MONTH, "AMT_CREDIT_SUM": bC,
        "AMT_CREDIT_SUM_DEBT": bC * rng.uniform(0, 1, m), "CREDIT_TYPE": bt, "AMT_ANNUITY": bA})
    bureau.loc[0, ["SK_ID_CURR", "CREDIT_ACTIVE", "CREDIT_TYPE", "AMT_ANNUITY",
                   "AMT_CREDIT_SUM_DEBT", "DAYS_CREDIT_ENDDATE"]] = \
        [100001, "Active", "Car loan", np.nan, 120000.0, 12 * aff.MONTH]
    bureau = bureau[~((bureau.SK_ID_CURR == 100001) & (bureau.index > 0))]
    bureau.to_csv(d / "bureau.csv", index=False)
    return d, tr_ids, te_ids


@pytest.fixture(scope="module")
def tables(raw):
    d, _, _ = raw
    apps = lp.load_applications(d)
    return lp.build_pit_table(apps, d)


# ----------------------------------------------------------------------------- lpd

def test_schema_identical_between_previous_and_current(tables):
    pit, cur, past = tables
    feats = lp.SCHEMA + lp.PRIOR
    assert list(cur.columns) == feats
    assert all(c in pit.columns for c in feats)
    assert (pit[feats].dtypes == cur[feats].dtypes).all()
    assert set(pit["ctype"].dropna().unique()) <= {0, 1, 2}  # XNA rows dropped
    # current rows: Cash -> 0, Revolving -> 2 (the same codes the heads were trained with)
    assert set(cur["ctype"].unique()) <= {0, 2}
    # menu rates of a previous row equal its own priced rate at its observed term
    row = pit[(pit.ctype == 1) & (pit.term == 12)].iloc[0]
    assert row["r12"] == pytest.approx(min(RATES.values(), key=lambda r: abs(r - row["r12"])),
                                       rel=1e-4)


def test_as_of_priors_and_totals(raw, tables):
    d, _, _ = raw
    pit, cur, _ = tables
    prev = pd.read_csv(d / "previous_application.csv")
    sid = prev.SK_ID_CURR.value_counts().index[0]
    p = prev[prev.SK_ID_CURR == sid]
    assert cur.loc[sid, "n_prior"] == len(p)
    assert cur.loc[sid, "n_prior_refused"] == (p.NAME_CONTRACT_STATUS == "Refused").sum()
    # as-of: a row's prior count = applications strictly before its DAYS_DECISION
    q = p[p.NAME_CONTRACT_TYPE != "XNA"].sort_values("DAYS_DECISION")
    rows = pit[pit.SK_ID_CURR == sid]
    exp = sorted((p.DAYS_DECISION < t).sum() for t in q.DAYS_DECISION)
    assert sorted(rows["n_prior"].astype(int).tolist()) == exp


def test_fit_uses_only_outer_train_and_scores_all(raw, tables, monkeypatch):
    _, tr_ids, te_ids = raw
    pit, cur, past = tables
    fit_ids, valid_ids = tr_ids[:1200], tr_ids[1200:]
    seen = []
    orig = lp._train

    def spy(X, y, ho, *args, **kw):
        seen.append(pit.loc[X.index, lp.KEY].to_numpy())
        return orig(X, y, ho, *args, **kw)

    monkeypatch.setattr(lp, "_train", spy)
    heads, diag = lp.fit_heads(pit, fit_ids, seed=43, n_jobs=1)
    assert len(seen) == 3
    for keys in seen:
        assert np.isin(keys, fit_ids).all()
        assert not np.isin(keys, valid_ids).any() and not np.isin(keys, te_ids).any()
    assert np.isin(heads["train_keys"], fit_ids).all()
    # the synthetic menu is learnable: term from (credit, annuity), yield from the rate
    assert diag["T1"]["top1_acc"] > 1.5 * diag["T1"]["majority_rate"]
    assert diag["T2"]["logloss"] < diag["T2"]["prior_logloss"]
    assert diag["T3"]["auroc"] > 0.6

    for ids in (fit_ids, valid_ids, te_ids):
        F = lp.score_current(heads, cur, past, ids)
        assert list(F.columns) == lp.NAMES and F.index.equals(pd.Index(ids))
        assert F.dtypes.eq(np.float32).all()
        rev = cur.loc[ids, "ctype"].to_numpy() == 2
        t_cols = [c for c in lp.NAMES if c.startswith(("lpd_t_", "lpd_y_", "lpd_rate"))]
        assert F.loc[rev, t_cols].isna().all().all()
        assert F.loc[~rev, "lpd_t_p1"].notna().all()
        assert F["lpd_p_refused"].between(0, 1).all()
        p = F.loc[~rev, [f"lpd_y_p_{y}" for y in lp.YIELD]].sum(1)
        np.testing.assert_allclose(p, 1, atol=1e-5)
        assert (F["lpd_t_p1"].dropna() >= F["lpd_t_p2"].dropna()).all()
    # unknown ids give NaN rows of the right shape
    assert lp.score_current(heads, cur, past, np.array([999])).isna().all().all()


def test_score_is_deterministic_per_seed(raw, tables):
    _, tr_ids, _ = raw
    pit, cur, past = tables
    a, _ = lp.fit_heads(pit, tr_ids[:1200], seed=44, n_jobs=1)
    b, _ = lp.fit_heads(pit, tr_ids[:1200], seed=44, n_jobs=1)
    pd.testing.assert_frame_equal(lp.score_current(a, cur, past, tr_ids[1200:]),
                                  lp.score_current(b, cur, past, tr_ids[1200:]))


# ----------------------------------------------------------------------------- aff

def test_running_loans_and_cards(raw):
    d, _, _ = raw
    hc = aff.running_hc_loans(d)
    assert hc["SK_ID_PREV"].tolist() == [1]  # stale 'Active' loan 2 and completed loan 3 out
    assert hc["pay"].iloc[0] == 1200.0 and hc["future"].iloc[0] == 4
    card = aff.card_payments(d)
    assert card.loc[100000, "card_pay"] == 350.0 and card.loc[100000, "card_bal"] == 6000.0


def test_bureau_rate_fit_and_imputation(raw):
    d, tr_ids, te_ids = raw
    b = aff.load_bureau(d)
    fit = aff.fit_bureau_rates(b, tr_ids)
    assert fit["rate"]["Car loan"] == pytest.approx(0.01, rel=0.05)
    assert fit["rate"]["Consumer credit"] == pytest.approx(0.02, rel=0.05)
    # implausibly priced rows (annuity * term / credit > MAX_MULT) are ignored by the fit
    b3 = b.copy()
    bad = b3.CREDIT_TYPE.astype(str).eq("Car loan") & b3.AMT_ANNUITY.notna()
    b3.loc[bad[bad].index[:5], "AMT_ANNUITY"] = b3.loc[bad[bad].index[:5], "AMT_CREDIT_SUM"]
    assert aff.fit_bureau_rates(b3, tr_ids)["rate"]["Car loan"] == pytest.approx(0.01, rel=0.05)
    # outer-train only: changing test applicants' rows does not change the fit
    b2 = b.copy()
    b2.loc[b2.SK_ID_CURR.isin(te_ids), "AMT_ANNUITY"] *= 3
    assert aff.fit_bureau_rates(b2, tr_ids) == fit
    agg = aff.bureau_obligations(b, fit)
    exp = annuity_payment(120000.0, fit["rate"]["Car loan"], 12.0)
    assert agg.loc[100001, "bur_imp"] == pytest.approx(float(exp), rel=1e-6)
    assert agg.loc[100001, "bur_obs"] == 0.0


def test_affordability_features(raw):
    d, tr_ids, te_ids = raw
    inc = aff.load_income(d)
    hc_agg = aff.hc_obligations(aff.running_hc_loans(d))
    card = aff.card_payments(d)
    b = aff.load_bureau(d)
    agg = aff.bureau_obligations(b, aff.fit_bureau_rates(b, tr_ids))
    F = aff.affordability_features(inc, hc_agg, card, agg)
    assert list(F.columns) == aff.NAMES and len(F) == len(tr_ids) + len(te_ids)
    r = F.loc[100000]
    bur = agg.loc[100000, ["bur_obs", "bur_imp"]].sum() if 100000 in agg.index else 0.0
    assert r["aff_oblig"] == pytest.approx(1200 + 350 + bur, rel=1e-5)
    inc_m = inc.loc[100000, "AMT_INCOME_TOTAL"]  # same per-period scale as AMT_ANNUITY
    assert r["aff_dsr_in"] == pytest.approx((r["aff_oblig"] + inc.loc[100000, "AMT_ANNUITY"])
                                            / inc_m, rel=1e-4)
    assert r["aff_hc_max_future"] == 4
    none = F.index.difference(hc_agg.index.union(card.index).union(agg.index))
    assert (F.loc[none, "aff_oblig"] == 0).all() and F.loc[none, "aff_imp_share"].isna().all()
