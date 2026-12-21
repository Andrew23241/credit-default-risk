"""Point-in-time (PIT) history for the historical-replay block (RPL). Label-free w.r.t. TARGET.

Query events
  * one per previous_application row, as of d = DAYS_DECISION of that row;
  * one per current application (train + test), as of d = 0.
For every query only events with t < d (strict) enter a statistic. As-of statistics use a
composite sort key key = SK_ID_CURR * 2^22 + (t + 2^21): the events are sorted by key once,
prefix sums / prefix maxima are taken over the sorted array and np.searchsorted(key, query_key)
minus the applicant's start index gives "events strictly before d" (windows [d - w, d) use a
second searchsorted). No merge_asof, no calendar dates: only relative day offsets.

Event times
  instalment payment          t = DAYS_ENTRY_PAYMENT
  instalment overdue at d     +1 at DAYS_INSTALMENT, -1 at DAYS_ENTRY_PAYMENT (late rows only)
  previous application        t = DAYS_DECISION
  earlier loan's own label    t = ceil(label-window close)  (only once the window has closed)
  open Home Credit loan       +1 at DAYS_FIRST_DUE, -1 at DAYS_LAST_DUE_1ST_VERSION - 1
  bureau credit               t = DAYS_CREDIT; active: -1 at DAYS_ENDDATE_FACT - 1
  monthly rows (bureau_balance / POS / card), month m: t = floor((m + 1) * 30.44) - 1, i.e. the
  month counts only once it is over.

Loan label (pre-registered, fixed, no grid), for an APPROVED previous loan with a schedule
(CNT_PAYMENT >= 1, DAYS_FIRST_DUE known). H = min(12, CNT_PAYMENT).
  Instalment rows are collapsed by (SK_ID_PREV, NUM_INSTALMENT_NUMBER) for numbers 1..H: due day =
  min DAYS_INSTALMENT, due amount = max AMT_INSTALMENT; payments sorted by DAYS_ENTRY_PAYMENT; the
  cure day is the first payment day at which the cumulative payment reaches 95% of the due amount.
  y = 1 if any of instalments 1..H is cured more than 30 days after its due day (or never), OR the
  loan has a POS row with SK_DPD_DEF > 0 in its first 12 months; else 0.
  Window close c = DAYS_FIRST_DUE + H * 30.44 + 30. The loan is LABELLED only if c < 0 and at least
  one instalment row 1..H exists; approved scheduled loans with c >= 0 are RUNNING (censored).
  Revolving / zero-term loans are never labelled (no outcome-dependent selection).

Features (all float32): h_* as-of history, g_* demographics at d, t_* loan terms at decision
(the previous-application row's own terms; for the d = 0 row the current application's fields
where an analogue exists, NaN otherwise). EXT_SOURCE_* and AMT_INCOME_TOTAL are not used.

d = 0 term imputation (TARGET-free): the current application has no CNT_PAYMENT. A LightGBM
regression of log1p(CNT_PAYMENT) on the shared terms + demographics, fitted on APPROVED previous
loans of application_train applicants only (no test applicant's rows), fills t_CNT_PAYMENT (and
hence t_simple_rate) on the d = 0 rows. meta['features_d0'] lists the columns that exist on both
past-loan and d = 0 rows (h_*, g_*, shared t_* terms, imputed term, ratios): the d = 0 transfer
score uses a head trained on those only, so no prev-only term is NaN-extrapolated at d = 0.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
SENT = 365243
MONTH = 30.44
HORIZON = 12
LATE_DAYS = 30
CURE_SHARE = 0.95
T_OFF = 1 << 21
KEY = "SK_ID_CURR"

APP_COLS = ["SK_ID_CURR", "NAME_CONTRACT_TYPE", "CODE_GENDER", "AMT_CREDIT", "AMT_ANNUITY",
            "AMT_GOODS_PRICE", "NAME_TYPE_SUITE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
            "DAYS_BIRTH", "DAYS_EMPLOYED", "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START"]
PREV_NUM_TERMS = ["AMT_ANNUITY", "AMT_APPLICATION", "AMT_CREDIT", "AMT_DOWN_PAYMENT",
                  "AMT_GOODS_PRICE", "HOUR_APPR_PROCESS_START", "RATE_DOWN_PAYMENT",
                  "SELLERPLACE_AREA", "CNT_PAYMENT"]
PREV_CAT_TERMS = ["NAME_CONTRACT_TYPE", "WEEKDAY_APPR_PROCESS_START", "NAME_CASH_LOAN_PURPOSE",
                  "NAME_PAYMENT_TYPE", "NAME_TYPE_SUITE", "NAME_CLIENT_TYPE", "NAME_GOODS_CATEGORY",
                  "NAME_PORTFOLIO", "NAME_PRODUCT_TYPE", "CHANNEL_TYPE", "NAME_SELLER_INDUSTRY",
                  "NAME_YIELD_GROUP", "PRODUCT_COMBINATION"]
SHARED_NUM = ["AMT_ANNUITY", "AMT_CREDIT", "AMT_GOODS_PRICE", "HOUR_APPR_PROCESS_START"]
SHARED_CAT = ["NAME_CONTRACT_TYPE", "WEEKDAY_APPR_PROCESS_START", "NAME_TYPE_SUITE"]
PREV_META = ["SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS", "DAYS_DECISION",
             "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION"]
INST_COLS = ["SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT",
             "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]
POS_COLS = ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "SK_DPD", "SK_DPD_DEF"]
CC_COLS = ["SK_ID_CURR", "MONTHS_BALANCE", "SK_DPD"]
BUREAU_COLS = ["SK_ID_CURR", "SK_ID_BUREAU", "DAYS_CREDIT", "DAYS_ENDDATE_FACT", "AMT_CREDIT_SUM"]
BB_COLS = ["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"]
STATUS_CODE = {"Approved": 0, "Refused": 1, "Canceled": 2, "Unused offer": 3}
D0_TERMS = (["t_" + c for c in SHARED_NUM + SHARED_CAT]
            + ["t_CNT_PAYMENT", "t_credit_annuity", "t_goods_credit", "t_simple_rate"])
TERM_PARAMS = dict(objective="regression", learning_rate=0.1, num_leaves=63, min_child_samples=200,
                   colsample_bytree=0.8, subsample=0.8, subsample_freq=1, verbose=-1)
TERM_ROUNDS = 300
DEC_AUDIT_MAX_GAP = 0.05  # dec arm: drop a term whose missing/XNA rate differs by > 5 points
DEC_ZERO_IS_MISSING = ("AMT_CREDIT",)  # 0 = nothing granted (95% of AMT_CREDIT == 0 rows are refused)
DEC_PURE_MIN_SHARE, DEC_PURE_RATE = 0.005, 0.99  # dec arm: a level with >= 0.5% of rows and >= 99% one decision


# --------------------------------------------------------------------------- as-of engine
def _key(curr, t):
    t = np.clip(np.asarray(t, dtype=np.int64), -T_OFF, T_OFF - 1)
    return (np.asarray(curr, dtype=np.int64) << 22) + (t + T_OFF)


def month_end_t(months_balance):
    """Event day of a monthly row: the last day of that month (it is known once the month is over)."""
    return np.floor((np.asarray(months_balance, np.float64) + 1.0) * MONTH) - 1.0


class AsOf:
    """Events (curr, t) bound to queries (curr, d): statistics over events with t < d."""

    def __init__(self, ev_curr, ev_t, q_curr, q_t, windows=()):
        ev_t = np.floor(np.asarray(ev_t, np.float64))
        self.keep = np.isfinite(ev_t)
        ev_curr = np.asarray(ev_curr, np.int64)[self.keep]
        ev_t = ev_t[self.keep].astype(np.int64)
        key = _key(ev_curr, ev_t)
        self.order = np.argsort(key, kind="stable")
        key = key[self.order]
        self.t = ev_t[self.order]
        self.grp = ev_curr[self.order]
        q_curr = np.asarray(q_curr, np.int64)
        q_t = np.asarray(q_t, np.int64)
        self.n = len(q_curr)
        self.start = np.searchsorted(key, q_curr << 22, "left")
        self.pos = np.searchsorted(key, _key(q_curr, q_t), "left")
        self.wpos = {w: np.maximum(np.searchsorted(key, _key(q_curr, q_t - w), "left"), self.start)
                     for w in windows}

    def _sorted(self, v):
        v = np.asarray(v, np.float64)
        return (v if v.ndim else np.full(len(self.keep), float(v)))[self.keep][self.order]

    def _lo(self, window):
        return self.start if window is None else self.wpos[window]

    def count(self, window=None):
        return (self.pos - self._lo(window)).astype(np.float64)

    def sums(self, v, windows=(None,)):
        cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(self._sorted(v)))])
        return [cs[self.pos] - cs[self._lo(w)] for w in windows]

    def sum(self, v, window=None):
        return self.sums(v, (window,))[0]

    def max(self, v):
        s = np.nan_to_num(self._sorted(v), nan=-np.inf)
        cm = pd.Series(s).groupby(self.grp, sort=False).cummax().to_numpy()
        out = np.full(self.n, np.nan)
        has = self.pos > self.start
        out[has] = cm[self.pos[has] - 1]
        out[np.isinf(out)] = np.nan
        return out

    def last_t(self):
        out = np.full(self.n, np.nan)
        has = self.pos > self.start
        out[has] = self.t[self.pos[has] - 1]
        return out


def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.asarray(a, np.float64) / np.asarray(b, np.float64)
    r[~np.isfinite(r)] = np.nan
    return r


# --------------------------------------------------------------------------- readers
def _read(path, usecols, dtype, ids=None, id_col=KEY, keep=None, chunksize=2_000_000):
    parts = []
    for ch in pd.read_csv(path, usecols=usecols, dtype=dtype, chunksize=chunksize):
        if ids is not None:
            ch = ch[ch[id_col].isin(ids)]
        if keep is not None:
            ch = ch[keep(ch)]
        parts.append(ch)
    return pd.concat(parts, ignore_index=True)


def _f32(cols):
    return {c: np.float32 for c in cols}


# --------------------------------------------------------------------------- loan labels
def instalment_lateness(inst, horizon=HORIZON):
    """Collapse instalment rows 1..horizon per (SK_ID_PREV, number): due day, cure day, late flag."""
    i = inst[(inst["NUM_INSTALMENT_NUMBER"] >= 1) & (inst["NUM_INSTALMENT_NUMBER"] <= horizon)]
    g = i["SK_ID_PREV"].to_numpy(np.int64) * 1024 + i["NUM_INSTALMENT_NUMBER"].to_numpy(np.int64)
    entry = i["DAYS_ENTRY_PAYMENT"].to_numpy(np.float64)
    entry = np.where(np.isnan(entry), np.inf, entry)
    o = np.lexsort((entry, g))
    g, entry = g[o], entry[o]
    due_amt_r = np.nan_to_num(i["AMT_INSTALMENT"].to_numpy(np.float64)[o])
    due_day_r = i["DAYS_INSTALMENT"].to_numpy(np.float64)[o]
    pay = np.nan_to_num(i["AMT_PAYMENT"].to_numpy(np.float64)[o])
    if len(g) == 0:
        return pd.DataFrame({"SK_ID_PREV": [], "num": [], "due_day": [], "cure": [], "late": []})
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    sizes = np.diff(np.r_[starts, len(g)])
    due_amt = np.maximum.reduceat(due_amt_r, starts)
    due_day = np.minimum.reduceat(due_day_r, starts)
    cs = np.cumsum(pay)
    base = np.r_[0.0, cs][starts]
    reached = (cs - np.repeat(base, sizes)) >= CURE_SHARE * np.repeat(due_amt, sizes) - 1e-6
    cure = np.minimum.reduceat(np.where(reached & np.isfinite(entry), entry, np.inf), starts)
    late = ((cure - due_day) > LATE_DAYS) & (due_amt > 1.0) & (due_day + LATE_DAYS < 0)
    return pd.DataFrame({"SK_ID_PREV": g[starts] // 1024, "num": g[starts] % 1024,
                         "due_day": due_day, "cure": cure, "late": late})


def loan_labels(prev, inst, pos_def):
    """Per previous-application row: y (NaN unless labelled), running flag, window close.

    prev:    SK_ID_PREV, NAME_CONTRACT_STATUS (str), CNT_PAYMENT, DAYS_FIRST_DUE (sentinel -> NaN)
    inst:    instalment rows (INST_COLS)
    pos_def: POS rows with SK_DPD_DEF > 0 (SK_ID_PREV, MONTHS_BALANCE)
    """
    p = pd.DataFrame({"SK_ID_PREV": prev["SK_ID_PREV"].to_numpy(np.int64),
                      "approved": (prev["NAME_CONTRACT_STATUS"].astype(str) == "Approved").to_numpy(),
                      "cnt": prev["CNT_PAYMENT"].to_numpy(np.float64),
                      "first_due": prev["DAYS_FIRST_DUE"].to_numpy(np.float64)})
    p["H"] = np.minimum(HORIZON, p["cnt"])
    sched = (p["approved"] & (p["cnt"] >= 1) & p["first_due"].notna()).to_numpy()
    p["close"] = np.where(sched, p["first_due"] + p["H"] * MONTH + LATE_DAYS, np.nan)
    lat = instalment_lateness(inst)
    lat = lat.merge(p[["SK_ID_PREV", "H"]], on="SK_ID_PREV", how="inner")
    lat = lat[lat["num"] <= lat["H"]]
    per = lat.groupby("SK_ID_PREV").agg(n_obs=("late", "size"), y_inst=("late", "max"),
                                        max_due=("due_day", "max"))
    # POS months inside the loan's own label window (H months, so y is fully known at `close`)
    pd_ = pos_def[["SK_ID_PREV", "MONTHS_BALANCE"]].merge(p[["SK_ID_PREV", "first_due", "H"]],
                                                         on="SK_ID_PREV", how="inner")
    mt = pd_["MONTHS_BALANCE"].to_numpy(np.float64) * MONTH
    fd = pd_["first_due"].to_numpy(np.float64)
    hh = pd_["H"].to_numpy(np.float64)
    y_pos_ids = np.unique(pd_["SK_ID_PREV"].to_numpy()[(mt >= fd - MONTH) & (mt < fd + hh * MONTH)])
    p = p.merge(per, left_on="SK_ID_PREV", right_index=True, how="left")
    p["n_obs"] = p["n_obs"].fillna(0)
    # PIT guard: a rescheduled instalment 1..H due after the nominal window pushes `close` out to
    # the day its 30-day grace ends (y = 0 is only knowable then)
    p["close"] = np.fmax(p["close"].to_numpy(), np.where(sched, p["max_due"].to_numpy() + LATE_DAYS + 1,
                                                        np.nan))
    y_pos = p["SK_ID_PREV"].isin(y_pos_ids).to_numpy()
    labelled = sched & (p["close"].to_numpy() < 0) & (p["n_obs"].to_numpy() >= 1)
    y_inst = p["y_inst"].to_numpy(dtype=object)
    y_inst = np.array([bool(v) if v is not None and v == v else False for v in y_inst], bool)
    y = (y_inst | y_pos).astype(np.float64)
    p["y"] = np.where(labelled, y, np.nan)
    p["running"] = sched & (p["close"].to_numpy() >= 0)
    p["labelled"] = labelled
    return p[["SK_ID_PREV", "y", "running", "labelled", "close"]]


# --------------------------------------------------------------------------- as-of features
def instalment_features(q_curr, q_d, inst):
    c = inst["SK_ID_CURR"].to_numpy(np.int64)
    di = inst["DAYS_INSTALMENT"].to_numpy(np.float64)
    de = inst["DAYS_ENTRY_PAYMENT"].to_numpy(np.float64)
    ai = inst["AMT_INSTALMENT"].to_numpy(np.float64)
    ap = inst["AMT_PAYMENT"].to_numpy(np.float64)
    f = {}
    a = AsOf(c, de, q_curr, q_d, windows=(365,))
    lag = de - di
    n, n365 = a.count(), a.count(365)
    late, late365 = a.sums((lag > 0).astype(np.float64), (None, 365))
    l30, l30_365 = a.sums((lag > LATE_DAYS).astype(np.float64), (None, 365))
    f["h_ip_n"], f["h_ip_n_365"] = n, n365
    f["h_ip_late_sh"], f["h_ip_late_sh_365"] = _ratio(late, n), _ratio(late365, n365)
    f["h_ip_late30_n"], f["h_ip_late30_n_365"] = l30, l30_365
    f["h_ip_dpd_max"] = a.max(np.clip(lag, 0, None))
    f["h_ip_under_sh"] = _ratio(a.sum((ap < ai - 1).astype(np.float64)), n)
    f["h_ip_paid_due"] = _ratio(a.sum(ap), a.sum(ai))
    f["h_ip_gap"] = np.asarray(q_d, np.float64) - a.last_t()
    del a
    # overdue at d: late rows (paid after due, or never) are outstanding on [DAYS_INSTALMENT, entry)
    lr = (de > di) | np.isnan(de)
    paid = lr & np.isfinite(de)
    ev_c = np.concatenate([c[lr], c[paid]])
    ev_t = np.concatenate([di[lr], de[paid]])
    sgn = np.concatenate([np.ones(lr.sum()), -np.ones(paid.sum())])
    amt = np.concatenate([np.nan_to_num(ai[lr]), -np.nan_to_num(ai[paid])])
    a = AsOf(ev_c, ev_t, q_curr, q_d)
    f["h_od_n"], f["h_od_amt"] = a.sum(sgn), a.sum(amt)
    return f


def prev_features(q_curr, q_d, prev, lab):
    c = prev["SK_ID_CURR"].to_numpy(np.int64)
    st = prev["NAME_CONTRACT_STATUS"].astype(str).to_numpy()
    f = {}
    a = AsOf(c, prev["DAYS_DECISION"].to_numpy(np.float64), q_curr, q_d, windows=(365,))
    f["h_pa_n"], f["h_pa_n_365"] = a.count(), a.count(365)
    f["h_pa_refused"], f["h_pa_refused_365"] = a.sums((st == "Refused").astype(np.float64), (None, 365))
    f["h_pa_approved"] = a.sum((st == "Approved").astype(np.float64))
    f["h_pa_gap"] = np.asarray(q_d, np.float64) - a.last_t()
    # earlier loans' own labels, only after their window closed
    m = lab["labelled"].to_numpy()
    a = AsOf(c[m], np.ceil(lab["close"].to_numpy()[m]), q_curr, q_d)
    f["h_pl_n"] = a.count()
    f["h_pl_y"] = a.sum(lab["y"].to_numpy()[m])
    f["h_pl_ymean"] = _ratio(f["h_pl_y"], f["h_pl_n"])
    # open Home Credit loans at d: DAYS_FIRST_DUE < d < DAYS_LAST_DUE_1ST_VERSION
    fd = prev["DAYS_FIRST_DUE"].to_numpy(np.float64)
    ld = prev["DAYS_LAST_DUE_1ST_VERSION"].to_numpy(np.float64)
    ann = np.nan_to_num(prev["AMT_ANNUITY"].to_numpy(np.float64))
    op = (st == "Approved") & np.isfinite(fd)
    en = op & np.isfinite(ld)
    ev_c = np.concatenate([c[op], c[en]])
    ev_t = np.concatenate([fd[op], np.maximum(ld[en] - 1, fd[en])])
    a = AsOf(ev_c, ev_t, q_curr, q_d)
    f["h_open_n"] = a.sum(np.concatenate([np.ones(op.sum()), -np.ones(en.sum())]))
    f["h_open_ann"] = a.sum(np.concatenate([ann[op], -ann[en]]))
    return f


def bureau_features(q_curr, q_d, bur, bb_dpd):
    c = bur["SK_ID_CURR"].to_numpy(np.int64)
    dc = bur["DAYS_CREDIT"].to_numpy(np.float64)
    ef = bur["DAYS_ENDDATE_FACT"].to_numpy(np.float64)
    s = np.nan_to_num(bur["AMT_CREDIT_SUM"].to_numpy(np.float64))
    f = {}
    a = AsOf(c, dc, q_curr, q_d, windows=(365,))
    f["h_bu_n"], f["h_bu_n_365"] = a.count(), a.count(365)
    f["h_bu_gap"] = np.asarray(q_d, np.float64) - a.last_t()
    en = np.isfinite(ef) & np.isfinite(dc)
    a = AsOf(np.concatenate([c, c[en]]), np.concatenate([dc, np.maximum(ef[en] - 1, dc[en])]),
             q_curr, q_d)
    f["h_bu_act_n"] = a.sum(np.concatenate([np.ones(len(c)), -np.ones(en.sum())]))
    f["h_bu_act_sum"] = a.sum(np.concatenate([s, -s[en]]))
    a = AsOf(bb_dpd["SK_ID_CURR"].to_numpy(np.int64), month_end_t(bb_dpd["MONTHS_BALANCE"]),
             q_curr, q_d, windows=(365,))
    f["h_bb_worst"] = a.max(bb_dpd["status"].to_numpy(np.float64))
    f["h_bb_dpd_n"], f["h_bb_dpd_n_365"] = a.count(), a.count(365)
    return f


def monthly_dpd_features(q_curr, q_d, rows, prefix, with_def=False):
    a = AsOf(rows["SK_ID_CURR"].to_numpy(np.int64), month_end_t(rows["MONTHS_BALANCE"]),
             q_curr, q_d, windows=(183,))
    f = {f"h_{prefix}_dpd_max": a.max(rows["SK_DPD"].to_numpy(np.float64)),
         f"h_{prefix}_dpd_n": a.count(), f"h_{prefix}_dpd_n_183": a.count(183)}
    if with_def:
        f[f"h_{prefix}_def_n"] = a.sum((rows["SK_DPD_DEF"].to_numpy() > 0).astype(np.float64))
    return f


# --------------------------------------------------------------------------- build
def _codes(prev_s, app_s=None):
    vals = set(prev_s.dropna().astype(str).unique())
    if app_s is not None:
        vals |= set(app_s.dropna().astype(str).unique())
    cats = sorted(vals)
    enc = lambda s: pd.Categorical(s.astype(object).where(s.notna(), None),  # noqa: E731
                                   categories=cats).codes.astype(np.float32)
    out_p = enc(prev_s)
    out_p[out_p < 0] = np.nan
    if app_s is None:
        return out_p, None
    out_a = enc(app_s)
    out_a[out_a < 0] = np.nan
    return out_p, out_a


class _F32Dict(dict):
    """Feature store that keeps every column as float32 (RAM)."""

    def __setitem__(self, k, v):
        super().__setitem__(k, np.asarray(v, np.float32))

    def update(self, other):
        for k, v in other.items():
            self[k] = v


def _missing_like(s):
    if s.dtype.kind in "fiu":
        return s.isna().to_numpy()
    return (s.isna() | s.astype(str).isin(["XNA", "XAP"])).to_numpy()


TERM_GROUPS = 5


def impute_term(feats, n_p, train_prev, approved, q_curr, n_jobs=4, seed=0, n_groups=TERM_GROUPS):
    """Label-free d = 0 term: LightGBM log1p(CNT_PAYMENT) regression on approved prev rows of
    application_train applicants (train_prev mask), applied to the d = 0 rows (index >= n_p).

    Cross-fitted by applicant: every applicant (train or test) gets a random group g over the
    sorted unique SK_ID_CURR, and its d = 0 row is imputed by the model fitted WITHOUT group g's
    prev rows, so no applicant's own past terms shape its own imputed term (fit / valid / test
    rows are treated alike, and Kaggle-test applicants' rows are never fitted on).
    Returns (predicted term for the d = 0 rows, out-of-group MAE in months)."""
    import lightgbm as lgb
    cols = ["t_" + c for c in SHARED_NUM + SHARED_CAT] + ["t_credit_annuity", "t_goods_credit",
                                                          "g_age", "g_emp_years", "g_CODE_GENDER",
                                                          "g_NAME_EDUCATION_TYPE", "g_NAME_INCOME_TYPE"]
    X = np.column_stack([feats[c] for c in cols]).astype(np.float32)
    cnt = feats["t_CNT_PAYMENT"][:n_p].astype(np.float64)
    m = train_prev & approved & np.isfinite(cnt) & (cnt >= 0)
    out = np.full(len(X) - n_p, np.nan)
    if m.sum() < 50:
        return out, None
    q_curr = np.asarray(q_curr, np.int64)
    uniq = np.unique(q_curr)
    grp = np.random.default_rng(seed).integers(0, n_groups, len(uniq))[np.searchsorted(uniq, q_curr)]
    g_prev, g_app = grp[:n_p], grp[n_p:]
    err = []
    for g in range(n_groups):
        idx = np.flatnonzero(m & (g_prev != g))
        if len(idx) < 50:
            continue
        mdl = lgb.train({**TERM_PARAMS, "seed": seed + g, "n_jobs": n_jobs},
                        lgb.Dataset(X[idx], np.log1p(cnt[idx])), num_boost_round=TERM_ROUNDS)
        sa = np.flatnonzero(g_app == g)
        if len(sa):
            out[sa] = np.expm1(mdl.predict(X[n_p + sa])).clip(0, None)
        ho = np.flatnonzero(m & (g_prev == g))
        if len(ho):
            err.append(np.abs(np.expm1(mdl.predict(X[ho])) - cnt[ho]))
    mae = float(np.mean(np.concatenate(err))) if err else None
    return out, mae


def build_pit(raw=RAW, ids=None, log=print, n_jobs=4):
    """Return (pit DataFrame, meta dict). ids: optional subset of SK_ID_CURR (smoke runs)."""
    raw = Path(raw)
    t0 = time.perf_counter()
    tick = lambda s: log(f"  pit {s}: {time.perf_counter() - t0:.0f}s")  # noqa: E731
    apps = [pd.read_csv(raw / f, usecols=APP_COLS) for f in ("application_train.csv", "application_test.csv")]
    train_app_ids = apps[0][KEY].to_numpy()
    app = pd.concat(apps, ignore_index=True)
    del apps
    if ids is not None:
        app = app[app[KEY].isin(ids)].reset_index(drop=True)
    pcat = {c: "category" for c in set(PREV_CAT_TERMS) | {"NAME_CONTRACT_STATUS"}}
    prev = pd.read_csv(raw / "previous_application.csv", usecols=PREV_META + PREV_NUM_TERMS + PREV_CAT_TERMS,
                       dtype={**pcat, **_f32(PREV_NUM_TERMS)})
    if ids is not None:
        prev = prev[prev[KEY].isin(ids)]
    prev = prev[prev[KEY].isin(app[KEY])].reset_index(drop=True)
    for col in ("DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION"):
        prev.loc[prev[col] == SENT, col] = np.nan
    tick("app+prev read")

    n_p, n_a = len(prev), len(app)
    q_curr = np.concatenate([prev[KEY].to_numpy(np.int64), app[KEY].to_numpy(np.int64)])
    q_d = np.concatenate([prev["DAYS_DECISION"].to_numpy(np.int64), np.zeros(n_a, np.int64)])
    cols = {KEY: q_curr.astype(np.int32),
            "SK_ID_PREV": np.concatenate([prev["SK_ID_PREV"].to_numpy(np.int64), -np.ones(n_a, np.int64)]),
            "d": q_d.astype(np.float32),
            "is_app": np.r_[np.zeros(n_p), np.ones(n_a)].astype(np.int8),
            "status": np.r_[prev["NAME_CONTRACT_STATUS"].astype(str).map(STATUS_CODE).fillna(4).to_numpy(),
                            -np.ones(n_a)].astype(np.int8)}
    feats = _F32Dict()
    sub = None if ids is None else set(app[KEY])

    # terms at decision
    for c in PREV_NUM_TERMS:
        a_v = app[c].to_numpy(np.float64) if c in SHARED_NUM else np.full(n_a, np.nan)
        feats[f"t_{c}"] = np.r_[prev[c].to_numpy(np.float64), a_v]
    for c in PREV_CAT_TERMS:
        cp, ca = _codes(prev[c], app[c] if c in SHARED_CAT else None)
        feats[f"t_{c}"] = np.r_[cp, ca if ca is not None else np.full(n_a, np.nan, np.float32)]
    feats["t_credit_annuity"] = _ratio(feats["t_AMT_CREDIT"], feats["t_AMT_ANNUITY"])
    feats["t_goods_credit"] = _ratio(feats["t_AMT_GOODS_PRICE"], feats["t_AMT_CREDIT"])
    feats["t_app_credit"] = _ratio(feats["t_AMT_APPLICATION"], feats["t_AMT_CREDIT"])
    feats["t_simple_rate"] = _ratio(feats["t_AMT_ANNUITY"] * feats["t_CNT_PAYMENT"], feats["t_AMT_CREDIT"]) - 1

    # demographics at d
    demo = app.set_index(KEY)
    qi = pd.Index(demo.index).get_indexer(q_curr)
    birth = demo["DAYS_BIRTH"].to_numpy(np.float64)[qi]
    emp = demo["DAYS_EMPLOYED"].to_numpy(np.float64)[qi]
    emp[emp == SENT] = np.nan
    feats["g_age"] = (q_d - birth) / 365.25
    e = (q_d - emp) / 365.25
    e[e < 0] = np.nan  # current job started after d: employment at d unknown
    feats["g_emp_years"] = e
    for c in ("CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE"):
        codes, _ = _codes(demo[c])
        feats[f"g_{c}"] = codes[qi]

    # d = 0 term (label-free imputation), then the rate proxy on all rows
    st_prev = prev["NAME_CONTRACT_STATUS"].astype(str).to_numpy()
    term0, term_mae = impute_term(feats, n_p, prev[KEY].isin(train_app_ids).to_numpy(),
                                  st_prev == "Approved", q_curr, n_jobs=n_jobs)
    cnt_all = feats["t_CNT_PAYMENT"].astype(np.float64)
    cnt_all[n_p:] = term0
    feats["t_CNT_PAYMENT"] = cnt_all
    feats["t_simple_rate"] = _ratio(feats["t_AMT_ANNUITY"] * feats["t_CNT_PAYMENT"], feats["t_AMT_CREDIT"]) - 1
    tick(f"d=0 term imputation (holdout MAE {term_mae} months)")

    # instalments: labels + payment history
    inst = _read(raw / "installments_payments.csv", INST_COLS,
                 {"SK_ID_PREV": np.int32, "SK_ID_CURR": np.int32, "NUM_INSTALMENT_NUMBER": np.float32,
                  **_f32(INST_COLS[3:])}, ids=sub)
    tick(f"instalments read ({len(inst)} rows)")
    pos = _read(raw / "POS_CASH_balance.csv", POS_COLS,
                {"SK_ID_PREV": np.int32, "SK_ID_CURR": np.int32, "MONTHS_BALANCE": np.int16,
                 "SK_DPD": np.float32, "SK_DPD_DEF": np.float32}, ids=sub,
                keep=lambda ch: (ch["SK_DPD"] > 0) | (ch["SK_DPD_DEF"] > 0))
    lab = loan_labels(prev, inst, pos[pos["SK_DPD_DEF"] > 0])
    tick(f"labels (labelled {int(lab['labelled'].sum())}, running {int(lab['running'].sum())})")
    # own-loan PIT guard (diagnostic): payments of a loan dated before its own decision
    own = inst.groupby("SK_ID_PREV")["DAYS_ENTRY_PAYMENT"].min()
    dd = prev.set_index("SK_ID_PREV")["DAYS_DECISION"]
    own_before = int((own.reindex(dd.index) < dd).sum())
    feats.update(instalment_features(q_curr, q_d, inst))
    del inst, own
    tick("instalment features")
    feats.update(monthly_dpd_features(q_curr, q_d, pos[pos["SK_DPD"] > 0], "pos", with_def=False))
    pd_def = pos[pos["SK_DPD_DEF"] > 0]
    a = AsOf(pd_def[KEY].to_numpy(np.int64), month_end_t(pd_def["MONTHS_BALANCE"]), q_curr, q_d)
    feats["h_pos_def_n"] = a.count()
    del pos, pd_def, a
    cc = _read(raw / "credit_card_balance.csv", CC_COLS,
               {"SK_ID_CURR": np.int32, "MONTHS_BALANCE": np.int16, "SK_DPD": np.float32},
               ids=sub, keep=lambda ch: ch["SK_DPD"] > 0)
    feats.update(monthly_dpd_features(q_curr, q_d, cc, "cc"))
    del cc
    tick("POS/card features")
    feats.update(prev_features(q_curr, q_d, prev, lab))
    tick("previous-application features")
    bur = _read(raw / "bureau.csv", BUREAU_COLS,
                {"SK_ID_CURR": np.int32, "SK_ID_BUREAU": np.int32, **_f32(BUREAU_COLS[2:])},
                ids=sub)
    bmap = pd.Series(bur[KEY].to_numpy(), index=bur["SK_ID_BUREAU"].to_numpy())
    st_num = {str(k): float(k) for k in range(1, 6)}
    parts = []
    for ch in pd.read_csv(raw / "bureau_balance.csv", usecols=BB_COLS, chunksize=3_000_000,
                          dtype={"SK_ID_BUREAU": np.int32, "MONTHS_BALANCE": np.int16, "STATUS": str}):
        ch = ch[ch["STATUS"].isin(list(st_num)) & ch["SK_ID_BUREAU"].isin(bmap.index)]
        parts.append(pd.DataFrame({KEY: bmap.reindex(ch["SK_ID_BUREAU"]).to_numpy(),
                                   "MONTHS_BALANCE": ch["MONTHS_BALANCE"].to_numpy(),
                                   "status": ch["STATUS"].map(st_num).to_numpy(np.float32)}))
    bb = pd.concat(parts, ignore_index=True)
    feats.update(bureau_features(q_curr, q_d, bur, bb))
    del bur, bb, parts
    tick("bureau features")

    labq = lab.set_index("SK_ID_PREV").reindex(prev["SK_ID_PREV"].to_numpy())
    cols["y_loan"] = np.r_[labq["y"].to_numpy(np.float64), np.full(n_a, np.nan)].astype(np.float32)
    cols["running"] = np.r_[labq["running"].fillna(False).to_numpy(bool), np.zeros(n_a, bool)].astype(np.int8)
    out = pd.DataFrame({**cols, **feats})
    del feats

    # dec-arm audit: terms whose missingness / XNA rate reveals the decision are dropped
    st = prev["NAME_CONTRACT_STATUS"].astype(str).to_numpy()
    audit, dec_drop = {}, []
    ar = np.isin(st, ("Approved", "Refused"))
    refused = st[ar] == "Refused"
    for c in PREV_NUM_TERMS + PREV_CAT_TERMS:
        mis = _missing_like(prev[c])
        if c in DEC_ZERO_IS_MISSING:  # granted amount: 0 means "not granted" (decision outcome)
            mis = mis | (prev[c].to_numpy() == 0)
        ra = float(mis[st == "Approved"].mean()) if (st == "Approved").any() else 0.0
        rr = float(mis[st == "Refused"].mean()) if (st == "Refused").any() else 0.0
        audit[c] = [round(ra, 4), round(rr, 4)]
        if abs(ra - rr) > DEC_AUDIT_MAX_GAP:
            dec_drop.append(f"t_{c}")
        elif c in PREV_CAT_TERMS and refused.size:
            # a sizeable level that (almost) determines the decision is an outcome artefact
            # (e.g. PRODUCT_COMBINATION 'Cash' = no yield group assigned, 99.98% refused)
            lv = pd.DataFrame({"v": prev[c].astype(str).to_numpy()[ar], "r": refused})
            g = lv.groupby("v")["r"].agg(["size", "mean"])
            pure = g[(g["size"] >= max(DEC_PURE_MIN_SHARE * refused.size, 20))
                     & ((g["mean"] >= DEC_PURE_RATE) | (g["mean"] <= 1 - DEC_PURE_RATE))]
            if len(pure):
                audit[c].append({str(k): [int(v["size"]), round(float(v["mean"]), 4)]
                                 for k, v in pure.iterrows()})
                dec_drop.append(f"t_{c}")
    if "t_CNT_PAYMENT" in dec_drop:
        dec_drop += ["t_simple_rate"]
    if "t_AMT_APPLICATION" in dec_drop:
        dec_drop += ["t_app_credit"]
    if "t_AMT_GOODS_PRICE" in dec_drop:
        dec_drop += ["t_goods_credit"]
    if "t_AMT_ANNUITY" in dec_drop:
        dec_drop += ["t_credit_annuity"]
    if "t_AMT_CREDIT" in dec_drop:
        dec_drop += ["t_credit_annuity", "t_goods_credit", "t_app_credit", "t_simple_rate"]
    features = [c for c in out.columns if c[:2] in ("h_", "g_", "t_")]
    meta = {"features": features,
            "features_d0": [c for c in features if c[:2] in ("h_", "g_") or c in D0_TERMS],
            "term_imputer_holdout_mae_months": term_mae, "dec_drop": sorted(set(dec_drop)), "dec_audit_approved_refused": audit,
            "n_prev_rows": n_p, "n_app_rows": n_a, "n_labelled": int(lab["labelled"].sum()),
            "n_running": int(lab["running"].sum()),
            "loan_label_prevalence": float(np.nanmean(lab["y"])) if lab["labelled"].any() else None,
            "own_loan_payment_before_decision": own_before,
            "build_seconds": round(time.perf_counter() - t0, 1)}
    tick("done")
    return out, meta


def load_or_build(cache_dir, raw=RAW, ids=None, rebuild=False, log=print, n_jobs=4):
    cache_dir = Path(cache_dir)
    path, mpath = cache_dir / "pit.parquet", cache_dir / "pit_meta.json"
    if rebuild or not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        pit, meta = build_pit(raw, ids=ids, log=log, n_jobs=n_jobs)
        pit.to_parquet(path)
        mpath.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return pit, meta
    return pd.read_parquet(path), json.loads(mpath.read_text(encoding="utf-8"))
