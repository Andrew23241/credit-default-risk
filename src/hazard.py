"""HAZ: behavioural roll-rate (discrete-time hazard) model on monthly loan panels.

Label-free with respect to TARGET. Monthly panels of every loan:
  pos: POS_CASH_balance (SK_DPD, NAME_CONTRACT_STATUS)            src 0
  cc:  credit_card_balance (SK_DPD, balance / limit)              src 1
  bu:  bureau_balance STATUS (+ bureau loan terms)                src 2
State per loan-month: 0 current, 1 = 1-29 dpd, 2 = 30-59, 3 = 60+, 4 = closed (absorbing),
-1 unknown (bureau 'X').

A LightGBM multiclass model learns P(state at m+1 | features at m) from consecutive known
loan-months: current bucket, months on book, remaining share / term, utilisation and its
3-month change, months since last delinquency (running), number of past cures, worst bucket so
far, source table and static loan terms. MONTHS_BALANCE / DAYS_* enter only as relative offsets
(months on book, remaining share); no calendar dates and no MONTHS_BALANCE level as a feature.

Projection: first-order, time-inhomogeneous Markov chain. From each running loan's last known
month (month >= -2, state 0-3) the 5x5 matrix of step t is the model evaluated at each source
state with deterministically updated features (months on book + t-1, remaining share
- (t-1)/term, months since delinquency, worst so far), 12 steps. Per applicant:
P(any running loan is 30+ at some month within 3/6/12), expected delinquent loans at +6,
max / mean per-loan 6-month hazard. Behavioural lift: (observed roll-forward transitions -
sum p) / sqrt(sum p(1-p)), overall and last 12 months, Home Credit (pos+cc) and bureau.

Leakage protocol (per outer fold): the transition models are fitted only on panel rows of
outer-train applicants. Outer-train applicants are scored by a 2-fold inner split grouped by
SK_ID_CURR (default_rng(seed).integers(0, 2, n) over sorted unique outer-train ids): the
model that scores an applicant never saw that applicant's own transitions. Outer-valid and
Kaggle-test applicants are scored by the model fitted on all outer-train applicants.
"""
from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.crossfit import inner_groups

RAW = Path("data/raw")
KEY = "SK_ID_CURR"
N_STATES = 5
CLOSED = 4
SRC = {"pos": 0, "cc": 1, "bu": 2}
FEATS = ["bucket", "mob", "rem", "term", "util", "util_chg3", "msld", "cures", "worst",
         "src", "log_amt", "ann_ratio", "prod", "yld"]
CAT_FEATS = ["src", "prod", "yld"]
FI = {n: i for i, n in enumerate(FEATS)}
PARAMS = dict(objective="multiclass", num_class=N_STATES, learning_rate=0.05, num_leaves=63,
              min_child_samples=200, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, max_cat_to_onehot=8, verbose=-1)
ROUNDS = 600
EARLY = 30
NONEVENT_RATE = 0.2       # share of 0 -> 0 rows kept for training (weight 1 / rate)
BUREAU_TRAIN_SHARE = 0.3  # share of SK_ID_BUREAU whose panels may train the model
ES_SHARE = 0.1            # applicant share of the fit set held out for early stopping
ORIGIN_MIN_MONTH = -2
HORIZONS = (3, 6, 12)
CLOSED_KEEP = 7           # keep the first 7 months of a closed run (enough for 6-month back-test)
NAMES = ["hz_n_running", "hz_p30_3m", "hz_p30_6m", "hz_p30_12m", "hz_p30_12m_hc",
         "hz_p30_12m_bu", "hz_exp_delq_6m", "hz_max_haz_6m", "hz_mean_haz_6m",
         "hz_lift_hc", "hz_lift_hc_12m", "hz_lift_bu", "hz_lift_bu_12m", "hz_xs_hc", "hz_xs_bu"]
CONTRACT = {"Cash loans": 0, "Consumer loans": 1, "Revolving loans": 2}
YIELD = {"XNA": 0, "low_action": 1, "low_normal": 2, "middle": 3, "high": 4}


def dpd_bucket(dpd):
    d = np.asarray(dpd, dtype=np.float64)
    return np.select([d >= 60, d >= 30, d >= 1], [3, 2, 1], 0).astype(np.int8)


# ----------------------------------------------------------------------------- raw loaders
def _prev_static(raw):
    p = pd.read_csv(raw / "previous_application.csv",
                    usecols=["SK_ID_PREV", "AMT_CREDIT", "AMT_ANNUITY", "NAME_CONTRACT_TYPE",
                             "NAME_YIELD_GROUP"],
                    dtype={"SK_ID_PREV": np.int32, "AMT_CREDIT": np.float32,
                           "AMT_ANNUITY": np.float32})
    p["prod"] = p["NAME_CONTRACT_TYPE"].map(CONTRACT).fillna(3).astype(np.float32)
    p["yld"] = p["NAME_YIELD_GROUP"].map(YIELD).astype(np.float32)
    p["log_amt"] = np.log1p(p["AMT_CREDIT"].clip(lower=0)).astype(np.float32)
    p["ann_ratio"] = (p["AMT_ANNUITY"] / p["AMT_CREDIT"].replace(0, np.nan)).astype(np.float32)
    return p.set_index("SK_ID_PREV")[["prod", "yld", "log_amt", "ann_ratio"]]


def _attach(df, static, key):
    pos = static.index.get_indexer(df[key].to_numpy())
    ok = pos >= 0
    for c in static.columns:
        v = np.full(len(df), np.nan, np.float32)
        v[ok] = static[c].to_numpy()[pos[ok]]
        df[c] = v
    return df


def load_pos(raw=RAW, ids=None, prev=None):
    s = pd.read_csv(raw / "POS_CASH_balance.csv",
                    usecols=["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "CNT_INSTALMENT",
                             "CNT_INSTALMENT_FUTURE", "NAME_CONTRACT_STATUS", "SK_DPD"],
                    dtype={"SK_ID_PREV": np.int32, "SK_ID_CURR": np.int32,
                           "MONTHS_BALANCE": np.int16, "CNT_INSTALMENT": np.float32,
                           "CNT_INSTALMENT_FUTURE": np.float32, "NAME_CONTRACT_STATUS": "category",
                           "SK_DPD": np.int32})
    if ids is not None:
        s = s[s["SK_ID_CURR"].isin(ids)]
    st = dpd_bucket(s["SK_DPD"].to_numpy())
    st[(s["NAME_CONTRACT_STATUS"] == "Completed").to_numpy()] = CLOSED
    term = s["CNT_INSTALMENT"].to_numpy(np.float32)
    term = np.where(term > 0, term, np.nan).astype(np.float32)
    df = pd.DataFrame({"cur": s["SK_ID_CURR"].to_numpy(), "loan": s["SK_ID_PREV"].to_numpy(),
                       "month": s["MONTHS_BALANCE"].to_numpy(), "state": st,
                       "rem": (s["CNT_INSTALMENT_FUTURE"].to_numpy(np.float32) / term),
                       "term": term})
    del s
    df = _attach(df, prev if prev is not None else _prev_static(raw), "loan")
    df["train_ok"] = True
    return df


def load_cc(raw=RAW, ids=None, prev=None):
    c = pd.read_csv(raw / "credit_card_balance.csv",
                    usecols=["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE",
                             "AMT_CREDIT_LIMIT_ACTUAL", "NAME_CONTRACT_STATUS", "SK_DPD"],
                    dtype={"SK_ID_PREV": np.int32, "SK_ID_CURR": np.int32,
                           "MONTHS_BALANCE": np.int16, "AMT_BALANCE": np.float32,
                           "AMT_CREDIT_LIMIT_ACTUAL": np.float32,
                           "NAME_CONTRACT_STATUS": "category", "SK_DPD": np.int32})
    if ids is not None:
        c = c[c["SK_ID_CURR"].isin(ids)]
    st = dpd_bucket(c["SK_DPD"].to_numpy())
    st[(c["NAME_CONTRACT_STATUS"] == "Completed").to_numpy()] = CLOSED
    lim = c["AMT_CREDIT_LIMIT_ACTUAL"].to_numpy(np.float32)
    util = np.clip(c["AMT_BALANCE"].to_numpy(np.float32) / np.where(lim > 0, lim, np.nan), -1, 5)
    df = pd.DataFrame({"cur": c["SK_ID_CURR"].to_numpy(), "loan": c["SK_ID_PREV"].to_numpy(),
                       "month": c["MONTHS_BALANCE"].to_numpy(), "state": st,
                       "util": util.astype(np.float32)})
    del c
    df = _attach(df, prev if prev is not None else _prev_static(raw), "loan")
    df["log_amt"] = np.log1p(np.maximum(lim, 0)).astype(np.float32)  # card: current limit
    df["train_ok"] = True
    return df


BUREAU_STATUS = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 3, "5": 3, "C": CLOSED, "X": -1}


def load_bureau(raw=RAW, ids=None, train_share=BUREAU_TRAIN_SHARE, seed=0):
    b = pd.read_csv(raw / "bureau.csv",
                    usecols=["SK_ID_CURR", "SK_ID_BUREAU", "DAYS_CREDIT", "DAYS_CREDIT_ENDDATE",
                             "AMT_CREDIT_SUM", "AMT_ANNUITY", "CREDIT_TYPE"],
                    dtype={"SK_ID_CURR": np.int32, "SK_ID_BUREAU": np.int32,
                           "DAYS_CREDIT": np.float32, "DAYS_CREDIT_ENDDATE": np.float32,
                           "AMT_CREDIT_SUM": np.float32, "AMT_ANNUITY": np.float32})
    if ids is not None:
        b = b[b["SK_ID_CURR"].isin(ids)]
    b = b.set_index("SK_ID_BUREAU")
    start_m = b["DAYS_CREDIT"].to_numpy() / 30.4375
    end_m = b["DAYS_CREDIT_ENDDATE"].to_numpy() / 30.4375
    term = end_m - start_m
    stat = pd.DataFrame(index=b.index)
    stat["cur"] = b["SK_ID_CURR"].to_numpy()
    stat["end_m"] = end_m.astype(np.float32)
    stat["term"] = np.where(term > 0, term, np.nan).astype(np.float32)
    stat["log_amt"] = np.log1p(b["AMT_CREDIT_SUM"].clip(lower=0)).to_numpy(np.float32)
    stat["ann_ratio"] = (b["AMT_ANNUITY"] / b["AMT_CREDIT_SUM"].replace(0, np.nan)).to_numpy(np.float32)
    ct = b["CREDIT_TYPE"].astype("category")
    stat["prod"] = (10 + ct.cat.codes).to_numpy(np.float32)
    uniq = np.sort(stat.index.to_numpy())
    ok_ids = uniq[np.random.default_rng(seed).random(len(uniq)) < train_share]
    del b
    bb = pd.read_csv(raw / "bureau_balance.csv",
                     dtype={"SK_ID_BUREAU": np.int32, "MONTHS_BALANCE": np.int16,
                            "STATUS": "category"})
    pos = stat.index.get_indexer(bb["SK_ID_BUREAU"].to_numpy())
    keep = pos >= 0
    loan = bb["SK_ID_BUREAU"].to_numpy()[keep]
    month = bb["MONTHS_BALANCE"].to_numpy()[keep]
    cat = bb["STATUS"].cat
    codes = np.array([BUREAU_STATUS.get(str(c), -1) for c in cat.categories], np.int8)
    state = codes[cat.codes.to_numpy()[keep]]
    del bb
    pos = pos[keep]
    df = pd.DataFrame({"cur": stat["cur"].to_numpy()[pos], "loan": loan, "month": month,
                       "state": state})
    term = stat["term"].to_numpy()[pos]
    df["rem"] = np.clip((stat["end_m"].to_numpy()[pos] - month) / term, -1, 1.5).astype(np.float32)
    df["term"] = term
    for c in ("log_amt", "ann_ratio", "prod"):
        df[c] = stat[c].to_numpy()[pos]
    df["train_ok"] = np.isin(loan, ok_ids)
    return df


# ----------------------------------------------------------------------------- panels
def _col(df, c, order, dtype=np.float32):
    if c in df.columns:
        return df[c].to_numpy()[order].astype(dtype, copy=False)
    return np.full(len(order), np.nan, dtype)


def build_panel(df, src, origin_min_month=ORIGIN_MIN_MONTH, closed_keep=CLOSED_KEEP):
    """Long frame (cur, loan, month, state, [rem, term, util, log_amt, ann_ratio, prod, yld,
    train_ok]) -> dict of transition rows, origin (running-loan) rows and back-test targets."""
    order = np.lexsort((df["month"].to_numpy(), df["loan"].to_numpy()))
    loan = df["loan"].to_numpy()[order]
    month = df["month"].to_numpy()[order].astype(np.int32)
    state = df["state"].to_numpy()[order].astype(np.int8)
    new = np.r_[True, loan[1:] != loan[:-1]]
    dup = np.r_[False, (~new[1:]) & (month[1:] == month[:-1])]
    # compaction: drop duplicate months, unknown months (except a loan's first row) and closed
    # months beyond the first `closed_keep` of a closed run (they carry no transition).
    idx = np.arange(len(loan))
    cl = state == CLOSED
    run_start = np.r_[True, ~(cl[1:] & cl[:-1] & (~new[1:]) & (np.diff(month) == 1))]
    rs = np.maximum.accumulate(np.where(run_start, idx, 0))
    keep = ~dup & ~((state < 0) & ~new) & ~(cl & (idx - rs >= closed_keep))
    del idx, cl, run_start, rs, dup
    order, loan, month, state = order[keep], loan[keep], month[keep], state[keep]
    del keep
    n = len(loan)
    idx = np.arange(n)
    new = np.r_[True, loan[1:] != loan[:-1]] if n else np.zeros(0, bool)
    gstart = np.maximum.accumulate(np.where(new, idx, 0)) if n else idx
    gnum = np.cumsum(new) - 1
    dm = np.diff(month)
    same1 = np.r_[(~new[1:]) & (dm == 1), False] if n else np.zeros(0, bool)
    nxt = np.full(n, -1, np.int8)
    if n > 1:
        nxt[:-1] = np.where(same1[:-1], state[1:], -1)
    prev = np.r_[np.int8(-1), np.where(same1[:-1], state[:-1], -1).astype(np.int8)] if n else nxt
    dl = (state >= 1) & (state <= 3)
    acc = np.maximum.accumulate(np.where(dl, idx, -1)) if n else idx
    msld = np.where(acc >= gstart, month - month[np.maximum(acc, 0)], np.nan).astype(np.float32)
    cure = (state == 0) & (prev >= 1) & (prev <= 3)
    cs = np.cumsum(cure)
    cures = (cs - cs[gstart] + cure[gstart]).astype(np.float32)
    worst = (np.maximum.accumulate(np.where(dl, state, 0) + gnum * 8) - gnum * 8).astype(np.float32) \
        if n else np.zeros(0, np.float32)
    mob = (month - month[gstart]).astype(np.float32)
    util = _col(df, "util", order)
    j = np.maximum(idx - 3, 0)
    ok3 = (idx >= 3) & (gnum[j] == gnum) & (month - month[j] == 3)
    util_chg3 = np.where(ok3, util - util[j], np.nan).astype(np.float32)
    # back-test target: 30+ at some month in (m, m+6], all six months observed and known
    k = np.minimum(idx + 6, max(n - 1, 0))
    ok6 = (idx + 6 < n) & (gnum[k] == gnum) & (month[k] - month == 6)
    unk = np.cumsum(state < 0)
    c30 = np.cumsum((state == 2) | (state == 3))
    ok6 &= (unk[k] - unk == 0) & (state >= 0) & (state <= 3)
    bt6 = np.where(ok6, (c30[k] - c30 > 0).astype(np.int8), -1).astype(np.int8)
    del unk, c30, k, ok6, j, ok3, cs, cure, acc, prev, dm
    trans = np.flatnonzero((state >= 0) & (state <= 3) & (nxt >= 0))
    known = np.flatnonzero(state >= 0)
    if len(known):
        lk = loan[known]
        last = known[np.r_[lk[1:] != lk[:-1], True]]
    else:
        last = known
    origin = last[(state[last] <= 3) & (month[last] >= origin_min_month)]
    cur = df["cur"].to_numpy()[order].astype(np.int32)
    dyn = {"mob": mob, "msld": msld, "cures": cures, "worst": worst, "util": util,
           "util_chg3": util_chg3}
    static = {c: _col(df, c, order) for c in ("rem", "term", "log_amt", "ann_ratio", "prod", "yld")}

    def X(rows):
        out = np.empty((len(rows), len(FEATS)), np.float32)
        out[:, FI["bucket"]] = state[rows]
        out[:, FI["src"]] = src
        for nm, arr in {**dyn, **static}.items():
            out[:, FI[nm]] = arr[rows]
        return out

    train_ok = df["train_ok"].to_numpy()[order].astype(bool) if "train_ok" in df.columns \
        else np.ones(n, bool)
    return {"src": src, "present": np.unique(cur),
            "cur_t": cur[trans], "month_t": month[trans].astype(np.int16),
            "state_t": state[trans], "next_t": nxt[trans], "bt6_t": bt6[trans],
            "train_ok_t": train_ok[trans], "X_t": X(trans),
            "cur_o": cur[origin], "state_o": state[origin], "X_o": X(origin)}


def load_panels(raw=RAW, ids=None, log=print):
    raw = Path(raw)
    prev = _prev_static(raw)
    panels = {}
    for name, fn in (("pos", load_pos), ("cc", load_cc), ("bu", load_bureau)):
        t = time.perf_counter()
        df = fn(raw, ids) if name == "bu" else fn(raw, ids, prev)
        panels[name] = build_panel(df, SRC[name])
        del df
        p = panels[name]
        log(f"panel {name}: {len(p['cur_t'])} transitions, {len(p['cur_o'])} running loans, "
            f"{len(p['present'])} applicants, {time.perf_counter() - t:.0f}s")
    return panels


# ----------------------------------------------------------------------------- model
class TransitionModel:
    def __init__(self, booster, best_iter, n_jobs=4, chunk=1_000_000):
        self.booster, self.best_iter, self.n_jobs, self.chunk = booster, best_iter, n_jobs, chunk

    def predict(self, X):
        out = np.empty((len(X), N_STATES), np.float32)
        for i in range(0, len(X), self.chunk):
            out[i:i + self.chunk] = self.booster.predict(
                X[i:i + self.chunk], num_iteration=self.best_iter, num_threads=self.n_jobs)
        return out


def fit_transition_model(X, y, w, es, seed=0, n_jobs=4, rounds=ROUNDS, params=None):
    p = {**PARAMS, **(params or {}), "seed": seed, "num_threads": n_jobs}
    dtr = lgb.Dataset(X[~es], y[~es], weight=w[~es], feature_name=FEATS,
                      categorical_feature=CAT_FEATS, free_raw_data=True)
    info = {"n_rows": int((~es).sum()), "n_holdout": int(es.sum())}
    if es.any():
        dva = lgb.Dataset(X[es], y[es], weight=w[es], reference=dtr)
        b = lgb.train(p, dtr, rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(EARLY, verbose=False)])
        best = b.best_iteration or rounds
        info["holdout_mlogloss"] = float(b.best_score["valid_0"]["multi_logloss"])
    else:
        b = lgb.train(p, dtr, rounds)
        best = rounds
    info["best_iter"] = int(best)
    return TransitionModel(b, best, n_jobs), info


# ----------------------------------------------------------------------------- projection
def step_features(X0, s, t):
    """Features of a loan projected t-1 months past its origin row, in source state s."""
    X = X0.copy()
    X[:, FI["bucket"]] = s
    X[:, FI["mob"]] += t - 1
    term = X0[:, FI["term"]]
    rem = X0[:, FI["rem"]]
    with np.errstate(invalid="ignore", divide="ignore"):
        floor = np.where(X0[:, FI["src"]] == SRC["bu"], -1.0, 0.0)  # bureau rem may run past the end
        X[:, FI["rem"]] = np.where(term > 0, np.maximum(rem - (t - 1) / term, floor), rem)
    X[:, FI["msld"]] = 0.0 if s > 0 else X0[:, FI["msld"]] + (t - 1)
    if t > 1:
        X[:, FI["util_chg3"]] = np.where(np.isnan(X0[:, FI["util"]]), np.nan, 0.0)
    X[:, FI["worst"]] = np.maximum(X0[:, FI["worst"]], s)
    return X


def project(predict, X0, s0, horizon=12, record=HORIZONS, delq_at=6, chunk=100_000):
    """First-order Markov projection. Returns dict hit{h} (P(state 2/3 at some month 1..h)) and
    delq{delq_at} (P(state 1-3 at month delq_at))."""
    n = len(X0)
    out = {f"hit{h}": np.zeros(n, np.float32) for h in record}
    out[f"delq{delq_at}"] = np.zeros(n, np.float32)
    for a in range(0, n, chunk):
        Xc, sc = X0[a:a + chunk], np.asarray(s0[a:a + chunk], int)
        m = len(Xc)
        v = np.zeros((m, N_STATES))
        v[np.arange(m), sc] = 1.0
        u = v.copy()
        hit = np.zeros(m)
        for t in range(1, horizon + 1):
            P = predict(np.concatenate([step_features(Xc, s, t) for s in range(4)]))
            P = P.reshape(4, m, N_STATES).astype(np.float64)
            P /= P.sum(axis=2, keepdims=True)
            vn = np.einsum("ns,snj->nj", v[:, :4], P)
            vn[:, CLOSED] += v[:, CLOSED]
            un = np.einsum("ns,snj->nj", u[:, :4], P)
            un[:, CLOSED] += u[:, CLOSED]
            hit += un[:, 2] + un[:, 3]
            un[:, 2:4] = 0.0
            v, u = vn, un
            if t in record:
                out[f"hit{t}"][a:a + m] = hit
            if t == delq_at:
                out[f"delq{delq_at}"][a:a + m] = v[:, 1:4].sum(1)
    return out


def roll_prob(P, state):
    """P(next bucket worse than current, closed excluded)."""
    cp = np.cumsum(P[:, :4], axis=1)
    return cp[:, 3] - cp[np.arange(len(P)), state]


# ----------------------------------------------------------------------------- per fold
def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def fold_features(panels, train_ids, valid_ids, test_ids, seed=42, n_jobs=4, fit=None,
                  bt_max=30000, rounds=ROUNDS, log=print):
    """Return (DataFrame NAMES indexed by sorted SK_ID_CURR of train/valid/test, diag)."""
    fit = fit or (lambda X, y, w, es, s: fit_transition_model(X, y, w, es, s, n_jobs, rounds))
    train_ids, valid_ids, test_ids = (np.asarray(a) for a in (train_ids, valid_ids, test_ids))
    assert not np.intersect1d(train_ids, valid_ids).size
    assert not np.intersect1d(train_ids, test_ids).size
    ids_all = np.unique(np.concatenate([train_ids, valid_ids, test_ids]))
    code_all = np.full(len(ids_all), -1, np.int8)
    uniq_tr = np.unique(train_ids)
    # 2 inner groups over the sorted unique outer-train ids (= src.crossfit.inner_groups(.., 2))
    grp = inner_groups(uniq_tr, seed=seed, n_inner=2).astype(np.int8)
    es_flag = np.zeros(len(ids_all), bool)
    code_all[np.searchsorted(ids_all, uniq_tr)] = grp
    es_flag[np.searchsorted(ids_all, uniq_tr)] = \
        np.random.default_rng(seed + 1).random(len(uniq_tr)) < ES_SHARE
    code_all[np.searchsorted(ids_all, valid_ids)] = 2
    code_all[np.searchsorted(ids_all, test_ids)] = 3

    def lookup(cur):
        p = np.minimum(np.searchsorted(ids_all, cur), len(ids_all) - 1)
        found = ids_all[p] == cur
        return np.where(found, code_all[p], -1).astype(np.int8), p, found

    diag = {"seed": seed, "n_train_ids": int(len(uniq_tr))}
    # ---- training rows (outer-train applicants only)
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 2)
    Xs, ys, ws, gs, es_rows = [], [], [], [], []
    for name, p in panels.items():
        code, pos, _ = lookup(p["cur_t"])
        m = p["train_ok_t"] & (code >= 0) & (code <= 1)
        event = (p["state_t"] != 0) | (p["next_t"] != 0)
        m &= event | (rng.random(len(m)) < NONEVENT_RATE)
        Xs.append(p["X_t"][m]); ys.append(p["next_t"][m].astype(np.int32))
        ws.append(np.where(event[m], 1.0, 1.0 / NONEVENT_RATE).astype(np.float32))
        gs.append(code[m]); es_rows.append(es_flag[pos[m]])
        diag[f"train_rows_{name}"] = int(m.sum())
    X, y, w, g, es = (np.concatenate(a) for a in (Xs, ys, ws, gs, es_rows))
    del Xs, ys, ws, gs, es_rows
    fit_ids = {}  # applicant ids each model saw (for leakage tests)
    models, infos = {}, {}
    for key, sel in (("full", np.ones(len(y), bool)), ("inner_for0", g == 1), ("inner_for1", g == 0)):
        t = time.perf_counter()
        models[key], infos[key] = fit(X[sel], y[sel], w[sel], es[sel], seed + len(models))
        infos[key]["seconds"] = round(time.perf_counter() - t, 1)
        log(f"  model {key}: {infos[key]}")
    del X, y, w, g, es
    diag["models"] = infos
    diag["fit_seconds"] = round(time.perf_counter() - t0, 1)
    use = {0: models["inner_for0"], 1: models["inner_for1"], 2: models["full"], 3: models["full"]}

    # ---- score transitions (lift) and running loans (projection)
    t0 = time.perf_counter()
    na = len(ids_all)
    acc = {f"{q}_{h}_{w_}": np.zeros(na) for q in ("O", "E", "V", "N") for h in ("hc", "bu")
           for w_ in ("all", "12")}
    present = {h: np.zeros(na, bool) for h in ("hc", "bu")}
    proj = {k: [] for k in ("pos", "hit3", "hit6", "hit12", "delq6", "hc")}
    calib = {"obs": 0.0, "pred": 0.0, "n": 0}
    bt = {"y": [], "p": [], "src": [], "s0": []}
    tm = {}
    for name, p in panels.items():
        t1 = time.perf_counter()
        h = "bu" if name == "bu" else "hc"
        _, ppos, found = lookup(p["present"])
        present[h][ppos[found]] = True
        code, pos, _ = lookup(p["cur_t"])
        pr = np.full(len(code), np.nan, np.float32)
        for c in (0, 1, 2, 3):
            sel = np.flatnonzero(code == c)
            for a in range(0, len(sel), 2_000_000):
                s_ = sel[a:a + 2_000_000]
                pr[s_] = roll_prob(use[c].predict(p["X_t"][s_]), p["state_t"][s_])
        obs = ((p["next_t"] > p["state_t"]) & (p["next_t"] <= 3)).astype(np.float64)
        ok = code >= 0
        rec = p["month_t"] >= -12
        for w_, m in (("all", ok), ("12", ok & rec)):
            acc[f"O_{h}_{w_}"] += np.bincount(pos[m], obs[m], na)
            acc[f"E_{h}_{w_}"] += np.bincount(pos[m], pr[m], na)
            acc[f"V_{h}_{w_}"] += np.bincount(pos[m], pr[m] * (1 - pr[m]), na)
            acc[f"N_{h}_{w_}"] += np.bincount(pos[m], minlength=na)
        vm = code == 2
        calib["obs"] += float(obs[vm].sum()); calib["pred"] += float(pr[vm].sum())
        calib["n"] += int(vm.sum())
        t2 = time.perf_counter()
        # running loans
        code_o, pos_o, _ = lookup(p["cur_o"])
        for c in (0, 1, 2, 3):
            sel = np.flatnonzero(code_o == c)
            if not len(sel):
                continue
            r = project(use[c].predict, p["X_o"][sel], p["state_o"][sel])
            proj["pos"].append(pos_o[sel])
            for k in ("hit3", "hit6", "hit12", "delq6"):
                proj[k].append(r[k])
            proj["hc"].append(np.full(len(sel), h == "hc"))
        t3 = time.perf_counter()
        # label-free back-test on outer-valid applicants (full model never saw them)
        cand = np.flatnonzero((code == 2) & (p["bt6_t"] >= 0))
        if len(cand) > bt_max:
            cand = np.sort(np.random.default_rng(seed + 3).choice(cand, bt_max, replace=False))
        if len(cand):
            r = project(models["full"].predict, p["X_t"][cand], p["state_t"][cand], horizon=6,
                        record=(6,))
            bt["y"].append(p["bt6_t"][cand]); bt["p"].append(r["hit6"])
            bt["src"].append(np.full(len(cand), p["src"], np.int8))
            bt["s0"].append(p["state_t"][cand])
        t4 = time.perf_counter()
        tm[name] = {"n_trans": int(len(code)), "n_running": int(len(code_o)),
                    "n_backtest": int(len(cand)), "lift_s": round(t2 - t1, 1),
                    "project_s": round(t3 - t2, 1), "backtest_s": round(t4 - t3, 1)}
        log(f"  score {name}: {tm[name]}")
    diag["score_timing"] = tm
    diag["score_seconds"] = round(time.perf_counter() - t0, 1)
    diag["valid_one_step_roll"] = {"obs_rate": calib["obs"] / max(calib["n"], 1),
                                   "pred_rate": calib["pred"] / max(calib["n"], 1),
                                   "n": calib["n"]}
    if bt["y"]:
        by, bp, bs, b0 = (np.concatenate(bt[k]) for k in ("y", "p", "src", "s0"))
        d = {}
        # 'from_current': origin bucket 0 (not yet delinquent) - the informative back-test, since
        # loans already 30+ at the origin are trivially predictable
        for nm, m in (("all", np.ones(len(by), bool)), ("from_current", b0 == 0),
                      ("pos", bs == 0), ("cc", bs == 1), ("bu", bs == 2),
                      ("pos_from_current", (bs == 0) & (b0 == 0)),
                      ("cc_from_current", (bs == 1) & (b0 == 0)),
                      ("bu_from_current", (bs == 2) & (b0 == 0))):
            if m.sum():
                yy, pp = by[m].astype(float), bp[m].astype(float)
                dec = np.quantile(pp, np.linspace(0, 1, 11))
                bins = np.clip(np.searchsorted(dec[1:-1], pp, side="right"), 0, 9)
                ece = sum(abs(yy[bins == b].mean() - pp[bins == b].mean()) * (bins == b).mean()
                          for b in range(10) if (bins == b).any())
                d[nm] = {"n": int(m.sum()), "auroc": _auc(yy, pp), "mean_pred": float(pp.mean()),
                         "obs_rate": float(yy.mean()), "brier": float(((yy - pp) ** 2).mean()),
                         "ece_decile": float(ece)}
        diag["backtest_6m"] = d

    # ---- aggregate per applicant
    F = pd.DataFrame(index=pd.Index(ids_all, name=KEY))
    any_present = present["hc"] | present["bu"]
    if proj["pos"]:
        pp = np.concatenate(proj["pos"])
        hc = np.concatenate(proj["hc"])
        r = {k: np.concatenate(proj[k]).astype(np.float64) for k in ("hit3", "hit6", "hit12", "delq6")}
    else:
        pp, hc = np.zeros(0, int), np.zeros(0, bool)
        r = {k: np.zeros(0) for k in ("hit3", "hit6", "hit12", "delq6")}
    nrun = np.bincount(pp, minlength=na).astype(float)
    lg = {k: np.log1p(-np.clip(v, 0, 1 - 1e-7)) for k, v in r.items()}

    def nan_absent(v, mask):
        return np.where(mask, v, np.nan)

    F["hz_n_running"] = nan_absent(nrun, any_present)
    for hh in HORIZONS:
        F[f"hz_p30_{hh}m"] = nan_absent(1 - np.exp(np.bincount(pp, lg[f"hit{hh}"], na)), any_present)
    F["hz_p30_12m_hc"] = nan_absent(1 - np.exp(np.bincount(pp[hc], lg["hit12"][hc], na)),
                                    present["hc"])
    F["hz_p30_12m_bu"] = nan_absent(1 - np.exp(np.bincount(pp[~hc], lg["hit12"][~hc], na)),
                                    present["bu"])
    F["hz_exp_delq_6m"] = nan_absent(np.bincount(pp, r["delq6"], na), any_present)
    mx = np.zeros(na)
    np.maximum.at(mx, pp, r["hit6"])
    F["hz_max_haz_6m"] = nan_absent(mx, any_present)
    with np.errstate(invalid="ignore", divide="ignore"):
        F["hz_mean_haz_6m"] = np.where(nrun > 0, np.bincount(pp, r["hit6"], na) / nrun, np.nan)
        for h in ("hc", "bu"):
            for w_, sfx in (("all", ""), ("12", "_12m")):
                O, E, V, N = (acc[f"{q}_{h}_{w_}"] for q in ("O", "E", "V", "N"))
                F[f"hz_lift_{h}{sfx}"] = np.where(N > 0, (O - E) / np.sqrt(V + 0.01), np.nan)
            O, E, N = acc[f"O_{h}_all"], acc[f"E_{h}_all"], acc[f"N_{h}_all"]
            F[f"hz_xs_{h}"] = np.where(N > 0, (O - E) / np.maximum(N, 1), np.nan)
    F = F[NAMES].astype(np.float32)
    diag["n_running_loans"] = int(len(pp))
    return F, diag
