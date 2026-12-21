"""Loan-level target propagation: score each previous / bureau loan with the applicant's label.

For a fixed outer fold:
  * loan rows of outer-train applicants get INNER cross-fitted scores (5 inner folds grouped
    by applicant), so the downstream applicant model never sees a score fitted on its own label;
  * loan rows of outer-validation and Kaggle-test applicants are scored by a model trained on
    all outer-train applicants' loans.
Per applicant the loan scores (logits) are aggregated: mean, max, min, std, most recent,
count. Labels used: only outer-train TARGET values of that fold.

Loan tables (label-free features, one row per loan):
  prev:   previous_application row + that loan's instalment / POS / credit-card behaviour
  bureau: bureau row + that loan's bureau_balance status history
"""
from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

RAW = Path("data/raw")
CACHE = Path("results/push/loan_tables")
KEY = "SK_ID_CURR"
PARAMS = dict(objective="binary", learning_rate=0.08, num_leaves=63, min_child_samples=200,
              colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
              verbose=-1, n_jobs=-1)
ROUNDS = 400


def _codes(df, cols):
    for c in cols:
        df[c] = df[c].astype("category").cat.codes.astype(np.int32)
    return df


def build_prev_table():
    p = pd.read_csv(RAW / "previous_application.csv")
    for c in ("DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
              "DAYS_LAST_DUE", "DAYS_TERMINATION"):
        p.loc[p[c] == 365243, c] = np.nan
    p["simple_rate"] = p["AMT_ANNUITY"] * p["CNT_PAYMENT"] / p["AMT_CREDIT"].replace(0, np.nan) - 1
    p["app_credit_ratio"] = p["AMT_APPLICATION"] / p["AMT_CREDIT"].replace(0, np.nan)
    cats = [c for c in p.columns if p[c].dtype == object]
    p = _codes(p, cats)
    i = pd.read_csv(RAW / "installments_payments.csv")
    i["dpd"] = (i["DAYS_ENTRY_PAYMENT"] - i["DAYS_INSTALMENT"]).clip(lower=0)
    i["late"] = (i["dpd"] > 0).astype(np.float32)
    i["under"] = ((i["AMT_INSTALMENT"] - i["AMT_PAYMENT"]) > 1).astype(np.float32)
    ia = i.groupby("SK_ID_PREV").agg(i_n=("NUM_INSTALMENT_NUMBER", "max"), i_late=("late", "mean"),
                                     i_under=("under", "mean"), i_dpd_max=("dpd", "max"),
                                     i_dpd_mean=("dpd", "mean"), i_paid=("AMT_PAYMENT", "sum"),
                                     i_due=("AMT_INSTALMENT", "sum"),
                                     i_last=("DAYS_INSTALMENT", "max"))
    ia["i_paid_due"] = ia["i_paid"] / ia["i_due"].replace(0, np.nan)
    s = pd.read_csv(RAW / "POS_CASH_balance.csv")
    sa = s.groupby("SK_ID_PREV").agg(s_dpd_max=("SK_DPD", "max"), s_dpd_def_max=("SK_DPD_DEF", "max"),
                                     s_months=("MONTHS_BALANCE", "size"),
                                     s_last_month=("MONTHS_BALANCE", "max"),
                                     s_future_min=("CNT_INSTALMENT_FUTURE", "min"))
    c = pd.read_csv(RAW / "credit_card_balance.csv")
    c["util"] = c["AMT_BALANCE"] / c["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    ca = c.groupby("SK_ID_PREV").agg(c_util_mean=("util", "mean"), c_util_max=("util", "max"),
                                     c_dpd_max=("SK_DPD", "max"), c_months=("MONTHS_BALANCE", "size"),
                                     c_draw_mean=("AMT_DRAWINGS_CURRENT", "mean"))
    p = p.merge(ia, left_on="SK_ID_PREV", right_index=True, how="left") \
         .merge(sa, left_on="SK_ID_PREV", right_index=True, how="left") \
         .merge(ca, left_on="SK_ID_PREV", right_index=True, how="left")
    p["order_time"] = p["DAYS_DECISION"]
    return p.drop(columns=["SK_ID_PREV"])


def build_bureau_table():
    b = pd.read_csv(RAW / "bureau.csv")
    bb = pd.read_csv(RAW / "bureau_balance.csv")
    st = bb["STATUS"].astype(str)
    bb["dpd"] = st.isin(list("12345")).astype(np.float32)
    bb["worst"] = pd.to_numeric(st.where(st.isin(list("012345"))), errors="coerce")
    bb["recent"] = bb["MONTHS_BALANCE"] >= -12
    ba = bb.groupby("SK_ID_BUREAU").agg(bb_n=("MONTHS_BALANCE", "size"), bb_dpd=("dpd", "mean"),
                                        bb_worst=("worst", "max"), bb_first=("MONTHS_BALANCE", "min"))
    br = bb[bb["recent"]].groupby("SK_ID_BUREAU").agg(bb_dpd_12m=("dpd", "mean"),
                                                      bb_worst_12m=("worst", "max"))
    b = b.merge(ba.join(br, how="left"), left_on="SK_ID_BUREAU", right_index=True, how="left")
    b["debt_ratio"] = b["AMT_CREDIT_SUM_DEBT"] / b["AMT_CREDIT_SUM"].replace(0, np.nan)
    cats = [c for c in b.columns if b[c].dtype == object]
    b = _codes(b, cats)
    b["order_time"] = b["DAYS_CREDIT"]
    return b.drop(columns=["SK_ID_BUREAU"])


def load_tables():
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, fn in (("prev", build_prev_table), ("bureau", build_bureau_table)):
        path = CACHE / f"{name}.parquet"
        if not path.exists():
            t = time.perf_counter()
            fn().to_parquet(path)
            print(f"built {name} loan table in {time.perf_counter() - t:.0f}s", flush=True)
        out[name] = pd.read_parquet(path)
    return out


def _fit(X, y, seed):
    d = lgb.Dataset(X, y, free_raw_data=True)
    return lgb.train({**PARAMS, "seed": seed}, d, num_boost_round=ROUNDS)


def _aggregate(ids, order_time, logit, prefix, applicant_ids):
    df = pd.DataFrame({KEY: ids, "t": order_time, "s": logit})
    g = df.groupby(KEY, sort=False)["s"]
    agg = pd.DataFrame({f"{prefix}_mean": g.mean(), f"{prefix}_max": g.max(),
                        f"{prefix}_min": g.min(), f"{prefix}_std": g.std(),
                        f"{prefix}_count": g.size()})
    last = df.sort_values([KEY, "t"]).groupby(KEY, sort=False)["s"].last()
    agg[f"{prefix}_last"] = last
    return agg.reindex(applicant_ids).to_numpy(dtype=np.float32), list(agg.columns)


def fold_features(table, name, y_by_id, train_ids, valid_ids, test_ids, seed=42, n_inner=5):
    """Return (F_train, F_valid, F_test, names) aligned to the given applicant id arrays."""
    feats = [c for c in table.columns if c not in (KEY, "order_time")]
    tr_mask = table[KEY].isin(train_ids).to_numpy()
    tr = table[tr_mask]
    y_tr = tr[KEY].map(y_by_id).to_numpy()
    logit_tr = np.zeros(len(tr), dtype=np.float32)
    rng = np.random.default_rng(seed)
    uniq = np.unique(tr[KEY].to_numpy())
    group = pd.Series(rng.integers(0, n_inner, len(uniq)), index=uniq)
    g = tr[KEY].map(group).to_numpy()
    for k in range(n_inner):
        m = _fit(tr.loc[g != k, feats], y_tr[g != k], seed + k)
        logit_tr[g == k] = m.predict(tr.loc[g == k, feats], raw_score=True)
    full = _fit(tr[feats], y_tr, seed + 99)
    out = []
    F_tr, names = _aggregate(tr[KEY].to_numpy(), tr["order_time"].to_numpy(), logit_tr,
                             f"ll_{name}", train_ids)
    out.append(F_tr)
    for ids in (valid_ids, test_ids):
        sub = table[table[KEY].isin(ids).to_numpy()]
        logit = full.predict(sub[feats], raw_score=True) if len(sub) else np.array([])
        F, _ = _aggregate(sub[KEY].to_numpy(), sub["order_time"].to_numpy(), logit,
                          f"ll_{name}", ids)
        out.append(F)
    return out[0], out[1], out[2], names
