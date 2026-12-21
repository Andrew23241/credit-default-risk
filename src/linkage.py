"""Shift-invariant repeat-applicant linkage (LINK).

One person applying twice keeps the durations DAYS_BIRTH - DAYS_ID_PUBLISH and
DAYS_BIRTH - DAYS_REGISTRATION; rows sharing (CODE_GENDER, both durations) are linked.
lag = DAYS_BIRTH_earlier - DAYS_BIRTH_later (> 0 days). No calendar dates are formed.

Two feature blocks for the LATER row i of a pair (time-directed: an earlier partner j only):
  link  (label-free): number of earlier partners, smallest lag, previous_application
        verification flag, within-person deltas (EXT_SOURCE_2/3, log income/credit/annuity)
        and same-day duplicate count.
  linky (labels):     mean TARGET of earlier partners / same-day duplicates whose label is in
        the supplied label pool (outer-train rows of the fold only).  The partner's TARGET can
        postdate i's application (lag 30-365 days), so this block is a Kaggle-setting
        result, not a deployable feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW = "data/raw/"
COLS = ["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION",
        "AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL", "EXT_SOURCE_2", "EXT_SOURCE_3"]
MAX_LAG = 365


def link_pairs(raw=RAW, max_lag=MAX_LAG):
    tr = pd.read_csv(raw + "application_train.csv", usecols=COLS)
    te = pd.read_csv(raw + "application_test.csv", usecols=COLS)
    a = pd.concat([tr, te], ignore_index=True)
    a["k1"] = a.DAYS_BIRTH - a.DAYS_ID_PUBLISH
    a["k2"] = (a.DAYS_BIRTH - a.DAYS_REGISTRATION).round()
    key = ["CODE_GENDER", "k1", "k2"]
    a["gid"] = a.groupby(key, sort=False).ngroup()
    d = a[a.groupby("gid")["SK_ID_CURR"].transform("size") > 1]
    m = d.merge(d, on="gid", suffixes=("_i", "_j"))
    m = m[m.SK_ID_CURR_i != m.SK_ID_CURR_j].copy()
    m["lag"] = m.DAYS_BIRTH_j - m.DAYS_BIRTH_i
    m = m[(m.lag >= 0) & (m.lag <= max_lag)]
    prev = pd.read_csv(raw + "previous_application.csv", usecols=["SK_ID_CURR", "AMT_CREDIT", "DAYS_DECISION"])
    v = m[["SK_ID_CURR_i", "SK_ID_CURR_j", "AMT_CREDIT_j", "lag"]].merge(
        prev, left_on="SK_ID_CURR_i", right_on="SK_ID_CURR")
    v = v[np.isclose(v.AMT_CREDIT, v.AMT_CREDIT_j) & ((v.DAYS_DECISION + v.lag).abs() <= 3)]
    ver = set(zip(v.SK_ID_CURR_i, v.SK_ID_CURR_j))
    m["verified"] = [(i, j) in ver for i, j in zip(m.SK_ID_CURR_i, m.SK_ID_CURR_j)]
    return m.reset_index(drop=True)


def _lr(x, y):
    return np.log(np.maximum(x, 1.0)) - np.log(np.maximum(y, 1.0))


def label_free_features(pairs):
    e = pairs[pairs.lag > 0].sort_values(["SK_ID_CURR_i", "lag"])
    near = e.drop_duplicates("SK_ID_CURR_i").set_index("SK_ID_CURR_i")
    f = pd.DataFrame(index=near.index)
    f["lk_n_earlier"] = e.groupby("SK_ID_CURR_i").size()
    f["lk_min_lag"] = near.lag
    f["lk_verified_any"] = e.groupby("SK_ID_CURR_i")["verified"].max().astype(float)
    f["lk_d_ext2"] = near.EXT_SOURCE_2_i - near.EXT_SOURCE_2_j
    f["lk_d_ext3"] = near.EXT_SOURCE_3_i - near.EXT_SOURCE_3_j
    f["lk_j_ext3"] = near.EXT_SOURCE_3_j
    f["lk_d_income"] = _lr(near.AMT_INCOME_TOTAL_i, near.AMT_INCOME_TOTAL_j)
    f["lk_d_credit"] = _lr(near.AMT_CREDIT_i, near.AMT_CREDIT_j)
    f["lk_d_annuity"] = _lr(near.AMT_ANNUITY_i, near.AMT_ANNUITY_j)
    dup = pairs[pairs.lag == 0].groupby("SK_ID_CURR_i").size()
    f = f.reindex(f.index.union(dup.index))
    f["lk_dup_n"] = dup
    f["lk_n_earlier"] = f["lk_n_earlier"].fillna(0)
    f["lk_dup_n"] = f["lk_dup_n"].fillna(0)
    return f


def label_features(pairs, y_pool):
    """y_pool: Series TARGET indexed by SK_ID_CURR (labels allowed for this fold)."""
    p = pairs.assign(yj=pairs.SK_ID_CURR_j.map(y_pool)).dropna(subset=["yj"])
    f = pd.DataFrame({
        "ly_partner_y": p[p.lag > 0].groupby("SK_ID_CURR_i")["yj"].mean(),
        "ly_partner_y_n": p[p.lag > 0].groupby("SK_ID_CURR_i").size(),
        "ly_partner_y_verified": p[(p.lag > 0) & p.verified].groupby("SK_ID_CURR_i")["yj"].mean(),
        "ly_dup_y": p[p.lag == 0].groupby("SK_ID_CURR_i")["yj"].mean()})
    return f
