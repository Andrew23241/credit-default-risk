"""Loan-level target propagation v3 (block 'll3'): per-BUREAU-CONTRACT sequence-shape table.

ll (src/loan_level.py) scores every bureau row with the raw bureau columns plus four
bureau_balance summaries (months, DPD share, worst status, first month; DPD share / worst in the
last 12 months). ll2 (src/loan_level2.py) added sequence-shape contract tables on the HOME CREDIT
side only (card, instalment / POS). ll3 is the bureau analogue of ll2, one row per SK_ID_BUREAU:

  terms      bureau row: status / currency / type codes, amounts, overdue, prolongations, and
             relative durations (planned and actual length, early-closure days, update lag,
             remaining term), debt / limit / overdue / annuity ratios;
  sequence   bureau_balance monthly statuses: months, gaps, shares of DPD / closed / unknown,
             last status, last known status, worst status overall / last 6 / last 12 / first 6,
             longest and trailing DPD streaks, trailing unknown streak, DPD onsets, months since
             the latest DPD month, slope of the status bucket, months from first 'C' to the end;
  context    the contract within the applicant's bureau file: number of contracts, rank by
             opening, days since the previous / until the next opening, openings within 90 / 365
             days of this one, contracts still open when this one was opened, share of the
             applicant's total debt; and capacity ratios against the CURRENT application
             (credit sum / income, annuity / income, debt / current credit).

All DAYS_* / MONTHS_* are used only as offsets / durations relative to the current application
(no calendar dates). Cross-fit protocol, model parameters and per-applicant aggregation
(mean / max / min / std / count / most recent contract logit) are exactly
src.loan_level2.fold_features.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import loan_level2 as l2
from src.loan_level2 import KEY, Groups, _f32, _ratio

BUR = "SK_ID_BUREAU"
l2.PREFIX.setdefault("bur", "ll3_bur")  # register the table prefix for l2.fold_features
BUREAU_NUM = ["DAYS_CREDIT", "CREDIT_DAY_OVERDUE", "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT",
              "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM",
              "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_LIMIT", "AMT_CREDIT_SUM_OVERDUE",
              "DAYS_CREDIT_UPDATE", "AMT_ANNUITY"]
BUREAU_CAT = ["CREDIT_ACTIVE", "CREDIT_CURRENCY", "CREDIT_TYPE"]
APP_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]
# status bucket: '0'..'5' -> 0..5 ; 'C' (closed) and 'X' (unknown) -> NaN bucket, own flags
STATUS_BUCKET = {str(i): float(i) for i in range(6)}


# ----------------------------------------------------------------------------- reading

def read_bureau(raw, ids=None):
    cols = [KEY, BUR] + BUREAU_NUM + BUREAU_CAT
    dt = {c: "float32" for c in BUREAU_NUM}
    dt.update({KEY: "int64", BUR: "int64"})
    dt.update({c: "category" for c in BUREAU_CAT})
    b = pd.read_csv(Path(raw) / "bureau.csv", usecols=cols, dtype=dt)
    if ids is not None:
        b = b[np.isin(b[KEY].to_numpy(), np.asarray(ids, dtype=np.int64))]
    return b.reset_index(drop=True)


def read_bureau_balance(raw, bureau_ids=None, chunksize=2_000_000):
    keep = None if bureau_ids is None else np.unique(np.asarray(bureau_ids, dtype=np.int64))
    out = []
    for c in pd.read_csv(Path(raw) / "bureau_balance.csv", chunksize=chunksize,
                         dtype={BUR: "int64", "MONTHS_BALANCE": "float32", "STATUS": "category"}):
        if keep is not None:
            c = c[np.isin(c[BUR].to_numpy(), keep)]
        out.append(c)
    bb = pd.concat(out, ignore_index=True)
    bb["STATUS"] = bb["STATUS"].astype(str)
    return bb


def read_app(raw, ids=None):
    parts = []
    for f in ("application_train.csv", "application_test.csv"):
        a = pd.read_csv(Path(raw) / f, usecols=[KEY] + APP_COLS,
                        dtype={KEY: "int64", **{c: "float32" for c in APP_COLS}})
        parts.append(a)
    a = pd.concat(parts, ignore_index=True).drop_duplicates(KEY).set_index(KEY)
    if ids is not None:
        a = a[a.index.isin(np.asarray(ids, dtype=np.int64))]
    return a


# ----------------------------------------------------------------------------- sequence shapes

def balance_sequence_features(bb):
    """One row per SK_ID_BUREAU from bureau_balance (columns SK_ID_BUREAU, MONTHS_BALANCE, STATUS)."""
    if not len(bb):
        return pd.DataFrame(index=pd.Index([], name=BUR, dtype=np.int64))
    bb = bb.sort_values([BUR, "MONTHS_BALANCE"], kind="mergesort").reset_index(drop=True)
    uniq, codes = np.unique(bb[BUR].to_numpy(), return_inverse=True)
    G = Groups(codes)
    mb = bb["MONTHS_BALANCE"].to_numpy(np.float64)
    st = bb["STATUS"].to_numpy()
    bucket = pd.Series(st).map(STATUS_BUCKET).to_numpy(np.float64)  # NaN for C / X
    is_c = (st == "C")
    is_x = (st == "X")
    dpd = np.nan_to_num(bucket, nan=0.0) > 0
    known = ~is_x
    # status as an ordered code for "last": 0..5 buckets, 6 = C, 7 = X
    code = np.where(is_c, 6.0, np.where(is_x, 7.0, bucket))
    n = G.size.astype(np.float64)
    first_mb, last_mb = G.first(mb), G.last(mb)
    long_dpd, trail_dpd = G.streaks(dpd)
    _, trail_x = G.streaks(is_x)
    onset = dpd & ~np.r_[False, dpd[:-1]]
    onset[G.start] = dpd[G.start]
    last_dpd_mb = G.max(np.where(dpd, mb, np.nan))
    first_c_mb = G.min(np.where(is_c, mb, np.nan))
    out = {
        "b_months": n, "b_first_mb": first_mb, "b_last_mb": last_mb,
        "b_gaps": (last_mb - first_mb + 1) - n,
        "b_dpd_share": G.mean(dpd.astype(np.float64)),
        "b_c_share": G.mean(is_c.astype(np.float64)),
        "b_x_share": G.mean(is_x.astype(np.float64)),
        "b_status_last": G.last(code),
        "b_status_last_known": G.last_valid(np.where(known, code, np.nan)),
        "b_worst": G.max(bucket),
        "b_worst_last6": G.max(bucket, G.rrank < 6),
        "b_worst_last12": G.max(bucket, G.rrank < 12),
        "b_worst_first6": G.max(bucket, G.rank < 6),
        "b_dpd_last12": G.mean(dpd.astype(np.float64), (G.rrank < 12) & known),
        "b_dpd_streak": long_dpd, "b_dpd_trail": trail_dpd, "b_x_trail": trail_x,
        "b_dpd_onsets": G.sum(onset.astype(np.float64)),
        "b_since_dpd": last_mb - last_dpd_mb,
        "b_bucket_slope": G.slope(mb, bucket),
        "b_closed_months": last_mb - first_c_mb,
        "b_bucket_mean": G.mean(bucket),
    }
    return pd.DataFrame(_f32(out), index=pd.Index(uniq, name=BUR))


# ----------------------------------------------------------------------------- applicant context

def context_features(b):
    """Per-contract position inside the applicant's bureau file (relative offsets only)."""
    b = b[[KEY, BUR, "DAYS_CREDIT", "DAYS_ENDDATE_FACT", "DAYS_CREDIT_ENDDATE",
           "AMT_CREDIT_SUM_DEBT"]].copy()
    b = b.sort_values([KEY, "DAYS_CREDIT", BUR], kind="mergesort").reset_index(drop=True)
    _, codes = np.unique(b[KEY].to_numpy(), return_inverse=True)
    G = Groups(codes)
    d = b["DAYS_CREDIT"].to_numpy(np.float64)
    d0 = np.nan_to_num(d, nan=0.0)
    span = 10_000.0  # > range of DAYS_CREDIT, so keys never collide across applicants
    v = codes * span * 4 + (d0 + span)
    n = G.size[codes].astype(np.float64)
    prev_gap = np.r_[np.nan, d[1:] - d[:-1]]
    prev_gap[G.rank == 0] = np.nan
    next_gap = np.r_[d[1:] - d[:-1], np.nan]
    next_gap[G.rrank == 0] = np.nan
    within = {}
    for w in (90, 365):
        lo = np.searchsorted(v, v - w, side="left")
        hi = np.searchsorted(v, v + w, side="right")
        within[w] = (hi - lo - 1).astype(np.float64)
    # contracts of the same applicant opened before this one and not (yet) closed at its opening:
    # actual end (or planned end when no actual end) later than this contract's opening day
    end = b["DAYS_ENDDATE_FACT"].to_numpy(np.float64)
    end = np.where(np.isfinite(end), end, b["DAYS_CREDIT_ENDDATE"].to_numpy(np.float64))
    end = np.where(np.isfinite(end), end, np.inf)
    open_at = np.zeros(len(b))
    starts, ends = G.start, G.end
    for g in np.flatnonzero(G.size > 1):  # O(sum n_g^2) on small groups; bureau files are short
        s, e = starts[g], ends[g]
        dd, ee = d[s:e], end[s:e]
        open_at[s:e] = ((dd[None, :] < dd[:, None]) & (ee[None, :] > dd[:, None])).sum(1)
    debt = b["AMT_CREDIT_SUM_DEBT"].to_numpy(np.float64)
    tot = G.sum(np.where(debt > 0, debt, 0.0))[codes]
    out = pd.DataFrame(_f32({
        "x_n_contracts": n, "x_rank_open": G.rank.astype(np.float64),
        "x_rrank_open": G.rrank.astype(np.float64),
        "x_prev_gap": prev_gap, "x_next_gap": next_gap,
        "x_open_90": within[90], "x_open_365": within[365],
        "x_open_at_start": open_at,
        "x_debt_share": _ratio(np.where(debt > 0, debt, 0.0), tot),
    }), index=pd.Index(b[BUR].to_numpy(), name=BUR))
    return out


# ----------------------------------------------------------------------------- table

def build_bureau_table(raw, ids=None, terms=None):
    """Label-free contract table, one row per SK_ID_BUREAU; columns SK_ID_CURR, order_time, features."""
    b = read_bureau(raw, ids)
    t = pd.DataFrame(index=pd.Index(b[BUR].to_numpy(), name=BUR))
    t[KEY] = b[KEY].to_numpy()
    for c in BUREAU_NUM:
        t[f"r_{c.lower()}"] = b[c].to_numpy(np.float32)
    for c in BUREAU_CAT:
        vocab = sorted(str(v) for v in b[c].cat.categories)
        t[f"r_{c.lower()}"] = l2._code(b[c].astype(object), vocab)
    dc = b["DAYS_CREDIT"].to_numpy(np.float64)
    ed = b["DAYS_CREDIT_ENDDATE"].to_numpy(np.float64)
    ef = b["DAYS_ENDDATE_FACT"].to_numpy(np.float64)
    s = b["AMT_CREDIT_SUM"].to_numpy(np.float64)
    debt = b["AMT_CREDIT_SUM_DEBT"].to_numpy(np.float64)
    t["d_planned_len"] = (ed - dc).astype(np.float32)
    t["d_actual_len"] = (ef - dc).astype(np.float32)
    t["d_early_close"] = (ed - ef).astype(np.float32)
    t["d_update_lag"] = (b["DAYS_CREDIT_UPDATE"].to_numpy(np.float64) - dc).astype(np.float32)
    t["d_elapsed_share"] = _ratio(-dc, ed - dc).astype(np.float32)
    t["q_debt_ratio"] = _ratio(debt, s).astype(np.float32)
    t["q_limit_ratio"] = _ratio(b["AMT_CREDIT_SUM_LIMIT"], s).astype(np.float32)
    t["q_overdue_ratio"] = _ratio(b["AMT_CREDIT_SUM_OVERDUE"], s).astype(np.float32)
    t["q_maxover_ratio"] = _ratio(b["AMT_CREDIT_MAX_OVERDUE"], s).astype(np.float32)
    t["q_annuity_ratio"] = _ratio(b["AMT_ANNUITY"], s).astype(np.float32)
    t["q_debt_per_day_left"] = _ratio(debt, np.where(ed > 0, ed, np.nan)).astype(np.float32)
    bb = read_bureau_balance(raw, None if ids is None else b[BUR].to_numpy())
    fb = balance_sequence_features(bb)
    del bb
    t = t.join(fb, how="left")
    t["has_bb"] = t["b_months"].notna().astype(np.float32)
    t = t.join(context_features(b), how="left")
    app = read_app(raw, ids)
    cur = t[KEY].to_numpy()
    inc = app["AMT_INCOME_TOTAL"].reindex(cur).to_numpy(np.float64)
    cred = app["AMT_CREDIT"].reindex(cur).to_numpy(np.float64)
    t["c_sum_income"] = _ratio(s, inc).astype(np.float32)
    t["c_annuity_income"] = _ratio(b["AMT_ANNUITY"], inc).astype(np.float32)
    t["c_debt_credit"] = _ratio(debt, cred).astype(np.float32)
    t["order_time"] = dc.astype(np.float32)
    cols = [KEY, "order_time"] + [c for c in t.columns if c not in (KEY, "order_time")]
    return t[cols].reset_index(drop=True)


BUILDERS = {"bur": build_bureau_table}
