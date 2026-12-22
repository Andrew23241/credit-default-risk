"""Loan-level target propagation v2 (block 'll2'): per-CONTRACT sequence-shape tables.

ll (src/loan_level.py) scores every previous_application / bureau row with a handful of
whole-contract behaviour aggregates. ll2 adds two contract tables built from the monthly /
per-instalment SEQUENCES, which ll only summarised by means and maxima:

  card  one row per SK_ID_PREV in credit_card_balance: utilisation last / mean / max / slope /
        last-6 mean / last-3 minus first-3, minimum-payment-only and no-payment shares,
        payment-to-minimum ratio, ATM shares, DPD statistics (share, last, trailing streak),
        months / gaps, credit-limit changes (count, up / down, last/first), receivable interest,
        status, plus the matching previous_application row's terms;
  inst  one row per SK_ID_PREV in installments_payments or POS_CASH_balance: instalment shape
        (first-3 vs last-3 lateness / delay, max and trailing late streak, slope of delay,
        shortfall share / amount share, partial-payment rate, unpaid share, version changes,
        instalment-amount drift, missed numbers) and POS shape (remaining instalments at the
        latest month, CNT_INSTALMENT changes, DPD statistics, status) plus terms.

Protocol per outer fold k (identical to src.loan_level.fold_features):
  * the TARGET of the fold's outer-train applicants is copied onto their contracts;
  * contracts of outer-train applicants get INNER cross-fitted logits: 5 inner groups by
    applicant, default_rng(42 + k).integers(0, 5, n_unique) over the sorted unique applicant
    ids of that table's outer-train contracts (src.crossfit.inner_groups);
  * contracts of outer-valid and Kaggle-test applicants are scored by one model fitted on all
    outer-train contracts; test / valid rows never enter a fit;
  * per applicant: mean, max, min, std, count and most recent (by order_time) contract logit.
Fixed parameters: src.loan_level.PARAMS / ROUNDS (n_jobs overridable). DAYS_* / MONTHS_* are
used only as durations relative to the current application (no calendar dates).
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.crossfit import inner_groups
from src.loan_level import PARAMS, ROUNDS

KEY, PREV = "SK_ID_CURR", "SK_ID_PREV"
STATS = ("mean", "max", "min", "std", "count", "last")
PREFIX = {"card": "ll2_card", "inst": "ll2_inst"}
CARD_STATUS = ["Active", "Completed", "Signed", "Demand", "Sent proposal", "Refused", "Approved"]
POS_STATUS = ["Active", "Completed", "Signed", "Approved", "Returned to the store", "Demand",
              "Canceled", "XNA", "Amortized debt"]
TERM_NUM = ["AMT_ANNUITY", "AMT_APPLICATION", "AMT_CREDIT", "AMT_DOWN_PAYMENT", "AMT_GOODS_PRICE",
            "RATE_DOWN_PAYMENT", "CNT_PAYMENT", "DAYS_DECISION", "NFLAG_INSURED_ON_APPROVAL",
            "SELLERPLACE_AREA"]
TERM_CAT = ["NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS", "NAME_YIELD_GROUP", "NAME_PRODUCT_TYPE",
            "NAME_PORTFOLIO", "NAME_CLIENT_TYPE", "CHANNEL_TYPE", "NAME_GOODS_CATEGORY",
            "PRODUCT_COMBINATION", "NAME_PAYMENT_TYPE", "NAME_CASH_LOAN_PURPOSE"]
CARD_COLS = [PREV, KEY, "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
             "AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT", "AMT_INST_MIN_REGULARITY",
             "AMT_PAYMENT_TOTAL_CURRENT", "AMT_RECEIVABLE_PRINCIPAL", "AMT_TOTAL_RECEIVABLE",
             "CNT_DRAWINGS_ATM_CURRENT", "CNT_DRAWINGS_CURRENT", "CNT_INSTALMENT_MATURE_CUM",
             "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF"]
INST_COLS = [PREV, KEY, "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT",
             "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]
POS_COLS = [PREV, KEY, "MONTHS_BALANCE", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE",
            "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF"]


# ----------------------------------------------------------------------------- reading

def _read(path, cols, ids=None, chunksize=1_000_000, strings=()):
    """usecols, float32 numerics, int64 ids, category strings; optional applicant filter."""
    dt = {c: ("int64" if c in (KEY, PREV) else "category" if c in strings else "float32")
          for c in cols}
    keep = None if ids is None else np.unique(np.asarray(ids, dtype=np.int64))
    out = []
    for c in pd.read_csv(path, usecols=cols, dtype=dt, chunksize=chunksize):
        out.append(c if keep is None else c[np.isin(c[KEY].to_numpy(), keep)])
    df = pd.concat(out, ignore_index=True)
    for c in strings:
        df[c] = df[c].astype("category")
    return df


def _code(s, vocab):
    c = pd.Categorical(np.asarray(s, dtype=object), categories=vocab).codes.astype(np.float32)
    c[c < 0] = np.nan
    return c


def prev_terms(raw, ids=None):
    """previous_application terms per SK_ID_PREV (label-free), prefixed t_."""
    p = _read(Path(raw) / "previous_application.csv", [PREV, KEY] + TERM_NUM + TERM_CAT, ids,
              strings=TERM_CAT)
    out = pd.DataFrame(index=pd.Index(p[PREV].to_numpy(), name=PREV))
    for c in TERM_NUM:
        out[f"t_{c.lower()}"] = p[c].to_numpy(np.float32)
    for c in TERM_CAT:
        vocab = sorted(str(v) for v in p[c].cat.categories)
        out[f"t_{c.lower()}"] = _code(p[c].astype(object), vocab)  # NaN -> NaN
    cr = out["t_amt_credit"].replace(0, np.nan)
    out["t_simple_rate"] = (out["t_amt_annuity"] * out["t_cnt_payment"] / cr - 1).astype(np.float32)
    out["t_app_credit"] = (out["t_amt_application"] / cr).astype(np.float32)
    out["t_annuity_credit"] = (out["t_amt_annuity"] / cr).astype(np.float32)
    return out[~out.index.duplicated()]


# ----------------------------------------------------------------------------- group algebra

class Groups:
    """Vectorised per-group statistics for rows sorted by (group, time); codes are 0..n-1,
    non-decreasing and contiguous."""

    def __init__(self, codes):
        self.codes = np.asarray(codes, dtype=np.int64)
        self.n = int(self.codes[-1]) + 1 if len(self.codes) else 0
        self.size = np.bincount(self.codes, minlength=self.n)
        self.start = np.r_[0, np.cumsum(self.size)[:-1]].astype(np.int64)
        self.end = self.start + self.size
        self.rank = np.arange(len(self.codes)) - self.start[self.codes]
        self.rrank = self.size[self.codes] - 1 - self.rank  # 0 = latest row

    def _ok(self, x, mask):
        x = np.asarray(x, dtype=np.float64)
        ok = np.isfinite(x)
        return x, ok if mask is None else ok & mask

    def sum(self, x, mask=None):
        x, ok = self._ok(x, mask)
        return np.bincount(self.codes[ok], x[ok], self.n)

    def count(self, x, mask=None):
        _, ok = self._ok(x, mask)
        return np.bincount(self.codes[ok], minlength=self.n).astype(np.float64)

    def mean(self, x, mask=None):
        c = self.count(x, mask)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(c > 0, self.sum(x, mask) / np.maximum(c, 1), np.nan)

    def std(self, x, mask=None):
        x, ok = self._ok(x, mask)
        c = np.bincount(self.codes[ok], minlength=self.n)
        m = np.bincount(self.codes[ok], x[ok], self.n) / np.maximum(c, 1)
        v = np.bincount(self.codes[ok], (x[ok] - m[self.codes[ok]]) ** 2, self.n)
        return np.where(c > 1, np.sqrt(v / np.maximum(c - 1, 1)), np.nan)

    def max(self, x, mask=None):
        x, ok = self._ok(x, mask)
        if not self.n:
            return np.zeros(0)
        return np.fmax.reduceat(np.where(ok, x, np.nan), self.start)

    def min(self, x, mask=None):
        x, ok = self._ok(x, mask)
        if not self.n:
            return np.zeros(0)
        return np.fmin.reduceat(np.where(ok, x, np.nan), self.start)

    def first(self, x):
        return np.asarray(x, dtype=np.float64)[self.start]

    def last(self, x):
        return np.asarray(x, dtype=np.float64)[self.end - 1]

    def last_valid(self, x):
        """Latest finite value of x per group (NaN if none)."""
        x, ok = self._ok(x, None)
        idx = np.full(self.n, -1, dtype=np.int64)
        pos = np.flatnonzero(ok)
        np.maximum.at(idx, self.codes[pos], pos)
        out = np.full(self.n, np.nan)
        out[idx >= 0] = x[idx[idx >= 0]]
        return out

    def head_mean(self, x, k):
        return self.mean(x, self.rank < k)

    def tail_mean(self, x, k):
        return self.mean(x, self.rrank < k)

    def slope(self, t, x, min_n=3):
        """OLS slope of x on t per group over rows with finite x and t."""
        t = np.asarray(t, dtype=np.float64)
        x, ok = self._ok(x, np.isfinite(t))
        c, tt, xx = self.codes[ok], t[ok], x[ok]
        n = np.bincount(c, minlength=self.n).astype(np.float64)
        St, Sx = np.bincount(c, tt, self.n), np.bincount(c, xx, self.n)
        Stt, Stx = np.bincount(c, tt * tt, self.n), np.bincount(c, tt * xx, self.n)
        den = n * Stt - St * St
        with np.errstate(invalid="ignore", divide="ignore"):
            s = (n * Stx - St * Sx) / den
        return np.where((n >= min_n) & (den > 1e-9), s, np.nan)

    def changes(self, x):
        """Number of consecutive-row changes of x inside each group (finite pairs only)."""
        up, dn = self.ups_downs(x)
        return up + dn

    def ups_downs(self, x):
        """Counts of consecutive-row increases / decreases of x inside each group."""
        x = np.asarray(x, dtype=np.float64)
        if len(x) < 2:
            return np.zeros(self.n), np.zeros(self.n)
        same = self.codes[1:] == self.codes[:-1]
        fin = np.isfinite(x[1:]) & np.isfinite(x[:-1])
        d = x[1:] - x[:-1]
        cc = self.codes[1:]
        up = np.bincount(cc[same & fin & (d > 0)], minlength=self.n).astype(np.float64)
        dn = np.bincount(cc[same & fin & (d < 0)], minlength=self.n).astype(np.float64)
        return up, dn

    def streaks(self, flag):
        """(longest run of True, run of True ending at the latest row) per group."""
        f = np.asarray(flag, dtype=bool)
        if not self.n:
            return np.zeros(0), np.zeros(0)
        prev = np.r_[False, f[:-1]]
        new = f & ((self.rank == 0) | ~prev)
        rid = np.cumsum(new) - 1
        rl = np.bincount(rid[f], minlength=int(new.sum())).astype(np.float64)
        longest = np.zeros(self.n)
        np.maximum.at(longest, self.codes[new], rl)
        li = self.end - 1
        rl_ext = np.r_[rl, 0.0]
        trail = rl_ext[np.where(f[li], rid[li], len(rl))]
        return longest, trail


def _ratio(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(b) & (b != 0), a / b, np.nan)


def _f32(d):
    return {k: np.asarray(v, dtype=np.float32) for k, v in d.items()}


# ----------------------------------------------------------------------------- card table

def card_sequence_features(c):
    """c: credit_card_balance rows (CARD_COLS). Returns one row per SK_ID_PREV."""
    c = c.sort_values([PREV, "MONTHS_BALANCE"], kind="mergesort").reset_index(drop=True)
    codes, uniq = pd.factorize(c[PREV].to_numpy(), sort=False)
    G = Groups(codes)
    col = lambda n: c[n].to_numpy(np.float64)  # noqa: E731
    mb, bal, lim = col("MONTHS_BALANCE"), col("AMT_BALANCE"), col("AMT_CREDIT_LIMIT_ACTUAL")
    lim_pos = np.where(lim > 0, lim, np.nan)
    util = bal / lim_pos
    draw, atm = col("AMT_DRAWINGS_CURRENT"), col("AMT_DRAWINGS_ATM_CURRENT")
    minreg, pay = col("AMT_INST_MIN_REGULARITY"), col("AMT_PAYMENT_TOTAL_CURRENT")
    dpd, dpd_def = col("SK_DPD"), col("SK_DPD_DEF")
    due_m = minreg > 0
    pay0 = np.nan_to_num(pay)
    minonly = ((pay0 > 0) & (pay0 <= 1.05 * minreg)).astype(np.float64)
    nopay = (pay0 <= 0).astype(np.float64)
    pay_min = np.clip(_ratio(pay0, np.where(due_m, minreg, np.nan)), 0, 20)
    dpd_pos = (dpd > 0).astype(np.float64)
    status = _code(c["NAME_CONTRACT_STATUS"].astype(object), CARD_STATUS)
    interest = (col("AMT_TOTAL_RECEIVABLE") - col("AMT_RECEIVABLE_PRINCIPAL")) / lim_pos
    n = G.size.astype(np.float64)
    first_mb, last_mb = G.first(mb), G.last(mb)
    dpd_long, dpd_trail = G.streaks(dpd > 0)
    lim_up, lim_dn = G.ups_downs(lim)
    s_draw = G.sum(draw)
    out = {
        "c_months": n, "c_first_mb": first_mb, "c_last_mb": last_mb,
        "c_gaps": (last_mb - first_mb + 1) - n,
        "c_util_last": G.last_valid(util), "c_util_mean": G.mean(util), "c_util_max": G.max(util),
        "c_util_std": G.std(util), "c_util_slope": G.slope(mb, util),
        "c_util_last6": G.tail_mean(util, 6), "c_util_d3": G.tail_mean(util, 3) - G.head_mean(util, 3),
        "c_over_limit_share": G.mean((util > 1.0).astype(np.float64), np.isfinite(util)),
        "c_zero_bal_share": G.mean((bal <= 0).astype(np.float64)),
        "c_minonly_share": G.mean(minonly, due_m), "c_nopay_share": G.mean(nopay, due_m),
        "c_nopay_last6": G.mean(nopay, due_m & (G.rrank < 6)),
        "c_pay_min_mean": G.mean(pay_min), "c_pay_min_last": G.last_valid(pay_min),
        "c_pay_min_sum": _ratio(G.sum(pay0), G.sum(minreg, due_m)),
        "c_due_months": G.sum(due_m.astype(np.float64)),
        "c_atm_share": _ratio(G.sum(atm), s_draw),
        "c_atm_cnt_share": _ratio(G.sum(col("CNT_DRAWINGS_ATM_CURRENT")),
                                  G.sum(col("CNT_DRAWINGS_CURRENT"))),
        "c_draw_months": G.mean((draw > 0).astype(np.float64), np.isfinite(draw)),
        "c_draw_limit": G.mean(draw / lim_pos), "c_draw_last6": G.tail_mean(draw / lim_pos, 6),
        "c_dpd_max": G.max(dpd), "c_dpd_last": G.last(dpd), "c_dpd_share": G.mean(dpd_pos),
        "c_dpd_share_last6": G.mean(dpd_pos, G.rrank < 6), "c_dpd_streak": dpd_long,
        "c_dpd_trail": dpd_trail, "c_dpd_def_max": G.max(dpd_def), "c_dpd_def_last": G.last(dpd_def),
        "c_lim_changes": G.changes(lim), "c_lim_up": lim_up, "c_lim_down": lim_dn,
        "c_lim_last": G.last_valid(lim), "c_lim_max": G.max(lim),
        "c_lim_ratio": _ratio(G.last_valid(lim_pos), G.first(lim_pos)),
        "c_bal_last": G.last(bal), "c_bal_max_lim": _ratio(G.max(bal), G.last_valid(lim_pos)),
        "c_interest_mean": G.mean(interest), "c_interest_last": G.last_valid(interest),
        "c_mature_last": G.last_valid(col("CNT_INSTALMENT_MATURE_CUM")),
        "c_status_last": G.last(status),
        "c_completed": G.max((status == CARD_STATUS.index("Completed")).astype(np.float64)),
    }
    df = pd.DataFrame(_f32(out), index=pd.Index(uniq, name=PREV))
    df.insert(0, KEY, c[KEY].to_numpy()[G.start])
    return df


def build_card_table(raw, ids=None, terms=None):
    c = _read(Path(raw) / "credit_card_balance.csv", CARD_COLS, ids, strings=["NAME_CONTRACT_STATUS"])
    t = card_sequence_features(c)
    del c
    t = _with_terms(t, raw, ids, terms)
    t["order_time"] = t["t_days_decision"].fillna(30.4 * t["c_first_mb"]).astype(np.float32)
    return t.reset_index(drop=True)


def _with_terms(t, raw, ids, terms):
    if terms is None:
        terms = prev_terms(raw, ids)
    tm = terms.reindex(t.index)
    t = pd.concat([t, tm], axis=1)
    t["t_found"] = tm.notna().any(axis=1).to_numpy(np.float32)
    return t


# ----------------------------------------------------------------------------- instalment / POS

def collapse_instalments(i):
    """Partial payments -> one row per (SK_ID_PREV, DAYS_INSTALMENT, NUM_INSTALMENT_NUMBER),
    sorted by (SK_ID_PREV, DAYS_INSTALMENT, NUM_INSTALMENT_NUMBER). numpy only (memory)."""
    prev = i[PREV].to_numpy()
    cur = i[KEY].to_numpy()
    days = i["DAYS_INSTALMENT"].to_numpy(np.float32)
    num = i["NUM_INSTALMENT_NUMBER"].to_numpy(np.float32)
    o = np.lexsort((num, days, prev))
    prev, cur, days, num = prev[o], cur[o], days[o], num[o]
    brk = np.r_[True, (prev[1:] != prev[:-1]) | (days[1:] != days[:-1]) | (num[1:] != num[:-1])]
    st = np.flatnonzero(brk)
    n_rows = np.diff(np.r_[st, len(prev)]).astype(np.float32)

    def red(colname, fn):
        a = i[colname].to_numpy(np.float32)[o]
        return fn.reduceat(a, st)

    pay = i["AMT_PAYMENT"].to_numpy(np.float64)[o]
    paid = np.add.reduceat(np.nan_to_num(pay), st)
    del pay
    out = pd.DataFrame({PREV: prev[st], KEY: cur[st], "days": days[st], "num": num[st],
                        "due": red("AMT_INSTALMENT", np.fmax), "paid": paid,
                        "entry_last": red("DAYS_ENTRY_PAYMENT", np.fmax),
                        "entry_first": red("DAYS_ENTRY_PAYMENT", np.fmin),
                        "version": red("NUM_INSTALMENT_VERSION", np.fmax), "n_rows": n_rows})
    return out


def instalment_sequence_features(ic):
    """ic: collapse_instalments output (sorted by prev, days). One row per SK_ID_PREV."""
    codes, uniq = pd.factorize(ic[PREV].to_numpy(), sort=False)
    G = Groups(codes)
    col = lambda n: ic[n].to_numpy(np.float64)  # noqa: E731
    days, due, paid, entry = col("days"), col("due"), col("paid"), col("entry_last")
    num, ver = col("num"), col("version")
    delay = entry - days                       # > 0 late, < 0 early; NaN unpaid
    late = (delay > 0).astype(np.float64)
    late[~np.isfinite(delay)] = np.nan
    unpaid = (~np.isfinite(entry)).astype(np.float64)
    short_amt = np.clip(due - paid, 0, None)
    short = ((due - paid) > 1).astype(np.float64)
    short[~np.isfinite(due)] = np.nan
    late_long, late_trail = G.streaks(delay > 0)
    short_long, _ = G.streaks((due - paid) > 1)
    n = G.size.astype(np.float64)
    first_d, last_d = G.first(days), G.last(days)
    out = {
        "i_n": n, "i_rows_per": G.mean(col("n_rows")), "i_first_days": first_d, "i_last_days": last_d,
        "i_spacing": _ratio(last_d - first_d, n - 1),
        "i_missed_num": (G.max(num) - G.min(num) + 1) - n,
        "i_late_share": G.mean(late), "i_late_first3": G.head_mean(late, 3),
        "i_late_last3": G.tail_mean(late, 3),
        "i_late_d3": G.tail_mean(late, 3) - G.head_mean(late, 3),
        "i_late_last6": G.tail_mean(late, 6),
        "i_delay_mean": G.mean(delay), "i_delay_max": G.max(delay), "i_delay_std": G.std(delay),
        "i_delay_first3": G.head_mean(delay, 3), "i_delay_last3": G.tail_mean(delay, 3),
        "i_delay_d3": G.tail_mean(delay, 3) - G.head_mean(delay, 3),
        "i_delay_slope": G.slope(G.rank.astype(np.float64), delay),
        "i_early_mean": G.mean(np.clip(-delay, 0, None)),
        "i_late_streak": late_long, "i_late_trail": late_trail,
        "i_short_share": G.mean(short), "i_short_last3": G.tail_mean(short, 3),
        "i_short_amt_share": _ratio(G.sum(short_amt), G.sum(due)), "i_short_streak": short_long,
        "i_unpaid_share": G.mean(unpaid), "i_paid_due": _ratio(G.sum(paid), G.sum(due)),
        "i_ver_changes": G.changes(ver), "i_ver_max": G.max(ver),
        "i_ver0_share": G.mean((ver == 0).astype(np.float64)),
        "i_due_drift": _ratio(G.last(due), G.first(due)),
        "i_due_cv": _ratio(G.std(due), G.mean(due)), "i_due_mean": G.mean(due),
        "i_split_days": G.mean(col("entry_last") - col("entry_first")),
    }
    df = pd.DataFrame(_f32(out), index=pd.Index(uniq, name=PREV))
    df.insert(0, KEY, ic[KEY].to_numpy()[G.start])
    return df


def pos_sequence_features(p):
    """p: POS_CASH_balance rows (POS_COLS). One row per SK_ID_PREV."""
    p = p.sort_values([PREV, "MONTHS_BALANCE"], kind="mergesort").reset_index(drop=True)
    codes, uniq = pd.factorize(p[PREV].to_numpy(), sort=False)
    G = Groups(codes)
    col = lambda n: p[n].to_numpy(np.float64)  # noqa: E731
    mb, cnt, fut = col("MONTHS_BALANCE"), col("CNT_INSTALMENT"), col("CNT_INSTALMENT_FUTURE")
    dpd, dpd_def = col("SK_DPD"), col("SK_DPD_DEF")
    status = _code(p["NAME_CONTRACT_STATUS"].astype(object), POS_STATUS)
    dpd_pos = (dpd > 0).astype(np.float64)
    long_, trail = G.streaks(dpd > 0)
    cnt_up, cnt_dn = G.ups_downs(cnt)
    n = G.size.astype(np.float64)
    first_mb, last_mb = G.first(mb), G.last(mb)
    cnt_last = G.last_valid(cnt)
    fut_last = G.last_valid(fut)
    out = {
        "p_months": n, "p_first_mb": first_mb, "p_last_mb": last_mb,
        "p_gaps": (last_mb - first_mb + 1) - n,
        "p_cnt_first": G.first(cnt), "p_cnt_last": cnt_last, "p_cnt_changes": G.changes(cnt),
        "p_cnt_up": cnt_up, "p_cnt_down": cnt_dn,
        "p_future_last": fut_last, "p_future_share": _ratio(fut_last, cnt_last),
        "p_future_slope": G.slope(mb, fut),
        "p_progress": _ratio(n, cnt_last),
        "p_dpd_max": G.max(dpd), "p_dpd_last": G.last(dpd), "p_dpd_share": G.mean(dpd_pos),
        "p_dpd_last6": G.mean(dpd_pos, G.rrank < 6), "p_dpd_first6": G.mean(dpd_pos, G.rank < 6),
        "p_dpd_streak": long_, "p_dpd_trail": trail,
        "p_dpd_def_max": G.max(dpd_def), "p_dpd_def_last": G.last(dpd_def),
        "p_status_last": G.last(status),
        "p_completed": G.max((status == POS_STATUS.index("Completed")).astype(np.float64)),
        "p_returned": G.max((status == POS_STATUS.index("Returned to the store")).astype(np.float64)),
    }
    df = pd.DataFrame(_f32(out), index=pd.Index(uniq, name=PREV))
    df.insert(0, KEY, p[KEY].to_numpy()[G.start])
    return df


def build_inst_table(raw, ids=None, terms=None):
    i = _read(Path(raw) / "installments_payments.csv", INST_COLS, ids)
    ic = collapse_instalments(i)
    del i
    fi = instalment_sequence_features(ic)
    del ic
    p = _read(Path(raw) / "POS_CASH_balance.csv", POS_COLS, ids, strings=["NAME_CONTRACT_STATUS"])
    fp = pos_sequence_features(p)
    del p
    key = fi[KEY].combine_first(fp[KEY]) if len(fi) or len(fp) else pd.Series(dtype=np.int64)
    t = fi.drop(columns=KEY).join(fp.drop(columns=KEY), how="outer")
    t.insert(0, KEY, key.reindex(t.index).astype(np.int64))
    t["has_inst"] = t["i_n"].notna().astype(np.float32)
    t["has_pos"] = t["p_months"].notna().astype(np.float32)
    t = _with_terms(t, raw, ids, terms)
    t["rem_amount_credit"] = _ratio(t["p_future_last"] * t["t_amt_annuity"],
                                    t["t_amt_credit"]).astype(np.float32)
    t["inst_vs_term"] = _ratio(t["i_n"], t["t_cnt_payment"]).astype(np.float32)
    t["due_vs_annuity"] = _ratio(t["i_due_mean"], t["t_amt_annuity"]).astype(np.float32)
    first = t["i_first_days"].fillna(30.4 * t["p_first_mb"])
    t["order_time"] = t["t_days_decision"].fillna(first).astype(np.float32)
    return t.reset_index(drop=True)


BUILDERS = {"card": build_card_table, "inst": build_inst_table}


# ----------------------------------------------------------------------------- cross-fit

def _fit(X, y, seed, n_jobs, params=None, rounds=None):
    p = {**PARAMS, **(params or {}), "seed": seed, "n_jobs": n_jobs}
    d = lgb.Dataset(X, y, free_raw_data=True)
    return lgb.train(p, d, num_boost_round=rounds or ROUNDS)


def aggregate(ids, order_time, logit, prefix, applicant_ids):
    df = pd.DataFrame({KEY: np.asarray(ids, dtype=np.int64), "t": order_time, "s": logit})
    g = df.groupby(KEY, sort=False)["s"]
    agg = pd.DataFrame({f"{prefix}_mean": g.mean(), f"{prefix}_max": g.max(),
                        f"{prefix}_min": g.min(), f"{prefix}_std": g.std(),
                        f"{prefix}_count": g.size()})
    agg[f"{prefix}_last"] = df.sort_values([KEY, "t"], kind="mergesort").groupby(KEY, sort=False)["s"].last()
    names = [f"{prefix}_{s}" for s in STATS]
    return agg[names].reindex(np.asarray(applicant_ids, dtype=np.int64)).to_numpy(np.float32), names


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    y, s = np.asarray(y)[ok], np.asarray(s)[ok]
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None


def fold_features(table, name, y_by_id, fit_ids, valid_ids, test_ids, seed=42, n_inner=5,
                  n_jobs=2, params=None, rounds=None):
    """(F_fit, F_valid, F_test, names, diag) aligned to the given applicant id arrays.

    Only y_by_id (outer-train labels) is read; contracts of fit applicants are inner
    cross-fitted (groups by applicant), valid / test contracts use the full outer-train model."""
    feats = [c for c in table.columns if c not in (KEY, "order_time")]
    cur = table[KEY].to_numpy()
    tr_mask = np.isin(cur, np.asarray(fit_ids, dtype=np.int64))
    tr = table[tr_mask]
    tr_ids = tr[KEY].to_numpy()
    y_tr = pd.Series(tr_ids).map(y_by_id).to_numpy()
    if np.isnan(y_tr.astype(np.float64)).any():
        raise ValueError("fit contract without an outer-train label")
    y_tr = y_tr.astype(np.int32)
    g = inner_groups(tr_ids, seed=seed, n_inner=n_inner)
    logit_tr = np.full(len(tr), np.nan, dtype=np.float32)
    X_tr = tr[feats]
    for k in range(n_inner):
        m = _fit(X_tr[g != k], y_tr[g != k], seed + k, n_jobs, params, rounds)
        if (g == k).any():
            logit_tr[g == k] = m.predict(X_tr[g == k], raw_score=True)
    full = _fit(X_tr, y_tr, seed + 99, n_jobs, params, rounds)
    prefix = PREFIX[name]
    F_fit, names = aggregate(tr_ids, tr["order_time"].to_numpy(), logit_tr, prefix, fit_ids)
    out, n_held = [F_fit], []
    for ids in (valid_ids, test_ids):
        sub = table[np.isin(cur, np.asarray(ids, dtype=np.int64))]
        logit = full.predict(sub[feats], raw_score=True) if len(sub) else np.zeros(0)
        F, _ = aggregate(sub[KEY].to_numpy(), sub["order_time"].to_numpy(), logit, prefix, ids)
        out.append(F)
        n_held.append(len(sub))
    # outer-train-only sanity: inner-OOF contract AUROC and applicant-level AUROC on fit rows
    y_fit = pd.Series(np.asarray(fit_ids)).map(y_by_id).to_numpy()
    j = names.index(f"{prefix}_mean")
    diag = {"n_features": len(feats), "n_contracts_fit": int(len(tr)),
            "n_contracts_valid": n_held[0], "n_contracts_test": n_held[1],
            "fit_contract_applicants_outside_fit": int((~np.isin(tr_ids, fit_ids)).sum()),
            "inner_oof_contract_auroc": _auc(y_tr, logit_tr),
            "inner_oof_applicant_auroc_mean": _auc(y_fit, F_fit[:, j]),
            "inner_oof_applicant_auroc_max": _auc(y_fit, F_fit[:, names.index(f"{prefix}_max")]),
            "fit_contract_default_rate": float(y_tr.mean()) if len(y_tr) else None}
    return out[0], out[1], out[2], names, diag
