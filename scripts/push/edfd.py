"""Error-driven feature discovery (EDFD): matched case-control mining of the final model's errors.

Pre-registered in docs/plan_beyond_u1.md ("Error-driven feature discovery"). Steps:
1. matched sample on folds 2-5: cases = hidden defaulters (y = 1, st7 OOF logit below the median of
   folds 2-5); 2 controls per case = non-defaulters of the same (fold, cash loan, bureau_balance)
   stratum with the nearest st7 logit (caliper 0.05, greedy without replacement, random case order);
2. statistics: Pool A = the existing s_y_ll2 inputs of these rows (fold-1 cache fit matrices: base,
   v2, ll, lpd, ll2); Pool B = `raw_stats` (label-free grammar over the raw tables, below);
3. test per statistic: rank-normal scores on the matched sample; d = case - mean(controls); OLS
   d ~ 1 + (z_case - mean z_controls), two-sided p of the intercept; missingness tested as its own
   binary statistic when 2-98 % missing; Benjamini-Hochberg within each pool;
4. novelty of Pool B hits = max |Spearman| with any Pool A column on the matched sample.
Writes results/push/analysis/edfd_discovery.{csv,json}. No Kaggle test rows are read.

`raw_stats(ids)` is the block builder too (any applicant set; chunked CSV reading, filtered to ids).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push import stack_multi as sm  # noqa: E402

PUSH, RAW = ROOT / "results" / "push", ROOT / "data" / "raw"
ANA = PUSH / "analysis"
CHUNK = 2_000_000


# ----------------------------------------------------------------------------- raw tables
def _read(name, cols, key, keep, dtype=None):
    parts = []
    for ch in pd.read_csv(RAW / f"{name}.csv", usecols=cols, chunksize=CHUNK, dtype=dtype):
        parts.append(ch[ch[key].isin(keep)])
    return pd.concat(parts, ignore_index=True)


def _win(df, tcol, w):
    return df if w is None else df[df[tcol] >= -w]


def _share(mask, by):
    return mask.astype(float).groupby(by).mean()


def _block(out, prefix, frames):
    for name, s in frames.items():
        out[f"{prefix}_{name}"] = s


def inst_stats(ids):
    cols = ["SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT",
            "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]
    d = _read("installments_payments", cols, "SK_ID_CURR", ids)
    g = d.groupby(["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER", "NUM_INSTALMENT_VERSION"], sort=False)
    i = g.agg(due=("DAYS_INSTALMENT", "min"), paid_day=("DAYS_ENTRY_PAYMENT", "max"),
              amt=("AMT_INSTALMENT", "max"), paid=("AMT_PAYMENT", "sum"), n_pay=("AMT_PAYMENT", "size")).reset_index()
    i["late"] = i.paid_day - i.due
    i["pr"] = i.paid / i.amt.where(i.amt > 0)
    i["short"] = (i.amt - i.paid).clip(lower=0)
    out = {}
    for w in (90, 180, 365, 730, None):
        x = _win(i, "due", w)
        by = x.SK_ID_CURR
        tag = f"w{w or 'all'}"
        _block(out, f"edfd_ins_{tag}", {
            "n": x.groupby(by).size().astype(float), "late_mean": x.late.groupby(by).mean(),
            "late_max": x.late.groupby(by).max(), "late_gt0": _share(x.late > 0, by),
            "late_gt10": _share(x.late > 10, by), "late_gt30": _share(x.late > 30, by),
            "early_mean": (-x.late).clip(lower=0).groupby(by).mean(), "early_gt10": _share(x.late < -10, by),
            "pr_mean": x.pr.groupby(by).mean(), "pr_min": x.pr.groupby(by).min(),
            "under": _share(x.pr < 0.99, by), "over": _share(x.pr > 1.01, by),
            "split": _share(x.n_pay > 1, by), "short_sum": x.short.groupby(by).sum(),
            "n_loans": x.SK_ID_PREV.groupby(by).nunique().astype(float)})
    rec, old = i[i.due >= -180], i[(i.due < -180) & (i.due >= -730)]
    out["edfd_ins_trend_late"] = rec.late.groupby(rec.SK_ID_CURR).mean() - old.late.groupby(old.SK_ID_CURR).mean()
    out["edfd_ins_trend_pr"] = rec.pr.groupby(rec.SK_ID_CURR).mean() - old.pr.groupby(old.SK_ID_CURR).mean()
    lt = i[i.late > 0]
    out["edfd_ins_days_since_late"] = -lt.due.groupby(lt.SK_ID_CURR).max()
    return out


def pos_stats(ids):
    cols = ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "CNT_INSTALMENT_FUTURE", "NAME_CONTRACT_STATUS",
            "SK_DPD", "SK_DPD_DEF"]
    d = _read("POS_CASH_balance", cols, "SK_ID_CURR", ids)
    out = {}
    statuses = ["Active", "Completed", "Signed", "Returned to the store", "Demand", "Approved", "Amortized debt"]
    for w in (3, 6, 12, 24, None):
        x = _win(d, "MONTHS_BALANCE", w)
        by = x.SK_ID_CURR
        tag = f"w{w or 'all'}"
        fr = {"n": x.groupby(by).size().astype(float), "dpd_max": x.SK_DPD.groupby(by).max(),
              "dpd_gt0": _share(x.SK_DPD > 0, by), "dpddef_max": x.SK_DPD_DEF.groupby(by).max(),
              "dpddef_gt0": _share(x.SK_DPD_DEF > 0, by), "fut_mean": x.CNT_INSTALMENT_FUTURE.groupby(by).mean(),
              "n_loans": x.SK_ID_PREV.groupby(by).nunique().astype(float)}
        for s in statuses:
            fr["st_" + s.replace(" ", "_").lower()] = _share(x.NAME_CONTRACT_STATUS == s, by)
        _block(out, f"edfd_pos_{tag}", fr)
    last = d.sort_values("MONTHS_BALANCE").groupby(["SK_ID_CURR", "SK_ID_PREV"]).tail(1)
    out["edfd_pos_remaining_inst"] = last.CNT_INSTALMENT_FUTURE.groupby(last.SK_ID_CURR).sum()
    dp = d[d.SK_DPD > 0]
    out["edfd_pos_months_since_dpd"] = -dp.MONTHS_BALANCE.groupby(dp.SK_ID_CURR).max()
    return out


def cc_stats(ids):
    cols = ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
            "AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT", "AMT_INST_MIN_REGULARITY",
            "AMT_PAYMENT_TOTAL_CURRENT", "CNT_DRAWINGS_ATM_CURRENT", "SK_DPD"]
    d = _read("credit_card_balance", cols, "SK_ID_CURR", ids)
    lim = d.AMT_CREDIT_LIMIT_ACTUAL.where(d.AMT_CREDIT_LIMIT_ACTUAL > 0)
    d["util"] = d.AMT_BALANCE / lim
    d["paymin"] = d.AMT_PAYMENT_TOTAL_CURRENT / d.AMT_INST_MIN_REGULARITY.where(d.AMT_INST_MIN_REGULARITY > 0)
    d["atm"] = d.AMT_DRAWINGS_ATM_CURRENT / d.AMT_DRAWINGS_CURRENT.where(d.AMT_DRAWINGS_CURRENT > 0)
    d["draw_lim"] = d.AMT_DRAWINGS_CURRENT / lim
    d["below_min"] = (d.AMT_INST_MIN_REGULARITY > 0) & (d.AMT_PAYMENT_TOTAL_CURRENT < d.AMT_INST_MIN_REGULARITY)
    out = {}
    for w in (3, 6, 12, None):
        x = _win(d, "MONTHS_BALANCE", w)
        by = x.SK_ID_CURR
        tag = f"w{w or 'all'}"
        _block(out, f"edfd_cc_{tag}", {
            "util_mean": x.util.groupby(by).mean(), "util_max": x.util.groupby(by).max(),
            "paymin_mean": x.paymin.groupby(by).mean(), "below_min": _share(x.below_min, by),
            "atm_mean": x.atm.groupby(by).mean(), "cnt_atm_mean": x.CNT_DRAWINGS_ATM_CURRENT.groupby(by).mean(),
            "draw_lim_mean": x.draw_lim.groupby(by).mean(), "dpd_max": x.SK_DPD.groupby(by).max(),
            "dpd_gt0": _share(x.SK_DPD > 0, by)})
    s = d.sort_values("MONTHS_BALANCE")
    last = s.groupby("SK_ID_CURR").tail(1).set_index("SK_ID_CURR")
    out["edfd_cc_util_last"] = last.util
    f12 = s[s.MONTHS_BALANCE >= -12]
    first, lastl = f12.groupby("SK_ID_CURR").AMT_CREDIT_LIMIT_ACTUAL.first(), f12.groupby("SK_ID_CURR").AMT_CREDIT_LIMIT_ACTUAL.last()
    out["edfd_cc_limit_change12"] = lastl / first.where(first > 0)
    return out


def bureau_stats(ids):
    cols = ["SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE",
            "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT", "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG",
            "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_LIMIT", "AMT_CREDIT_SUM_OVERDUE",
            "CREDIT_TYPE", "DAYS_CREDIT_UPDATE"]
    b = _read("bureau", cols, "SK_ID_CURR", ids)
    out = {}
    types = ["Consumer credit", "Credit card", "Car loan", "Mortgage", "Microloan"]
    for w in (30, 90, 180, 365, 730, None):
        x = _win(b, "DAYS_CREDIT", w)
        by = x.SK_ID_CURR
        tag = f"w{w or 'all'}"
        fr = {"n": x.groupby(by).size().astype(float),
              "n_active": (x.CREDIT_ACTIVE == "Active").groupby(by).sum().astype(float),
              "n_bad": x.CREDIT_ACTIVE.isin(["Bad debt", "Sold"]).groupby(by).sum().astype(float),
              "sum_credit": x.AMT_CREDIT_SUM.groupby(by).sum(), "sum_debt": x.AMT_CREDIT_SUM_DEBT.groupby(by).sum(),
              "sum_overdue": x.AMT_CREDIT_SUM_OVERDUE.groupby(by).sum(),
              "max_overdue": x.AMT_CREDIT_MAX_OVERDUE.groupby(by).max(),
              "prolong": x.CNT_CREDIT_PROLONG.groupby(by).sum().astype(float),
              "n_dayover": (x.CREDIT_DAY_OVERDUE > 0).groupby(by).sum().astype(float),
              "early_close": (x.DAYS_ENDDATE_FACT - x.DAYS_CREDIT_ENDDATE).groupby(by).mean()}
        for t in types:
            fr["n_" + t.replace(" ", "_").lower()] = (x.CREDIT_TYPE == t).groupby(by).sum().astype(float)
        _block(out, f"edfd_bur_{tag}", fr)
    out["edfd_bur_update_recency"] = b.DAYS_CREDIT_UPDATE.groupby(b.SK_ID_CURR).max()
    card = b[b.CREDIT_TYPE == "Credit card"]
    lim = card.AMT_CREDIT_SUM_LIMIT.groupby(card.SK_ID_CURR).sum()
    out["edfd_bur_card_debt_limit"] = card.AMT_CREDIT_SUM_DEBT.groupby(card.SK_ID_CURR).sum() / lim.where(lim > 0)
    return out, b[["SK_ID_CURR", "SK_ID_BUREAU"]]


def bb_stats(bmap):
    keep = set(bmap.SK_ID_BUREAU)
    d = _read("bureau_balance", ["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"], "SK_ID_BUREAU", keep)
    d = d.merge(bmap, on="SK_ID_BUREAU", how="left")
    d["st"] = pd.to_numeric(d.STATUS.where(~d.STATUS.isin(["C", "X"])), errors="coerce")
    out = {}
    for w in (3, 6, 12, 24, None):
        x = _win(d, "MONTHS_BALANCE", w)
        by = x.SK_ID_CURR
        tag = f"w{w or 'all'}"
        bad = x[x.st >= 1]
        _block(out, f"edfd_bb_{tag}", {
            "n": x.groupby(by).size().astype(float), "st_max": x.st.groupby(by).max(),
            "st_gt0": (x.st >= 1).astype(float).where(x.st.notna()).groupby(by).mean(),
            "st_ge2": (x.st >= 2).astype(float).where(x.st.notna()).groupby(by).mean(),
            "x_share": _share(x.STATUS == "X", by), "c_share": _share(x.STATUS == "C", by),
            "n_contracts": x.SK_ID_BUREAU.groupby(by).nunique().astype(float),
            "n_bad_contracts": bad.SK_ID_BUREAU.groupby(bad.SK_ID_CURR).nunique().astype(float)})
    bad = d[d.st >= 1]
    out["edfd_bb_months_since_bad"] = -bad.MONTHS_BALANCE.groupby(bad.SK_ID_CURR).max()
    return out


def prev_stats(ids):
    cols = ["SK_ID_CURR", "NAME_CONTRACT_TYPE", "AMT_APPLICATION", "AMT_CREDIT", "RATE_DOWN_PAYMENT",
            "NFLAG_LAST_APPL_IN_DAY", "NAME_CONTRACT_STATUS", "DAYS_DECISION", "CODE_REJECT_REASON",
            "NAME_CLIENT_TYPE", "CNT_PAYMENT", "NAME_YIELD_GROUP", "NFLAG_INSURED_ON_APPROVAL"]
    p = _read("previous_application", cols, "SK_ID_CURR", ids)
    p["ratio"] = p.AMT_CREDIT / p.AMT_APPLICATION.where(p.AMT_APPLICATION > 0)
    out = {}
    for w in (30, 90, 180, 365, 730, None):
        x = _win(p, "DAYS_DECISION", w)
        by = x.SK_ID_CURR
        tag = f"w{w or 'all'}"
        fr = {"n": x.groupby(by).size().astype(float)}
        for s in ("Approved", "Refused", "Canceled", "Unused offer"):
            fr["n_" + s.split()[0].lower()] = (x.NAME_CONTRACT_STATUS == s).groupby(by).sum().astype(float)
        fr["refused_share"] = _share(x.NAME_CONTRACT_STATUS == "Refused", by)
        for t in ("Cash loans", "Consumer loans", "Revolving loans"):
            fr["n_" + t.split()[0].lower()] = (x.NAME_CONTRACT_TYPE == t).groupby(by).sum().astype(float)
        for r in ("HC", "LIMIT", "SCO", "SCOFR"):
            fr["rej_" + r.lower()] = (x.CODE_REJECT_REASON == r).groupby(by).sum().astype(float)
        for yg in ("high", "middle", "low_normal", "low_action"):
            fr["yield_" + yg] = _share(x.NAME_YIELD_GROUP == yg, by)
        fr.update({"ratio_mean": x.ratio.groupby(by).mean(), "ratio_min": x.ratio.groupby(by).min(),
                   "down_mean": x.RATE_DOWN_PAYMENT.groupby(by).mean(), "cnt_mean": x.CNT_PAYMENT.groupby(by).mean(),
                   "sameday": (x.NFLAG_LAST_APPL_IN_DAY == 0).groupby(by).sum().astype(float),
                   "insured": x.NFLAG_INSURED_ON_APPROVAL.groupby(by).mean()})
        _block(out, f"edfd_prev_{tag}", fr)
    last = p.sort_values("DAYS_DECISION").groupby("SK_ID_CURR").tail(1).set_index("SK_ID_CURR")
    out["edfd_prev_last_days"] = -last.DAYS_DECISION
    for s in ("Approved", "Refused", "Canceled"):
        out[f"edfd_prev_last_{s.lower()}"] = (last.NAME_CONTRACT_STATUS == s).astype(float)
    for c in ("New", "Repeater", "Refreshed"):
        out[f"edfd_prev_last_client_{c.lower()}"] = (last.NAME_CLIENT_TYPE == c).astype(float)
    out["edfd_prev_last_ratio"] = last.ratio
    return out


def raw_stats(ids, log=print):
    ids = pd.Index(np.asarray(ids, dtype=np.int64))
    keep = set(ids.tolist())
    cols = {}
    t0 = time.perf_counter()
    for f in (inst_stats, pos_stats, cc_stats):
        cols.update(f(keep))
        log(f"  {f.__name__} done {time.perf_counter() - t0:.0f}s ({len(cols)} columns)")
    bs, bmap = bureau_stats(keep)
    cols.update(bs)
    cols.update(bb_stats(bmap))
    log(f"  bureau / bureau_balance done {time.perf_counter() - t0:.0f}s ({len(cols)} columns)")
    cols.update(prev_stats(keep))
    log(f"  previous_application done {time.perf_counter() - t0:.0f}s ({len(cols)} columns)")
    df = pd.DataFrame({k: v.reindex(ids) for k, v in cols.items()}, index=ids)
    return df.replace([np.inf, -np.inf], np.nan).astype(np.float32)


# ----------------------------------------------------------------------------- matched design
def match(z, y, strata, cases, n_ctrl=2, caliper=0.05, seed=0):
    """Greedy nearest-neighbour matching on z within strata, without replacement.
    Returns (case_idx [m], ctrl_idx [m, n_ctrl]) for the cases that found n_ctrl controls."""
    rng = np.random.default_rng(seed)
    out_c, out_k = [], []
    for s in np.unique(strata[cases]):
        cs = cases[strata[cases] == s]
        pool = np.flatnonzero((strata == s) & (y == 0))
        order = np.argsort(z[pool])
        pz, pi = z[pool][order], pool[order]
        used = np.zeros(len(pz), bool)
        for c in rng.permutation(cs):
            j = np.searchsorted(pz, z[c])
            lo, hi, picks = j - 1, j, []
            while len(picks) < n_ctrl:
                while lo >= 0 and used[lo]:
                    lo -= 1
                while hi < len(pz) and used[hi]:
                    hi += 1
                dl = z[c] - pz[lo] if lo >= 0 else np.inf
                dh = pz[hi] - z[c] if hi < len(pz) else np.inf
                if min(dl, dh) > caliper:
                    break
                if dl <= dh:
                    picks.append(lo); used[lo] = True; lo -= 1
                else:
                    picks.append(hi); used[hi] = True; hi += 1
            if len(picks) == n_ctrl:
                out_c.append(c); out_k.append(pi[picks])
            else:
                for p in picks:
                    used[p] = False
    return np.asarray(out_c), np.asarray(out_k)


def rank_normal(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    r = np.full(len(x), np.nan)
    if ok.sum() > 2:
        r[ok] = sst.norm.ppf((sst.rankdata(x[ok]) - 0.5) / ok.sum())
    return r


def paired_test(vals, n_case, n_ctrl, dz):
    """vals: [n_case + n_case * n_ctrl] (cases first, then controls case-major). -> (effect, p, n_pairs)."""
    r = rank_normal(vals)
    rc, rk = r[:n_case], r[n_case:].reshape(n_case, n_ctrl)
    with np.errstate(all="ignore"):
        d = rc - np.nanmean(rk, axis=1)
    ok = np.isfinite(d)
    if ok.sum() < 50 or np.nanstd(d[ok]) == 0:
        return np.nan, np.nan, int(ok.sum())
    X = np.column_stack([np.ones(ok.sum()), dz[ok]])
    beta, *_ = np.linalg.lstsq(X, d[ok], rcond=None)
    res = d[ok] - X @ beta
    s2 = res @ res / (ok.sum() - 2)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
    return float(beta[0]), float(2 * sst.norm.sf(abs(beta[0] / se))), int(ok.sum())


def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]
        o = np.argsort(pv)
        qq = pv[o] * ok.sum() / np.arange(1, ok.sum() + 1)
        qq = np.minimum.accumulate(qq[::-1])[::-1]
        tmp = np.empty_like(qq); tmp[o] = np.minimum(qq, 1)
        q[ok] = tmp
    return q


def multivariate(A, B, m, K, seed=0):
    """Can ANY combination of the statistics tell cases from their score-matched controls?
    Out-of-fold AUROC (case vs control) with folds grouped by matched set: LightGBM (small, fixed) on
    pool A, pool B, A + B; L2 logistic regression on rank-normal pool B. 0.5 = no residual signal."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    yy = np.r_[np.ones(m), np.zeros(m * K)]
    grp = np.r_[np.arange(m), np.repeat(np.arange(m), K)]
    gkf = GroupKFold(n_splits=5)
    out = {}
    for name, X in (("lgb_poolA", A), ("lgb_poolB", B), ("lgb_poolAB", np.hstack([A, B]))):
        s = np.zeros(len(yy))
        for tr, te in gkf.split(X, yy, grp):
            mdl = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                                     colsample_bytree=0.3, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
                                     random_state=seed, n_jobs=4, verbose=-1)
            mdl.fit(X[tr], yy[tr])
            s[te] = mdl.predict_proba(X[te])[:, 1]
        out[name] = float(roc_auc_score(yy, s))
    R = np.column_stack([np.nan_to_num(rank_normal(B[:, j])) for j in range(B.shape[1])])
    s = np.zeros(len(yy))
    for tr, te in gkf.split(R, yy, grp):
        s[te] = LogisticRegression(C=0.05, max_iter=3000).fit(R[tr], yy[tr]).decision_function(R[te])
    out["lr_poolB"] = float(roc_auc_score(yy, s))
    return out


def pool_a(ids_sel, meta):
    """Existing s_y_ll2 inputs (fold-1 fit matrices) for the selected train ids."""
    train_ids = np.asarray(meta["train_ids"])
    fit_ids = train_ids[np.asarray(meta["folds"][0]["train"])]
    pos = pd.Series(np.arange(len(fit_ids)), index=fit_ids).reindex(ids_sel).to_numpy()
    assert not np.isnan(pos).any(), "selected rows must be fold-1 fit rows (folds 2-5)"
    pos = pos.astype(int)
    mats, names = [], []
    for d in (PUSH / "cache", PUSH / "loanlevel", PUSH / "lpd", PUSH / "ll2"):
        mats.append(np.asarray(np.load(d / "fold1_fit.npy", mmap_mode="r")[pos], dtype=np.float32))
        names += json.loads((d / "fold1_names.json").read_text(encoding="utf-8"))
    v2 = pd.read_parquet(PUSH / "features_v2.parquet")
    mats.insert(1, v2.reindex(ids_sel).to_numpy(np.float32))
    names = names[:len(json.loads((PUSH / "cache" / "fold1_names.json").read_text(encoding="utf-8")))] + \
        list(v2.columns) + names[len(json.loads((PUSH / "cache" / "fold1_names.json").read_text(encoding="utf-8"))):]
    del v2
    return np.hstack(mats), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="st7")
    ap.add_argument("--n-ctrl", type=int, default=2)
    ap.add_argument("--cases", choices=["hidden", "all"], default="hidden",
                    help="hidden = defaulters below the median st7 logit (pre-registered); all = every defaulter")
    a = ap.parse_args()
    t0 = time.perf_counter()
    log = lambda s: print(f"[edfd {time.perf_counter() - t0:5.0f}s] {s}", flush=True)  # noqa: E731
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y, ids = np.asarray(meta["y"]), np.asarray(meta["train_ids"])
    fold = pd.read_csv(ROOT / "data" / "processed" / "folds.csv").set_index("SK_ID_CURR").loc[ids, "fold"].to_numpy()
    from scripts.push.analyze_gap import covariates
    cov, _, _ = covariates(ids, np.asarray(meta["test_ids"]))
    cash, bb = cov.cash.to_numpy(), cov.bb.to_numpy()
    p7 = np.load(PUSH / "stack" / a.stack / "oof.npy").astype(float)
    assert np.isfinite(p7).all()
    z = sm.logit(np.clip(p7, 1e-6, 1 - 1e-6))
    D = fold != 1
    hid = z < np.median(z[D]) if a.cases == "hidden" else np.ones(len(z), bool)
    cases = np.flatnonzero(D & (y == 1) & hid)
    strata = np.where(D, fold * 4 + cash * 2 + bb, -1)
    ci, ki = match(z, y, strata, cases, n_ctrl=a.n_ctrl)
    m, K = len(ci), a.n_ctrl
    dz = z[ci] - z[ki].mean(axis=1)
    log(f"cases {len(cases)} ({a.cases} defaulters, folds 2-5); matched {m} with {K} controls; "
        f"mean |dz| {np.abs(dz).mean():.4f}; TL2 cases {int((cash & bb)[ci].sum())}")
    sel = np.r_[ci, ki.ravel()]
    ids_sel = ids[sel]

    A, a_names = pool_a(ids_sel, meta)
    log(f"pool A: {A.shape[1]} existing inputs")
    B = raw_stats(ids_sel, log=log)
    log(f"pool B: {B.shape[1]} new raw statistics")

    rows = []
    for pool, X, names in (("A", A, a_names), ("B", B.to_numpy(np.float64), list(B.columns))):
        for j, n in enumerate(names):
            v = X[:, j].astype(float)
            miss = np.isnan(v).mean()
            e, p, npair = paired_test(v, m, K, dz)
            rows.append({"pool": pool, "stat": n, "kind": "value", "effect": e, "p": p, "n_pairs": npair,
                         "missing": miss})
            if 0.02 < miss < 0.98:
                e2, p2, n2 = paired_test(np.isnan(v).astype(float), m, K, dz)
                rows.append({"pool": pool, "stat": n, "kind": "missing", "effect": e2, "p": p2, "n_pairs": n2,
                             "missing": miss})
    res = pd.DataFrame(rows)
    res["q"] = np.nan
    for pool in ("A", "B"):
        k = res.pool == pool
        res.loc[k, "q"] = bh(res.loc[k, "p"].to_numpy())
    # novelty of Pool B hits vs Pool A on the matched sample (Spearman via rank-normal scores, NaN -> 0)
    RA = np.column_stack([np.nan_to_num(rank_normal(A[:, j])) for j in range(A.shape[1])])
    RA = (RA - RA.mean(0)) / np.where(RA.std(0) > 0, RA.std(0), 1)
    res["novelty_max_abs_rho"], res["closest_existing"] = np.nan, ""
    for i in np.flatnonzero((res.pool == "B") & (res.q < 0.05)):
        v = B[res.stat[i]].to_numpy(np.float64)
        v = np.isnan(v).astype(float) if res.kind[i] == "missing" else v
        r = np.nan_to_num(rank_normal(v))
        r = (r - r.mean()) / (r.std() or 1)
        rho = np.abs(RA.T @ r) / len(r)
        res.loc[i, "novelty_max_abs_rho"] = float(rho.max())
        res.loc[i, "closest_existing"] = a_names[int(rho.argmax())]
    res = res.sort_values(["pool", "p"])
    mv = multivariate(A, B.to_numpy(np.float64), m, K)
    log("multivariate case-vs-control AUROC (pair-grouped 5-fold): " + ", ".join(f"{k} {v:.4f}" for k, v in mv.items()))
    ANA.mkdir(parents=True, exist_ok=True)
    suf = "" if a.cases == "hidden" else "_all"
    res.to_csv(ANA / f"edfd_discovery{suf}.csv", index=False)
    hits = res[(res.pool == "B") & (res.q < 0.05)]
    novel = hits[hits.novelty_max_abs_rho < 0.9]
    summ = {"stack": a.stack, "n_cases_hidden": int(len(cases)), "n_matched": int(m), "n_controls_per_case": K,
            "caliper_logit": 0.05, "mean_abs_dz": float(np.abs(dz).mean()), "tl2_cases": int((cash & bb)[ci].sum()),
            "pool_a": {"n_tests": int((res.pool == "A").sum()), "n_q05": int(((res.pool == "A") & (res.q < 0.05)).sum())},
            "pool_b": {"n_stats": int(B.shape[1]), "n_tests": int((res.pool == "B").sum()), "n_q05": int(len(hits)),
                       "n_novel": int(len(novel))},
            "p_below_005_share": {pool: float((res[res.pool == pool].p < 0.05).mean()) for pool in ("A", "B")},
            "multivariate_case_vs_control_auroc": mv,
            "novel_hits": novel.head(60).to_dict(orient="records"),
            "top_pool_a": res[res.pool == "A"].head(15).to_dict(orient="records"),
            "top_pool_b": res[res.pool == "B"].head(25).to_dict(orient="records"),
            "seconds": time.perf_counter() - t0}
    summ["cases_definition"] = a.cases
    (ANA / f"edfd_discovery{suf}.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    log(f"pool A: {summ['pool_a']['n_q05']}/{summ['pool_a']['n_tests']} tests at q < 0.05; "
        f"pool B: {summ['pool_b']['n_q05']}/{summ['pool_b']['n_tests']} at q < 0.05, {len(novel)} novel (max |rho| < 0.9)")
    print(res[res.pool == "B"].head(15)[["stat", "kind", "effect", "p", "q", "missing", "novelty_max_abs_rho",
                                         "closest_existing"]].to_string(index=False))
    print(res[res.pool == "A"].head(8)[["stat", "kind", "effect", "p", "q"]].to_string(index=False))


if __name__ == "__main__":
    main()
