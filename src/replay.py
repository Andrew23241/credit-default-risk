"""Historical replay (RPL): surrogate-default model on past Home Credit loans' OWN outcomes.

Per outer fold k (TARGET is never used to fit anything here):
  * the replay model is trained only on labelled past loans (src/pit_history label) of the
    fold's outer-train applicants, with fixed parameters (no tuning, no early stopping);
  * outer-train applicants are split into 5 inner groups (default_rng(seed).integers(0, 5, n) over
    their sorted unique SK_ID_CURR; seed = 42 + k as in src/loan_level). Every row of an applicant
    in group g (its labelled past loans, its running loans and its d = 0 row) is scored by the
    model that never saw group g's loans; outer-valid and Kaggle-test applicants are scored by
    the model fitted on all outer-train loans.
Two heads share the same training loans, groups and cross-fit: the FULL head (all term features)
scores the past loans (surprise residuals, running loans); the D0 head (features_d0: history,
demographics and the terms that also exist on the current application, term imputed label-free)
gives the d = 0 transfer score, so no prev-only term is NaN-extrapolated at d = 0.
Block 'rp' aggregates per applicant: the d = 0 transfer logit, surprise residuals y - p on
labelled past loans, and the expected delinquency of still-running loans. Optional block 'dec'
does the same for a refusal-imitation model (Refused vs Approved past applications).
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

KEY = "SK_ID_CURR"
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=500,
              colsample_bytree=0.5, subsample=0.8, subsample_freq=1, verbose=-1)
ROUNDS = 600
N_INNER = 5
SURPRISE_W_DAYS = 730.0
UNEXP_BAD_P, UNEXP_GOOD_P = 0.05, 0.30
UNEXP_REFUSED_P = 0.10


def inner_groups(train_ids, seed, n_inner=N_INNER):
    uniq = np.unique(np.asarray(train_ids))
    return pd.Series(np.random.default_rng(seed).integers(0, n_inner, len(uniq)), index=uniq)


def lgb_fit(X, y, seed, n_jobs, rounds=ROUNDS):
    d = lgb.Dataset(X, y, free_raw_data=True, params={"verbose": -1})
    return lgb.train({**PARAMS, "seed": seed, "n_jobs": n_jobs}, d, num_boost_round=rounds)


def crossfit_logits(X, y, row_group, score_mask, seed, n_jobs, fit_fn=None, rounds=ROUNDS,
                    n_inner=N_INNER):
    """Cross-fitted raw scores.

    X: (n, p) float32; y: (n,) label with NaN = unlabelled; row_group: inner group of the row's
    applicant (0..n_inner-1 for outer-train applicants, -1 otherwise); score_mask: rows to score.
    Train rows = labelled rows of outer-train applicants. Returns (logit, info).
    """
    fit_fn = fit_fn or (lambda Xf, yf, s: lgb_fit(Xf, yf, s, n_jobs, rounds))
    logit = np.full(len(y), np.nan, np.float32)
    lab = ~np.isnan(y) & (row_group >= 0)
    info = {"n_train_rows": int(lab.sum()), "prevalence": float(y[lab].mean()) if lab.any() else None,
            "fit_seconds": []}
    for g in range(n_inner):
        t = time.perf_counter()
        fit = lab & (row_group != g)
        m = fit_fn(X[fit], y[fit], seed + g)
        sc = score_mask & (row_group == g)
        if sc.any():
            logit[sc] = m.predict(X[sc], raw_score=True)
        info["fit_seconds"].append(round(time.perf_counter() - t, 1))
    t = time.perf_counter()
    full = fit_fn(X[lab], y[lab], seed + 99)
    sc = score_mask & (row_group < 0)
    if sc.any():
        logit[sc] = full.predict(X[sc], raw_score=True)
    info["fit_seconds"].append(round(time.perf_counter() - t, 1))
    oof = lab & score_mask
    info["inner_oof_auc"] = _auc(y[oof], logit[oof])
    ho = ~np.isnan(y) & (row_group < 0) & score_mask
    info["holdout_auc_nontrain_applicants"] = _auc(y[ho], logit[ho])
    return logit, info


def _auc(y, s):
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return None
    return round(float(roc_auc_score(y, s)), 4)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def _last_by_time(cur, d, v):
    df = pd.DataFrame({KEY: cur, "d": d, "v": v}).sort_values([KEY, "d"], kind="stable")
    return df.groupby(KEY, sort=False)["v"].last()


def aggregate_rp(pit, logit):
    """Per-applicant 'rp' features (index SK_ID_CURR, every applicant that has a d = 0 row)."""
    cur = pit[KEY].to_numpy()
    d = pit["d"].to_numpy(np.float64)
    is_app = pit["is_app"].to_numpy() == 1
    y = pit["y_loan"].to_numpy(np.float64)
    run = pit["running"].to_numpy() == 1
    p = _sig(logit)
    out = pd.DataFrame(index=pd.Index(cur[is_app], name=KEY))
    out["rp_d0_logit"] = pd.Series(logit[is_app], index=cur[is_app])
    lab = ~np.isnan(y) & ~is_app
    r = y[lab] - p[lab]
    L = pd.DataFrame({KEY: cur[lab], "r": r, "w": r * np.exp(d[lab] / SURPRISE_W_DAYS), "y": y[lab],
                      "p": p[lab], "bad": (y[lab] == 1) & (p[lab] < UNEXP_BAD_P),
                      "good": (y[lab] == 0) & (p[lab] > UNEXP_GOOD_P)})
    g = L.groupby(KEY)
    agg = pd.DataFrame({"rp_sur_mean": g["r"].mean(), "rp_sur_sum": g["r"].sum(),
                        "rp_sur_wsum": g["w"].sum(),
                        "rp_sur_last": _last_by_time(cur[lab], d[lab], r),
                        "rp_n_lab": g.size(), "rp_y_mean": g["y"].mean(), "rp_p_mean": g["p"].mean(),
                        "rp_n_unexp_bad": g["bad"].sum(), "rp_n_unexp_good": g["good"].sum()})
    out = out.join(agg, how="left")
    R = pd.DataFrame({KEY: cur[run], "p": p[run]}).groupby(KEY)["p"]
    out = out.join(pd.DataFrame({"rp_run_p_max": R.max(), "rp_run_p_mean": R.mean(), "rp_run_n": R.size()}),
                   how="left")
    for c in ("rp_sur_sum", "rp_sur_wsum", "rp_n_lab", "rp_n_unexp_bad", "rp_n_unexp_good", "rp_run_n"):
        out[c] = out[c].fillna(0)
    return out.astype(np.float32)


def aggregate_dec(pit, logit):
    """Per-applicant 'dec' features: refusal propensity at d = 0 and refusal surprise residuals."""
    cur = pit[KEY].to_numpy()
    d = pit["d"].to_numpy(np.float64)
    is_app = pit["is_app"].to_numpy() == 1
    st = pit["status"].to_numpy()
    p = _sig(logit)
    out = pd.DataFrame(index=pd.Index(cur[is_app], name=KEY))
    out["dc_d0_logit"] = pd.Series(logit[is_app], index=cur[is_app])
    m = np.isin(st, (0, 1)) & ~is_app
    yr = (st[m] == 1).astype(np.float64)
    r = yr - p[m]
    L = pd.DataFrame({KEY: cur[m], "r": r, "ux": (yr == 1) & (p[m] < UNEXP_REFUSED_P)})
    g = L.groupby(KEY)
    agg = pd.DataFrame({"dc_res_mean": g["r"].mean(), "dc_res_sum": g["r"].sum(),
                        "dc_res_last": _last_by_time(cur[m], d[m], r),
                        "dc_n_unexp_refused": g["ux"].sum(), "dc_n": g.size()})
    out = out.join(agg, how="left")
    for c in ("dc_res_sum", "dc_n_unexp_refused", "dc_n"):
        out[c] = out[c].fillna(0)
    return out.astype(np.float32)


def fold_block(pit, feats, arm, train_ids, seed, n_jobs, fit_fn=None, rounds=ROUNDS, feats_d0=None):
    """Return (per-applicant DataFrame, info) for arm 'rp' or 'dec' for one outer fold.

    feats_d0: optional feature list of the d = 0 head (scores only the d = 0 rows); None = the
    full head scores every row."""
    grp = inner_groups(train_ids, seed)
    cur = pit[KEY].to_numpy()
    row_group = grp.reindex(cur).fillna(-1).to_numpy(np.int64)
    is_app = pit["is_app"].to_numpy() == 1
    if arm == "rp":
        y = pit["y_loan"].to_numpy(np.float64)
        score = is_app | ~np.isnan(y) | (pit["running"].to_numpy() == 1)
    elif arm == "dec":
        st = pit["status"].to_numpy()
        y = np.where(np.isin(st, (0, 1)) & ~is_app, (st == 1).astype(np.float64), np.nan)
        score = is_app | ~np.isnan(y)
    else:
        raise ValueError(arm)
    X = pit[feats].to_numpy(np.float32)
    s_full = score if feats_d0 is None else score & ~is_app
    logit, info = crossfit_logits(X, y, row_group, s_full, seed, n_jobs, fit_fn=fit_fn, rounds=rounds)
    del X
    if feats_d0 is not None:
        X = pit[feats_d0].to_numpy(np.float32)
        # the d0 head also scores labelled loans, only for its sanity AUC (not used in features)
        l0, i0 = crossfit_logits(X, y, row_group, is_app | ~np.isnan(y), seed + 500, n_jobs,
                                 fit_fn=fit_fn, rounds=rounds)
        del X
        logit[is_app] = l0[is_app]
        info.update({f"d0head_{k}": v for k, v in i0.items() if k != "n_train_rows" and k != "prevalence"})
    agg = aggregate_rp(pit, logit) if arm == "rp" else aggregate_dec(pit, logit)
    return agg, info
