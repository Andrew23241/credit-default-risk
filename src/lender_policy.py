"""LPD: lender-policy distillation for the CURRENT loan (no TARGET anywhere).

application_train/test carry no term (CNT_PAYMENT), price tier (NAME_YIELD_GROUP) or rate.
About 1.2M priced previous applications teach the lender's menu
(credit, annuity, goods, product, applicant basics) -> (term, yield tier, refusal); the
heads are then applied to the current application, which has the identical schema.

  T1  CNT_PAYMENT multiclass (values with >= 0.5% frequency + 'other'), Cash/Consumer rows
      with CNT_PAYMENT > 0;
  T2  NAME_YIELD_GROUP (low_action < low_normal < middle < high), Cash/Consumer, XNA dropped;
  T3  Refused vs Approved on all contract types, plus as-of prior application / refusal
      counts (prior counts go into T3 only).

Fitting is per outer fold on previous_application rows of that fold's outer-train
applicants only; early stopping uses a 5% applicant-grouped holdout inside that set.
DAYS_* are used only as durations (age at decision = (DAYS_DECISION - DAYS_BIRTH) / 365).
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.crossfit import annual, solve_rate

KEY = "SK_ID_CURR"
MENU = (6, 10, 12, 18, 24, 30, 36, 48, 60)
CONTRACT = ["Cash loans", "Consumer loans", "Revolving loans"]
SUITE = ["Unaccompanied", "Family", "Spouse, partner", "Children", "Other_A", "Other_B",
         "Group of people"]
WEEKDAY = ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"]
GENDER = ["F", "M"]
YIELD = ["low_action", "low_normal", "middle", "high"]  # ordinal 0..3
CATS = ["ctype", "suite", "weekday", "gender"]
SCHEMA = (["credit", "annuity", "goods", "credit_annuity", "goods_credit", "annuity_goods",
           "goods_missing", "hour", "age"] + CATS
          + [f"r{n}" for n in MENU] + [f"frac{n}" for n in MENU])
PRIOR = ["n_prior", "n_prior_refused", "prior_refused_share"]
APP_COLS = [KEY, "NAME_CONTRACT_TYPE", "CODE_GENDER", "AMT_CREDIT", "AMT_ANNUITY",
            "AMT_GOODS_PRICE", "NAME_TYPE_SUITE", "WEEKDAY_APPR_PROCESS_START",
            "HOUR_APPR_PROCESS_START", "DAYS_BIRTH"]
PREV_COLS = [KEY, "NAME_CONTRACT_TYPE", "AMT_ANNUITY", "AMT_CREDIT", "AMT_GOODS_PRICE",
             "NAME_TYPE_SUITE", "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START",
             "NAME_CONTRACT_STATUS", "DAYS_DECISION", "CNT_PAYMENT", "NAME_YIELD_GROUP"]
PARAMS = dict(learning_rate=0.1, num_leaves=63, min_child_samples=200, colsample_bytree=0.6,
              verbose=-1, deterministic=True, force_row_wise=True)
ROUNDS, PATIENCE, HOLDOUT, MIN_FREQ = 300, 30, 0.05, 0.005


def _code(s, vocab):
    c = pd.Categorical(s, categories=vocab).codes.astype(np.float32)
    c[c < 0] = np.nan
    return c


STR_COLS = {"NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_TYPE_SUITE", "WEEKDAY_APPR_PROCESS_START",
            "NAME_CONTRACT_STATUS", "NAME_YIELD_GROUP"}


def _read(path, cols, ids=None, chunksize=500_000):
    """usecols + category dtypes; optional applicant filter (smoke runs), read in chunks."""
    dt = {c: "category" for c in cols if c in STR_COLS}
    keep = None if ids is None else set(np.asarray(ids).tolist())
    out = []
    for c in pd.read_csv(path, usecols=cols, dtype=dt, chunksize=chunksize):
        out.append(c if keep is None else c[c[KEY].isin(keep)])
    # chunks may carry different category sets (concat -> object): re-cast once
    df = pd.concat(out, ignore_index=True)
    for c in dt:
        df[c] = df[c].astype("category")
    return df


def contract_features(df):
    """Shared schema for previous and current applications.

    df: AMT_CREDIT, AMT_ANNUITY, AMT_GOODS_PRICE, NAME_CONTRACT_TYPE, NAME_TYPE_SUITE,
    WEEKDAY_APPR_PROCESS_START, HOUR_APPR_PROCESS_START, CODE_GENDER, age (years)."""
    C = df["AMT_CREDIT"].to_numpy(np.float64)
    A = df["AMT_ANNUITY"].to_numpy(np.float64)
    G = df["AMT_GOODS_PRICE"].to_numpy(np.float64)
    Cz = np.where(C > 0, C, np.nan)
    Az = np.where(A > 0, A, np.nan)
    Gz = np.where(G > 0, G, np.nan)
    f = {"credit": C, "annuity": A, "goods": G, "credit_annuity": Cz / Az,
         "goods_credit": Gz / Cz, "annuity_goods": Az / Gz,
         "goods_missing": np.isnan(G).astype(np.float64),
         "hour": df["HOUR_APPR_PROCESS_START"].to_numpy(np.float64),
         "age": df["age"].to_numpy(np.float64),
         "ctype": _code(df["NAME_CONTRACT_TYPE"], CONTRACT),
         "suite": _code(df["NAME_TYPE_SUITE"], SUITE),
         "weekday": _code(df["WEEKDAY_APPR_PROCESS_START"], WEEKDAY),
         "gender": _code(df["CODE_GENDER"], GENDER)}
    for n in MENU:
        f[f"r{n}"] = solve_rate(C, A, n)
        x = A * n / Cz
        f[f"frac{n}"] = x - np.floor(x)
    out = pd.DataFrame(f, index=df.index)[SCHEMA].astype(np.float32)
    return out


def load_applications(raw="data/raw", ids=None):
    raw = Path(raw)
    a = pd.concat([_read(raw / "application_train.csv", APP_COLS, ids),
                   _read(raw / "application_test.csv", APP_COLS, ids)], ignore_index=True)
    a["age"] = -a["DAYS_BIRTH"] / 365.0
    return a


def _as_of_priors(prev):
    """Prior application / refusal counts strictly before each row (same-day rows excluded)."""
    d = pd.DataFrame({KEY: prev[KEY].to_numpy(), "t": prev["DAYS_DECISION"].to_numpy(),
                      "ref": (prev["NAME_CONTRACT_STATUS"] == "Refused").to_numpy(np.int64)})
    g = d.groupby([KEY, "t"], sort=True).agg(n=("ref", "size"), r=("ref", "sum"))
    cum = g.groupby(level=0).cumsum() - g
    m = d.join(cum, on=[KEY, "t"])
    n = m["n"].to_numpy(np.float32)
    r = m["r"].to_numpy(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(n > 0, r / np.maximum(n, 1), np.nan).astype(np.float32)
    return pd.DataFrame({"n_prior": n, "n_prior_refused": r, "prior_refused_share": share},
                        index=prev.index)


def build_pit_table(apps, raw="data/raw", ids=None):
    """Previous-application training table in the current-application schema.

    Returns (pit, cur, past):
      pit  one row per previous application (Cash / Consumer / Revolving) with SCHEMA + PRIOR,
           targets term / yield / status and the owner KEY;
      cur  one row per current application (DAYS_DECISION = 0) with SCHEMA + PRIOR (priors =
           all of the applicant's previous applications), indexed by KEY;
      past per-applicant observed label-free history used by the contrast features."""
    p = _read(Path(raw) / "previous_application.csv", PREV_COLS, ids)
    p = p.merge(apps[[KEY, "CODE_GENDER", "DAYS_BIRTH"]], on=KEY, how="inner")
    pri = _as_of_priors(p)
    tot = pd.DataFrame({"n_prior": p.groupby(KEY).size(),
                        "n_prior_refused": (p["NAME_CONTRACT_STATUS"] == "Refused")
                        .groupby(p[KEY]).sum()}).astype(np.float32)
    p = p[p["NAME_CONTRACT_TYPE"].isin(CONTRACT)].copy()
    pri = pri.loc[p.index]
    p["age"] = (p["DAYS_DECISION"] - p["DAYS_BIRTH"]) / 365.0
    X = contract_features(p)
    pit = pd.concat([p[[KEY]].reset_index(drop=True), X.reset_index(drop=True),
                     pri.reset_index(drop=True)], axis=1)
    pit["term"] = p["CNT_PAYMENT"].to_numpy(np.float32)
    pit["yield"] = _code(p["NAME_YIELD_GROUP"], YIELD)
    st = p["NAME_CONTRACT_STATUS"].to_numpy()
    pit["status"] = np.where(st == "Refused", 1.0, np.where(st == "Approved", 0.0, np.nan))
    pit["status"] = pit["status"].astype(np.float32)

    # observed past values (label-free) for the within-applicant contrasts
    inst = p["NAME_CONTRACT_TYPE"].isin(CONTRACT[:2]).to_numpy()
    appr = (st == "Approved") & inst & (p["CNT_PAYMENT"].to_numpy() > 0)
    rate = annual(solve_rate(p["AMT_CREDIT"].to_numpy(), p["AMT_ANNUITY"].to_numpy(),
                             p["CNT_PAYMENT"].to_numpy()))
    keys = p[KEY].to_numpy()
    past = pd.DataFrame({
        "past_rate": pd.Series(np.where(appr, rate, np.nan)).groupby(keys).mean(),
        "past_yord": pd.Series(pit["yield"].to_numpy()).groupby(keys).mean(),
        "past_refused_share": pd.Series(pit["status"].to_numpy()).groupby(keys).mean()})

    cur = apps.set_index(KEY)
    Xc = contract_features(cur)
    Xc = Xc.join(tot, how="left")
    Xc[["n_prior", "n_prior_refused"]] = Xc[["n_prior", "n_prior_refused"]].fillna(0)
    n = Xc["n_prior"].to_numpy()
    Xc["prior_refused_share"] = np.where(n > 0, Xc["n_prior_refused"] / np.maximum(n, 1),
                                         np.nan).astype(np.float32)
    Xc = Xc.astype(np.float32)
    return pit, Xc, past


# ----------------------------------------------------------------------------- fitting

def _holdout_mask(keys, seed, share=HOLDOUT):
    uniq = np.unique(keys)
    ho = np.random.default_rng(seed).random(len(uniq)) < share
    return ho[np.searchsorted(uniq, keys)]


def _train(X, y, ho, params, n_jobs, seed, cats):
    p = {**PARAMS, **params, "seed": seed, "num_threads": n_jobs}
    dtr = lgb.Dataset(X[~ho], y[~ho], categorical_feature=cats, free_raw_data=True)
    dva = lgb.Dataset(X[ho], y[ho], categorical_feature=cats, reference=dtr)
    m = lgb.train(p, dtr, num_boost_round=ROUNDS, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    return m


def _logloss(P, y):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y.astype(int)], 1e-15, 1))))


def fit_heads(pit, train_ids, seed=42, n_jobs=8):
    """Fit T1-T3 on previous applications of the given (outer-train) applicants only."""
    from sklearn.metrics import roc_auc_score

    tr = pit[pit[KEY].isin(np.asarray(train_ids)).to_numpy()]
    keys = tr[KEY].to_numpy()
    ho = _holdout_mask(keys, seed)
    inst = tr["ctype"].isin([0, 1]).to_numpy()
    diag = {"n_rows": int(len(tr)), "n_applicants": int(len(np.unique(keys))),
            "holdout_share": float(ho.mean())}
    heads = {"train_keys": np.unique(keys)}

    # T1 term
    m1 = inst & (tr["term"].to_numpy() > 0)
    term = tr.loc[m1, "term"].to_numpy()
    freq = pd.Series(term).value_counts(normalize=True)
    vals = np.sort(freq[freq >= MIN_FREQ].index.to_numpy())
    other = ~np.isin(term, vals)
    n_other = float(np.round(term[other].mean())) if other.any() else 0.0
    cls = np.where(other, len(vals), np.searchsorted(vals, term))
    tvals = np.append(vals, n_other).astype(np.float64)
    X1, h1 = tr.loc[m1, SCHEMA], ho[m1]
    t1 = _train(X1, cls, h1, dict(objective="multiclass", num_class=len(tvals)), n_jobs,
                seed, CATS)
    P = t1.predict(X1[h1], num_iteration=t1.best_iteration)
    maj = np.bincount(cls[~h1], minlength=len(tvals)).argmax()
    is_cash = X1["ctype"].to_numpy() == 0
    cash = is_cash[h1]
    maj_cash = np.bincount(cls[~h1 & is_cash], minlength=len(tvals)).argmax()
    acc = (P.argmax(1) == cls[h1])
    diag["T1"] = {"classes": tvals.tolist(), "best_iter": int(t1.best_iteration),
                  "top1_acc": float(acc.mean()), "majority_rate": float((cls[h1] == maj).mean()),
                  "top1_acc_cash": float(acc[cash].mean()) if cash.any() else None,
                  "majority_rate_cash": float((cls[h1][cash] == maj_cash).mean())
                  if cash.any() else None,
                  "logloss": _logloss(P, cls[h1])}
    heads["T1"], heads["tvals"] = t1, tvals

    # T2 yield group
    m2 = inst & np.isfinite(tr["yield"].to_numpy())
    yv = tr.loc[m2, "yield"].to_numpy().astype(int)
    X2, h2 = tr.loc[m2, SCHEMA], ho[m2]
    t2 = _train(X2, yv, h2, dict(objective="multiclass", num_class=4), n_jobs, seed + 1, CATS)
    P2 = t2.predict(X2[h2], num_iteration=t2.best_iteration)
    prior = np.bincount(yv[~h2], minlength=4) / max((~h2).sum(), 1)
    diag["T2"] = {"best_iter": int(t2.best_iteration), "logloss": _logloss(P2, yv[h2]),
                  "prior_logloss": _logloss(np.tile(prior, (h2.sum(), 1)), yv[h2]),
                  "acc": float((P2.argmax(1) == yv[h2]).mean())}
    heads["T2"] = t2

    # T3 refusal, on priced rows only: ~16% of refused Cash rows carry AMT_CREDIT = 0 /
    # AMT_ANNUITY = NaN (refused before pricing), a recording artefact that every current
    # application lacks; training on it would teach "unpriced -> refused" and skew the
    # holdout AUROC without transferring to the scored population.
    priced = (tr["credit"].to_numpy() > 0) & (tr["annuity"].to_numpy() > 0)
    m3 = np.isfinite(tr["status"].to_numpy()) & priced
    diag["T3_unpriced_dropped"] = int((np.isfinite(tr["status"].to_numpy()) & ~priced).sum())
    ys = tr.loc[m3, "status"].to_numpy().astype(int)
    X3, h3 = tr.loc[m3, SCHEMA + PRIOR], ho[m3]
    t3 = _train(X3, ys, h3, dict(objective="binary"), n_jobs, seed + 2, CATS)
    p3 = t3.predict(X3[h3], num_iteration=t3.best_iteration)
    diag["T3"] = {"best_iter": int(t3.best_iteration), "auroc": float(roc_auc_score(ys[h3], p3)),
                  "refused_rate": float(ys.mean())}
    heads["T3"] = t3
    return heads, diag


# ----------------------------------------------------------------------------- scoring

NAMES = ["lpd_t_p1", "lpd_t_p2", "lpd_t_p3", "lpd_t_p_short", "lpd_t_p_long", "lpd_t_exp",
         "lpd_t_argmax", "lpd_t_entropy", "lpd_t_p_infeasible", "lpd_rate_argmax",
         "lpd_rate_exp", "lpd_rate_sd", "lpd_y_p_low_action", "lpd_y_p_low_normal",
         "lpd_y_p_middle", "lpd_y_p_high", "lpd_y_ord", "lpd_p_refused",
         "lpd_d_rate_past", "lpd_d_yord_past", "lpd_d_refused_past"]


def score_current(heads, cur, past, ids):
    """lpd features for the applicants `ids` (rows of cur indexed by KEY) -> DataFrame."""
    ids = np.asarray(ids)
    X = cur.reindex(ids)
    F = np.full((len(ids), len(NAMES)), np.nan)
    col = {c: j for j, c in enumerate(NAMES)}
    if len(ids) == 0:
        return pd.DataFrame(F, index=pd.Index(ids, name=KEY), columns=NAMES, dtype=np.float32)
    ct = X["ctype"].to_numpy()
    inst = (ct == 0) | (ct == 1)  # T1/T2 outputs stay NaN for revolving loans
    if inst.any():
        Xi = X.loc[inst, SCHEMA]
        tv = heads["tvals"]
        P = heads["T1"].predict(Xi, num_iteration=heads["T1"].best_iteration)
        srt = -np.sort(-P, axis=1)
        R = annual(solve_rate(Xi["credit"].to_numpy()[:, None],
                              Xi["annuity"].to_numpy()[:, None], tv[None, :]))
        feas = np.isfinite(R)
        w = P * feas
        ws = w.sum(1)
        R0 = np.nan_to_num(R)
        with np.errstate(invalid="ignore", divide="ignore"):
            rexp = np.where(ws > 0, (w * R0).sum(1) / ws, np.nan)
            rsd = np.sqrt(np.where(ws > 0, (w * (R0 - rexp[:, None]) ** 2).sum(1) / ws, np.nan))
        am = P.argmax(1)
        t = {"lpd_t_p1": srt[:, 0],
             "lpd_t_p2": srt[:, 1] if P.shape[1] > 1 else np.nan,
             "lpd_t_p3": srt[:, 2] if P.shape[1] > 2 else np.nan,
             "lpd_t_p_short": P[:, tv <= 12].sum(1), "lpd_t_p_long": P[:, tv >= 36].sum(1),
             "lpd_t_exp": P @ tv, "lpd_t_argmax": tv[am],
             "lpd_t_entropy": -(P * np.log(np.clip(P, 1e-12, 1))).sum(1),
             "lpd_t_p_infeasible": (P * ~feas).sum(1),
             "lpd_rate_argmax": R[np.arange(len(am)), am], "lpd_rate_exp": rexp,
             "lpd_rate_sd": rsd}
        P2 = heads["T2"].predict(Xi, num_iteration=heads["T2"].best_iteration)
        for j, nm in enumerate(YIELD):
            t[f"lpd_y_p_{nm}"] = P2[:, j]
        t["lpd_y_ord"] = P2 @ np.arange(4.0)
        for c, v in t.items():
            F[inst, col[c]] = v
    known = np.isin(ids, cur.index.to_numpy())
    if known.any():
        F[known, col["lpd_p_refused"]] = heads["T3"].predict(
            X.loc[known, SCHEMA + PRIOR], num_iteration=heads["T3"].best_iteration)
    pa = past.reindex(ids)
    F[:, col["lpd_d_rate_past"]] = F[:, col["lpd_rate_exp"]] - pa["past_rate"].to_numpy()
    F[:, col["lpd_d_yord_past"]] = F[:, col["lpd_y_ord"]] - pa["past_yord"].to_numpy()
    F[:, col["lpd_d_refused_past"]] = (F[:, col["lpd_p_refused"]]
                                       - pa["past_refused_share"].to_numpy())
    return pd.DataFrame(F.astype(np.float32), index=pd.Index(ids, name=KEY), columns=NAMES)
