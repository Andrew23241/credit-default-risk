"""LPD2: lender-policy distillation v2 (no TARGET anywhere), block 'lpd2'.

The current application (application_train / _test) lacks several contract attributes that
previous_application records. Heads trained on previous applications of the fold's
outer-train applicants predict them for the current application from the shared schema of
src.lender_policy (amounts, ratios, implied rates per menu term, contract type, suite,
weekday / hour, age at decision, gender, as-of prior application / refusal counts):

  ins   NFLAG_INSURED_ON_APPROVAL                       binary
  xsell NAME_PRODUCT_TYPE x-sell (1) vs walk-in (0)     binary
  chan  CHANNEL_TYPE                                    multiclass (fixed vocabulary + other)
  sell  NAME_SELLER_INDUSTRY                            multiclass (fixed vocabulary + other)
  comb  PRODUCT_COMBINATION                             multiclass (fixed vocabulary + other)
  gap   DAYS_FIRST_DUE - DAYS_DECISION (days, a duration; 365243 sentinel / NaN dropped,
        clipped to [0, 365])                            regression (L2)

Training rows: APPROVED, PRICED (AMT_CREDIT > 0 and AMT_ANNUITY > 0) previous applications of
type Cash or Revolving -- the only contract types current applications have (current loans
are disbursed, priced contracts). Two requested heads are not built because their target is
degenerate on that population (checked on the full previous_application table):
NAME_GOODS_CATEGORY is XNA for 100 % of approved Cash and 99.6 % of approved Revolving rows,
and RATE_DOWN_PAYMENT is missing for 89 % of approved Cash rows and exactly 0 where present.

Leakage protocol per outer fold k (TARGET is never read):
  * heads are trained only on previous applications of the fold's outer-train ("fit")
    applicants; early stopping uses a 5 % applicant-grouped holdout inside each training set;
  * fit applicants are scored by INNER cross-fitted heads (5 inner groups by applicant,
    src.crossfit.inner_groups): the head that scores an applicant's current application never
    saw that applicant's own previous contracts, as is the case for valid / test applicants;
  * valid and Kaggle-test applicants are scored by the heads trained on all fit applicants.
Contrasts compare the predicted attribute with the applicant's own past approved
Cash / Revolving contracts (observed, label-free).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import lender_policy as lp
from src.crossfit import inner_groups

KEY = lp.KEY
CUR_TYPES = ["Cash loans", "Revolving loans"]
FEATS = lp.SCHEMA + lp.PRIOR
GAP_MAX = 365.0
SENTINEL = 365000.0
PREFIX = "lpd2"

# fixed vocabularies (levels with >= 0.5 % share among approved priced Cash / Revolving
# previous applications; everything else -> 'other')
VOCAB = {
    "chan": ["Credit and cash offices", "Country-wide", "AP+ (Cash loan)", "Contact center",
             "Regional / Local", "Stone", "Channel of corporate sales"],
    "sell": ["XNA", "Consumer electronics", "Connectivity"],
    "comb": ["Cash X-Sell: low", "Cash X-Sell: middle", "Cash X-Sell: high", "Cash Street: low",
             "Cash Street: middle", "Cash Street: high", "Card Street", "Card X-Sell"],
}
SOURCE = {"chan": "CHANNEL_TYPE", "sell": "NAME_SELLER_INDUSTRY", "comb": "PRODUCT_COMBINATION"}
BINARY = ["ins", "xsell"]
MULTI = ["chan", "sell", "comb"]
REGRESSION = ["gap"]
HEADS = BINARY + MULTI + REGRESSION

PREV_COLS = [KEY, "NAME_CONTRACT_TYPE", "AMT_ANNUITY", "AMT_CREDIT", "AMT_GOODS_PRICE",
             "NAME_TYPE_SUITE", "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START",
             "NAME_CONTRACT_STATUS", "DAYS_DECISION", "NFLAG_INSURED_ON_APPROVAL",
             "NAME_PRODUCT_TYPE", "CHANNEL_TYPE", "NAME_SELLER_INDUSTRY", "PRODUCT_COMBINATION",
             "DAYS_FIRST_DUE"]
STR_COLS = {"NAME_CONTRACT_TYPE", "NAME_TYPE_SUITE", "WEEKDAY_APPR_PROCESS_START",
            "NAME_CONTRACT_STATUS", "NAME_PRODUCT_TYPE", "CHANNEL_TYPE", "NAME_SELLER_INDUSTRY",
            "PRODUCT_COMBINATION"}


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def class_names(head):
    return [_slug(v) for v in VOCAB[head]] + ["other"]


# 'other' probability columns not emitted: on the full table 'other' is 23 of 408,746 training
# rows for chan and 0 for comb, so those columns are constant up to ~1e-5 (they still enter
# entropy / tv_past / p_last through the full probability vector).
NO_OTHER_COL = {"chan", "comb"}


def out_class_names(head):
    return [c for c in class_names(head) if not (c == "other" and head in NO_OTHER_COL)]


def names():
    out = []
    for h in BINARY:
        out += [f"{PREFIX}_{h}_p", f"{PREFIX}_{h}_d_past"]
    for h in MULTI:
        out += [f"{PREFIX}_{h}_p_{c}" for c in out_class_names(h)]
        out += [f"{PREFIX}_{h}_entropy", f"{PREFIX}_{h}_tv_past", f"{PREFIX}_{h}_p_last"]
    out += [f"{PREFIX}_gap_pred", f"{PREFIX}_gap_d_past"]
    return out


NAMES = names()


def _read(path, cols, ids=None, chunksize=500_000):
    dt = {c: "category" for c in cols if c in STR_COLS}
    keep = None if ids is None else set(np.asarray(ids).tolist())
    out = []
    for c in pd.read_csv(path, usecols=cols, dtype=dt, chunksize=chunksize):
        out.append(c if keep is None else c[c[KEY].isin(keep)])
    df = pd.concat(out, ignore_index=True)
    for c in dt:
        df[c] = df[c].astype("category")
    return df


def _encode(s, head):
    """Category strings -> class index (vocab order, 'other' last); NaN stays NaN."""
    v = VOCAB[head]
    s = pd.Series(np.asarray(s, dtype=object))
    code = pd.Categorical(s, categories=v).codes.astype(np.float32)
    code[(code < 0) & s.notna().to_numpy()] = len(v)
    code[code < 0] = np.nan
    return code


def build_tables(apps, raw="data/raw", ids=None):
    """Returns (rows, cur):

      rows one row per approved priced Cash / Revolving previous application with FEATS, the
           owner KEY, the decision time t (DAYS_DECISION, for ordering only) and the head
           targets ins / xsell / chan / sell / comb (class index) / gap;
      cur  one row per current application with FEATS, indexed by KEY (priors = all of the
           applicant's previous applications), exactly as src.lender_policy.build_pit_table."""
    p = _read(Path(raw) / "previous_application.csv", PREV_COLS, ids)
    p = p.merge(apps[[KEY, "CODE_GENDER", "DAYS_BIRTH"]], on=KEY, how="inner")
    pri = lp._as_of_priors(p)
    tot = pd.DataFrame({"n_prior": p.groupby(KEY).size(),
                        "n_prior_refused": (p["NAME_CONTRACT_STATUS"] == "Refused")
                        .groupby(p[KEY]).sum()}).astype(np.float32)
    keep = (p["NAME_CONTRACT_TYPE"].isin(CUR_TYPES).to_numpy()
            & (p["NAME_CONTRACT_STATUS"] == "Approved").to_numpy()
            & (p["AMT_CREDIT"].to_numpy() > 0) & (p["AMT_ANNUITY"].to_numpy() > 0))
    p, pri = p[keep].copy(), pri[keep]
    p["age"] = (p["DAYS_DECISION"] - p["DAYS_BIRTH"]) / 365.0
    X = lp.contract_features(p)
    rows = pd.concat([p[[KEY]].reset_index(drop=True), X.reset_index(drop=True),
                      pri.reset_index(drop=True)], axis=1)
    rows["t"] = p["DAYS_DECISION"].to_numpy(np.float32)
    rows["ins"] = p["NFLAG_INSURED_ON_APPROVAL"].to_numpy(np.float32)
    pt = p["NAME_PRODUCT_TYPE"].astype(object).to_numpy()
    rows["xsell"] = np.where(pt == "x-sell", 1.0, np.where(pt == "walk-in", 0.0, np.nan)
                             ).astype(np.float32)
    for h in MULTI:
        rows[h] = _encode(p[SOURCE[h]], h)
    fd = p["DAYS_FIRST_DUE"].to_numpy(np.float64)
    gap = fd - p["DAYS_DECISION"].to_numpy(np.float64)
    ok = np.isfinite(fd) & (fd < SENTINEL)
    rows["gap"] = np.where(ok, np.clip(gap, 0.0, GAP_MAX), np.nan).astype(np.float32)

    cur = apps.set_index(KEY)
    Xc = lp.contract_features(cur).join(tot, how="left")
    Xc[["n_prior", "n_prior_refused"]] = Xc[["n_prior", "n_prior_refused"]].fillna(0)
    n = Xc["n_prior"].to_numpy()
    Xc["prior_refused_share"] = np.where(n > 0, Xc["n_prior_refused"] / np.maximum(n, 1),
                                         np.nan).astype(np.float32)
    return rows, Xc[FEATS].astype(np.float32)


def past_profile(rows):
    """Per-applicant observed history (label-free) for the contrasts, indexed by KEY."""
    keys = rows[KEY].to_numpy()
    out = {}
    for h in BINARY + REGRESSION:
        out[f"past_{h}"] = pd.Series(rows[h].to_numpy(np.float64)).groupby(keys).mean()
    srt = rows.sort_values([KEY, "t"], kind="mergesort")
    for h in MULTI:
        K = len(VOCAB[h]) + 1
        c = rows[h].to_numpy()
        ok = np.isfinite(c)
        oh = pd.DataFrame(np.eye(K)[c[ok].astype(int)], index=keys[ok])
        sh = oh.groupby(level=0).mean()
        for j in range(K):
            out[f"past_{h}_q{j}"] = sh[j]
        s = srt[np.isfinite(srt[h].to_numpy())]
        out[f"past_{h}_last"] = s.groupby(KEY)[h].last()
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- fitting

def _spec(h):
    if h in BINARY:
        return dict(objective="binary")
    if h in MULTI:
        return dict(objective="multiclass", num_class=len(VOCAB[h]) + 1)
    return dict(objective="regression")


def fit_heads(rows, train_ids, seed=42, n_jobs=4, with_diag=False):
    """Train all heads on previous applications of the given applicants only."""
    tr = rows[rows[KEY].isin(np.asarray(train_ids)).to_numpy()]
    keys = tr[KEY].to_numpy()
    ho = lp._holdout_mask(keys, seed)
    heads, diag = {"train_keys": np.unique(keys)}, {"n_rows": int(len(tr)),
                                                   "n_applicants": int(len(np.unique(keys)))}
    for i, h in enumerate(HEADS):
        y = tr[h].to_numpy()
        m = np.isfinite(y)
        X, yy, hh = tr.loc[m, FEATS], y[m], ho[m]
        if h in MULTI:
            yy = yy.astype(int)
        model = lp._train(X, yy, hh, _spec(h), n_jobs, seed + 10 * i, lp.CATS)
        heads[h] = model
        if with_diag:
            diag[h] = _head_diag(h, model, X[hh], yy[hh], yy[~hh])
            diag[h]["n_rows"] = int(m.sum())
    return heads, diag


def _head_diag(h, model, Xh, yh, ytr):
    from sklearn.metrics import roc_auc_score

    P = model.predict(Xh, num_iteration=model.best_iteration)
    d = {"best_iter": int(model.best_iteration), "n_holdout": int(len(yh))}
    if h in BINARY:
        d["holdout_auroc"] = (float(roc_auc_score(yh, P)) if len(np.unique(yh)) == 2 else None)
        d["base_rate"] = float(ytr.mean())
    elif h in MULTI:
        K = P.shape[1]
        prior = np.bincount(ytr, minlength=K) / max(len(ytr), 1)
        d["logloss"] = lp._logloss(P, yh)
        d["prior_logloss"] = lp._logloss(np.tile(np.clip(prior, 1e-6, 1), (len(yh), 1)), yh)
        d["acc"] = float((P.argmax(1) == yh).mean())
        d["majority_rate"] = float((yh == prior.argmax()).mean())
    else:
        d["rmse"] = float(np.sqrt(np.mean((P - yh) ** 2)))
        d["const_rmse"] = float(np.sqrt(np.mean((ytr.mean() - yh) ** 2)))
        d["mean_target"] = float(ytr.mean())
    return d


# ----------------------------------------------------------------------------- scoring

def _predict(heads, X):
    out = {}
    for h in HEADS:
        out[h] = heads[h].predict(X, num_iteration=heads[h].best_iteration)
    return out


def assemble(pred, past, ids):
    """Raw head predictions for ids (rows aligned) -> lpd2 feature matrix (len(ids), NAMES)."""
    ids = np.asarray(ids)
    pa = past.reindex(ids)
    cols = {}
    for h in BINARY:
        cols[f"{PREFIX}_{h}_p"] = pred[h]
        cols[f"{PREFIX}_{h}_d_past"] = pred[h] - pa[f"past_{h}"].to_numpy()
    for h in MULTI:
        P = np.asarray(pred[h]).reshape(len(ids), -1)
        K = P.shape[1]
        for j, c in enumerate(class_names(h)):
            cols[f"{PREFIX}_{h}_p_{c}"] = P[:, j]
        cols[f"{PREFIX}_{h}_entropy"] = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
        Q = pa[[f"past_{h}_q{j}" for j in range(K)]].to_numpy()
        cols[f"{PREFIX}_{h}_tv_past"] = 0.5 * np.abs(P - Q).sum(1)  # NaN without history
        last = pa[f"past_{h}_last"].to_numpy()
        okl = np.isfinite(last)
        pl = np.full(len(ids), np.nan)
        pl[okl] = P[np.flatnonzero(okl), last[okl].astype(int)]
        cols[f"{PREFIX}_{h}_p_last"] = pl
    cols[f"{PREFIX}_gap_pred"] = pred["gap"]
    cols[f"{PREFIX}_gap_d_past"] = pred["gap"] - pa["past_gap"].to_numpy()
    F = np.column_stack([np.asarray(cols[n], dtype=np.float64) for n in NAMES])
    return F.astype(np.float32)


def _empty_pred(n):
    out = {h: np.zeros(n) for h in BINARY + REGRESSION}
    for h in MULTI:
        out[h] = np.zeros((n, len(VOCAB[h]) + 1))
    return out


def fold_features(rows, cur, past, fit_ids, valid_ids, test_ids, seed=42, n_jobs=4,
                  n_inner=5, log=None):
    """(F_fit, F_valid, F_test, diag) for one outer fold; see the module docstring."""
    fit_ids, valid_ids, test_ids = (np.asarray(x) for x in (fit_ids, valid_ids, test_ids))
    heads, diag = fit_heads(rows, fit_ids, seed=seed, n_jobs=n_jobs, with_diag=True)
    used = heads["train_keys"]
    held = np.concatenate([valid_ids, test_ids])
    diag["train_ids_outside_fit"] = int((~np.isin(used, fit_ids)).sum())
    diag["train_ids_in_valid_or_test"] = int(np.isin(used, held).sum())
    F_out = []
    for ids in (valid_ids, test_ids):
        pred = _predict(heads, cur.reindex(ids)) if len(ids) else _empty_pred(0)
        F_out.append(assemble(pred, past, ids))
    del heads
    if log:
        log("full-fold heads done")

    # inner cross-fit for fit applicants: group by applicant over the fit ids
    g = inner_groups(fit_ids, seed=seed, n_inner=n_inner)
    row_ids = rows[KEY].to_numpy()
    in_fit = np.isin(row_ids, fit_ids)
    pred_fit = _empty_pred(len(fit_ids))
    diag["inner"] = []
    for j in range(n_inner):
        train_j = fit_ids[g != j]
        score_j = fit_ids[g == j]
        hj, _ = fit_heads(rows, train_j, seed=seed + 1000 * (j + 1), n_jobs=n_jobs)
        own = int(np.isin(hj["train_keys"], score_j).sum())
        if own:
            raise AssertionError(f"inner group {j}: {own} scored applicants trained the head")
        sel = np.flatnonzero(g == j)
        pj = _predict(hj, cur.reindex(score_j))
        for h in HEADS:
            pred_fit[h][sel] = pj[h]
        diag["inner"].append({"group": j, "n_scored": int(len(score_j)),
                              "n_train_rows": int((in_fit & np.isin(row_ids, train_j)).sum()),
                              "own_rows_in_training": own,
                              "best_iter": {h: int(hj[h].best_iteration) for h in HEADS}})
        del hj
        if log:
            log(f"inner group {j} done")
    F_fit = assemble(pred_fit, past, fit_ids)
    return F_fit, F_out[0], F_out[1], diag
