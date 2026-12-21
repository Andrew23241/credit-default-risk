"""SELL: applicant-loan-merchant/product graph, one-hop cross-fitted node risk.

Every previous_application row (loan) links its applicant to a few counterparty / product
nodes (seller place, seller place x industry, product x yield x term bucket, channel x
portfolio, goods category x industry). For a fixed outer fold, node statistics are pooled
over the loans of OUTER-TRAIN applicants only:

  behavioural (label-free): share of approved loans that went bad (instalment dpd > 30 or POS
      SK_DPD_DEF > 0), refusal share, share of 'New' clients, distinct applicants (support);
  label (residual):         sum over applicants at the node of (y - p_hat) / (n_applicants + M),
      each applicant counted once per node (w = 1 / its loans at that node), where p_hat is
      an application-only LightGBM.

Cross-fitting (no row sees a statistic that contains its own label):
  * outer-train applicants with loans are split into 5 inner groups exactly as in
    src/loan_level.py (default_rng(seed).integers(0, 5, n) over the sorted unique ids that have
    a previous_application row);
  * a fit row in inner group g gets node statistics pooled over groups != g only;
  * the residual of an applicant in group h used inside group g's statistic comes from an
    application-only model trained WITHOUT groups g and h (pairwise exclusion, 10 models), so
    g's labels do not enter its own feature even through p_hat;
  * outer-valid and Kaggle-test rows get the MEAN of the 5 group statistics (each built on
    4/5 of the pool, the same density as the fit rows).
Behavioural statistics use the same group exclusion (no self-inclusion asymmetry).
Only relative offsets (DAYS_DECISION for recency weights) are used, no calendar dates.
"""
from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RAW = Path("data/raw")
LOAN_TABLE = Path("results/push/loan_tables/prev.parquet")
KEY = "SK_ID_CURR"
M_SMOOTH = 50.0
N_INNER = 5
RECENCY_DAYS = 730.0
PREFIX = "sl"
APP_PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=31, min_child_samples=100,
                  colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
                  max_bin=63, verbose=-1)
APP_ROUNDS = 300
PREV_COLS = [KEY, "NAME_CONTRACT_STATUS", "NAME_CLIENT_TYPE", "SELLERPLACE_AREA",
             "NAME_SELLER_INDUSTRY", "PRODUCT_COMBINATION", "NAME_YIELD_GROUP", "CNT_PAYMENT",
             "CHANNEL_TYPE", "NAME_PORTFOLIO", "NAME_GOODS_CATEGORY", "DAYS_DECISION"]
STR_COLS = ["NAME_CONTRACT_STATUS", "NAME_CLIENT_TYPE", "NAME_SELLER_INDUSTRY",
            "PRODUCT_COMBINATION", "NAME_YIELD_GROUP", "CHANNEL_TYPE", "NAME_PORTFOLIO",
            "NAME_GOODS_CATEGORY"]
TERM_EDGES = [0.5, 6.5, 12.5, 18.5, 24.5, 36.5]
# node type -> columns defining the node
NODE_TYPES = {
    "area": ["SELLERPLACE_AREA"],
    "areaind": ["SELLERPLACE_AREA", "NAME_SELLER_INDUSTRY"],
    "prod": ["PRODUCT_COMBINATION", "NAME_YIELD_GROUP", "term_bucket"],
    "chan": ["CHANNEL_TYPE", "NAME_PORTFOLIO"],
    "goods": ["NAME_GOODS_CATEGORY", "NAME_SELLER_INDUSTRY"],
}


# ----------------------------------------------------------------------------- data
def node_codes(p: pd.DataFrame) -> pd.DataFrame:
    """Loan frame -> one int32 node code column per node type (missing values are a node)."""
    p = p.copy()
    cnt = p["CNT_PAYMENT"].to_numpy(dtype=float)
    p["term_bucket"] = np.where(np.isnan(cnt), -1, np.digitize(np.nan_to_num(cnt), TERM_EDGES))
    for c in p.columns:                       # categoricals -> int codes (NaN -> -1, a node)
        if isinstance(p[c].dtype, pd.CategoricalDtype):
            p[c] = p[c].cat.codes
    out = pd.DataFrame(index=p.index)
    for t, cols in NODE_TYPES.items():
        out[f"node_{t}"] = p.groupby(cols, dropna=False, sort=True).ngroup().astype(np.int32)
    return out


def build_loans(prev: pd.DataFrame, beh: pd.DataFrame) -> pd.DataFrame:
    """prev: raw previous_application columns (PREV_COLS); beh: i_dpd_max, s_dpd_def_max aligned
    row by row. Returns the compact loan table used by the block."""
    st = prev["NAME_CONTRACT_STATUS"]
    approved = (st == "Approved").to_numpy()
    i_dpd = beh["i_dpd_max"].to_numpy(dtype=float)
    s_def = beh["s_dpd_def_max"].to_numpy(dtype=float)
    observed = approved & (~np.isnan(i_dpd) | ~np.isnan(s_def))
    bad = observed & ((np.nan_to_num(i_dpd) > 30) | (np.nan_to_num(s_def) > 0))
    L = pd.DataFrame({
        KEY: prev[KEY].to_numpy(np.int64),
        "t": prev["DAYS_DECISION"].to_numpy(np.float32),
        "approved": approved,
        "refused": (st == "Refused").to_numpy(),
        "new": (prev["NAME_CLIENT_TYPE"] == "New").to_numpy(),
        "observed": observed,
        "bad": bad,
    })
    nc = node_codes(prev)
    for c in nc.columns:
        L[c] = nc[c].to_numpy()
    return L


def load_loans(keep_ids=None) -> pd.DataFrame:
    prev = pd.read_csv(RAW / "previous_application.csv", usecols=PREV_COLS,
                       dtype={c: "category" for c in STR_COLS})
    beh = pd.read_parquet(LOAN_TABLE, columns=[KEY, "DAYS_DECISION", "i_dpd_max", "s_dpd_def_max"])
    assert len(beh) == len(prev)
    assert (beh[KEY].to_numpy() == prev[KEY].to_numpy()).all()
    assert np.allclose(beh["DAYS_DECISION"].to_numpy(), prev["DAYS_DECISION"].to_numpy())
    L = build_loans(prev, beh)
    del prev, beh
    if keep_ids is not None:
        L = L[np.isin(L[KEY].to_numpy(), keep_ids)].reset_index(drop=True)
    return L


def load_app(keep_ids=None):
    """application_train only (p_hat is needed for labelled applicants). Returns (X float32
    DataFrame indexed by SK_ID_CURR with categoricals as int codes, categorical column list)."""
    a = pd.read_csv(RAW / "application_train.csv")
    a = a.drop(columns=["TARGET"]).set_index(KEY)
    if keep_ids is not None:
        a = a.loc[a.index.isin(keep_ids)]
    cats = [c for c in a.columns if a[c].dtype == object]
    for c in cats:
        a[c] = a[c].astype("category").cat.codes.replace(-1, np.nan)
    return a.astype(np.float32), cats


# ----------------------------------------------------------------------------- cross-fit
def inner_groups(loan_ids, train_ids, seed, n_inner=N_INNER) -> pd.Series:
    """Same construction as src/loan_level.py: sorted unique outer-train ids with a loan."""
    tr = np.asarray(loan_ids)[np.isin(loan_ids, train_ids)]
    uniq = np.unique(tr)
    rng = np.random.default_rng(seed)
    return pd.Series(rng.integers(0, n_inner, len(uniq)), index=uniq)


def _lgb_dataset(X, y, cat_idx):
    return lgb.Dataset(X, y, categorical_feature=cat_idx, free_raw_data=False,
                       params={"max_bin": APP_PARAMS["max_bin"], "verbose": -1})


def pairwise_residuals(X, y, agrp, cat_idx, seed, n_jobs=2, n_inner=N_INNER, center=True):
    """R[a, g] = y_a - p^{-g,-h}(a) for applicant a in group h, g != h (NaN otherwise).
    p^{-g,-h} is an application-only LightGBM trained on applicants outside groups g and h
    (applicants with group -1, i.e. without loans, are always in the training pool).
    center: subtract each pair model's mean residual per holdout group (removes the global
    calibration bias of the small-ish pair models, which would otherwise add a support-driven
    artefact cnt/(cnt+M) * bias to every node value).
    Returns (R, list of holdout AUCs of the pair models)."""
    n = len(y)
    R = np.full((n, n_inner), np.nan, dtype=np.float32)
    full = _lgb_dataset(X, y.astype(np.float32), cat_idx).construct()
    aucs = []
    for g in range(n_inner):
        for h in range(g + 1, n_inner):
            tr_idx = np.flatnonzero((agrp != g) & (agrp != h))
            ho_idx = np.flatnonzero((agrp == g) | (agrp == h))
            if len(ho_idx) == 0:
                continue
            m = lgb.train({**APP_PARAMS, "seed": seed + 10 * g + h, "n_jobs": n_jobs},
                          full.subset(tr_idx), num_boost_round=APP_ROUNDS)
            p = m.predict(X[ho_idx]).astype(np.float32)
            if 0 < y[ho_idx].sum() < len(ho_idx):
                aucs.append(float(roc_auc_score(y[ho_idx], p)))
            res = y[ho_idx] - p
            ing = agrp[ho_idx] == g
            rh, rg = res[~ing], res[ing]
            if center:
                # remove the pair model's global bias, estimated on the SAME applicants whose
                # residuals enter the other group's statistic (h-labels for column g, g-labels
                # for column h): no extra label enters any statistic.
                rh = rh - rh.mean() if len(rh) else rh
                rg = rg - rg.mean() if len(rg) else rg
            R[ho_idx[~ing], g] = rh            # h-applicants, used in group g's statistic
            R[ho_idx[ing], h] = rg             # g-applicants, used in group h's statistic
    return R, aucs


def oof_phat(X, y, agrp, cat_idx, seed, n_jobs=2, n_inner=N_INNER):
    """Plain inner OOF p_hat (Step-0 diagnostic). Group -1 rows are always trained on and get
    NaN."""
    full = _lgb_dataset(X, y.astype(np.float32), cat_idx).construct()
    p = np.full(len(y), np.nan, dtype=np.float32)
    for g in range(n_inner):
        tr_idx = np.flatnonzero(agrp != g)
        ho_idx = np.flatnonzero(agrp == g)
        if len(ho_idx) == 0:
            continue
        m = lgb.train({**APP_PARAMS, "seed": seed + g, "n_jobs": n_jobs},
                      full.subset(tr_idx), num_boost_round=APP_ROUNDS)
        p[ho_idx] = m.predict(X[ho_idx])
    return p


# ----------------------------------------------------------------------------- node stats
def node_stats(node, lgrp, a_idx, R, beh, n_nodes, m=M_SMOOTH, n_inner=N_INNER):
    """Per-group node statistics from outer-train loans.

    node:  node code per outer-train loan; lgrp: inner group per loan; a_idx: row of the loan's
    applicant in R; beh: dict of boolean loan arrays (approved, observed, bad, refused, new).
    Returns dict name -> array (n_inner + 1, n_nodes); row n_inner is the mean over groups.
    """
    # one (applicant, node) pair per applicant and node: w = 1 / loans at the node
    pair = pd.DataFrame({"a": a_idx, "n": node, "g": lgrp}).drop_duplicates(["a", "n"])
    pn, pa, pg = pair["n"].to_numpy(), pair["a"].to_numpy(), pair["g"].to_numpy()
    out = {k: np.zeros((n_inner + 1, n_nodes), dtype=np.float32) for k in ("L", "B", "R", "N", "S")}
    for g in range(n_inner):
        mp = pg != g
        res = R[pa[mp], g]
        assert not np.isnan(res).any(), "missing pairwise residual"
        num = np.bincount(pn[mp], weights=res, minlength=n_nodes)
        cnt = np.bincount(pn[mp], minlength=n_nodes)
        out["L"][g] = num / (cnt + m)
        out["S"][g] = np.log1p(cnt)
        ml = lgrp != g
        nl = node[ml]
        obs = np.bincount(nl, weights=beh["observed"][ml], minlength=n_nodes)
        bad = np.bincount(nl, weights=beh["bad"][ml], minlength=n_nodes)
        nall = np.bincount(nl, minlength=n_nodes)
        ref = np.bincount(nl, weights=beh["refused"][ml], minlength=n_nodes)
        new = np.bincount(nl, weights=beh["new"][ml], minlength=n_nodes)
        pb = bad.sum() / max(obs.sum(), 1.0)
        pr = ref.sum() / max(nall.sum(), 1.0)
        pnw = new.sum() / max(nall.sum(), 1.0)
        out["B"][g] = (bad + m * pb) / (obs + m)
        out["R"][g] = (ref + m * pr) / (nall + m)
        out["N"][g] = (new + m * pnw) / (nall + m)
    for k in out:
        out[k][n_inner] = out[k][:n_inner].mean(axis=0)
    return out


def _aggregate(df, vals, applicant_ids):
    """df: KEY, t, approved, refused per loan; vals: dict col -> per-loan value array, with the
    kind encoded in the name (sl_L_*, sl_B_*, ...). Returns DataFrame indexed by applicant."""
    d = pd.DataFrame({KEY: df[KEY].to_numpy(), "t": df["t"].to_numpy()})
    w = np.exp(d["t"].to_numpy(dtype=np.float64) / RECENCY_DAYS)
    d["w"] = w
    feats = {}
    vdf = pd.DataFrame(vals, index=d.index)
    gk = d[KEY].to_numpy()
    wsum = pd.Series(w).groupby(gk).sum()
    for col in vdf.columns:
        kind, t = col.split("_")[1], col.split("_")[2]
        v = vdf[col]
        g = v.groupby(gk)
        if kind == "L":
            feats[f"{PREFIX}_L_{t}_mean"] = g.mean()
            feats[f"{PREFIX}_L_{t}_max"] = g.max()
            feats[f"{PREFIX}_L_{t}_rw"] = (v * w).groupby(gk).sum() / wsum
        elif kind in ("B", "R", "N"):
            feats[f"{PREFIX}_{kind}_{t}_rw"] = (v * w).groupby(gk).sum() / wsum
        elif kind == "S":
            feats[f"{PREFIX}_S_{t}_min"] = g.min()
    F = pd.DataFrame(feats)
    order = np.lexsort((d["t"].to_numpy(), gk))
    for flag, nm in (("approved", "lastapp"), ("refused", "lastref")):
        sel = order[df[flag].to_numpy()[order]]
        sub = vdf.iloc[sel][[c for c in vdf.columns if c.split("_")[1] == "L"]]
        last = sub.groupby(gk[sel]).last()
        for col in last.columns:
            F[f"{PREFIX}_L_{col.split('_')[2]}_{nm}"] = last[col]
    F = F[sorted(F.columns, key=feature_sort_key)]
    return F.reindex(applicant_ids)


def feature_sort_key(c):
    _, kind, t, agg = c.split("_")
    return (list(NODE_TYPES).index(t), "LBRNS".index(kind), agg)


def fold_features(loans, X_app, cat_cols, y_by_id, train_ids, valid_ids, test_ids, seed,
                  n_jobs=2, m=M_SMOOTH, n_inner=N_INNER):
    """Return (F_fit, F_valid, F_test, names, diag); rows aligned to the given id arrays.

    y_by_id must contain exactly the outer-train labels; nothing else is label-bearing."""
    t0 = time.perf_counter()
    train_ids = np.asarray(train_ids)
    ids = loans[KEY].to_numpy()
    grp = inner_groups(ids, train_ids, seed, n_inner)
    # ---- application-only pairwise residuals for outer-train applicants
    y_tr = y_by_id.reindex(train_ids).to_numpy()
    assert not np.isnan(y_tr.astype(float)).any()
    agrp = grp.reindex(train_ids).fillna(-1).to_numpy(np.int64)
    X = X_app.reindex(train_ids)[X_app.columns].to_numpy(np.float32)
    cat_idx = [X_app.columns.get_loc(c) for c in cat_cols]
    R, aucs = pairwise_residuals(X, y_tr.astype(np.float32), agrp, cat_idx, seed, n_jobs, n_inner)
    del X
    t_model = time.perf_counter() - t0
    # ---- node statistics from outer-train loans
    in_tr = np.isin(ids, train_ids)
    tr_loans = loans[in_tr]
    lgrp = tr_loans[KEY].map(grp).to_numpy(np.int64)
    pos = pd.Series(np.arange(len(train_ids)), index=train_ids)
    a_idx = tr_loans[KEY].map(pos).to_numpy(np.int64)
    beh = {k: tr_loans[k].to_numpy(np.float64) for k in ("observed", "bad", "refused", "new")}
    # loans to score: outer-train (own group's statistic) and valid/test (group mean)
    valid_ids, test_ids = np.asarray(valid_ids), np.asarray(test_ids)
    in_vt = np.isin(ids, valid_ids) | np.isin(ids, test_ids)
    score = loans[in_tr | in_vt]
    srow = np.where(np.isin(score[KEY].to_numpy(), train_ids),
                    score[KEY].map(grp).fillna(n_inner).to_numpy(np.int64), n_inner)
    vals, diag_nodes = {}, {}
    for t in NODE_TYPES:
        col = f"node_{t}"
        n_nodes = int(loans[col].max()) + 1
        st = node_stats(tr_loans[col].to_numpy(), lgrp, a_idx, R, beh, n_nodes, m, n_inner)
        sn = score[col].to_numpy()
        for k in ("L", "B", "R", "N", "S"):
            vals[f"{PREFIX}_{k}_{t}"] = st[k][srow, sn]
        sup = np.expm1(st["S"][n_inner])
        diag_nodes[t] = {"n_nodes_seen": int((sup > 0).sum()),
                         "n_nodes_support50": int((sup >= 50).sum()),
                         "L_node_sd_support50": float(st["L"][n_inner][sup >= 50].std())
                         if (sup >= 50).any() else None}
    F = _aggregate(score, vals, np.concatenate([train_ids, valid_ids, test_ids]))
    names = list(F.columns)
    A = F.to_numpy(np.float32)
    n1, n2 = len(train_ids), len(valid_ids)
    F_fit, F_va, F_te = A[:n1], A[n1:n1 + n2], A[n1 + n2:]
    j = names.index(f"{PREFIX}_L_area_mean")
    diag = {
        "pair_model_auc_mean": float(np.mean(aucs)) if aucs else None,
        "pair_model_auc_min": float(np.min(aucs)) if aucs else None,
        "n_pair_models": len(aucs),
        "coverage": {p: float((~np.isnan(Fp[:, j])).mean()) if len(Fp) else None
                     for p, Fp in (("fit", F_fit), ("valid", F_va), ("test", F_te))},
        "L_area_mean_sd": {p: float(np.nanstd(Fp[:, j])) if len(Fp) else None
                           for p, Fp in (("fit", F_fit), ("valid", F_va), ("test", F_te))},
        "nodes": diag_nodes,
        "n_outer_train_loans": int(in_tr.sum()),
        "seconds_app_models": round(t_model, 1),
        "seconds_total": round(time.perf_counter() - t0, 1),
    }
    return F_fit, F_va, F_te, names, diag


# ----------------------------------------------------------------------------- step 0
def dispersion(node, a_idx, y, p, min_support=1):
    """Pearson dispersion of node default counts (one count per applicant and node) against
    the sum of p_hat. Returns (ratio, n_nodes used)."""
    pair = pd.DataFrame({"a": a_idx, "n": node}).drop_duplicates()
    pn, pa = pair["n"].to_numpy(), pair["a"].to_numpy()
    n_nodes = int(pn.max()) + 1
    O = np.bincount(pn, weights=y[pa], minlength=n_nodes)
    E = np.bincount(pn, weights=p[pa], minlength=n_nodes)
    V = np.bincount(pn, weights=p[pa] * (1 - p[pa]), minlength=n_nodes)
    c = np.bincount(pn, minlength=n_nodes)
    use = (c >= min_support) & (V > 0)
    if not use.any():
        return float("nan"), 0
    return float(((O[use] - E[use]) ** 2 / V[use]).sum() / use.sum()), int(use.sum())
