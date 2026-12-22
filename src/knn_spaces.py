"""Block 'knn2': cross-fitted neighbour target means in three new similarity spaces.

U1's ``neighbors_target_mean_500`` (src/preprocessing.py, FoldAdvancedFeatureEngineer) is the
default rate of the 500 nearest training rows in a space of EXT_SOURCE_1..3 and
CREDIT_ANNUITY_RATIO (median impute + RobustScaler). knn2 asks the same question in spaces
built from other information:

  pp  pricing / policy:  lender-policy distillation outputs (lpd_t_exp, lpd_rate_exp,
      lpd_y_ord, lpd_p_refused + one "lpd undefined" flag), log credit, log annuity,
      credit / annuity, goods / credit, age, EXT_SOURCE_1..3                 (13 dims)
  hb  history behaviour: 20 history aggregates from features_v2 chosen by a fixed,
      label-free rule (highest non-missing coverage on the fold's outer-train rows among
      HB_CANDIDATES, ties in list order), rank-gauss                          (20 dims)
  ls  loan-level score:  the 12 ll block columns (cross-fitted loan-level logit aggregates)
      + v2 loan counts (active bureau loans, running previous loans, POS loans)  (15 dims)

Every space is standardised with statistics fitted on the fold's outer-train rows only
(median impute, z-score, clip to +-5; rank-gauss for hb, NaN -> 0 = the median).

Per space and k in KS = (50, 500):
  knn2_<sp>_m<k>  mean TARGET of the k nearest outer-train neighbours
  knn2_<sp>_d<k>  euclidean distance to the k-th neighbour (label-free density)

Leakage protocol (crossfit_knn):
  * fit (outer-train) rows are split into N_INNER applicant groups (crossfit.inner_groups,
    seed 42 + outer fold, as loan_level); a row of group g only sees neighbours among the
    outer-train rows of the other groups, so neither its own label nor any label of its
    group enters its value (self is excluded by construction);
  * valid / test rows ("all" mode, the default) see all outer-train rows. Their reference
    set is 1/(1-1/N_INNER) = 1.25x larger, so the distance column is read at the
    rank-matched neighbour round(k * n_ref_held / mean n_ref_fit) (same expected radius
    as the fit rows); the target mean uses the k nearest as specified;
  * "complement" mode (option) instead gives each held row a seeded pseudo-group and uses
    exactly the fit rows' reference sets (perfect fit / held parity, 20% fewer references);
  * no label of a valid or test row is ever read; test rows enter no fitted statistic.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer

KS = (50, 500)
N_INNER = 5
CLIP = 5.0
SPACES = ("pp", "hb", "ls")

APP_COLS = ["SK_ID_CURR", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "DAYS_BIRTH",
            "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
LPD_COLS = ["lpd_t_exp", "lpd_rate_exp", "lpd_y_ord", "lpd_p_refused"]
LL_COLS = ["ll_prev_mean", "ll_prev_max", "ll_prev_min", "ll_prev_std", "ll_prev_count",
           "ll_prev_last", "ll_bureau_mean", "ll_bureau_max", "ll_bureau_min", "ll_bureau_std",
           "ll_bureau_count", "ll_bureau_last"]
LS_V2_COUNTS = ["b2_active_count", "p2_running_count", "pos2_loans"]

# hb: counts are defined for every applicant (NaN = no such loan -> 0, coverage 1); the
# other candidates are ranked by non-missing coverage on outer-train rows, top HB_N kept.
HB_COUNTS = ["p2_count", "p2_n_approved", "p2_n_refused", "b2_count", "b2_active_count",
             "cc2_rows"]
HB_CANDIDATES = HB_COUNTS + [
    # instalments: lateness / underpayment
    "ins2_late_mean", "ins2_late30_mean", "ins2_under_mean", "ins2_pay_ratio_mean",
    # previous applications: refusals, priced yield of approved contracts
    "p2_NAME_CONTRACT_STATUS_Refused", "p2_last_refused", "p2_approved_simple_rate_mean",
    # POS: days past due, remaining share of the most recent month
    "pos2_dpd_pos_mean", "pos2_SK_DPD_DEF_max", "pos2_loanlast_future_share_mean",
    # bureau: debt, overdue, debt / credit
    "b2_AMT_CREDIT_SUM_DEBT_sum", "b2_CREDIT_DAY_OVERDUE_max", "b2_overdue_credit_ratio_max",
    "b2_debt_credit_ratio_mean", "b2_active_share", "b2_active_debt_credit_ratio_mean",
    "b2_bb_dpd_share_mean",
    # credit cards: utilisation, days past due
    "cc2_util_mean", "cc2_dpd_pos_mean", "cc2_util_max",
]
HB_N = 20
V2_COLS = sorted(set(HB_CANDIDATES + LS_V2_COUNTS + ["p2_NAME_CONTRACT_STATUS_Approved"])
                 - {"p2_n_approved", "p2_n_refused"})


def names_for(space, ks=KS):
    return [f"knn2_{space}_m{k}" for k in ks] + [f"knn2_{space}_d{k}" for k in ks]


# ----------------------------------------------------------------------------- raw spaces

def app_frame(app):
    """Application-level pp inputs (label-free), indexed by SK_ID_CURR."""
    a = app.set_index("SK_ID_CURR") if "SK_ID_CURR" in app.columns else app
    credit = a["AMT_CREDIT"].where(a["AMT_CREDIT"] > 0)
    annuity = a["AMT_ANNUITY"].where(a["AMT_ANNUITY"] > 0)
    return pd.DataFrame({
        "log_credit": np.log(credit), "log_annuity": np.log(annuity),
        "credit_annuity": credit / annuity, "goods_credit": a["AMT_GOODS_PRICE"] / credit,
        "age": -a["DAYS_BIRTH"] / 365.25,
        "EXT_SOURCE_1": a["EXT_SOURCE_1"], "EXT_SOURCE_2": a["EXT_SOURCE_2"],
        "EXT_SOURCE_3": a["EXT_SOURCE_3"],
    }, index=a.index)


def v2_frame(v2):
    """v2 columns used by hb / ls with counts NaN -> 0 and derived approved / refused counts."""
    v = v2.copy()
    for c in ("p2_count", "b2_count", "b2_active_count", "cc2_rows", "p2_running_count",
              "pos2_loans"):
        if c in v:
            v[c] = v[c].fillna(0.0)
    v["p2_n_approved"] = (v["p2_count"] * v["p2_NAME_CONTRACT_STATUS_Approved"]).fillna(0.0)
    v["p2_n_refused"] = (v["p2_count"] * v["p2_NAME_CONTRACT_STATUS_Refused"]).fillna(0.0)
    return v


def select_hb(v2_fit, candidates=HB_CANDIDATES, n=HB_N):
    """Label-free: top-n candidates by non-missing share on the outer-train rows (stable)."""
    cov = v2_fit[candidates].notna().mean()
    order = sorted(range(len(candidates)), key=lambda i: -cov.iloc[i])
    keep = [candidates[i] for i in sorted(order[:n])]
    return keep, {c: round(float(cov[c]), 4) for c in candidates}


def space_frames(space, parts, app=None, v2=None, lpd=None, ll=None, hb_cols=None):
    """Raw (untransformed) frames of one space for each id array in parts, plus kinds.

    lpd / ll: lists (one per part) of DataFrames with LPD_COLS / LL_COLS aligned to parts."""
    out, kinds = [], {}
    for i, ids in enumerate(parts):
        if space == "pp":
            f = lpd[i][LPD_COLS].reset_index(drop=True).copy()
            f["lpd_undefined"] = f["lpd_t_exp"].isna().astype(np.float64)
            f = pd.concat([f, app.reindex(ids).reset_index(drop=True)], axis=1)
            kinds = {c: "z" for c in f.columns}
            kinds["lpd_undefined"] = "flag"
        elif space == "hb":
            f = v2.reindex(ids)[hb_cols].reset_index(drop=True)
            kinds = {c: "rg" for c in hb_cols}
        elif space == "ls":
            f = ll[i][LL_COLS].reset_index(drop=True).copy()
            for c in ("ll_prev_count", "ll_bureau_count"):
                f[c] = f[c].fillna(0.0)
            f = pd.concat([f, v2.reindex(ids)[LS_V2_COUNTS].reset_index(drop=True)], axis=1)
            kinds = {c: "z" for c in LL_COLS}
            kinds.update({c: "cnt" for c in ("ll_prev_count", "ll_bureau_count", *LS_V2_COUNTS)})
        else:
            raise ValueError(space)
        out.append(f)
    return out, kinds


# ----------------------------------------------------------------------------- standardise

class SpaceScaler:
    """Per-column transform fitted on the outer-train (fit) rows only.

    kinds: z    median impute -> z-score -> clip +-CLIP
           cnt  NaN -> 0, log1p(max(x, 0)) -> z
           flag 0/1 indicator -> z
           rg   rank-gauss (QuantileTransformer normal) -> NaN -> 0 -> clip"""

    def __init__(self, kinds):
        self.kinds = dict(kinds)

    def _pre(self, frame):
        X = frame[list(self.kinds)].astype(np.float64).replace([np.inf, -np.inf], np.nan)
        for c, k in self.kinds.items():
            if k == "cnt":
                X[c] = np.log1p(X[c].fillna(0.0).clip(lower=0.0))
        return X

    def fit(self, frame):
        X = self._pre(frame)
        self.cols_ = list(self.kinds)
        self.rg_ = [c for c in self.cols_ if self.kinds[c] == "rg"]
        if self.rg_:
            self.qt_ = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                           subsample=100_000, random_state=0)
            self.qt_.fit(X[self.rg_].to_numpy())
        lin = [c for c in self.cols_ if self.kinds[c] != "rg"]
        med = X[lin].median()
        self.median_ = med.fillna(0.0)
        Z = X[lin].fillna(self.median_)
        self.mean_ = Z.mean()
        sd = Z.std(ddof=0)
        self.sd_ = sd.where(sd > 1e-12, 1.0)
        return self

    def transform(self, frame):
        X = self._pre(frame)
        out = np.zeros((len(X), len(self.cols_)), dtype=np.float32)
        lin = [c for c in self.cols_ if self.kinds[c] != "rg"]
        if lin:
            Z = (X[lin].fillna(self.median_) - self.mean_) / self.sd_
            for c in lin:
                out[:, self.cols_.index(c)] = Z[c].to_numpy()
        if self.rg_:
            R = np.nan_to_num(self.qt_.transform(X[self.rg_].to_numpy()), nan=0.0)
            for j, c in enumerate(self.rg_):
                out[:, self.cols_.index(c)] = R[:, j]
        return np.clip(out, -CLIP, CLIP).astype(np.float32)

    def summary(self):
        return {"cols": self.cols_, "kinds": self.kinds,
                "median": {c: float(v) for c, v in self.median_.items()},
                "mean": {c: float(v) for c, v in self.mean_.items()},
                "sd": {c: float(v) for c, v in self.sd_.items()}}


# ----------------------------------------------------------------------------- kNN

def _index(X, k, n_jobs, algorithm):
    return NearestNeighbors(n_neighbors=k, algorithm=algorithm, n_jobs=n_jobs).fit(X)


def _query(nn, Q, y_ref, ks, kd, batch):
    """[mean y of the k nearest for k in ks] + [distance to the kd-th nearest for kd]."""
    n_ref = nn.n_samples_fit_
    ks = [min(k, n_ref) for k in ks]
    kd = [min(max(int(k), 1), n_ref) for k in kd]
    kmax = max(ks + kd)
    out = np.empty((len(Q), len(ks) + len(kd)), dtype=np.float32)
    for s in range(0, len(Q), batch):
        e = min(s + batch, len(Q))
        dist, ind = nn.kneighbors(Q[s:e], n_neighbors=kmax, return_distance=True)
        yy = y_ref[ind]
        for j, k in enumerate(ks):
            out[s:e, j] = yy[:, :k].mean(axis=1)
        for j, k in enumerate(kd):
            out[s:e, len(ks) + j] = dist[:, k - 1]
    return out


def crossfit_knn(X_fit, y_fit, groups, X_held, ks=KS, n_jobs=2, held_ref="all",
                 held_groups=None, max_ref=None, seed=0, batch=4096, algorithm="brute"):
    """Cross-fitted neighbour target means (see module docstring for the protocol).

    Returns (F_fit, [F_held...], info); columns: m<k> for ks, then d<k> for ks."""
    from threadpoolctl import threadpool_limits

    ks = [int(k) for k in ks]
    y_fit = np.asarray(y_fit, dtype=np.float32)
    groups = np.asarray(groups)
    n_inner = int(groups.max()) + 1
    width = 2 * len(ks)
    F_fit = np.full((len(X_fit), width), np.nan, dtype=np.float32)
    F_held = [np.full((len(X), width), np.nan, dtype=np.float32) for X in X_held]
    rng = np.random.default_rng(seed)
    info = {"ref_sizes_fit": [], "held_ref": held_ref, "max_ref": max_ref,
            "algorithm": algorithm, "seconds_inner": []}
    if held_ref == "complement" and held_groups is None:
        raise ValueError("complement mode needs held_groups")
    with threadpool_limits(n_jobs):
        for g in range(n_inner):
            t = time.perf_counter()
            ref = np.flatnonzero(groups != g)
            if max_ref and len(ref) > max_ref:
                ref = np.sort(rng.choice(ref, max_ref, replace=False))
            info["ref_sizes_fit"].append(int(len(ref)))
            q = np.flatnonzero(groups == g)
            if len(ref) == 0 or len(q) == 0:
                continue
            nn = _index(X_fit[ref], min(max(ks), len(ref)), n_jobs, algorithm)
            F_fit[q] = _query(nn, X_fit[q], y_fit[ref], ks, ks, batch)
            if held_ref == "complement":
                for X, hg, F in zip(X_held, held_groups, F_held):
                    m = np.flatnonzero(np.asarray(hg) == g)
                    if len(m):
                        F[m] = _query(nn, X[m], y_fit[ref], ks, ks, batch)
            info["seconds_inner"].append(round(time.perf_counter() - t, 1))
        if held_ref == "all":
            t = time.perf_counter()
            ref = np.arange(len(X_fit))
            if max_ref and len(ref) > max_ref:
                ref = np.sort(rng.choice(ref, max_ref, replace=False))
            mean_fit = float(np.mean([s for s in info["ref_sizes_fit"] if s > 0]))
            kd = [int(round(k * len(ref) / mean_fit)) for k in ks]
            info["held_ref_size"], info["held_distance_ranks"] = int(len(ref)), kd
            nn = _index(X_fit[ref], min(max(ks + kd), len(ref)), n_jobs, algorithm)
            for X, F in zip(X_held, F_held):
                if len(X):
                    F[:] = _query(nn, X, y_fit[ref], ks, kd, batch)
            info["seconds_held"] = round(time.perf_counter() - t, 1)
        elif held_ref != "complement":
            raise ValueError(held_ref)
    return F_fit, F_held, info
