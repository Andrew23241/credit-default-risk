"""Tuned-lambda FL-Median and LP-relaxation prototype scores (follow-up to the E5 ablation).

Two ideas, both scored on missing-aware overlap-L2 distances (BalancedPrototypeClassifier):

1. FL-Median with a tuned opening cost lambda. With class-normalised weights 1/n_y the
   facility-location objective is submodular, so the greedy marginal gains are
   non-increasing. One greedy run up to ``max_medoids`` therefore gives the greedy solution
   for EVERY lambda at once: K_y(lambda) = number of opened medoids whose gain exceeded
   lambda (the first medoid is always opened). Lambda is chosen on an inner holdout of the
   outer-training rows, never on the scored fold.

2. Fixed-K k-median LP relaxation with outliers, fitted on non-default rows only (the
   "normal manifold"):

       min (1/n) sum_ij d_ij x_ij
       s.t. sum_j x_ij + z_i = 1,  x_ij <= y_j,  sum_j y_j = K,  sum_i z_i <= rho * n,
            0 <= x, y, z <= 1.

   The fractional outlier mass z_i is the abnormality score. For a NEW row, holding the
   fractional openings y fixed, the LP-optimal response is a fill: take facilities in order
   of distance, each up to y_j, while d_j < p, where p = n * (dual price of the outlier
   budget) is the distance at which being an outlier becomes cheaper than being served.
   z_new = 1 - filled mass; cost_new = sum(filled * d) + p * z_new. With rho = 0 there is no
   outlier variable (p = inf) and cost_new is the fractional k-median assignment cost,
   which gives an LP analogue of fixed-K prototype margins when fitted per class.

Everything here is fitted on the rows passed to ``fit``; callers keep validation rows out.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .prototype_model import BalancedPrototypeClassifier

EPS = 1e-9


def overlap_distances(X, C, feature_weights=None):
    """Missing-aware overlap-L2 distances (rows of X to rows of C), NaN = missing."""
    probe = BalancedPrototypeClassifier(metric="overlap_l2", feature_weights=feature_weights)
    return probe.distances(np.asarray(X, dtype=np.float32), np.asarray(C, dtype=np.float32))


def _safe_auc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _platt(score_fit, y_fit):
    """Logistic calibration of a 1-D score (or 2-D feature block) on held-out rows."""
    s = np.asarray(score_fit, dtype=np.float64)
    s = s.reshape(len(s), -1)
    mu, sd = s.mean(axis=0), s.std(axis=0) + EPS
    model = LogisticRegression(C=1e6, max_iter=2000).fit((s - mu) / sd, y_fit)
    return model, mu, sd


def _platt_apply(calib, score):
    model, mu, sd = calib
    s = np.asarray(score, dtype=np.float64).reshape(len(score), -1)
    return model.predict_proba((s - mu) / sd)[:, 1]


# ----------------------------------------------------------------------------------------
# 1. Greedy FL-Median path (all lambdas in one run)
# ----------------------------------------------------------------------------------------

def greedy_fl_path(D, max_medoids):
    """Greedy facility location on a distance matrix D (rows x candidates), weights 1/n.

    Returns (chosen candidate indices in opening order, marginal gains; gain[0] = inf).
    Gains are non-increasing (submodular coverage), so lambda -> K is monotone.
    """
    D = np.asarray(D, dtype=np.float64)
    first = int(np.argmin(D.mean(axis=0)))
    chosen, gains = [first], [np.inf]
    nearest = D[:, first].copy()
    for _ in range(1, min(int(max_medoids), D.shape[1])):
        g = np.maximum(nearest[:, None] - D, 0.0).mean(axis=0)
        g[chosen] = -np.inf
        j = int(np.argmax(g))
        if not np.isfinite(g[j]) or g[j] <= 0:
            break
        chosen.append(j)
        gains.append(float(g[j]))
        nearest = np.minimum(nearest, D[:, j])
    return np.asarray(chosen, dtype=int), np.asarray(gains, dtype=np.float64)


def k_for_lambda(gains, lam):
    """Number of medoids the greedy run opens at opening cost lam (stops at first gain <= lam)."""
    k = 1
    for g in gains[1:]:
        if g > lam:
            k += 1
        else:
            break
    return k


class TunedFLMedianClassifier:
    """Per-class greedy FL-Median medoids; lambda chosen on an inner holdout; Platt output.

    Score = normalised margin (d1 - d0) / (d1 + d0) between the nearest default and
    non-default medoid (higher = closer to defaulters, i.e. sign flipped below).
    """

    def __init__(self, lambdas=(0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003), max_medoids=200,
                 fit_rows=4000, n_candidates=600, holdout=0.25, feature_weights=None,
                 random_state=42):
        self.lambdas = tuple(float(v) for v in lambdas)
        self.max_medoids = int(max_medoids)
        self.fit_rows = int(fit_rows)
        self.n_candidates = int(n_candidates)
        self.holdout = float(holdout)
        self.feature_weights = feature_weights
        self.random_state = int(random_state)

    def _class_path(self, X, rows, rng):
        if len(rows) > self.fit_rows:
            rows = np.sort(rng.choice(rows, self.fit_rows, replace=False))
        cand = rows if len(rows) <= self.n_candidates else np.sort(
            rng.choice(rows, self.n_candidates, replace=False))
        D = overlap_distances(X[rows], X[cand], self.feature_weights)
        order, gains = greedy_fl_path(D, self.max_medoids)
        return X[cand[order]].copy(), gains

    def _margin(self, X, lam):
        d = {}
        for label in (0, 1):
            k = k_for_lambda(self.gains_[label], lam)
            d[label] = overlap_distances(X, self.medoids_[label][:k], self.feature_weights).min(axis=1)
        return (d[0] - d[1]) / (d[0] + d[1] + EPS)  # high = closer to default medoids

    def margins_all(self, X):
        """Margin for every lambda (diagnostic sweep); one distance matrix per class."""
        dist = {label: overlap_distances(X, self.medoids_[label], self.feature_weights)
                for label in (0, 1)}
        out = {}
        for lam in self.lambdas:
            k0, k1 = k_for_lambda(self.gains_[0], lam), k_for_lambda(self.gains_[1], lam)
            d0, d1 = dist[0][:, :k0].min(axis=1), dist[1][:, :k1].min(axis=1)
            out[lam] = (d0 - d1) / (d0 + d1 + EPS)
        return out

    def fit(self, X, y):
        t0 = time.perf_counter()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)
        idx = np.arange(len(y))
        a, b = train_test_split(idx, test_size=self.holdout, stratify=y,
                                random_state=self.random_state)
        rng = np.random.default_rng(self.random_state)
        self.medoids_, self.gains_ = {}, {}
        for label in (0, 1):
            self.medoids_[label], self.gains_[label] = self._class_path(X, a[y[a] == label], rng)
        sweep = self.margins_all(X[b])
        inner = {lam: _safe_auc(y[b], s) for lam, s in sweep.items()}
        self.lambda_ = max(inner, key=lambda k: (inner[k], k))
        self.calib_ = _platt(sweep[self.lambda_], y[b])
        self.holdout_rows_, self.holdout_scores_ = b, sweep[self.lambda_]
        self.fit_info_ = {
            "lambda": self.lambda_,
            "k0": k_for_lambda(self.gains_[0], self.lambda_),
            "k1": k_for_lambda(self.gains_[1], self.lambda_),
            "inner_auc": inner,
            "k_by_lambda": {lam: (k_for_lambda(self.gains_[0], lam),
                                  k_for_lambda(self.gains_[1], lam)) for lam in self.lambdas},
            "seconds": time.perf_counter() - t0,
        }
        return self

    def score(self, X):
        return self._margin(np.asarray(X, dtype=np.float32), self.lambda_)

    def predict_proba(self, X):
        p = _platt_apply(self.calib_, self.score(X))
        return np.column_stack((1 - p, p))


# ----------------------------------------------------------------------------------------
# 2. k-median LP relaxation with outliers
# ----------------------------------------------------------------------------------------

def solve_kmedian_outlier_lp(D, K, rho):
    """Solve the LP relaxation on a dense distance matrix D (n rows x m candidates).

    Returns dict(y, z, x (n x m dense), price_distance p, objective, status, seconds).
    rho = 0 removes the outlier variables (pure fractional k-median, p = inf).
    """
    D = np.asarray(D, dtype=np.float64)
    n, m = D.shape
    K = float(min(K, m))
    nx = n * m
    use_z = rho > 0
    nz = n if use_z else 0
    nv = m + nx + nz
    c = np.concatenate([np.zeros(m), D.ravel() / n, np.zeros(nz)])
    # Equalities: sum_j x_ij (+ z_i) = 1 for each i; sum_j y_j = K.
    rows_i = np.repeat(np.arange(n), m)
    cols_x = m + np.arange(nx)
    eq_r = [rows_i]
    eq_c = [cols_x]
    eq_v = [np.ones(nx)]
    if use_z:
        eq_r.append(np.arange(n))
        eq_c.append(m + nx + np.arange(n))
        eq_v.append(np.ones(n))
    eq_r.append(np.full(m, n))
    eq_c.append(np.arange(m))
    eq_v.append(np.ones(m))
    A_eq = sparse.csr_matrix((np.concatenate(eq_v), (np.concatenate(eq_r), np.concatenate(eq_c))),
                             shape=(n + 1, nv))
    b_eq = np.concatenate([np.ones(n), [K]])
    # Inequalities: x_ij - y_j <= 0; sum_i z_i <= rho * n.
    ub_r = [np.arange(nx), np.arange(nx)]
    ub_c = [cols_x, np.tile(np.arange(m), n)]
    ub_v = [np.ones(nx), -np.ones(nx)]
    b_ub = [np.zeros(nx)]
    n_ub = nx
    if use_z:
        ub_r.append(np.full(n, nx))
        ub_c.append(m + nx + np.arange(n))
        ub_v.append(np.ones(n))
        b_ub.append([rho * n])
        n_ub += 1
    A_ub = sparse.csr_matrix((np.concatenate(ub_v), (np.concatenate(ub_r), np.concatenate(ub_c))),
                             shape=(n_ub, nv))
    t0 = time.perf_counter()
    res = linprog(c, A_ub=A_ub, b_ub=np.concatenate(b_ub), A_eq=A_eq, b_eq=b_eq,
                  bounds=(0, 1), method="highs")
    seconds = time.perf_counter() - t0
    if res.status != 0:
        raise RuntimeError(f"LP failed: status {res.status} {res.message}")
    sol = res.x
    y = sol[:m]
    x = sol[m:m + nx].reshape(n, m)
    z = sol[m + nx:] if use_z else np.zeros(n)
    if use_z:
        mu = -float(res.ineqlin.marginals[-1])  # objective change per unit of outlier budget
        price = mu * n                           # in distance units (objective has 1/n)
    else:
        mu, price = 0.0, np.inf
    return {"y": y, "x": x, "z": z, "mu": mu, "price": price, "objective": float(res.fun),
            "status": int(res.status), "seconds": seconds}


def lp_fill(D_new, y, price):
    """LP-optimal response of new rows to fixed fractional openings y and outlier price p.

    Facilities are taken in order of distance, each up to y_j, while d < p.
    Returns (z_new, cost_new, filled_mass).
    """
    D_new = np.asarray(D_new, dtype=np.float64)
    keep = y > 1e-9
    D_new, y = D_new[:, keep], y[keep]
    order = np.argsort(D_new, axis=1)
    d_sorted = np.take_along_axis(D_new, order, axis=1)
    y_sorted = y[order]
    before = np.cumsum(y_sorted, axis=1) - y_sorted
    take = np.clip(1.0 - before, 0.0, y_sorted)
    if np.isfinite(price):
        take = np.where(d_sorted < price, take, 0.0)
    filled = take.sum(axis=1)
    z = np.clip(1.0 - filled, 0.0, 1.0)
    p = price if np.isfinite(price) else 0.0
    cost = (take * d_sorted).sum(axis=1) + p * z
    return z, cost, filled


class OutlierLPClassifier:
    """Fixed-K k-median-with-outliers LP on non-default rows; grid (K, rho, score) chosen on
    an inner holdout; also per-class rho=0 LP margins and a 2-feature 'dual-LP' combiner."""

    def __init__(self, Ks=(10, 30, 60), rhos=(0.05, 0.1, 0.2), fit_rows=1500, n_candidates=150,
                 holdout=0.25, feature_weights=None, random_state=42):
        self.Ks = tuple(int(k) for k in Ks)
        self.rhos = tuple(float(r) for r in rhos)
        self.fit_rows = int(fit_rows)
        self.n_candidates = int(n_candidates)
        self.holdout = float(holdout)
        self.feature_weights = feature_weights
        self.random_state = int(random_state)

    def _sub(self, rows, cap, rng):
        return rows if len(rows) <= cap else np.sort(rng.choice(rows, cap, replace=False))

    def fit(self, X, y, split=None):
        t0 = time.perf_counter()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)
        if split is None:
            a, b = train_test_split(np.arange(len(y)), test_size=self.holdout, stratify=y,
                                    random_state=self.random_state)
        else:
            a, b = split
        rng = np.random.default_rng(self.random_state + 7)
        self.lps_, self.cands_, diag = {}, {}, []
        # One-class outlier LPs (non-defaulters only).
        rows0 = self._sub(a[y[a] == 0], self.fit_rows, rng)
        cand0 = self._sub(rows0, self.n_candidates, rng)
        self.cands_[0] = X[cand0].copy()
        D0 = overlap_distances(X[rows0], self.cands_[0], self.feature_weights)
        Db0 = overlap_distances(X[b], self.cands_[0], self.feature_weights)
        inner = {}
        for K in self.Ks:
            for rho in self.rhos:
                sol = solve_kmedian_outlier_lp(D0, K, rho)
                z_tr, _, _ = lp_fill(D0, sol["y"], sol["price"])
                zb, cb, _ = lp_fill(Db0, sol["y"], sol["price"])
                key = ("outlier", K, rho)
                self.lps_[key] = sol
                frac = float(np.mean((sol["y"] > 1e-6) & (sol["y"] < 1 - 1e-6)))
                inner[key + ("z",)] = _safe_auc(y[b], zb)
                inner[key + ("cost",)] = _safe_auc(y[b], cb)
                diag.append({"kind": "outlier", "K": K, "rho": rho, "lp_seconds": sol["seconds"],
                             "price": sol["price"], "objective": sol["objective"],
                             "n_open_frac": int(np.sum(sol["y"] > 1e-6)), "share_y_fractional": frac,
                             "z_fill_vs_lp_mae": float(np.mean(np.abs(z_tr - sol["z"]))),
                             "share_train_z_pos": float(np.mean(sol["z"] > 1e-6)),
                             "share_holdout_z_pos": float(np.mean(zb > 1e-6)),
                             "inner_auc_z": inner[key + ("z",)],
                             "inner_auc_cost": inner[key + ("cost",)]})
        # Per-class pure fractional k-median LPs (rho = 0) -> LP margin.
        rows1 = self._sub(a[y[a] == 1], self.fit_rows, rng)
        cand1 = self._sub(rows1, self.n_candidates, rng)
        self.cands_[1] = X[cand1].copy()
        D1 = overlap_distances(X[rows1], self.cands_[1], self.feature_weights)
        Db1 = overlap_distances(X[b], self.cands_[1], self.feature_weights)
        margin_b = {}
        for K in self.Ks:
            s0 = solve_kmedian_outlier_lp(D0, K, 0.0)
            s1 = solve_kmedian_outlier_lp(D1, K, 0.0)
            self.lps_[("margin0", K)], self.lps_[("margin1", K)] = s0, s1
            _, c0, _ = lp_fill(Db0, s0["y"], np.inf)
            _, c1, _ = lp_fill(Db1, s1["y"], np.inf)
            margin_b[K] = (c0 - c1) / (c0 + c1 + EPS)
            inner[("margin", K)] = _safe_auc(y[b], margin_b[K])
            diag.append({"kind": "margin", "K": K, "lp_seconds": s0["seconds"] + s1["seconds"],
                         "inner_auc_margin": inner[("margin", K)]})
        out_keys = [k for k in inner if k[0] == "outlier"]
        self.best_outlier_ = max(out_keys, key=lambda k: inner[k])
        self.best_margin_ = max((k for k in inner if k[0] == "margin"), key=lambda k: inner[k])
        sb_out = self._outlier_score(None, self.best_outlier_, Db=Db0)
        sb_mar = margin_b[self.best_margin_[1]]
        self.calib_ = {
            "outlier": _platt(sb_out, y[b]),
            "margin": _platt(sb_mar, y[b]),
            "dual_lp": _platt(np.column_stack((sb_mar, sb_out)), y[b]),
        }
        self.inner_auc_ = {"|".join(map(str, k)): v for k, v in inner.items()}
        self.fit_info_ = {"best_outlier": "|".join(map(str, self.best_outlier_)),
                          "best_margin": "|".join(map(str, self.best_margin_)),
                          "inner_auc": self.inner_auc_, "lp_diag": diag,
                          "seconds": time.perf_counter() - t0}
        self.holdout_rows_ = b
        return self

    def _outlier_score(self, X, key, Db=None):
        _, K, rho, which = key
        sol = self.lps_[("outlier", K, rho)]
        D = Db if Db is not None else overlap_distances(X, self.cands_[0], self.feature_weights)
        z, cost, _ = lp_fill(D, sol["y"], sol["price"])
        return z if which == "z" else cost

    def raw_scores(self, X):
        X = np.asarray(X, dtype=np.float32)
        D0 = overlap_distances(X, self.cands_[0], self.feature_weights)
        D1 = overlap_distances(X, self.cands_[1], self.feature_weights)
        out = {}
        for key, sol in self.lps_.items():
            if key[0] == "outlier":
                z, cost, _ = lp_fill(D0, sol["y"], sol["price"])
                out[f"outlier|{key[1]}|{key[2]}|z"] = z
                out[f"outlier|{key[1]}|{key[2]}|cost"] = cost
        for K in self.Ks:
            _, c0, _ = lp_fill(D0, self.lps_[("margin0", K)]["y"], np.inf)
            _, c1, _ = lp_fill(D1, self.lps_[("margin1", K)]["y"], np.inf)
            out[f"margin|{K}"] = (c0 - c1) / (c0 + c1 + EPS)
        return out

    def predict_all(self, X):
        """Calibrated probabilities of the three selected models + every raw grid score."""
        raw = self.raw_scores(X)
        s_out = raw["|".join(map(str, self.best_outlier_))]
        s_mar = raw[f"margin|{self.best_margin_[1]}"]
        probs = {
            "lp_outlier": _platt_apply(self.calib_["outlier"], s_out),
            "lp_margin": _platt_apply(self.calib_["margin"], s_mar),
            "dual_lp": _platt_apply(self.calib_["dual_lp"], np.column_stack((s_mar, s_out))),
        }
        _, K, rho, which = self.best_outlier_
        if which == "z":
            probs["lp_outlier_raw_z"] = np.clip(s_out, 0, 1)  # the fractional z itself
        else:
            z, _, _ = lp_fill(overlap_distances(np.asarray(X, np.float32), self.cands_[0],
                                                self.feature_weights),
                              self.lps_[("outlier", K, rho)]["y"],
                              self.lps_[("outlier", K, rho)]["price"])
            probs["lp_outlier_raw_z"] = z
        return probs, raw
