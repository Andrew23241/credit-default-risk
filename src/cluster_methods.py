"""Per-class clustering prototypes: objective x outlier rule x feature space.

Each class (non-default 0, default 1) is clustered on its own; a new row gets, per class,
a "fit" score s_c(x) (distance to the nearest centre, or to the nearest ball boundary for
min-sum-of-radii) and an outlier flag (s_c beyond the class's training cut line).
A small logistic on [log s_0, log s_1, flag_0, flag_1] turns this into a default
probability. The two classes may use different K / outlier rule / cost.

Clustering objectives (all on a dense distance matrix D: fit rows x candidate centres,
candidates are a subset of the fit rows):
  kmedian  - greedy (facility-location style) seeding + trimmed Lloyd medoid updates
             ("k-means--" style trimming, Chawla & Gionis 2013).
  kcenter  - Charikar et al. (2001) greedy for k-center with outliers: for radius r pick the
             centre covering most uncovered rows within r, remove rows within 3r; r is the
             smallest grid radius meeting the outlier rule.
  msr      - k-min-sum-of-radii, greedy set-cover on (centre, radius) balls by cost-
             effectiveness radius / newly covered rows (a heuristic; MSR is NP-hard).

Outlier rules:
  ("none", 0)      every fit row must be covered / assigned.
  ("count", rho)   at most rho * n fit rows may be outliers (fixed cut line).
  ("penalty", t)   each outlier costs t times the average per-row cost of the no-outlier
                   solution of the same objective (k-median: average distance; k-center:
                   r_full / n; msr: sum of radii / n); the number of outliers is free.

Feature spaces (fitted on inner-training rows only):
  overlap   - top-k importance-weighted overlap-L2 with missing values (R2 prototype space)
  pca       - imputed, standardised top-k -> PCA(n_components), Euclidean
  nca       - imputed, standardised top-k -> NeighborhoodComponentsAnalysis, Euclidean
              (a projection learned to make same-class neighbours close)
  leaf_top  - LightGBM leaf indices on the top-k matrix, Hamming distance
  leaf_all  - LightGBM leaf indices on all encoded features, Hamming distance
"""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.preprocessing import StandardScaler

from .lp_prototypes import overlap_distances

EPS = 1e-6


# ----------------------------------------------------------------------------------------
# feature spaces
# ----------------------------------------------------------------------------------------

class FeatureSpace:
    """fit(Xtop, Xall, y) on inner-training rows; transform(Xtop, Xall); dist(A, C)."""

    def __init__(self, name, feature_weights=None, n_components=10, nca_rows=1500,
                 n_trees=100, random_state=42):
        self.name = name
        self.feature_weights = feature_weights
        self.n_components = int(n_components)
        self.nca_rows = int(nca_rows)
        self.n_trees = int(n_trees)
        self.random_state = int(random_state)

    def fit(self, Xtop, Xall, y):
        t0 = time.perf_counter()
        y = np.asarray(y).astype(int)
        if self.name in ("pca", "nca"):
            Z = np.nan_to_num(np.asarray(Xtop, np.float32), nan=0.0)  # robust-scaled: median 0
            self.scaler_ = StandardScaler().fit(Z)
            Z = self.scaler_.transform(Z)
            if self.name == "pca":
                self.proj_ = PCA(n_components=self.n_components,
                                 random_state=self.random_state).fit(Z)
            else:
                rng = np.random.default_rng(self.random_state)
                rows = np.concatenate([
                    rng.choice(np.flatnonzero(y == c), min(self.nca_rows, int((y == c).sum())),
                               replace=False) for c in (0, 1)])
                self.proj_ = NeighborhoodComponentsAnalysis(
                    n_components=self.n_components, max_iter=60,
                    random_state=self.random_state).fit(Z[rows], y[rows])
        elif self.name in ("leaf_top", "leaf_all"):
            from lightgbm import LGBMClassifier
            src = Xtop if self.name == "leaf_top" else Xall
            self.gbm_ = LGBMClassifier(n_estimators=self.n_trees, num_leaves=16,
                                       learning_rate=0.05, colsample_bytree=0.5,
                                       subsample=0.8, subsample_freq=1, min_child_samples=50,
                                       random_state=self.random_state, n_jobs=2, verbose=-1)
            self.gbm_.fit(np.asarray(src, np.float32), y)
        elif self.name != "overlap":
            raise ValueError(f"unknown feature space {self.name}")
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def transform(self, Xtop, Xall=None):
        if self.name == "overlap":
            return np.asarray(Xtop, np.float32)
        if self.name in ("pca", "nca"):
            Z = self.scaler_.transform(np.nan_to_num(np.asarray(Xtop, np.float32), nan=0.0))
            return self.proj_.transform(Z).astype(np.float32)
        src = Xtop if self.name == "leaf_top" else Xall
        return self.gbm_.predict(np.asarray(src, np.float32), pred_leaf=True).astype(np.int16)

    def dist(self, A, C):
        if self.name == "overlap":
            return overlap_distances(A, C, self.feature_weights).astype(np.float32)
        if self.name in ("pca", "nca"):
            return cdist(A, C).astype(np.float32)
        out = np.empty((len(A), len(C)), np.float32)  # Hamming share of trees
        step = max(1, int(2e7 // max(1, len(C) * A.shape[1])))
        for s in range(0, len(A), step):
            out[s:s + step] = (A[s:s + step, None, :] != C[None, :, :]).mean(axis=2)
        return out


# ----------------------------------------------------------------------------------------
# clustering objectives on a dense D (n rows x m candidates)
# ----------------------------------------------------------------------------------------

def _n_out(rule, n):
    kind, val = rule
    return int(np.floor(val * n)) if kind == "count" else 0


def _greedy_seed(D, K, robust_cost):
    """Greedy K-median seeding; robust_cost(new_d (n x m)) -> per-candidate objective."""
    centres = []
    dmin = np.full(D.shape[0], np.inf, np.float32)
    for _ in range(K):
        cost = robust_cost(np.minimum(D, dmin[:, None]))
        cost[centres] = np.inf
        j = int(np.argmin(cost))
        centres.append(j)
        dmin = np.minimum(dmin, D[:, j])
    return centres, dmin


def kmedian_trim(D, K, rule=("none", 0), iters=10):
    n, m = D.shape
    K = min(int(K), m)
    centres, dmin = _greedy_seed(D, K, lambda nd: nd.sum(axis=0))
    full_avg = float(dmin.mean())
    kind, val = rule
    q = _n_out(rule, n)
    if kind == "count" and q > 0:  # seed on the trimmed objective (drop q largest)
        centres, _ = _greedy_seed(D, K, lambda nd: np.partition(nd, n - q, axis=0)[:n - q]
                                  .sum(axis=0))
    elif kind == "penalty":  # seed on the capped objective sum min(d, c)
        cap = val * full_avg
        centres, _ = _greedy_seed(D, K, lambda nd: np.minimum(nd, cap).sum(axis=0))
    cut = np.inf
    for _ in range(iters):
        Dc = D[:, centres]
        a = Dc.argmin(axis=1)
        d = Dc[np.arange(n), a]
        if kind == "count" and _n_out(rule, n) > 0:
            cut = float(np.partition(d, n - _n_out(rule, n) - 1)[n - _n_out(rule, n) - 1])
        elif kind == "penalty":
            cut = val * full_avg
        inl = d <= cut
        new = list(centres)
        for k in range(len(centres)):
            rows = np.flatnonzero(inl & (a == k))
            if len(rows):
                cost = D[rows].sum(axis=0)
                cost[[c for i, c in enumerate(new) if i != k]] = np.inf  # keep centres distinct
                new[k] = int(np.argmin(cost))
        if new == centres:
            break
        centres = new
    d = D[:, centres].min(axis=1)
    if kind == "count" and _n_out(rule, n) > 0:
        cut = float(np.partition(d, n - _n_out(rule, n) - 1)[n - _n_out(rule, n) - 1])
    elif kind == "penalty":
        cut = val * full_avg
    return {"centres": np.array(centres), "radii": None, "cut": cut,
            "train_outlier_share": float(np.mean(d > cut))}


def _charikar(Bf, B3, K):
    n = Bf.shape[0]
    unc = np.ones(n, np.float32)
    centres = []
    for _ in range(K):
        cnt = unc @ Bf
        j = int(np.argmax(cnt))
        if cnt[j] <= 0:
            break
        centres.append(j)
        unc[B3[:, j]] = 0
    return centres, int(unc.sum())


def kcenter_outliers(D, K, rule=("none", 0), n_radii=80):
    n, m = D.shape
    K = min(int(K), m)
    grid = np.unique(np.quantile(D, np.linspace(0.0, 1.0, n_radii) ** 2))
    grid = grid[grid > 0] / 3.0  # 3r-expansion reaches the D quantile
    runs = {}

    def run(i):
        if i not in runs:
            r = grid[i]
            runs[i] = _charikar((D <= r).astype(np.float32), D <= 3 * r, K)
        return runs[i]

    def smallest(limit):  # smallest radius index with outliers <= limit (monotone)
        lo, hi = 0, len(grid) - 1
        while run(hi)[1] > limit and hi < len(grid) - 1:
            hi += 1
        while lo < hi:
            mid = (lo + hi) // 2
            if run(mid)[1] <= limit:
                hi = mid
            else:
                lo = mid + 1
        return lo

    kind, val = rule
    i_full = smallest(0)
    if kind == "penalty":
        r_full = 3 * grid[i_full]
        idx = range(0, i_full + 1)
        obj = [3 * grid[i] + val * r_full * run(i)[1] / n for i in idx]
        i = list(idx)[int(np.argmin(obj))]
    else:
        i = smallest(_n_out(rule, n)) if kind == "count" else i_full
    centres, n_unc = run(i)
    cut = float(3 * grid[i])
    # fill unused slots farthest-first among inlier rows (only shrinks distances)
    centres = list(centres)
    while len(centres) < K:
        d = D[:, centres].min(axis=1)
        d_in = np.where(d <= cut, d, -np.inf)
        far = int(np.argmax(d_in))
        if d_in[far] <= 0:
            break
        order = [c for c in np.argsort(D[far]) if c not in centres]
        centres.append(int(order[0]))
    return {"centres": np.array(centres), "radii": None, "cut": cut,
            "train_outlier_share": n_unc / n}


def msr_greedy(D, K, rule=("none", 0), n_radii=16):
    n, m = D.shape
    K = min(int(K), m)
    radii = np.unique(np.concatenate([np.quantile(D, np.geomspace(0.005, 0.5, n_radii - 1)),
                                      [D.max()]]))
    radii = radii[radii > 0]
    covers = [(D <= r).astype(np.float32) for r in radii]

    def greedy(f, n_allowed, price):
        """Cost-effectiveness greedy with a per-ball opening cost f (Lagrangian for K).
        Stops when coverage target met, when covering is dearer than the outlier price,
        or after K + 1 balls (= infeasible for this f)."""
        unc = np.ones(n, np.float32)
        balls = []
        while len(balls) <= K and unc.sum() > n_allowed:
            best = (np.inf, None, None)
            for r_i, C in enumerate(covers):
                cnt = unc @ C
                ratio = np.where(cnt > 0, (radii[r_i] + f) / np.maximum(cnt, 1), np.inf)
                j = int(np.argmin(ratio))
                if ratio[j] < best[0]:
                    best = (float(ratio[j]), j, r_i)
            if best[1] is None or best[0] > price:
                break
            balls.append((best[1], radii[best[2]]))
            unc[covers[best[2]][:, best[1]] > 0] = 0
        return balls, int(unc.sum())

    def solve(n_allowed, price):
        res = greedy(0.0, n_allowed, price)
        if len(res[0]) <= K:
            return res
        lo, hi = 0.0, float(radii[-1]) * n  # hi: one max ball is always cheapest
        best = greedy(hi, n_allowed, price)
        for _ in range(14):  # smallest opening cost that needs <= K balls
            mid = np.sqrt(max(lo, radii[0] * 1e-3) * hi)
            res = greedy(mid, n_allowed, price)
            if len(res[0]) <= K:
                hi, best = mid, res
            else:
                lo = mid
        return best

    def grow(centres, n_allowed, price):
        """Given centres, grow per-ball radii (grid levels) by marginal cost
        delta_r / newly covered rows until the coverage target / outlier price."""
        Dc = D[:, centres]
        k = Dc.shape[1]
        L = np.searchsorted(radii, Dc, side="left")  # smallest level covering the row
        r_lv = np.full(k, -1)
        cov = (Dc <= 0).any(axis=1)
        while (~cov).sum() > n_allowed:
            idx = L[~cov]
            cnt = np.zeros((k, len(radii) + 1))
            np.add.at(cnt, (np.broadcast_to(np.arange(k), idx.shape), idx), 1)
            cnt = np.cumsum(cnt[:, :len(radii)], axis=1)
            cur = np.where(r_lv >= 0, radii[np.maximum(r_lv, 0)], 0.0)
            dr = radii[None, :] - cur[:, None]
            ok = (np.arange(len(radii))[None, :] > r_lv[:, None]) & (cnt > 0)
            ratio = np.where(ok, dr / np.maximum(cnt, 1), np.inf)
            j, lv = np.unravel_index(int(np.argmin(ratio)), ratio.shape)
            if not np.isfinite(ratio[j, lv]) or ratio[j, lv] > price:
                break
            r_lv[j] = lv
            cov |= L[:, j] <= lv
        r = np.where(r_lv >= 0, radii[np.maximum(r_lv, 0)], 0.0).astype(np.float32)
        keep = r > 0
        if not keep.any():
            keep[:] = True
        return np.asarray(centres)[keep], r[keep], int((~cov).sum())

    def best_of_seeds(n_allowed, price, rule_):
        seeds = [solve(n_allowed, price)[0], None]
        seeds[0] = [b[0] for b in seeds[0]] or [int(np.argmin(D.sum(axis=0)))]
        seeds[1] = list(kmedian_trim(D, K, rule_)["centres"])
        out = None
        for cs in seeds:
            c, r, unc = grow(cs, n_allowed, price)
            obj = float(r.sum()) + (price * unc if np.isfinite(price) else 0.0)
            if out is None or obj < out[0]:
                out = (obj, c, r, unc)
        return out[1:]

    kind, val = rule
    if kind == "penalty":
        _, r_full, _ = best_of_seeds(0, np.inf, ("none", 0))
        price = val * float(r_full.sum()) / n
        centres, r, n_unc = best_of_seeds(0, price, ("none", 0))
    else:
        centres, r, n_unc = best_of_seeds(_n_out(rule, n), np.inf, rule)
    return {"centres": centres, "radii": r, "cut": 1.0, "train_outlier_share": n_unc / n}


ALGORITHMS = {"kmedian": kmedian_trim, "kcenter": kcenter_outliers, "msr": msr_greedy}


def class_score(Dnew, sol):
    """Per-class fit scores for rows of Dnew (rows x candidates):
    s    - nearest-centre distance (kmedian/kcenter) or nearest normalised ball distance
           d / r (msr);
    flag - s beyond the training cut line (outlier of this class);
    soft - log-sum-exp of -(d/r)^2 / tau over all of the class's centres (soft support,
           like the RBF vote of the R2 prototypes); tau = median s^2 on the fit rows,
           stored in sol["tau"] by set_tau().
    """
    Dc = Dnew[:, sol["centres"]].astype(np.float64)
    if sol["radii"] is not None:
        Dc = Dc / np.maximum(sol["radii"], EPS)
    s = Dc.min(axis=1)
    flag = (s > sol["cut"]).astype(np.float32)
    tau = sol.get("tau", 1.0)
    logits = -(Dc ** 2) / tau
    mx = logits.max(axis=1)
    soft = mx + np.log(np.exp(logits - mx[:, None]).sum(axis=1))
    return s.astype(np.float32), flag, soft.astype(np.float32)


def set_tau(D_fit, sol):
    s, _, _ = class_score(D_fit, {**sol, "tau": 1.0})
    sol["tau"] = float(max(np.median(s.astype(np.float64) ** 2), EPS))
    return sol


def pair_features(s0, f0, g0, s1=None, f1=None, g1=None):
    cols = [np.log(s0 + EPS), f0, g0]
    if s1 is not None:
        cols += [np.log(s1 + EPS), f1, g1]
    return np.column_stack(cols)


def fit_logistic(F, y):
    return LogisticRegression(C=1.0, max_iter=500).fit(F, y)


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
