"""Idea S3: cross-fitted kNN-graph label propagation as a LightGBM feature (pilot, NOT a result).

Protocol (one outer fold of a stratified sample, cached E2 encoder matrices from
scripts/pilots/common.encoded_fold):
  1. Baseline LightGBM (src/traditional_models.lightgbm) is fitted on outer-train; its gain
     ranks the features. The graph space is the top-``--top-k-features`` (default 30) by gain,
     EXCLUDING target-derived columns (any name containing "target_mean", which covers the
     encoder's neighbors_target_mean_500 and categorical target means) and duplicate names.
  2. Median imputation + StandardScaler fitted on outer-train rows only.
  3. One kNN graph (k=``--k``, default 20) over ALL rows of the fold (outer-train + valid;
     transductive in features only - valid labels are never read). Gaussian edge weights
     exp(-d^2 / (2 sigma^2)), sigma = median distance to the k-th neighbour; symmetrised.
  4. Personalized-PageRank propagation with row-stochastic P = D^-1 W:
        F <- (1 - alpha) * Y0 + alpha * P F         (``--n-iter`` iterations)
     run twice, once with Y0 = y * labelled ("default mass") and once with Y0 = labelled
     ("labelled mass"); score = (F_pos + m * prior) / (F_lab + m)  (smoothed ratio, m small),
     which removes the dependence on how many seeds lie nearby.
  5. Cross-fitting: StratifiedKFold(5) over outer-train. In inner split j only the other inner
     folds are seeds; held-out inner rows take their score from that run, so no train row's
     own label ever enters its own feature. Valid rows take the MEAN of the 5 inner runs, so
     their seed density (80% of outer-train) matches the train rows'.
  6. LightGBM variants (same params, seed 42):  baseline | +lp | +lp -nb500 (lp replaces
     neighbors_target_mean_500, a redundancy check). Paired DeLong on valid vs baseline.
  7. Diagnostics: single-feature AUROC of lp and of neighbors_target_mean_500, Pearson and
     Spearman correlation between them on train (OOF) and valid rows, new-feature gain rank.

Run (pilot):  .venv/Scripts/python.exe scripts/findings/s3_label_propagation.py
Smoke:        ... --sample-frac 0.02 --no-cache
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEED = 42
NB_NAME = "neighbors_target_mean_500"


# --------------------------------------------------------------------------- graph / propagation
def knn_graph(X, k=20, n_jobs=2):
    """Symmetric Gaussian-weighted kNN graph (CSR, zero diagonal) over the rows of X."""
    n = len(X)
    k = int(min(k, n - 1))
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=n_jobs).fit(X)
    dist, idx = nn.kneighbors(X, return_distance=True)
    # drop self (first column, distance 0); duplicates of a row may displace it, so mask by index
    rows = np.repeat(np.arange(n), k + 1)
    cols = idx.ravel()
    d = dist.ravel()
    keep = cols != rows
    rows, cols, d = rows[keep], cols[keep], d[keep]
    kth = dist[:, -1]
    sigma = float(np.median(kth[kth > 0])) if np.any(kth > 0) else 1.0
    w = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
    W = sp.csr_matrix((w, (rows, cols)), shape=(n, n))
    W = W.maximum(W.T).tocsr()
    W.setdiag(0)
    W.eliminate_zeros()
    return W, sigma


def row_stochastic(W):
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv = np.zeros_like(deg)
    inv[deg > 0] = 1.0 / deg[deg > 0]
    return sp.diags(inv) @ W


def propagate(P, seed_mask, y_seed, alpha=0.8, n_iter=30, smooth=1e-3):
    """PPR-style propagation; returns smoothed P(default | labelled mass) for every node.

    seed_mask : bool (n,) rows whose labels may be used; y_seed : (n,) labels (ignored off-mask).
    """
    seed_mask = np.asarray(seed_mask, dtype=bool)
    yv = np.where(seed_mask, np.asarray(y_seed, dtype=np.float64), 0.0)
    prior = float(yv[seed_mask].mean()) if seed_mask.any() else 0.0
    Y0 = np.column_stack([yv, seed_mask.astype(np.float64)])
    F = Y0.copy()
    for _ in range(int(n_iter)):
        F = (1.0 - alpha) * Y0 + alpha * (P @ F)
    return ((F[:, 0] + smooth * prior) / (F[:, 1] + smooth)).astype(np.float32)


def lp_crossfit(Xtr, ytr, Xva, k=20, alpha=0.8, n_iter=30, n_splits=5, n_jobs=2, seed=SEED):
    """Cross-fitted label-propagation feature.

    Returns (train_feature, valid_feature, info). Train rows: score from the inner run in
    which they were held out (own label unseen). Valid rows: mean over inner runs. Valid
    labels are never an input.
    """
    imp = SimpleImputer(strategy="median").fit(Xtr)
    sc = StandardScaler().fit(imp.transform(Xtr))
    Z = np.vstack([sc.transform(imp.transform(Xtr)), sc.transform(imp.transform(Xva))])
    Z = np.nan_to_num(Z.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    t = time.perf_counter()
    W, sigma = knn_graph(Z, k=k, n_jobs=n_jobs)
    graph_seconds = time.perf_counter() - t
    P = row_stochastic(W)
    ntr = len(Xtr)
    y_all = np.concatenate([np.asarray(ytr), np.zeros(len(Xva))])
    tr_feat = np.full(ntr, np.nan, dtype=np.float32)
    va_runs = []
    t = time.perf_counter()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for in_tr, in_va in skf.split(np.zeros(ntr), ytr):
        mask = np.zeros(len(Z), dtype=bool)
        mask[in_tr] = True
        f = propagate(P, mask, y_all, alpha=alpha, n_iter=n_iter)
        tr_feat[in_va] = f[in_va]
        va_runs.append(f[ntr:])
    info = {"graph_seconds": graph_seconds, "propagation_seconds": time.perf_counter() - t,
            "sigma": sigma, "n_edges_sym": int(W.nnz), "n_nodes": int(len(Z)),
            "isolated_nodes": int((np.asarray(W.sum(axis=1)).ravel() == 0).sum())}
    return tr_feat, np.mean(va_runs, axis=0).astype(np.float32), info


# --------------------------------------------------------------------------- feature selection
def select_graph_features(names, gain, top_k=30):
    """Indices of the top_k gain features, excluding target-derived names and duplicates."""
    order = np.argsort(-np.asarray(gain), kind="stable")
    seen, out = set(), []
    for i in order:
        n = names[i]
        if "target_mean" in n or n in seen or gain[i] <= 0:
            continue
        seen.add(n)
        out.append(int(i))
        if len(out) == top_k:
            break
    return out


def corr_pair(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return {"pearson": None, "spearman": None, "n": int(m.sum())}
    return {"pearson": float(np.corrcoef(a[m], b[m])[0, 1]),
            "spearman": float(pd.Series(a[m]).corr(pd.Series(b[m]), method="spearman")),
            "n": int(m.sum())}


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--top-k-features", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--n-iter", type=int, default=30)
    ap.add_argument("--no-cache", action="store_true", help="do not read/write the encoder cache")
    args = ap.parse_args(argv)

    from scripts.pilots.common import (baseline_lgbm, encoded_fold, load_sample,
                                       pilot_run_dir, write_summary)
    from src.metrics import calculate_metrics, delong_test

    t0 = time.perf_counter()
    run_dir = pilot_run_dir("s3_label_propagation", sample_frac=args.sample_frac, args=vars(args))
    frame, y, splits = load_sample(args.sample_frac)
    enc = encoded_fold(frame, y, splits, fold=args.fold, sample_frac=args.sample_frac,
                       use_cache=not args.no_cache)
    Xtr0, Xva0, names = enc["train"], enc["valid"], enc["names"]
    ytr, yva = y[enc["train_idx"]], y[enc["valid_idx"]]
    print(f"train {Xtr0.shape}, valid {Xva0.shape}, pos rate train {ytr.mean():.4f}")

    def fit_eval(A, B):
        t = time.perf_counter()
        m = baseline_lgbm(n_jobs=args.n_jobs).fit(A, ytr)
        return m, m.predict_proba(B)[:, 1], time.perf_counter() - t

    base_model, p_base, sec_base = fit_eval(Xtr0, Xva0)
    gain = base_model.booster_.feature_importance(importance_type="gain")
    gidx = select_graph_features(names, gain, args.top_k_features)
    gnames = [names[i] for i in gidx]
    print(f"graph features ({len(gidx)}):", gnames)

    lp_tr, lp_va, lp_info = lp_crossfit(Xtr0[:, gidx], ytr, Xva0[:, gidx], k=args.k,
                                        alpha=args.alpha, n_iter=args.n_iter, n_jobs=args.n_jobs)
    print(f"lp: graph {lp_info['graph_seconds']:.1f}s, propagation {lp_info['propagation_seconds']:.1f}s")

    nb = next((i for i, n in enumerate(names) if n == NB_NAME), None)
    keep_no_nb = [i for i, n in enumerate(names) if n != NB_NAME]
    variants = {"+lp": (np.hstack([Xtr0, lp_tr[:, None]]), np.hstack([Xva0, lp_va[:, None]]))}
    if nb is not None:
        variants["+lp_-nb500"] = (np.hstack([Xtr0[:, keep_no_nb], lp_tr[:, None]]),
                                  np.hstack([Xva0[:, keep_no_nb], lp_va[:, None]]))
    preds, secs, ranks = {"baseline": p_base}, {"baseline": sec_base}, {}
    for name, (A, B) in variants.items():
        m, p, s = fit_eval(A, B)
        preds[name], secs[name] = p, s
        g = m.booster_.feature_importance(importance_type="gain")
        rank = (-g).argsort(kind="stable").argsort()
        ranks[name] = {"lp_gain": float(g[-1]), "lp_gain_rank": int(rank[-1]) + 1,
                       "n_features": int(A.shape[1])}
        print(f"{name}: AUROC {roc_auc_score(yva, p):.5f} ({s:.1f}s)")

    results = {}
    for name, p in preds.items():
        mt = calculate_metrics(yva, p)
        r = {k: mt[k] for k in ("AUROC", "PR-AUC", "Brier", "KS", "ECE")}
        r["fit_seconds"] = secs[name]
        if name != "baseline":
            r["delong_vs_baseline"] = delong_test(yva, p, p_base)
        results[name] = r

    diag = {"lp_valid_auroc_alone": float(roc_auc_score(yva, lp_va)),
            "lp_train_oof_auroc_alone": float(roc_auc_score(ytr, lp_tr)),
            "lp_train_mean": float(np.mean(lp_tr)), "lp_valid_mean": float(np.mean(lp_va))}
    if nb is not None:
        nbv = Xva0[:, nb]
        fill = float(np.nanmean(nbv))
        diag["nb500_valid_auroc_alone"] = float(roc_auc_score(yva, np.nan_to_num(nbv, nan=fill)))
        diag["corr_lp_vs_nb500_train"] = corr_pair(lp_tr, Xtr0[:, nb])
        diag["corr_lp_vs_nb500_valid"] = corr_pair(lp_va, nbv)
        rho = diag["corr_lp_vs_nb500_valid"]["spearman"]
        dl = results["+lp"]["delong_vs_baseline"]
        diag["redundancy_rule"] = ("redundant if valid Spearman(lp, nb500) >= 0.9 OR +lp vs "
                                   "baseline DeLong CI contains 0")
        diag["redundant_with_nb500"] = bool((rho is not None and rho >= 0.9)
                                            or (dl["ci_low"] <= 0 <= dl["ci_high"]))
    else:
        diag["nb500_present"] = False

    np.savez_compressed(Path(run_dir) / "valid_preds.npz", y=yva, lp_valid=lp_va,
                        **{k.replace("+", "plus_").replace("-", "minus_"): v for k, v in preds.items()})
    summary = {
        "pilot": "S3 cross-fitted kNN-graph label propagation feature",
        "note": "single outer fold of a stratified sample; noisy, not a final result",
        "rows": {"train": int(len(ytr)), "valid": int(len(yva)), "valid_pos": int(yva.sum())},
        "base_features": int(Xtr0.shape[1]),
        "graph_features": gnames,
        "params": {"k": args.k, "alpha": args.alpha, "n_iter": args.n_iter,
                   "inner_splits": 5, "top_k_features": args.top_k_features},
        "lp_info": lp_info, "lp_diagnostics": diag, "lp_gain_rank": ranks,
        "results": results, "total_seconds": time.perf_counter() - t0,
    }
    write_summary(run_dir, summary)
    print("run_dir:", run_dir)


if __name__ == "__main__":
    main()
