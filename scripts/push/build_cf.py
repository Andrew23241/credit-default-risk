"""Block `cf` for run_push: correlation-cluster summary features of the f5_v3 input matrix (label-free).

Pre-registered 2026-12-24 (docs/plan_beyond_u1.md). C1 showed that PRUNING correlated columns to one per
cluster costs AUROC; this block instead ADDS per-cluster summaries next to all original columns, which a
GBDT cannot form itself (it splits one column at a time):
  - cf<c>_mean: mean of the cluster's sign-aligned, rank-normalised members (a denoised common factor);
  - cf<c>_sd:   their standard deviation over the available members (disagreement between columns that
                usually move together; NaN when fewer than 2 members are present).
Fold k protocol (fit = fold k's outer-train rows; nothing is fitted on valid or Kaggle test rows):
  1. f5_v3 inputs = blocks base v2 ll lpd ll2 (run_push.block_matrices), 1531 columns.
  2. Spearman correlation on a seeded subsample of fit rows (--corr-rows, seed 100 + k): NaN-aware ranks
     within the sample, pairwise-complete Pearson (s5_collinearity.pairwise_corr); NaN correlation -> 0.
     Columns with < 2 distinct finite fit values are left out.
  3. Average-linkage dendrogram on d = 1 - |rho|, cut at d <= 1 - TAU (TAU 0.7); clusters of >= 2
     columns are kept, larger ones capped at --max-members (the members closest to the medoid).
  4. Per member: mid-rank ECDF of the fit rows, u in [0, 1] (NaN stays NaN), flipped to 1 - u when its
     correlation with the cluster medoid (member with the largest summed |rho|) is negative.
No TARGET is read. Writes results/push/cf/fold{k}_{fit,valid,test}.npy, fold{k}_names.json and
fold{k}_clusters.json (members and signs per cluster).

Usage: python -m scripts.push.build_cf --folds 1        (smoke: --smoke, writes results/push/smoke_cf)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.findings.s5_collinearity import pairwise_corr  # noqa: E402
from scripts.push.run_push import block_matrices  # noqa: E402

PUSH = ROOT / "results" / "push"
BLOCKS = ("base", "v2", "ll", "lpd", "ll2")
TAU = 0.7


def assemble(k, meta, v2):
    train_ids, test_ids = np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"])
    tr = np.asarray(meta["folds"][k - 1]["train"])
    va = np.asarray(meta["folds"][k - 1]["valid"])
    part_ids = (train_ids[tr], train_ids[va], test_ids)
    mats = [block_matrices(b, k, part_ids, v2) for b in BLOCKS]
    X = [np.hstack([mb[i][0] for mb in mats]).astype(np.float32) for i in range(3)]
    names = sum((mb[0][1] for mb in mats), [])
    return X, names


def clusters_from_corr(r, tau, max_members):
    d = 1.0 - np.abs(np.nan_to_num(r, nan=0.0))
    d = np.clip((d + d.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(d, 0.0)
    lab = fcluster(linkage(squareform(d, checks=False), "average"), t=1.0 - tau, criterion="distance")
    out = []
    for c in np.unique(lab):
        idx = np.flatnonzero(lab == c)
        if len(idx) < 2:
            continue
        a = np.abs(np.nan_to_num(r[np.ix_(idx, idx)], nan=0.0))
        med = idx[int(np.argmax(a.sum(1)))]
        if len(idx) > max_members:
            closeness = np.abs(np.nan_to_num(r[med, idx], nan=0.0))
            idx = idx[np.argsort(-closeness, kind="stable")[:max_members]]
        sign = np.where(np.nan_to_num(r[med, idx], nan=0.0) < 0, -1, 1)
        out.append((int(med), idx.tolist(), sign.tolist()))
    out.sort(key=lambda t: t[0])
    return out


def ecdf_u(fit_col, cols):
    s = np.sort(fit_col[np.isfinite(fit_col)])
    n = len(s)
    res = []
    for x in cols:
        u = np.full(len(x), np.nan, dtype=np.float32)
        f = np.isfinite(x)
        lo = np.searchsorted(s, x[f], side="left")
        hi = np.searchsorted(s, x[f], side="right")
        u[f] = (lo + hi) / (2.0 * n)
        res.append(u)
    return res


def cf_block(X, clusters):
    """X = [fit, valid, test] float32 matrices; returns list of float32 blocks (2 columns per cluster)."""
    outs = [np.full((len(x), 2 * len(clusters)), np.nan, dtype=np.float32) for x in X]
    for c, (_, idx, sign) in enumerate(clusters):
        acc = [[] for _ in X]
        for j, s in zip(idx, sign):
            us = ecdf_u(X[0][:, j], [x[:, j] for x in X])
            for p, u in enumerate(us):
                acc[p].append(u if s > 0 else 1.0 - u)
        for p in range(len(X)):
            U = np.column_stack(acc[p])
            cnt = np.isfinite(U).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.nansum(U, 1) / cnt
                var = np.nansum((U - mean[:, None]) ** 2, 1) / cnt
            mean[cnt == 0] = np.nan
            sd = np.sqrt(var)
            sd[cnt < 2] = np.nan
            outs[p][:, 2 * c] = mean
            outs[p][:, 2 * c + 1] = sd
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1])
    ap.add_argument("--corr-rows", type=int, default=40000)
    ap.add_argument("--max-members", type=int, default=40)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out_dir = PUSH / ("smoke_cf" if a.smoke else "cf")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    v2 = pd.read_parquet(PUSH / "features_v2.parquet")
    for k in a.folds:
        t0 = time.perf_counter()
        X, names = assemble(k, meta, v2)
        if a.smoke:
            rng = np.random.default_rng(0)
            X = [x[np.sort(rng.choice(len(x), min(len(x), 5000), replace=False))] for x in X]
        fit = X[0]
        rng = np.random.default_rng(100 + k)
        samp = fit[np.sort(rng.choice(len(fit), min(len(fit), a.corr_rows), replace=False))]
        # distinct finite values on the sample; a column constant there is re-checked on all fit rows
        # (it can still not be clustered: its sample correlation is NaN -> 0, so it stays a singleton)
        nuniq = np.array([len(np.unique(samp[:, j][np.isfinite(samp[:, j])])) for j in range(fit.shape[1])])
        for j in np.flatnonzero(nuniq < 2):
            nuniq[j] = len(np.unique(fit[:, j][np.isfinite(fit[:, j])]))
        use = np.flatnonzero(nuniq >= 2)
        ranks = pd.DataFrame(samp[:, use]).rank(axis=0, method="average").to_numpy(np.float64)
        r_use, _ = pairwise_corr(ranks)
        del ranks
        t_corr = time.perf_counter() - t0
        cl = clusters_from_corr(r_use, TAU, a.max_members)
        clusters = [(int(use[m]), [int(use[i]) for i in idx], sg) for m, idx, sg in cl]
        mats = cf_block(X, clusters)
        cf_names = []
        for c, (m, idx, _) in enumerate(clusters):
            stem = f"cf{c:03d}_n{len(idx)}__{names[m]}"
            cf_names += [f"{stem}_mean", f"{stem}_sd"]
        for x, p in zip(mats, ("fit", "valid", "test")):
            np.save(out_dir / f"fold{k}_{p}.npy", x)
        (out_dir / f"fold{k}_names.json").write_text(json.dumps(cf_names), encoding="utf-8")
        (out_dir / f"fold{k}_clusters.json").write_text(json.dumps({
            "tau": TAU, "linkage": "average", "distance": "1-|spearman|", "corr_rows": int(len(samp)),
            "n_input_columns": len(names), "n_clustered_columns": int(len(use)),
            "n_clusters_ge2": len(clusters),
            "n_members_used": int(sum(len(i) for _, i, _ in clusters)),
            "clusters": [{"medoid": names[m], "members": [names[i] for i in idx], "signs": sg}
                         for m, idx, sg in clusters]}, indent=1), encoding="utf-8")
        sizes = pd.Series([len(i) for _, i, _ in clusters])
        print(f"cf fold {k}: {len(names)} inputs ({len(use)} non-constant) -> {len(clusters)} clusters of >=2 "
              f"(members {int(sizes.sum())}, size median {sizes.median():.0f}, max {sizes.max()}) -> "
              f"{mats[0].shape[1]} features; fit {mats[0].shape} valid {mats[1].shape} test {mats[2].shape}; "
              f"NaN share fit {np.isnan(mats[0]).mean():.3f}; corr {t_corr:.0f}s total {time.perf_counter() - t0:.0f}s",
              flush=True)
        del X, mats, fit, samp


if __name__ == "__main__":
    main()
