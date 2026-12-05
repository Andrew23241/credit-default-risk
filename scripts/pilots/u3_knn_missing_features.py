"""Pilot U3: multi-scale OOF kNN target-mean features + building-info missing count.

Single outer fold (fold 1) of a 20% stratified sample; cached E2 encoder matrices.
Variants (same LightGBM params, seed 42):
  baseline  = cached E2 matrix
  +knn      = + kNN target mean, k in {50, 200, 1000}, on S1 (EXT_SOURCE_1..3 +
              CREDIT_ANNUITY_RATIO) and S2 (top-20 baseline-LightGBM gain features, gain
              from the outer-train fit; target-derived columns excluded)
  +missing  = + building_missing_count, building_missing_share (row-wise, no fitting)
  +both     = both blocks

kNN protocol: median imputation + StandardScaler fitted on outer-train. Train rows get
inner-OOF values (StratifiedKFold(5) over outer-train, neighbours from the other inner
folds); valid rows use neighbours from all outer-train rows.

Single-fold 20% numbers are noisy: this is a cost/benefit pilot, not a result.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.metrics import calculate_metrics, delong_test  # noqa: E402

N_JOBS = 4
KS = (50, 200, 1000)
SAMPLE_FRAC = 0.2
FOLD = 1


def knn_target_means(X_ref, y_ref, X_query, ks, exclude_self=False):
    """Fraction of positives among the k nearest reference rows, for each k in ks."""
    kmax = max(ks) + (1 if exclude_self else 0)
    nn = NearestNeighbors(n_neighbors=kmax, algorithm="auto", n_jobs=N_JOBS).fit(X_ref)
    _, idx = nn.kneighbors(X_query, return_distance=True)
    if exclude_self:
        idx = idx[:, 1:]
    ylab = y_ref[idx].astype(np.float32)
    csum = np.cumsum(ylab, axis=1)
    return np.column_stack([csum[:, k - 1] / k for k in ks]).astype(np.float32)


def knn_block(Xtr_raw, ytr, Xva_raw, ks):
    """Inner-OOF kNN features for train rows; full-outer-train neighbours for valid rows."""
    imp = SimpleImputer(strategy="median").fit(Xtr_raw)
    sc = StandardScaler().fit(imp.transform(Xtr_raw))
    Xtr = sc.transform(imp.transform(Xtr_raw)).astype(np.float32)
    Xva = sc.transform(imp.transform(Xva_raw)).astype(np.float32)
    tr_feat = np.zeros((len(Xtr), len(ks)), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for in_tr, in_va in skf.split(Xtr, ytr):
        tr_feat[in_va] = knn_target_means(Xtr[in_tr], ytr[in_tr], Xtr[in_va], ks)
    va_feat = knn_target_means(Xtr, ytr, Xva, ks)
    return tr_feat, va_feat


def fit_eval(Xtr, ytr, Xva, yva):
    start = time.perf_counter()
    model = baseline_lgbm(n_jobs=N_JOBS).fit(Xtr, ytr)
    p = model.predict_proba(Xva)[:, 1]
    return model, p, time.perf_counter() - start


def main():
    t0 = time.perf_counter()
    run_dir = pilot_run_dir("u3_knn_missing", sample_frac=SAMPLE_FRAC,
                            args={"fold": FOLD, "ks": list(KS), "n_jobs": N_JOBS})
    frame, y, splits = load_sample(SAMPLE_FRAC)
    enc = encoded_fold(frame, y, splits, fold=FOLD, sample_frac=SAMPLE_FRAC)
    Xtr0, Xva0, names = enc["train"], enc["valid"], enc["names"]
    tr_idx, va_idx = enc["train_idx"], enc["valid_idx"]
    ytr, yva = y[tr_idx], y[va_idx]
    print(f"train {Xtr0.shape}, valid {Xva0.shape}, pos rate train {ytr.mean():.4f}")

    # ---- baseline (also provides outer-train gain for S2) ----
    base_model, p_base, sec_base = fit_eval(Xtr0, ytr, Xva0, yva)
    gain = base_model.booster_.feature_importance(importance_type="gain")
    order = np.argsort(-gain)
    excluded_target_derived = [names[i] for i in order[:40] if "target_mean" in names[i]]
    s2_idx = [i for i in order if "target_mean" not in names[i] and gain[i] > 0][:20]
    s2_names = [names[i] for i in s2_idx]
    print("S2 top-20 gain:", s2_names)
    print("excluded target-derived among top-40:", excluded_target_derived)

    first = {}
    for i, n in enumerate(names):
        first.setdefault(n, i)
    s1_names = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    if "CREDIT_ANNUITY_RATIO" in first:
        s1_names.append("CREDIT_ANNUITY_RATIO")
    s1_idx = [first[n] for n in s1_names]

    # ---- kNN block ----
    t_knn = time.perf_counter()
    knn_tr, knn_va, knn_names = [], [], []
    knn_seconds = {}
    for tag, idx in (("S1", s1_idx), ("S2", s2_idx)):
        ts = time.perf_counter()
        a, b = knn_block(Xtr0[:, idx], ytr, Xva0[:, idx], KS)
        knn_seconds[tag] = time.perf_counter() - ts
        knn_tr.append(a)
        knn_va.append(b)
        knn_names += [f"knn_tm_{tag}_k{k}" for k in KS]
        print(f"kNN {tag}: {knn_seconds[tag]:.1f}s")
    knn_tr = np.hstack(knn_tr)
    knn_va = np.hstack(knn_va)
    knn_total = time.perf_counter() - t_knn

    # diagnostics: per-feature AUROC on valid, correlation with neighbors_target_mean_500
    nb = first.get("neighbors_target_mean_500")
    diag = {}
    for j, n in enumerate(knn_names):
        d = {"valid_auroc_alone": float(roc_auc_score(yva, knn_va[:, j])),
             "train_oof_auroc_alone": float(roc_auc_score(ytr, knn_tr[:, j])),
             "train_mean": float(knn_tr[:, j].mean()), "valid_mean": float(knn_va[:, j].mean())}
        if nb is not None:
            for split, A, B in (("train", knn_tr[:, j], Xtr0[:, nb]), ("valid", knn_va[:, j], Xva0[:, nb])):
                m = np.isfinite(B)
                d[f"pearson_vs_nb500_{split}"] = float(np.corrcoef(A[m], B[m])[0, 1])
                d[f"spearman_vs_nb500_{split}"] = float(pd.Series(A[m]).corr(pd.Series(B[m]), method="spearman"))
        diag[n] = d
    if nb is not None:
        diag["neighbors_target_mean_500"] = {
            "valid_auroc_alone": float(roc_auc_score(yva, np.nan_to_num(Xva0[:, nb], nan=float(np.nanmean(Xva0[:, nb])))))}

    # ---- building missing count (row-wise) ----
    bcols = [c for c in frame.columns if c.endswith(("_AVG", "_MODE", "_MEDI"))
             and not c.startswith("is_missing_")]  # exclude never-NaN encoder/external indicators
    miss = frame[bcols].isna().sum(axis=1).to_numpy(dtype=np.float32)
    miss_feat = np.column_stack([miss, miss / len(bcols)]).astype(np.float32)
    miss_tr, miss_va = miss_feat[tr_idx], miss_feat[va_idx]
    miss_names = ["building_missing_count", "building_missing_share"]
    miss_diag = {"n_building_cols": len(bcols), "building_cols": bcols,
                 "valid_auroc_alone": float(roc_auc_score(yva, miss_va[:, 0])),
                 "train_mean_count": float(miss_tr[:, 0].mean()),
                 "default_rate_by_all_missing_train": {
                     "all_missing": float(ytr[miss_tr[:, 0] == len(bcols)].mean()),
                     "share_rows_all_missing_train": float((miss_tr[:, 0] == len(bcols)).mean()),
                     "none_missing": float(ytr[miss_tr[:, 0] == 0].mean()) if (miss_tr[:, 0] == 0).any() else None}}

    # ---- variants ----
    variants = {
        "baseline": (Xtr0, Xva0),
        "+knn": (np.hstack([Xtr0, knn_tr]), np.hstack([Xva0, knn_va])),
        "+missing": (np.hstack([Xtr0, miss_tr]), np.hstack([Xva0, miss_va])),
        "+both": (np.hstack([Xtr0, knn_tr, miss_tr]), np.hstack([Xva0, knn_va, miss_va])),
    }
    preds = {"baseline": p_base}
    fit_seconds = {"baseline": sec_base}
    gains_new = {}
    for name, (A, B) in variants.items():
        if name == "baseline":
            continue
        model, p, sec = fit_eval(A, ytr, B, yva)
        preds[name] = p
        fit_seconds[name] = sec
        g = model.booster_.feature_importance(importance_type="gain")
        rank = (-g).argsort().argsort()
        extra = (knn_names if name in ("+knn", "+both") else []) + (miss_names if name in ("+missing", "+both") else [])
        gains_new[name] = {n: {"gain": float(g[Xtr0.shape[1] + k]), "rank": int(rank[Xtr0.shape[1] + k]) + 1}
                           for k, n in enumerate(extra)}
        print(f"{name}: AUROC {calculate_metrics(yva, p)['AUROC']:.5f} ({sec:.1f}s)")

    results = {}
    for name, p in preds.items():
        m = calculate_metrics(yva, p)
        r = {k: m[k] for k in ("AUROC", "PR-AUC", "Brier", "KS", "ECE")}
        r["fit_seconds"] = fit_seconds[name]
        if name != "baseline":
            r["delong_vs_baseline"] = delong_test(yva, p, p_base)
        results[name] = r
    results["+both_vs_+knn"] = delong_test(yva, preds["+both"], preds["+knn"])

    np.savez_compressed(Path(run_dir) / "valid_preds.npz", y=yva, **{k.strip("+"): v for k, v in preds.items()})
    summary = {
        "pilot": "U3 multi-scale OOF kNN target mean + building missing count",
        "note": "single outer fold (fold 1) of a 20% stratified sample; noisy, not a final result",
        "rows": {"train": int(len(ytr)), "valid": int(len(yva)), "valid_pos": int(yva.sum())},
        "base_features": int(Xtr0.shape[1]),
        "S1": s1_names, "S2": s2_names,
        "S2_excluded_target_derived_in_top40": excluded_target_derived,
        "knn_seconds": knn_seconds, "knn_total_seconds": knn_total,
        "knn_feature_diagnostics": diag,
        "building_missing": miss_diag,
        "new_feature_gain_rank": gains_new,
        "results": results,
        "total_seconds": time.perf_counter() - t0,
    }
    write_summary(run_dir, summary)
    print("run_dir:", run_dir)


if __name__ == "__main__":
    main()
