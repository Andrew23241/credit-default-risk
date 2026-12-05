"""SANITY pilot: shuffled-label leakage check through the REAL fold pipeline.

Design
  * 5% stratified sample (load_sample(0.05)); outer folds are computed from the ORIGINAL
    labels (get_folds over data/processed/folds.csv), so the split is unchanged.
  * For each permutation seed s in {42, 43, 44}: y_perm = y[np.random.default_rng(s).permutation(n)].
    For each of the 5 outer folds: src.predict_kaggle.FoldFeatures (FoldCategoricalEncoder with
    inner-OOF target encoding -> LeakFreePreprocessor) fitted on outer-train rows with y_perm,
    baseline LightGBM (300 trees, lr 0.05) fitted on top, validation rows scored via the same
    transform path. Validation AUROC is computed against y_perm (the labels the model was fit on).
  * Positive control: the same pipeline with the TRUE labels on the same rows.
  * AUROC CI / p vs 0.5: DeLong (src.metrics.delong_test) of the scores against a constant
    score (AUC exactly 0.5, zero variance), i.e. delta = AUC - 0.5.
  * Leakage probe: gain importance of each shuffled model (selected feature names) and the
    univariate validation AUROC of every preprocessed feature against y_perm.

Single 5% sample (~15k rows, ~3k validation rows per fold): numbers are noisy.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import SEED, baseline_lgbm, load_sample, pilot_run_dir, write_summary  # noqa: E402
from src.metrics import calculate_metrics, delong_test  # noqa: E402
from src.predict_kaggle import FoldFeatures, _features  # noqa: E402


def auc_vs_half(y, p):
    d = delong_test(y, p, np.zeros(len(y)))
    return {"auc": d["auc1"], "delta_vs_0.5": d["delta"], "se": d["se"], "p": d["p"],
            "ci_low": 0.5 + d["ci_low"], "ci_high": 0.5 + d["ci_high"],
            "half_in_ci": bool(d["ci_low"] <= 0.0 <= d["ci_high"])}


def run_labels(X, y_fit, splits, n_jobs, tag):
    oof = np.full(len(y_fit), np.nan)
    per_fold, importances, uni = [], [], []
    for k, (tr, va) in enumerate(splits, start=1):
        t0 = time.perf_counter()
        feats = FoldFeatures(random_state=SEED).fit(X.iloc[tr], y_fit[tr])
        Xtr, _ = feats.transform_training(X.iloc[tr])
        Xva, _ = feats.transform(X.iloc[va])
        model = baseline_lgbm(n_jobs=n_jobs)
        model.fit(Xtr, y_fit[tr])
        p = model.predict_proba(Xva)[:, 1]
        oof[va] = p
        names = feats.selected_feature_names_
        if len(names) != Xtr.shape[1]:
            names = [f"f{i}" for i in range(Xtr.shape[1])]
        gain = model.booster_.feature_importance(importance_type="gain")
        importances.append(pd.DataFrame({"tag": tag, "fold": k, "feature": names,
                                         "gain": gain / max(gain.sum(), 1e-12)}))
        for j, name in enumerate(names):
            col = Xva[:, j]
            ok = np.isfinite(col)
            if ok.sum() > 50 and len(np.unique(col[ok])) > 1 and len(np.unique(y_fit[va][ok])) == 2:
                uni.append({"tag": tag, "fold": k, "feature": name,
                            "auc": float(roc_auc_score(y_fit[va][ok], col[ok]))})
        res = auc_vs_half(y_fit[va], p)
        res.update(fold=k, n_valid=int(len(va)), pos_valid=int(y_fit[va].sum()),
                   seconds=round(time.perf_counter() - t0, 1))
        per_fold.append(res)
        print(f"[{tag}] fold {k}: AUROC={res['auc']:.4f} CI=({res['ci_low']:.4f},{res['ci_high']:.4f}) "
              f"p={res['p']:.3g} ({res['seconds']}s)", flush=True)
    pooled = auc_vs_half(y_fit, oof)
    pooled["metrics"] = calculate_metrics(y_fit, oof)
    print(f"[{tag}] pooled OOF AUROC={pooled['auc']:.4f} CI=({pooled['ci_low']:.4f},"
          f"{pooled['ci_high']:.4f}) p={pooled['p']:.3g} half_in_ci={pooled['half_in_ci']}", flush=True)
    return oof, per_fold, pooled, pd.concat(importances), pd.DataFrame(uni)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.05)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--skip-true", action="store_true")
    args = ap.parse_args(argv)

    start = time.perf_counter()
    run_dir = pilot_run_dir("sanity_shuffled_labels", sample_frac=args.sample_frac, args=vars(args))
    frame, y, splits = load_sample(args.sample_frac)   # folds from the ORIGINAL labels
    X = _features(frame)
    print(f"rows={len(y)} positives={int(y.sum())} ({y.mean():.4f}) run_dir={run_dir}", flush=True)

    summary = {"design": "5-fold real FoldFeatures+baseline LGBM on permuted labels; folds from original y",
               "sample_frac": args.sample_frac, "n_rows": int(len(y)), "n_pos": int(y.sum()),
               "fold_sizes_valid": [int(len(v)) for _, v in splits],
               "note": "single 5% sample; noisy", "runs": {}}
    all_imp, all_uni, oofs = [], [], {}

    if not args.skip_true:
        oof, pf, pooled, imp, uni = run_labels(X, y, splits, args.n_jobs, "true")
        summary["runs"]["true_labels"] = {"per_fold": pf, "pooled": pooled}
        oofs["true"] = oof
        all_imp.append(imp)

    for s in args.seeds:
        y_perm = y[np.random.default_rng(s).permutation(len(y))]
        tag = f"perm{s}"
        oof, pf, pooled, imp, uni = run_labels(X, y_perm, splits, args.n_jobs, tag)
        entry = {"per_fold": pf, "pooled": pooled,
                 "frac_labels_unchanged": float(np.mean(y_perm == y))}
        if "true" in oofs:
            # AUROC of the true-label model's OOF scores on these permuted labels (should be ~0.5)
            entry["true_model_scores_vs_perm_labels"] = auc_vs_half(y_perm, oofs["true"])
        top = (imp.groupby("feature")["gain"].mean().sort_values(ascending=False).head(10))
        entry["top_gain_features"] = {k: float(v) for k, v in top.items()}
        if len(uni):
            u = uni.groupby("feature")["auc"].mean()
            u = u.reindex((u - 0.5).abs().sort_values(ascending=False).index).head(10)
            entry["top_univariate_valid_auc_vs_perm_y"] = {k: float(v) for k, v in u.items()}
        summary["runs"][tag] = entry
        oofs[tag] = oof
        all_imp.append(imp)
        all_uni.append(uni)

    perm_pooled = [summary["runs"][f"perm{s}"]["pooled"]["auc"] for s in args.seeds]
    summary["perm_pooled_auc_mean"] = float(np.mean(perm_pooled))
    summary["any_perm_significant_gt_0.5"] = bool(any(
        summary["runs"][f"perm{s}"]["pooled"]["ci_low"] > 0.5 for s in args.seeds))
    summary["seconds"] = round(time.perf_counter() - start, 1)

    pd.concat(all_imp).to_csv(Path(run_dir) / "gain_importance.csv", index=False)
    if all_uni:
        pd.concat(all_uni).to_csv(Path(run_dir) / "univariate_valid_auc.csv", index=False)
    pd.DataFrame({"y": y, **{f"oof_{k}": v for k, v in oofs.items()}}).to_csv(
        Path(run_dir) / "oof_predictions.csv", index=False)
    write_summary(run_dir, summary)


if __name__ == "__main__":
    main()
