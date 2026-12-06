"""Finding M2: does the imputation strategy matter (LightGBM vs logistic regression)?

TRAINING PILOT (build + smoke here; the user runs the larger pilot).

Pilot protocol (scripts/pilots/common.py): stratified sample (default 20%), fixed outer folds
from data/processed/folds.csv, encoder-only (E2-style) matrices from ``encoded_fold`` (fitted
on outer-train rows only), every imputer / scaler / model fitted on outer-train rows only and
scored on the outer-validation rows of the same fold.

Arms
  LightGBM (project baseline config, class_weight=None):
    lgbm_native      - NaN passed through (LightGBM's own missing-value handling)
    lgbm_median      - SimpleImputer(median)
    lgbm_median_ind  - SimpleImputer(median, add_indicator=True)
    lgbm_mice        - IterativeImputer (BayesianRidge, max_iter=5, n_nearest_features cap,
                       fitted on a row-capped subsample of the outer-train rows)
  Logistic regression (StandardScaler + LogisticRegression(max_iter=1500), class_weight=None):
    lr_zero, lr_median, lr_median_ind, lr_mice   (zero-fill = fill 0 BEFORE standardising)

Metrics per arm: AUROC (DeLong 95% CI), PR-AUC (average precision), Brier. Paired DeLong of
every LightGBM arm vs lgbm_native and vs lgbm_median, every LR arm vs lr_median (and
lr_median vs lgbm_median for the model-family gap).

Several folds (``--fold 1 2 3 4 5``) run sequentially in one process; per-fold tables plus a
pooled table (concatenated validation predictions; every row once since folds partition the
sample) are written. Pooled AUROC mixes 5 separately fitted models (as R1 does); DeLong CIs
condition on the fitted models.

Columns that are all-NaN or constant on the outer-train rows are dropped before every arm (so
all arms see the same inputs). No DAYS_* calendar dates.

Run: .venv/Scripts/python.exe scripts/findings/m2_imputation.py
         [--sample-frac 0.2] [--fold 1 [2 ...]] [--n-jobs 2]
         [--mice-max-rows 20000] [--mice-nearest 30] [--mice-max-iter 5]
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.metrics import _delong_components, delong_test  # noqa: E402

Z95 = float(norm.ppf(0.975))
LGBM_ARMS = ("lgbm_native", "lgbm_median", "lgbm_median_ind", "lgbm_mice")
LR_ARMS = ("lr_zero", "lr_median", "lr_median_ind", "lr_mice")
PAIRS = ([(a, "lgbm_native") for a in LGBM_ARMS if a != "lgbm_native"]
         + [(a, "lgbm_median") for a in LGBM_ARMS if a not in ("lgbm_native", "lgbm_median")]
         + [(a, "lr_median") for a in LR_ARMS if a != "lr_median"]
         + [("lr_median", "lgbm_median")])


def usable_columns(train: np.ndarray) -> np.ndarray:
    """Boolean mask of columns that are neither all-NaN nor constant on the training rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanmin(train, axis=0), np.nanmax(train, axis=0)
    return np.isfinite(lo) & np.isfinite(hi) & (hi > lo)


def impute(kind: str, train: np.ndarray, valid: np.ndarray, mice_max_rows=20000,
           mice_nearest=30, mice_max_iter=5, seed=SEED):
    """Fit imputer ``kind`` on ``train`` only; return (train_out, valid_out, info)."""
    t = time.perf_counter()
    if kind == "native":
        out = (train, valid)
    elif kind == "zero":
        out = (np.nan_to_num(train, nan=0.0), np.nan_to_num(valid, nan=0.0))
    elif kind in ("median", "median_ind"):
        imp = SimpleImputer(strategy="median", add_indicator=(kind == "median_ind"),
                            keep_empty_features=True).fit(train)
        out = (imp.transform(train), imp.transform(valid))
    elif kind == "mice":
        n = train.shape[0]
        rng = np.random.default_rng(seed)
        fit_rows = np.sort(rng.choice(n, mice_max_rows, replace=False)) if n > mice_max_rows \
            else np.arange(n)
        nearest = min(mice_nearest, train.shape[1] - 1) if train.shape[1] > 1 else None
        # MICE runs in float64 on train-standardised columns, bounded per feature to the
        # observed (standardised) training range at every iteration: raw heavy-tailed columns
        # (values up to ~1e7) otherwise make BayesianRidge diverge to inf/NaN.
        tr64 = train.astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, sd = np.nanmean(tr64, axis=0), np.nanstd(tr64, axis=0)
            lo, hi = np.nanmin(tr64, axis=0), np.nanmax(tr64, axis=0)
        mu, sd = np.nan_to_num(mu), np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        zlo = np.where(np.isfinite(lo), (lo - mu) / sd, -np.inf)
        zhi = np.where(np.isfinite(hi), (hi - mu) / sd, np.inf)
        imp = IterativeImputer(max_iter=mice_max_iter, n_nearest_features=nearest,
                               initial_strategy="median", skip_complete=True,
                               min_value=zlo, max_value=zhi,
                               keep_empty_features=True, random_state=seed, tol=1e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # ConvergenceWarning at max_iter=5 is expected
            imp.fit((tr64[fit_rows] - mu) / sd)
            out = (imp.transform((tr64 - mu) / sd) * sd + mu,
                   imp.transform((valid.astype(np.float64) - mu) / sd) * sd + mu)
        info_extra = {"mice_fit_rows": int(len(fit_rows)), "mice_n_iter": int(imp.n_iter_)}
    else:
        raise ValueError(kind)
    info = {"impute_seconds": time.perf_counter() - t, "n_features_out": int(out[0].shape[1])}
    if kind == "mice":
        info.update(info_extra)
    return out[0].astype(np.float32, copy=False), out[1].astype(np.float32, copy=False), info


def fit_lgbm(Xtr, ytr, Xva, n_jobs=2, **overrides):
    overrides = {"class_weight": None, **overrides}
    model = baseline_lgbm(n_jobs=n_jobs, **overrides).fit(Xtr, ytr)
    return model.predict_proba(Xva)[:, 1]


def fit_lr(Xtr, ytr, Xva, max_iter=1500):
    scaler = StandardScaler().fit(Xtr)
    a, b = scaler.transform(Xtr), scaler.transform(Xva)
    # Guard against extreme standardised values from heavy-tailed engineered ratios.
    a, b = np.clip(a, -50, 50), np.clip(b, -50, 50)
    model = LogisticRegression(max_iter=max_iter, class_weight=None, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(a, ytr)
    return model.predict_proba(b)[:, 1], int(np.max(model.n_iter_))


def run_fold(train, valid, ytr, n_jobs=2, lgbm_overrides=None, lr_max_iter=1500,
             mice_kw=None, arms=LGBM_ARMS + LR_ARMS):
    """Fit all arms on one fold; returns (preds dict, per-arm info dict)."""
    keep = usable_columns(train)
    train, valid = train[:, keep], valid[:, keep]
    cache, preds, info = {}, {}, {"n_features_in": int(keep.sum()),
                                  "n_features_dropped": int((~keep).sum()),
                                  "n_features_with_nan_train": int(np.isnan(train).any(0).sum())}
    for arm in arms:
        family, kind = arm.split("_", 1)
        if kind not in cache:
            cache[kind] = impute(kind, train, valid, **(mice_kw or {}))
        Xtr, Xva, imp_info = cache[kind]
        t = time.perf_counter()
        extra = {}
        if family == "lgbm":
            preds[arm] = fit_lgbm(Xtr, ytr, Xva, n_jobs=n_jobs, **(lgbm_overrides or {}))
        else:
            if kind == "native":
                raise ValueError("LR cannot take NaN")
            preds[arm], extra["lr_n_iter"] = fit_lr(Xtr, ytr, Xva, lr_max_iter)
        info[arm] = {**imp_info, "fit_seconds": time.perf_counter() - t, **extra}
    return preds, info


def arm_metrics(y, preds):
    rows = []
    for arm, p in preds.items():
        aucs, cov = _delong_components(np.asarray(y).astype(int), np.asarray(p, float)[None, :])
        se = float(np.sqrt(max(cov[0, 0], 0.0)))
        rows.append({"arm": arm, "auroc": float(aucs[0]), "auroc_se": se,
                     "auroc_ci_low": float(aucs[0]) - Z95 * se,
                     "auroc_ci_high": float(aucs[0]) + Z95 * se,
                     "pr_auc": float(average_precision_score(y, p)),
                     "brier": float(brier_score_loss(y, p)),
                     "mean_pred": float(np.mean(p))})
    return pd.DataFrame(rows)


def delong_pairs(y, preds):
    rows = []
    for a, b in PAIRS:
        if a in preds and b in preds:
            d = delong_test(np.asarray(y).astype(int), preds[a], preds[b])
            rows.append({"arm": a, "vs": b, "auc_arm": d["auc1"], "auc_vs": d["auc2"],
                         "delta": d["delta"], "se": d["se"], "ci_low": d["ci_low"],
                         "ci_high": d["ci_high"], "p": d["p"]})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, nargs="+", default=[1])
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--mice-max-rows", type=int, default=20000)
    ap.add_argument("--mice-nearest", type=int, default=30)
    ap.add_argument("--mice-max-iter", type=int, default=5)
    ap.add_argument("--lr-max-iter", type=int, default=1500)
    args = ap.parse_args(argv)
    if any(k not in (1, 2, 3, 4, 5) for k in args.fold):
        ap.error("--fold values must be in 1..5")
    if not 1 <= args.n_jobs <= 4:
        ap.error("--n-jobs must be in 1..4")
    run_dir = pilot_run_dir("findings_m2_imputation", sample_frac=args.sample_frac,
                            args=vars(args))
    t0 = time.perf_counter()
    frame, y, splits = load_sample(args.sample_frac)
    mice_kw = {"mice_max_rows": args.mice_max_rows, "mice_nearest": args.mice_nearest,
               "mice_max_iter": args.mice_max_iter}
    fold_tables, fold_pairs, pooled_rows, fold_info = [], [], [], {}
    for k in args.fold:
        tf = time.perf_counter()
        enc = encoded_fold(frame, y, splits, k, args.sample_frac)
        tr, va = enc["train_idx"], enc["valid_idx"]
        preds, info = run_fold(enc["train"], enc["valid"], y[tr], n_jobs=args.n_jobs,
                               lr_max_iter=args.lr_max_iter, mice_kw=mice_kw)
        m = arm_metrics(y[va], preds).assign(fold=k)
        p = delong_pairs(y[va], preds).assign(fold=k)
        fold_tables.append(m)
        fold_pairs.append(p)
        pooled_rows.append(pd.DataFrame({"fold": k, "row": va,
                                         "SK_ID_CURR": frame["SK_ID_CURR"].to_numpy()[va],
                                         "TARGET": y[va], **preds}))
        fold_info[str(k)] = {**info, "n_train": int(len(tr)), "n_valid": int(len(va)),
                             "fold_seconds": time.perf_counter() - tf}
        print(f"fold {k} done in {fold_info[str(k)]['fold_seconds']:.0f}s")
        print(m[["arm", "auroc", "pr_auc", "brier"]].to_string(index=False))

    per_fold = pd.concat(fold_tables, ignore_index=True)
    per_fold_pairs = pd.concat(fold_pairs, ignore_index=True)
    oof = pd.concat(pooled_rows, ignore_index=True)
    arms = [a for a in LGBM_ARMS + LR_ARMS if a in oof.columns]
    pooled = arm_metrics(oof["TARGET"].to_numpy(), {a: oof[a].to_numpy() for a in arms})
    pooled_pairs = delong_pairs(oof["TARGET"].to_numpy(), {a: oof[a].to_numpy() for a in arms})
    if len(args.fold) > 1:
        agg = per_fold.groupby("arm")["auroc"].agg(["mean", "std"]).rename(
            columns={"mean": "fold_auroc_mean", "std": "fold_auroc_sd"})
        pooled = pooled.merge(agg, left_on="arm", right_index=True, how="left")
        signs = per_fold_pairs.groupby(["arm", "vs"])["delta"].agg(
            folds_positive=lambda d: int((d > 0).sum()), fold_delta_mean="mean").reset_index()
        pooled_pairs = pooled_pairs.merge(signs, on=["arm", "vs"], how="left")

    per_fold.to_csv(run_dir / "fold_metrics.csv", index=False)
    per_fold_pairs.to_csv(run_dir / "fold_delong_pairs.csv", index=False)
    pooled.to_csv(run_dir / "pooled_metrics.csv", index=False)
    pooled_pairs.to_csv(run_dir / "pooled_delong_pairs.csv", index=False)
    oof.to_csv(run_dir / "valid_predictions.csv", index=False)
    summary = {
        "finding": "M2 imputation strategy comparison (LightGBM vs logistic regression)",
        "sample_frac": args.sample_frac, "folds": args.fold, "n_rows_scored": int(len(oof)),
        "valid_default_rate": float(oof["TARGET"].mean()),
        "pooled_metrics": pooled.to_dict(orient="records"),
        "pooled_delong_pairs": pooled_pairs.to_dict(orient="records"),
        "fold_info": fold_info,
        "files": {"fold_metrics": "fold_metrics.csv", "fold_pairs": "fold_delong_pairs.csv",
                  "pooled_metrics": "pooled_metrics.csv",
                  "pooled_pairs": "pooled_delong_pairs.csv",
                  "predictions": "valid_predictions.csv"},
        "caveats": [
            "Pilot on a sample: not an official run.",
            "Inputs are the E2 encoder matrices (target-encoded categoricals); categorical "
            "missingness is already absorbed by the encoder, so imputation acts on numeric "
            "columns only.",
            "class_weight=None for both families (so Brier is interpretable); the project R1 "
            "baselines use class_weight='balanced', so absolute numbers differ from R1.",
            "MICE: BayesianRidge, max_iter capped (ConvergenceWarning suppressed), fitted on a "
            "row-capped subsample with n_nearest_features cap, imputations clipped to the "
            "observed training range (via min_value/max_value on train-standardised columns); "
            "it is an approximation of full MICE.",
            "LR inputs are standardised then clipped to +-50 SD.",
            "Pooled metrics concatenate separately fitted per-fold models; DeLong CIs condition "
            "on the fitted models (no training variance).",
        ],
        "total_seconds": time.perf_counter() - t0,
    }
    write_summary(run_dir, summary)
    print("run_dir:", run_dir)
    return run_dir


if __name__ == "__main__":
    main()
