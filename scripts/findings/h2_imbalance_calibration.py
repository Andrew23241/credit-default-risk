"""Finding H2: imbalance tricks hurt calibration, not ranking (pilot).

20% stratified sample, fixed outer fold 1, cached E2 encoder matrices (scripts/pilots/common.py).
Arms (baseline LightGBM params, seed 42; the project baseline itself uses
  class_weight='balanced', so 'none' overrides class_weight=None and 'class_weight' = project baseline; resampling applied to TRAINING rows only):
  none, class_weight (class_weight='balanced'), rus (random undersampling to 1:1),
  ros (random oversampling to 1:1), smote (imblearn SMOTE 1:1; NaNs median-imputed with
  training-fold medians for this arm only; training rows capped at --smote-cap by a
  stratified subsample before SMOTE; disclosed in summary.json).
Metrics on the fold-1 validation rows: AUROC, PR-AUC, Brier, ECE (10 equal-width bins),
mean predicted PD vs observed default rate, DeLong vs 'none'.
Platt: a stratified 20% inner holdout of the TRAINING fold is held out; the arm is refit
on the remaining 80% (resampled the same way), a logistic regression on logit(p) is fitted
on the untouched inner holdout, and the calibrated model is scored on the validation fold.
The validation fold is never used for fitting anything.
Also tabulates teammate Stage 2 AUROC deltas vs their Stage 1 baseline (same model) from
tables/teammate_stage1_4/summary_key_columns.csv (their numbers, not recomputed).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.metrics import delong_test  # noqa: E402

ARMS = ["none", "class_weight", "rus", "ros", "smote"]
TEAMMATE_CSV = ROOT / "tables" / "teammate_stage1_4" / "summary_key_columns.csv"


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-width bins on [0, 1]."""
    y = np.asarray(y, float); p = np.asarray(p, float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def resample(arm, X, y, rng, smote_cap=40000):
    """Return (X, y, info) for the arm. Never touches validation rows."""
    info = {"n_in": int(len(y)), "pos_in": int(y.sum())}
    pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    if arm == "rus":
        keep = np.concatenate([pos, rng.choice(neg, size=len(pos), replace=False)])
    elif arm == "ros":
        keep = np.concatenate([neg, pos, rng.choice(pos, size=len(neg) - len(pos), replace=True)])
    elif arm == "smote":
        from imblearn.over_sampling import SMOTE
        if len(y) > smote_cap:
            sub, _ = train_test_split(np.arange(len(y)), train_size=smote_cap,
                                      stratify=y, random_state=SEED)
            X, y = X[sub], y[sub]
            info["capped_to"] = int(smote_cap)
        X, y = SMOTE(random_state=SEED).fit_resample(X, y)
        info.update(n_out=int(len(y)), pos_out=int(y.sum()))
        return X, y, info
    else:
        return X, y, info
    rng.shuffle(keep)
    info.update(n_out=int(len(keep)), pos_out=int(y[keep].sum()))
    return X[keep], y[keep], info


def impute_median(Xtr, *others):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    out = []
    for X in (Xtr, *others):
        X = X.copy(); r, c = np.where(np.isnan(X)); X[r, c] = med[c]; out.append(X)
    return out


def fit_arm(arm, Xtr, ytr, Xeval, n_jobs, smote_cap, rng):
    if arm == "smote":
        Xtr, *Xeval = impute_median(Xtr, *Xeval)
    Xr, yr, info = resample(arm, Xtr, ytr, rng, smote_cap)
    # The project baseline (src/traditional_models.lightgbm) already sets class_weight='balanced';
    # 'none' and the resampling arms override it to None so each arm applies ONE correction.
    model = baseline_lgbm(n_jobs=n_jobs, class_weight="balanced" if arm == "class_weight" else None)
    model.fit(Xr, yr)
    return [model.predict_proba(X)[:, 1] for X in Xeval], info


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def metrics(y, p):
    return {"auroc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "ece10": ece(y, p),
            "mean_pred": float(np.mean(p)), "observed_rate": float(np.mean(y))}


def teammate_stage2(path=TEAMMATE_CSV):
    df = pd.read_csv(path)
    base = df[df["stage"].str.startswith("Stage 1") & (df["method"] == "baseline")]
    base = base.set_index("model")["roc_auc_fold_mean"]
    s2 = df[df["stage"].str.startswith("Stage 2")].copy()
    s2 = s2[s2["model"].isin(base.index)]
    s2["baseline_roc_auc_fold_mean"] = s2["model"].map(base)
    s2["delta_vs_baseline"] = s2["roc_auc_fold_mean"] - s2["baseline_roc_auc_fold_mean"]
    return s2[["row", "experiment", "model", "method", "roc_auc_fold_mean",
               "baseline_roc_auc_fold_mean", "delta_vs_baseline", "average_precision_fold_mean"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--smote-cap", type=int, default=40000)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    a = ap.parse_args(argv)
    arms = list(a.arms)
    notes = []
    if "smote" in arms:
        try:
            import imblearn  # noqa: F401
        except ImportError:
            arms.remove("smote"); notes.append("imblearn not installed: SMOTE skipped")
    run_dir = Path(pilot_run_dir("h2_imbalance_calibration", a.sample_frac, vars(a)))
    frame, y, splits = load_sample(a.sample_frac)
    enc = encoded_fold(frame, y, splits, fold=a.fold, sample_frac=a.sample_frac)
    Xtr, Xva = enc["train"], enc["valid"]
    ytr, yva = y[enc["train_idx"]], y[enc["valid_idx"]]
    itr, ical = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr, random_state=SEED)

    rows, preds, infos = [], {}, {}
    for arm in arms:
        t = time.perf_counter()
        (p,), info = fit_arm(arm, Xtr, ytr, [Xva], a.n_jobs, a.smote_cap, np.random.default_rng(SEED))
        (p_cal_in, p_va_in), _ = fit_arm(arm, Xtr[itr], ytr[itr], [Xtr[ical], Xva], a.n_jobs,
                                         a.smote_cap, np.random.default_rng(SEED))
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_cal_in), ytr[ical])
        p_platt = platt.predict_proba(logit(p_va_in))[:, 1]
        preds[arm] = p; infos[arm] = info
        r = {"arm": arm, **metrics(yva, p)}
        m80 = metrics(yva, p_va_in); mp = metrics(yva, p_platt)
        r.update({"auroc_inner80_raw": m80["auroc"], "brier_inner80_raw": m80["brier"],
                  "auroc_platt": mp["auroc"], "brier_platt": mp["brier"], "ece10_platt": mp["ece10"],
                  "mean_pred_platt": mp["mean_pred"], "seconds": time.perf_counter() - t})
        if arm != "none" and "none" in preds:
            d = delong_test(yva, preds[arm], preds["none"])
            r.update({"delong_delta_vs_none": d["delta"], "delong_ci_low": d["ci_low"],
                      "delong_ci_high": d["ci_high"], "delong_p": d["p"]})
        rows.append(r); print(r, flush=True)

    res = pd.DataFrame(rows); res.to_csv(run_dir / "h2_arms.csv", index=False)
    tm = teammate_stage2(); tm.to_csv(run_dir / "h2_teammate_stage2_deltas.csv", index=False)
    write_summary(run_dir, {"finding": "H2", "sample_frac": a.sample_frac, "fold": a.fold,
                            "n_train": int(len(ytr)), "n_valid": int(len(yva)),
                            "n_inner_fit": int(len(itr)), "n_inner_platt": int(len(ical)),
                            "resample_info": infos, "notes": notes,
                            "arms": rows, "teammate_csv": str(TEAMMATE_CSV.relative_to(ROOT))})
    return run_dir


if __name__ == "__main__":
    main()
