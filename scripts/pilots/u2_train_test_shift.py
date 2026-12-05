"""Pilot U2: train/test shift (adversarial validation + importance weighting + Cash-only CV).

Single outer fold (fold 1) on a 20% stratified sample. These are PILOT numbers (noisy), not
final results. Never uses TARGET for the adversarial task and never uses Kaggle LB.

(a) Adversarial validation: outer-train rows (label 0) vs all Kaggle test rows (label 1), both
    encoded with the same FoldCategoricalEncoder fitted on outer-train rows only and applied
    with ``transform`` (identical maps on both sides, so the OOF-vs-full-map difference of
    target encodings cannot fake a shift). 5-fold stratified CV over the pool -> AUROC and
    mean gain importance.
(b) Importance weights w = p/(1-p) for outer-train rows from the cross-fitted adversarial
    predictions, clipped to [0.1, 10], normalised to mean 1. Baseline LightGBM trained on the
    E2 matrix (OOF target encodings for outer-train) with and without sample_weight=w; scored
    on the outer validation fold overall and on Cash-loan rows only (DeLong paired test).
(c) Cash-only vs all-rows AUROC of the unweighted baseline.

Run: .venv/Scripts/python.exe scripts/pilots/u2_train_test_shift.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.metrics import calculate_metrics, delong_test  # noqa: E402
from src.predict_kaggle import _features  # noqa: E402
from src.preprocessing import FoldCategoricalEncoder  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

N_JOBS = 4
SAMPLE_FRAC = 0.2
FOLD = 1
CASH = "Cash loans"


def _clean(a):
    a = np.asarray(a, dtype=np.float32)
    a[~np.isfinite(a)] = np.nan
    return a


def adversarial_cv(X, label, names, n_splits=5):
    """Cross-fitted adversarial predictions, AUROC and mean gain importance."""
    oof = np.zeros(len(label), dtype=np.float64)
    gain = np.zeros(X.shape[1], dtype=np.float64)
    fold_auc = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr, va in skf.split(X, label):
        model = baseline_lgbm(n_jobs=N_JOBS, class_weight=None)
        model.fit(X[tr], label[tr])
        oof[va] = model.predict_proba(X[va])[:, 1]
        fold_auc.append(float(roc_auc_score(label[va], oof[va])))
        gain += model.booster_.feature_importance(importance_type="gain")
    gain /= n_splits
    imp = (pd.DataFrame({"feature": names, "gain": gain})
           .sort_values("gain", ascending=False).reset_index(drop=True))
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    return oof, float(roc_auc_score(label, oof)), fold_auc, imp


def compare(y, p_variant, p_base):
    d = delong_test(y, p_variant, p_base)
    return {"n": int(len(y)), "positives": int(y.sum()),
            "auc_variant": d["auc1"], "auc_baseline": d["auc2"], "delta": d["delta"],
            "ci_low": d["ci_low"], "ci_high": d["ci_high"], "p": d["p"],
            "variant_metrics": calculate_metrics(y, p_variant),
            "baseline_metrics": calculate_metrics(y, p_base)}


def main():
    t0 = time.perf_counter()
    run_dir = Path(pilot_run_dir("u2_train_test_shift", sample_frac=SAMPLE_FRAC,
                                 args={"fold": FOLD, "n_jobs": N_JOBS}))
    frame, y, splits, test = load_sample(SAMPLE_FRAC, with_test=True)
    train_idx, valid_idx = splits[FOLD - 1]
    print(f"sample rows={len(frame)} test rows={len(test)} train={len(train_idx)} valid={len(valid_idx)}",
          flush=True)

    # ---- contract-type shares (cross-check of audit R3.3-6) --------------------------------
    ct = frame["NAME_CONTRACT_TYPE"].astype(str)
    shares = {
        "cash_share_sample_all": float((ct == CASH).mean()),
        "cash_share_outer_train": float((ct.iloc[train_idx] == CASH).mean()),
        "cash_share_outer_valid": float((ct.iloc[valid_idx] == CASH).mean()),
        "cash_share_test": float((test["NAME_CONTRACT_TYPE"].astype(str) == CASH).mean()),
        "default_rate_cash_sample": float(y[(ct == CASH).to_numpy()].mean()),
        "default_rate_revolving_sample": float(y[(ct != CASH).to_numpy()].mean()),
        "audit_reference": "train 90.48% cash vs test 99.10% cash (full data, audit R3.3-6)",
    }
    print(shares, flush=True)

    # ---- encoder fitted on outer-train only -------------------------------------------------
    X_all = _features(frame)
    X_test = _features(test).reindex(columns=X_all.columns)
    t_enc = time.perf_counter()
    enc = FoldCategoricalEncoder(n_splits=5, random_state=SEED).fit(X_all.iloc[train_idx], y[train_idx])
    tr_oof = _clean(enc.transform_training(X_all.iloc[train_idx]))   # E2 training matrix
    tr_map = _clean(enc.transform(X_all.iloc[train_idx]))            # same maps as test
    va = _clean(enc.transform(X_all.iloc[valid_idx]))
    te = _clean(enc.transform(X_test))
    names = list(enc.feature_names_out_)
    encode_seconds = time.perf_counter() - t_enc
    print(f"encoded in {encode_seconds:.1f}s; dims train={tr_oof.shape} test={te.shape}", flush=True)

    cache = encoded_fold(frame, y, splits, fold=FOLD, sample_frac=SAMPLE_FRAC)
    cache_match = bool(cache["train"].shape == tr_oof.shape
                       and np.allclose(cache["train"], tr_oof, equal_nan=True)
                       and np.allclose(cache["valid"], va, equal_nan=True))
    print(f"matches shared pilot cache: {cache_match}", flush=True)

    # ---- (a) adversarial validation ---------------------------------------------------------
    t_adv = time.perf_counter()
    X_pool = np.vstack([tr_map, te])
    label = np.r_[np.zeros(len(tr_map), dtype=np.int32), np.ones(len(te), dtype=np.int32)]
    oof, adv_auc, adv_fold_auc, imp = adversarial_cv(X_pool, label, names)
    adv_seconds = time.perf_counter() - t_adv
    imp.to_csv(run_dir / "adversarial_gain_importance.csv", index=False)
    top15 = imp.head(15)
    print(f"adversarial AUROC={adv_auc:.4f} folds={np.round(adv_fold_auc, 4)} ({adv_seconds:.0f}s)",
          flush=True)
    print(top15.to_string(), flush=True)

    # Variant: drop every column whose name mentions NAME_CONTRACT_TYPE (is the shift only contract type?)
    keep = [i for i, n in enumerate(names) if "CONTRACT_TYPE" not in n.upper()]
    _, adv_auc_noct, adv_fold_auc_noct, imp_noct = adversarial_cv(
        X_pool[:, keep], label, [names[i] for i in keep])
    print(f"adversarial AUROC without contract-type columns={adv_auc_noct:.4f} "
          f"(dropped {len(names) - len(keep)} cols)", flush=True)

    # Adversarial AUROC restricted to Cash rows on both sides (from the same OOF predictions)
    cash_tr = (ct.iloc[train_idx] == CASH).to_numpy()
    cash_te = (test["NAME_CONTRACT_TYPE"].astype(str) == CASH).to_numpy()
    cash_pool = np.r_[cash_tr, cash_te]
    adv_auc_cash_rows = float(roc_auc_score(label[cash_pool], oof[cash_pool]))

    # ---- (b) importance weights -------------------------------------------------------------
    p_tr = np.clip(oof[: len(tr_map)], 1e-6, 1 - 1e-6)
    w_raw = p_tr / (1 - p_tr)
    w = np.clip(w_raw, 0.1, 10.0)
    w = w / w.mean()
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    weight_stats = {
        "raw_min": float(w_raw.min()), "raw_max": float(w_raw.max()),
        "frac_clipped_low": float((w_raw < 0.1).mean()), "frac_clipped_high": float((w_raw > 10).mean()),
        "final_min": float(w.min()), "final_p50": float(np.median(w)), "final_p99": float(np.quantile(w, 0.99)),
        "final_max": float(w.max()),
        "effective_sample_size": ess, "ess_fraction": ess / len(w),
        "mean_weight_cash": float(w[cash_tr].mean()), "mean_weight_revolving": float(w[~cash_tr].mean()),
        "weighted_cash_share": float(w[cash_tr].sum() / w.sum()),
    }
    print(weight_stats, flush=True)

    y_tr, y_va = y[train_idx], y[valid_idx]
    t_fit = time.perf_counter()
    base = baseline_lgbm(n_jobs=N_JOBS).fit(tr_oof, y_tr)
    base_fit_seconds = time.perf_counter() - t_fit
    t_fit = time.perf_counter()
    weighted = baseline_lgbm(n_jobs=N_JOBS).fit(tr_oof, y_tr, sample_weight=w)
    weighted_fit_seconds = time.perf_counter() - t_fit
    p_base = base.predict_proba(va)[:, 1]
    p_w = weighted.predict_proba(va)[:, 1]

    cash_va = (ct.iloc[valid_idx] == CASH).to_numpy()
    res_all = compare(y_va, p_w, p_base)
    res_cash = compare(y_va[cash_va], p_w[cash_va], p_base[cash_va])
    print("weighted vs baseline, all valid:", {k: res_all[k] for k in
          ("n", "auc_variant", "auc_baseline", "delta", "ci_low", "ci_high", "p")}, flush=True)
    print("weighted vs baseline, cash valid:", {k: res_cash[k] for k in
          ("n", "auc_variant", "auc_baseline", "delta", "ci_low", "ci_high", "p")}, flush=True)

    # ---- (c) Cash-only CV report for the unweighted baseline --------------------------------
    cash_report = {
        "baseline_auc_all_valid": float(roc_auc_score(y_va, p_base)),
        "baseline_auc_cash_valid": float(roc_auc_score(y_va[cash_va], p_base[cash_va])),
        "baseline_auc_revolving_valid": float(roc_auc_score(y_va[~cash_va], p_base[~cash_va])),
        "n_cash_valid": int(cash_va.sum()), "n_revolving_valid": int((~cash_va).sum()),
        "pos_cash_valid": int(y_va[cash_va].sum()), "pos_revolving_valid": int(y_va[~cash_va].sum()),
        # Test-mix reweighting of validation: Cash rows re-weighted to the test cash share.
    }
    print(cash_report, flush=True)

    summary = {
        "pilot": "U2 train/test shift", "fold": FOLD, "sample_frac": SAMPLE_FRAC, "seed": SEED,
        "note": "single outer fold on a 20% sample; noisy pilot numbers, not final results",
        "contract_type_shares": shares,
        "encoder": {"fit_rows": "outer-train only", "dims": len(names),
                    "encode_seconds": encode_seconds, "matches_shared_pilot_cache": cache_match},
        "adversarial": {
            "pool_train_rows": int(len(tr_map)), "pool_test_rows": int(len(te)),
            "auroc_5fold_cv": adv_auc, "fold_auroc": adv_fold_auc,
            "auroc_cash_rows_only_same_oof": adv_auc_cash_rows,
            "auroc_without_contract_type_cols": adv_auc_noct,
            "fold_auroc_without_contract_type_cols": adv_fold_auc_noct,
            "top15_by_gain": top15.to_dict(orient="records"),
            "top15_by_gain_without_contract_type_cols": imp_noct.head(15).to_dict(orient="records"),
            "seconds": adv_seconds,
        },
        "importance_weights": weight_stats,
        "weighted_vs_baseline_all_valid": res_all,
        "weighted_vs_baseline_cash_valid": res_cash,
        "cash_only_cv_report": cash_report,
        "timing": {"baseline_fit_seconds": base_fit_seconds, "weighted_fit_seconds": weighted_fit_seconds,
                   "total_seconds": time.perf_counter() - t0},
    }
    np.savez_compressed(run_dir / "predictions.npz", valid_idx=valid_idx, y_valid=y_va,
                        p_baseline=p_base, p_weighted=p_w, cash_valid=cash_va,
                        adv_oof=oof, adv_label=label, train_weights=w)
    write_summary(run_dir, summary)
    print(f"run_dir={run_dir}")


if __name__ == "__main__":
    main()
