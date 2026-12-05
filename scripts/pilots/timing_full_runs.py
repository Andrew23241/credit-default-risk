"""Timing pilot for Checkpoint C CPU estimates (20% sample, fold 1, non-smoke settings).

Times the predict_kaggle / run_experiments per-fold components on 20% fold 1:
FoldFeatures fit, transform_training, outer-valid transform, Kaggle test transform
(48,744 rows), and LightGBM / XGBoost / CatBoost (project configs, n_jobs=4) fit + predict.
Reports baseline LightGBM AUROC on the fold-1 valid rows (noisy: single fold, 20% sample).
Does not run any CLI and writes only under results/smoke/<stamp>_pilot_timing_full_runs/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SEED, baseline_lgbm, load_sample, pilot_run_dir, write_summary  # noqa: E402
from src.metrics import calculate_metrics  # noqa: E402
from src.metrics import delong_test  # noqa: E402
from src.predict_kaggle import FoldFeatures, _aligned_features, make_fold_pipeline  # noqa: E402
from src.traditional_models import HybridPrototypeGBDTClassifier  # noqa: E402
from src.traditional_models import catboost, xgboost  # noqa: E402

N_JOBS = 4


def main():
    t = {}
    s = time.perf_counter()
    frame, y, splits, test = load_sample(0.2, with_test=True)
    t["load_seconds"] = time.perf_counter() - s
    X, X_test = _aligned_features(frame, test)
    tr, va = splits[0]

    s = time.perf_counter()
    feats = FoldFeatures(random_state=SEED).fit(X.iloc[tr], y[tr])
    t["foldfeatures_fit_seconds"] = time.perf_counter() - s
    t["encoder_fit_seconds"] = feats.encoder_seconds_
    t["preprocessor_fit_seconds"] = feats.preprocessing_seconds_
    s = time.perf_counter(); Xt, _ = feats.transform_training(X.iloc[tr])
    t["transform_training_seconds"] = time.perf_counter() - s
    s = time.perf_counter(); Xv, _ = feats.transform(X.iloc[va])
    t["transform_valid_seconds"] = time.perf_counter() - s
    s = time.perf_counter(); Xte, _ = feats.transform(X_test)
    t["transform_test_seconds"] = time.perf_counter() - s

    models = {"lightgbm": baseline_lgbm(n_jobs=N_JOBS),
              "xgboost": xgboost(SEED).set_params(n_jobs=N_JOBS),
              "catboost": catboost(SEED).set_params(thread_count=N_JOBS)}
    aucs = {}
    for name, m in models.items():
        s = time.perf_counter(); m.fit(Xt, y[tr]); t[f"{name}_fit_seconds"] = time.perf_counter() - s
        s = time.perf_counter(); p = m.predict_proba(Xv)[:, 1]
        m.predict_proba(Xte); t[f"{name}_predict_valid_test_seconds"] = time.perf_counter() - s
        aucs[name] = float(calculate_metrics(y[va], p)["AUROC"])

    run_dir = pilot_run_dir("timing_full_runs")
    write_summary(run_dir, {
        "pilot": "timing_full_runs", "sample_frac": 0.2, "fold": 1, "n_jobs": N_JOBS,
        "n_train": int(len(tr)), "n_valid": int(len(va)), "n_test": int(len(X_test)),
        "n_features_after_preprocess": int(Xt.shape[1]),
        "timings_seconds": t, "auroc_fold1_valid": aucs,
        "note": "single fold, 20% sample; AUROC is noisy and only a sanity check",
        "run_dir": str(run_dir)})


class _CappedHybrid(HybridPrototypeGBDTClassifier):
    """Same model as predict_kaggle's hybrid, but GBDT base models capped at N_JOBS threads
    (pilot rule n_jobs <= 4; the project default is n_jobs=-1, so full runs may be faster)."""

    def _new_base_models(self, seed=42):
        models = super()._new_base_models(seed)
        for m in models[1:]:
            params = m.get_params(deep=False)
            if "thread_count" in params:
                m.set_params(thread_count=min(N_JOBS, params.get("thread_count") or N_JOBS))
            elif "n_jobs" in params:
                m.set_params(n_jobs=N_JOBS if params["n_jobs"] in (None, -1) else min(N_JOBS, params["n_jobs"]))
        return models


def proto_main(frac, smoke, kinds):
    """Time dual / hybrid (fit + valid + Kaggle-test inference) on one fold, predict_kaggle path."""
    t = {}
    s = time.perf_counter()
    frame, y, splits, test = load_sample(frac, with_test=True)
    t["load_seconds"] = time.perf_counter() - s
    X, X_test = _aligned_features(frame, test)
    tr, va = splits[0]
    s = time.perf_counter()
    feats = FoldFeatures(random_state=SEED).fit(X.iloc[tr], y[tr])
    t["foldfeatures_fit_seconds"] = time.perf_counter() - s
    Xt, Mt = feats.transform_training(X.iloc[tr])
    Xv, Mv = feats.transform(X.iloc[va])
    Xte, Mte = feats.transform(X_test)
    base = baseline_lgbm(n_jobs=N_JOBS).fit(Xt, y[tr])
    p_base = base.predict_proba(Xv)[:, 1]
    res = {"lightgbm_baseline_auroc": float(calculate_metrics(y[va], p_base)["AUROC"])}
    for kind in kinds:
        pipe = make_fold_pipeline(kind, random_state=SEED, smoke=smoke)
        if kind == "hybrid":
            old = pipe.model
            pipe.model = _CappedHybrid(K=old.K, random_state=old.random_state,
                                       n_splits=old.n_splits, fast_mode=old.fast_mode)
        s = time.perf_counter(); pipe.fit_matrix(feats, Xt, Mt, y[tr])
        t[f"{kind}_fit_seconds"] = time.perf_counter() - s
        s = time.perf_counter(); p = pipe.predict_proba_matrix(Xv, Mv)[:, 1]
        t[f"{kind}_valid_inference_seconds"] = time.perf_counter() - s
        s = time.perf_counter(); pipe.predict_proba_matrix(Xte, Mte)
        t[f"{kind}_test_inference_seconds"] = time.perf_counter() - s
        d = delong_test(y[va], p, p_base)
        res[kind] = {"auroc": float(calculate_metrics(y[va], p)["AUROC"]), "delong_vs_lgbm": d}
        print(kind, t, res[kind], flush=True)
    name = f"timing_proto_{'smoke' if smoke else 'full'}_f{int(frac*100)}"
    run_dir = pilot_run_dir(name, sample_frac=frac)
    write_summary(run_dir, {
        "pilot": name, "sample_frac": frac, "fold": 1, "smoke_model_settings": smoke,
        "n_jobs_cap": N_JOBS, "n_train": int(len(tr)), "n_valid": int(len(va)),
        "n_test": int(len(X_test)), "timings_seconds": t, "auroc_fold1_valid": res,
        "note": "single fold; AUROC/DeLong are noisy sanity checks, timing is the deliverable",
        "run_dir": str(run_dir)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proto", action="store_true", help="time dual/hybrid only")
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--smoke", action="store_true", help="smoke model settings (as 5%% Kaggle smoke)")
    ap.add_argument("--kinds", default="dual,hybrid")
    a = ap.parse_args()
    if a.proto:
        proto_main(a.frac, a.smoke, a.kinds.split(","))
    else:
        main()
