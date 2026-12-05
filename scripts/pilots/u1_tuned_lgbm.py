"""Pilot U1: tuned LightGBM with inner early stopping (Checkpoint C pilot, NOT a final result).

Protocol (scripts/pilots/common.py): 20% stratified sample, fixed outer fold 1, cached
E2-style encoder matrices. Baseline = project LightGBM (300 trees, lr 0.05).

Variant configs (lr 0.02, up to 5000 trees, early stopping patience 200; metric="auc" is the ONLY tracked metric, so best_iteration = inner AUC argmax):
  * cfgA: num_leaves 32, colsample 0.3, subsample 0.8 (freq 1), min_child_samples 70, L2 5
  * cfgB: same but num_leaves 16, colsample 0.2
Early stopping uses an INNER stratified 10% holdout carved from outer-train rows only.
Each config is then refit on 100% of outer-train with round(best_iter / 0.9) trees.
The outer validation fold is used only for reporting; any config choice for the full run
must be made on inner-holdout AUROC (reported as inner_auc).

Run: .venv/Scripts/python.exe scripts/pilots/u1_tuned_lgbm.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.metrics import calculate_metrics, delong_test  # noqa: E402

N_JOBS = 4
SAMPLE_FRAC = 0.2
FOLD = 1

CONFIGS = {
    "cfgA_nl32_cs0.3": dict(num_leaves=32, colsample_bytree=0.3),
    "cfgB_nl16_cs0.2": dict(num_leaves=16, colsample_bytree=0.2),
}
COMMON = dict(learning_rate=0.02, subsample=0.8, subsample_freq=1, min_child_samples=70,
              reg_lambda=5.0, reg_alpha=0.0, max_depth=-1, random_state=SEED,
              verbosity=-1, n_jobs=N_JOBS, metric="auc")


def variant(n_estimators, **cfg):
    return LGBMClassifier(n_estimators=n_estimators, **COMMON, **cfg)


def compare(y, p_variant, p_base):
    d = delong_test(y, p_variant, p_base)
    return {"auc_variant": d["auc1"], "auc_baseline": d["auc2"], "delta": d["delta"],
            "ci_low": d["ci_low"], "ci_high": d["ci_high"], "p": d["p"], "se": d["se"]}


def main():
    run_dir = pilot_run_dir("u1_tuned_lgbm", sample_frac=SAMPLE_FRAC,
                            args={"fold": FOLD, "configs": list(CONFIGS), "n_jobs": N_JOBS})
    t0 = time.perf_counter()
    frame, y, splits = load_sample(SAMPLE_FRAC)
    data = encoded_fold(frame, y, splits, fold=FOLD, sample_frac=SAMPLE_FRAC)
    Xtr, Xva = data["train"], data["valid"]
    ytr, yva = y[data["train_idx"]], y[data["valid_idx"]]
    print(f"train {Xtr.shape}, valid {Xva.shape}, pos rate train {ytr.mean():.4f} valid {yva.mean():.4f}")

    # Baseline (as in the project).
    start = time.perf_counter()
    base = baseline_lgbm(n_jobs=N_JOBS).fit(Xtr, ytr)
    base_sec = time.perf_counter() - start
    p_base = base.predict_proba(Xva)[:, 1]
    summary = {
        "pilot": "U1 tuned LightGBM with inner early stopping",
        "warning": "single outer fold, 20% sample: noisy; not a final result",
        "rows": {"outer_train": int(len(ytr)), "outer_valid": int(len(yva)), "features": int(Xtr.shape[1])},
        "baseline": {"fit_seconds": base_sec, "valid_metrics": calculate_metrics(yva, p_base)},
        "variants": {},
    }

    # Inner holdout carved from outer-train only.
    in_tr, in_ho = train_test_split(np.arange(len(ytr)), test_size=0.10, stratify=ytr, random_state=SEED)
    print(f"inner train {len(in_tr)}, inner holdout {len(in_ho)} (pos {ytr[in_ho].sum()})")
    # Baseline AUROC on the inner holdout too (baseline refit on inner-train), for reference.
    base_inner = baseline_lgbm(n_jobs=N_JOBS).fit(Xtr[in_tr], ytr[in_tr])
    summary["baseline"]["inner_auc"] = float(roc_auc_score(ytr[in_ho], base_inner.predict_proba(Xtr[in_ho])[:, 1]))

    for name, cfg in CONFIGS.items():
        res = {"params": {**COMMON, **cfg}}
        start = time.perf_counter()
        es_model = variant(5000, **cfg).fit(
            Xtr[in_tr], ytr[in_tr], eval_set=[(Xtr[in_ho], ytr[in_ho])], eval_metric="auc",
            callbacks=[lgb.early_stopping(200, first_metric_only=True, verbose=False)])
        res["es_fit_seconds"] = time.perf_counter() - start
        best = int(es_model.best_iteration_)
        res["best_iteration"] = best
        res["es_metrics_tracked"] = sorted(es_model.evals_result_["valid_0"].keys())
        res["inner_auc_curve_argmax"] = int(np.argmax(es_model.evals_result_["valid_0"]["auc"])) + 1
        res["inner_auc"] = float(roc_auc_score(ytr[in_ho], es_model.predict_proba(Xtr[in_ho], num_iteration=best)[:, 1]))
        p_es = es_model.predict_proba(Xva, num_iteration=best)[:, 1]
        res["es_model_valid"] = {"metrics": calculate_metrics(yva, p_es), "vs_baseline": compare(yva, p_es, p_base)}

        n_refit = int(round(best / 0.9))
        start = time.perf_counter()
        refit = variant(n_refit, **cfg).fit(Xtr, ytr)
        res["refit_n_estimators"] = n_refit
        res["refit_fit_seconds"] = time.perf_counter() - start
        p_rf = refit.predict_proba(Xva)[:, 1]
        res["refit_valid"] = {"metrics": calculate_metrics(yva, p_rf), "vs_baseline": compare(yva, p_rf, p_base),
                              "vs_es_model": compare(yva, p_rf, p_es)}
        np.save(Path(run_dir) / f"pred_valid_{name}_refit.npy", p_rf)
        summary["variants"][name] = res
        print(f"{name}: best_iter={best} inner_auc={res['inner_auc']:.5f} "
              f"es_valid={res['es_model_valid']['metrics']['AUROC']:.5f} "
              f"refit_valid={res['refit_valid']['metrics']['AUROC']:.5f} base={summary['baseline']['valid_metrics']['AUROC']:.5f} "
              f"es_sec={res['es_fit_seconds']:.1f} refit_sec={res['refit_fit_seconds']:.1f}", flush=True)

    np.save(Path(run_dir) / "pred_valid_baseline.npy", p_base)
    summary["inner_selected_config"] = max(summary["variants"], key=lambda k: summary["variants"][k]["inner_auc"])
    summary["selection_note"] = "inner_selected_config chosen by inner-holdout AUROC only; outer-valid not used for choice"
    summary["total_seconds"] = time.perf_counter() - t0
    write_summary(run_dir, summary)
    print(f"run_dir: {run_dir}")


if __name__ == "__main__":
    main()
