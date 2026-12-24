"""Phase R0 item 3 (docs/CLAUDE_CODE_REVISION_PLAN.md): wall-clock timings on the current machine.

(A) One default-LightGBM 5-fold run in the R3 configuration = arm I of
    scripts/external/compare_legacy_vs_rebuilt.py (run 20261205T105017Z_external_legacy_vs_rebuilt):
    application table, add_external_features(sources=()), E2 FoldCategoricalEncoder fitted per outer
    fold, src.traditional_models.lightgbm(42) (300 trees, LR 0.05). Encoder, fit and predict time are
    recorded separately per fold, because a seed-replicated R1 can re-use the encoded matrices and only
    refit LightGBM. Parity: pooled OOF vs R3 arm I (max |diff|, AUROC).
(B) One fold of U1 (TunedLightGBMClassifier defaults: LR 0.02, 16 leaves, colsample 0.2, inner 10 %
    early stopping, refit) with seed 42 on fold 1 of the cached U1 FoldFeatures matrix
    (results/push/cache/fold1_*; 696 columns). Parity: vs the U1 seed-42 OOF of
    results/runs/20261205T174713Z_predict_kaggle_u1 on the fold-1 validation rows.
Run it with no other heavy job on the machine. The run directory (results/runs/<stamp>_r0_timing)
gets run_meta.json (environment, folds hash) and timing.json.

Usage: .venv/Scripts/python.exe scripts/revision/r0_timing.py --n-jobs 16
Smoke (code path only): ... --smoke --n-jobs 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_application  # noqa: E402
from src.external_data import add_external_features  # noqa: E402
from src.folds import ensure_folds_sha256, get_folds  # noqa: E402
from src.predict_kaggle import _features  # noqa: E402
from src.preprocessing import FoldCategoricalEncoder  # noqa: E402
from src.results_log import make_run_dir  # noqa: E402
from src.traditional_models import TunedLightGBMClassifier, lightgbm  # noqa: E402

SEED = 42
R3_OOF = ROOT / "results" / "runs" / "20261205T105017Z_external_legacy_vs_rebuilt" / "oof_predictions.csv"
U1_OOF = ROOT / "results" / "runs" / "20261205T174713Z_predict_kaggle_u1" / "kaggle_oof_predictions.csv"
CACHE = ROOT / "results" / "push" / "cache"


def part_a(frac, folds, n_jobs, smoke):
    t_load = time.perf_counter()
    base = load_application(sample_frac=frac)
    y = base["TARGET"].to_numpy(dtype=np.int32)
    splits = get_folds(base, y)
    X = _features(add_external_features(base.copy(), sources=()))
    load_s = time.perf_counter() - t_load
    oof = np.full(len(y), np.nan)
    per_fold = []
    for f in folds:
        tr, va = splits[f - 1]
        t0 = time.perf_counter()
        enc = FoldCategoricalEncoder(n_splits=5, random_state=SEED).fit(X.iloc[tr], y[tr])
        Xt = enc.transform_training(X.iloc[tr]).astype(np.float32)
        Xv = enc.transform(X.iloc[va]).astype(np.float32)
        Xt[~np.isfinite(Xt)] = np.nan
        Xv[~np.isfinite(Xv)] = np.nan
        t1 = time.perf_counter()
        model = lightgbm(SEED)
        model.set_params(n_jobs=n_jobs)
        model.fit(Xt, y[tr])
        t2 = time.perf_counter()
        oof[va] = model.predict_proba(Xv)[:, 1]
        t3 = time.perf_counter()
        per_fold.append({"fold": f, "encoder_s": round(t1 - t0, 1), "fit_s": round(t2 - t1, 1),
                         "predict_s": round(t3 - t2, 1), "n_features": int(Xt.shape[1]),
                         "fit_rows": int(len(tr)), "valid_rows": int(len(va))})
        print(f"[A] fold {f}: encoder {t1 - t0:.0f}s fit {t2 - t1:.0f}s predict {t3 - t2:.0f}s "
              f"features {Xt.shape[1]}", flush=True)
    m = np.isfinite(oof)
    res = {"load_and_features_s": round(load_s, 1), "per_fold": per_fold,
           "total_encoder_s": round(sum(p["encoder_s"] for p in per_fold), 1),
           "total_fit_s": round(sum(p["fit_s"] for p in per_fold), 1),
           "total_predict_s": round(sum(p["predict_s"] for p in per_fold), 1),
           "pooled_auroc": float(roc_auc_score(y[m], oof[m]))}
    if not smoke and R3_OOF.exists():
        r3 = pd.read_csv(R3_OOF, usecols=["SK_ID_CURR", "oof_I"]).set_index("SK_ID_CURR")["oof_I"]
        ref = r3.reindex(base["SK_ID_CURR"].to_numpy()).to_numpy()
        res["parity_vs_r3_arm_I"] = {"max_abs_diff": float(np.nanmax(np.abs(ref[m] - oof[m]))),
                                     "r3_auroc": float(roc_auc_score(y[m], ref[m]))}
    return res


def part_b(n_jobs, smoke):
    meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(meta["y"], dtype=np.int32)
    tr = np.asarray(meta["folds"][0]["train"])
    va = np.asarray(meta["folds"][0]["valid"])
    Xf = np.load(CACHE / "fold1_fit.npy")
    Xv = np.load(CACHE / "fold1_valid.npy")
    yf, yv = y[tr], y[va]
    if smoke:
        rng = np.random.default_rng(0)
        sf, sv = np.sort(rng.choice(len(tr), 5000, replace=False)), np.sort(rng.choice(len(va), 2000, replace=False))
        Xf, yf, Xv, yv, va = Xf[sf], yf[sf], Xv[sv], yv[sv], va[sv]
    t0 = time.perf_counter()
    model = TunedLightGBMClassifier(random_state=SEED, fold=1, n_jobs=n_jobs)
    model.fit(Xf, yf)
    t1 = time.perf_counter()
    p = model.predict_proba(Xv)[:, 1]
    t2 = time.perf_counter()
    res = {"fit_s": round(t1 - t0, 1), "predict_s": round(t2 - t1, 1), "n_features": int(Xf.shape[1]),
           "fit_rows": int(len(yf)), "refit_n_estimators": int(model.refit_n_estimators_),
           "fold1_auroc": float(roc_auc_score(yv, p))}
    print(f"[B] U1 fold 1: fit {t1 - t0:.0f}s predict {t2 - t1:.0f}s trees {model.refit_n_estimators_} "
          f"AUROC {res['fold1_auroc']:.5f}", flush=True)
    if not smoke and U1_OOF.exists():
        u1 = pd.read_csv(U1_OOF, usecols=["SK_ID_CURR", "u1_seed42"]).set_index("SK_ID_CURR")["u1_seed42"]
        ref = u1.reindex(np.asarray(meta["train_ids"])[va]).to_numpy()
        res["parity_vs_u1_seed42"] = {"max_abs_diff": float(np.max(np.abs(ref - p))),
                                      "u1_fold1_auroc": float(roc_auc_score(yv, ref))}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    frac, folds = (0.02, [1]) if a.smoke else (1.0, [1, 2, 3, 4, 5])
    run_dir = make_run_dir("r0_timing", sample_frac=frac, smoke=a.smoke, args=vars(a),
                           folds_sha256=ensure_folds_sha256(), seed=SEED)
    print(f"run dir: {run_dir}", flush=True)
    t0 = time.perf_counter()
    res = {"n_jobs": a.n_jobs, "smoke": a.smoke, "sample_frac": frac, "folds": folds}
    res["A_default_lgbm_r3_config"] = part_a(frac, folds, a.n_jobs, a.smoke)
    res["B_u1_one_fold"] = part_b(a.n_jobs, a.smoke)
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    (run_dir / "timing.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "A_default_lgbm_r3_config"}, indent=1))
    print("A totals:", {k: v for k, v in res["A_default_lgbm_r3_config"].items() if k != "per_fold"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
