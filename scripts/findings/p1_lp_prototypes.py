"""P1: tuned-lambda FL-Median and LP-relaxation prototype scores vs the existing prototypes.

Same features and folds as the R2 prototype suite (fold-local encoder + LeakFreePreprocessor,
top-k importance-weighted features, missing values kept as NaN for the overlap-L2 distance).
Per outer fold, all hyper-parameters (lambda, K, rho, score type) and all Platt calibrators
are chosen on an inner 25% holdout of the OUTER-TRAINING rows; the scored fold is only
transformed and scored. Grid results on the scored fold are written as diagnostics only.

Models (all standalone classifiers):
  kmedians_K30     BalancedPrototypeClassifier K=30 k-medians, supervised (R2 configuration)
  dual_manifold    DualManifoldPrototypeClassifier K=10 as in run_experiments, but on the
                   same top-40 matrix as the others (R6 itself used all weighted features) [--with-dual]
  fl_lambda_0.3    greedy FL-Median at the ablation's fixed lambda = 0.30
  fl_tuned         greedy FL-Median, lambda chosen on the inner holdout
  lp_outlier       k-median-with-outliers LP on non-defaulters (K, rho, z/cost chosen inner)
  lp_outlier_raw_z the fractional outlier mass z itself, no calibration
  lp_margin        per-class fractional k-median LP costs -> margin (K chosen inner)
  dual_lp          logistic on (lp_margin, lp_outlier score), fitted on the inner holdout

Usage:
  python -m scripts.findings.p1_lp_prototypes --sample-frac 0.2 --folds 1 2 3 4 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_application  # noqa: E402
from src.external_data import add_external_features  # noqa: E402
from src.folds import ensure_folds_sha256, get_folds  # noqa: E402
from src.lp_prototypes import (OutlierLPClassifier, _safe_auc, TunedFLMedianClassifier,  # noqa: E402
                               _platt, _platt_apply)
from src.metrics import calculate_metrics, delong_test  # noqa: E402
from src.preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor  # noqa: E402
from src.prototype_model import (BalancedPrototypeClassifier,  # noqa: E402
                                 DualManifoldPrototypeClassifier)
from src.results_log import make_run_dir  # noqa: E402
from src.run_experiments import numeric_features  # noqa: E402

SEED = 42


def fold_matrices(X, y, train, valid, top_k):
    enc = FoldCategoricalEncoder().fit(X.iloc[train], y[train])
    tr = enc.transform_training(X.iloc[train])
    va = enc.transform(X.iloc[valid])
    pre = LeakFreePreprocessor(scaling="robust",
                               feature_selection="top_k" if top_k else "importance_weighted",
                               top_k=top_k or 40, feature_names=enc.feature_names_out_).fit(tr, y[train])
    Xt, mt = pre.transform_with_mask(tr)
    Xv, mv = pre.transform_with_mask(va)
    Xt, Xv = Xt.astype(np.float32), Xv.astype(np.float32)
    Xt[mt == 0] = np.nan
    Xv[mv == 0] = np.nan
    return Xt, Xv, pre.weights_.astype(np.float32)


def run(a):
    start_all = time.perf_counter()
    frame = add_external_features(load_application(sample_frac=a.sample_frac))
    X, y = numeric_features(frame)
    for column in X.select_dtypes(include=[np.number]).columns:
        X[column] = X[column].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    folds = get_folds(frame, y)
    folds_hash = ensure_folds_sha256()
    run_dir = make_run_dir("p1_lp_prototypes", sample_frac=a.sample_frac, smoke=a.sample_frac < 1,
                           args=a, folds_sha256=folds_hash, seed=SEED)
    print(f"run dir: {run_dir}", flush=True)

    oof = {}
    fold_rows, lam_rows, grid_rows, fit_info = [], [], [], []
    scored = np.zeros(len(y), dtype=bool)
    for fold in a.folds:
        train, valid = folds[fold - 1]
        t0 = time.perf_counter()
        Xt, Xv, w = fold_matrices(X, y, train, valid, a.top_k)
        prep_s = time.perf_counter() - t0
        yt, yv = y[train], y[valid]
        preds, secs = {}, {}

        t = time.perf_counter()
        base = BalancedPrototypeClassifier(K=30, metric="overlap_l2", training_mode="supervised",
                                           center_update="kmedians", feature_weights=w,
                                           random_state=SEED).fit(Xt, yt)
        preds["kmedians_K30"] = base.predict_proba(Xv)[:, 1]
        secs["kmedians_K30"] = time.perf_counter() - t

        if a.with_dual:
            t = time.perf_counter()
            dual = DualManifoldPrototypeClassifier(K=10, metric="overlap_l2", feature_weights=w,
                                                   random_state=SEED).fit(Xt, yt)
            preds["dual_manifold"] = dual.predict_proba(Xv)[:, 1]
            secs["dual_manifold"] = time.perf_counter() - t

        t = time.perf_counter()
        fl = TunedFLMedianClassifier(lambdas=tuple(a.lambdas), max_medoids=a.fl_max_medoids,
                                     fit_rows=a.fl_fit_rows, n_candidates=a.fl_candidates,
                                     feature_weights=w, random_state=SEED).fit(Xt, yt)
        preds["fl_tuned"] = fl.predict_proba(Xv)[:, 1]
        sweep_v = fl.margins_all(Xv)
        sweep_b = fl.margins_all(Xt[fl.holdout_rows_])
        fixed = 0.3 if 0.3 in sweep_b else max(sweep_b)
        calib03 = _platt(sweep_b[fixed], yt[fl.holdout_rows_])
        preds["fl_lambda_0.3"] = _platt_apply(calib03, sweep_v[fixed])
        secs["fl_tuned"] = time.perf_counter() - t
        for lam in fl.lambdas:
            k0, k1 = fl.fit_info_["k_by_lambda"][lam]
            lam_rows.append({"fold": fold, "lambda": lam, "k0": k0, "k1": k1,
                             "inner_auc": fl.fit_info_["inner_auc"][lam],
                             "valid_auc_diagnostic": _safe_auc(yv, sweep_v[lam]),
                             "chosen": lam == fl.lambda_})

        t = time.perf_counter()
        lp = OutlierLPClassifier(Ks=tuple(a.lp_ks), rhos=tuple(a.lp_rhos), fit_rows=a.lp_fit_rows,
                                 n_candidates=a.lp_candidates, feature_weights=w,
                                 random_state=SEED).fit(Xt, yt)
        lp_probs, lp_raw = lp.predict_all(Xv)
        preds.update(lp_probs)
        secs["lp_all"] = time.perf_counter() - t
        for d in lp.fit_info_["lp_diag"]:
            row = {"fold": fold, **d}
            if d["kind"] == "outlier":
                for which in ("z", "cost"):
                    s = lp_raw[f"outlier|{d['K']}|{d['rho']}|{which}"]
                    row[f"valid_auc_{which}_diagnostic"] = _safe_auc(yv, s)
                row["share_valid_z_strictly_fractional"] = float(np.mean(
                    (lp_raw[f"outlier|{d['K']}|{d['rho']}|z"] > 1e-6)
                    & (lp_raw[f"outlier|{d['K']}|{d['rho']}|z"] < 1 - 1e-6)))
            else:
                row["valid_auc_margin_diagnostic"] = _safe_auc(yv, lp_raw[f"margin|{d['K']}"])
            grid_rows.append(row)

        for name, p in preds.items():
            oof.setdefault(name, np.full(len(y), np.nan))[valid] = p
            m = calculate_metrics(yv, p)
            fold_rows.append({"fold": fold, "model": name, **m, "n_valid": len(valid),
                              "seconds": secs.get(name, secs.get("lp_all") if name.startswith(("lp_", "dual_lp")) else secs.get("fl_tuned"))})
        scored[valid] = True
        fit_info.append({"fold": fold, "prep_seconds": prep_s,
                         "fl": {k: v for k, v in fl.fit_info_.items() if k != "inner_auc"},
                         "fl_inner_auc": {str(k): v for k, v in fl.fit_info_["inner_auc"].items()},
                         "lp_best_outlier": lp.fit_info_["best_outlier"],
                         "lp_best_margin": lp.fit_info_["best_margin"],
                         "lp_inner_auc": lp.fit_info_["inner_auc"], "seconds": secs})
        msg = " ".join(f"{k}={_safe_auc(yv, v):.4f}" for k, v in preds.items())
        print(f"fold {fold}: lambda*={fl.lambda_} (K0={fl.fit_info_['k0']},K1={fl.fit_info_['k1']}) "
              f"lp*={lp.fit_info_['best_outlier']} margin*={lp.fit_info_['best_margin']} | {msg} "
              f"| {time.perf_counter() - t0:.0f}s", flush=True)

    # pooled metrics + paired DeLong on the scored rows
    idx = np.flatnonzero(scored)
    pooled, tests = [], []
    for name, p in oof.items():
        pooled.append({"model": name, **calculate_metrics(y[idx], p[idx]), "n": len(idx)})
    for ref in ("kmedians_K30", "fl_lambda_0.3", "dual_manifold"):
        if ref not in oof:
            continue
        for name, p in oof.items():
            if name == ref:
                continue
            r = delong_test(y[idx], p[idx], oof[ref][idx])
            tests.append({"model": name, "reference": ref, **r})

    pd.DataFrame(fold_rows).to_csv(run_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(pooled).sort_values("AUROC", ascending=False).to_csv(run_dir / "pooled_metrics.csv", index=False)
    pd.DataFrame(tests).to_csv(run_dir / "delong.csv", index=False)
    pd.DataFrame(lam_rows).to_csv(run_dir / "fl_lambda_sweep.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(run_dir / "lp_grid.csv", index=False)
    oof_df = pd.DataFrame({"SK_ID_CURR": frame["SK_ID_CURR"].to_numpy(), "TARGET": y})
    for name, p in oof.items():
        oof_df[name] = p
    oof_df[scored].to_csv(run_dir / "oof_predictions.csv.gz", index=False)
    (run_dir / "fit_info.json").write_text(json.dumps(fit_info, indent=1, default=float), encoding="utf-8")
    summary = {
        "finding": "P1 tuned-lambda FL-Median and LP-relaxation prototypes",
        "sample_frac": a.sample_frac, "folds": a.folds, "n_scored": int(len(idx)),
        "pilot": a.sample_frac < 1, "top_k": a.top_k, "folds_sha256": folds_hash,
        "selection": "lambda, K, rho, score type and Platt calibrators chosen on an inner 25% "
                     "holdout of the outer-training rows; scored-fold grid AUROCs are diagnostics only",
        "pooled_auroc": {r["model"]: r["AUROC"] for r in pooled},
        "seconds": time.perf_counter() - start_all,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(pd.DataFrame(pooled).sort_values("AUROC", ascending=False)[["model", "AUROC", "PR-AUC", "Brier", "ECE"]].to_string(index=False))
    print(f"done in {summary['seconds']:.0f}s -> {run_dir}")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample-frac", type=float, default=0.2)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--with-dual", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lambdas", type=float, nargs="+",
                   default=[0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001])
    p.add_argument("--fl-max-medoids", type=int, default=200)
    p.add_argument("--fl-fit-rows", type=int, default=4000)
    p.add_argument("--fl-candidates", type=int, default=600)
    p.add_argument("--lp-ks", type=int, nargs="+", default=[10, 30, 60])
    p.add_argument("--lp-rhos", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    p.add_argument("--lp-fit-rows", type=int, default=1500)
    p.add_argument("--lp-candidates", type=int, default=150)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())
