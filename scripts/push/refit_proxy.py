"""Full-data refit, Phase 1 proxy test (pre-registered in docs/plan_beyond_u1.md, 2026-12-24).

Simulates the Kaggle-time choice inside each outer fold k on f5_v3 inputs (cached fold-k matrices,
LR 0.02, U1 protocol), scored on fold k's outer-valid rows:
  A  mean probability of 5 models, each fitted on 4/5 of the fit rows (stratified inner 5-fold
     split, random_state 0), seed 42                       = today's 5-fold-average practice
  B  one model on all fit rows, seed 42                    = the existing f5_v3 fold model
  C  mean of 3 models on all fit rows, seeds 42, 1, 2      = the proposed full-data refit
Primary: C - A on TL2 rows pooled over the folds, paired DeLong; Phase 2 only if C - A > 0, p < 0.05.
Outputs: results/push/runs/refit_proxy/fold{k}_{A,C_seed1,C_seed2}_valid.npy,
         results/push/analysis/refit_proxy.json.
Usage: python -m scripts.push.refit_proxy [--folds 1 2 3 4 5] [--n-jobs 16] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push.run_push import block_matrices, meta  # noqa: E402
from src.traditional_models import TunedLightGBMClassifier  # noqa: E402

PUSH = ROOT / "results" / "push"
BLOCKS = ["base", "v2", "ll", "lpd", "ll2"]
LR = 0.02
SEEDS_C = (1, 2)            # seed 42 on all fit rows is the existing f5_v3 fold model (B)


def log(*a):
    print(f"[refit_proxy {time.strftime('%H:%M:%S')}]", *a, flush=True)


def fold_inputs(k, v2):
    m = meta()
    tid, teid = np.asarray(m["train_ids"]), np.asarray(m["test_ids"])
    tr, va = np.asarray(m["folds"][k - 1]["train"]), np.asarray(m["folds"][k - 1]["valid"])
    mats = [block_matrices(b, k, (tid[tr], tid[va], teid), v2) for b in BLOCKS]
    X_fit = np.hstack([mb[0][0] for mb in mats]).astype(np.float32)
    X_va = np.hstack([mb[1][0] for mb in mats]).astype(np.float32)
    return X_fit, X_va, tr, va


def fit_predict(X, y, Xv, seed, k, lr, n_jobs):
    model = TunedLightGBMClassifier(learning_rate=lr, random_state=seed, fold=k, n_jobs=n_jobs)
    model.fit(X, y)
    return model.predict_proba(Xv)[:, 1].astype(np.float64), model.refit_n_estimators_


def run_fold(k, out, y, v2, a):
    X_fit, X_va, tr, va = fold_inputs(k, v2)
    y_fit = y[tr]
    lr = 0.1 if a.smoke else LR
    if a.smoke:                                   # code-path check only, never evidence
        rng = np.random.default_rng(0)
        s = rng.choice(len(tr), 20000, replace=False)
        X_fit, y_fit = X_fit[s], y_fit[s]
    fa = out / f"fold{k}_A_valid.npy"
    if not fa.exists():
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        preds = []
        for i, (sub, _) in enumerate(skf.split(np.zeros(len(y_fit)), y_fit)):
            t0 = time.perf_counter()
            p, trees = fit_predict(X_fit[sub], y_fit[sub], X_va, 42, k, lr, a.n_jobs)
            preds.append(p)
            np.save(out / f"fold{k}_A{i}_valid.npy", p)
            log(f"fold {k} A{i}: rows {len(sub)} trees {trees} {time.perf_counter() - t0:.0f}s")
        np.save(fa, np.mean(preds, 0))
    for s in SEEDS_C:
        fc = out / f"fold{k}_C_seed{s}_valid.npy"
        if not fc.exists():
            t0 = time.perf_counter()
            p, trees = fit_predict(X_fit, y_fit, X_va, s, k, lr, a.n_jobs)
            np.save(fc, p)
            log(f"fold {k} C seed {s}: rows {len(y_fit)} trees {trees} {time.perf_counter() - t0:.0f}s")


def compare(folds, out, y, a):
    from scripts.push.analyze_gap import covariates
    from scripts.push.stack_multi import _dl
    m = meta()
    cov, _, _ = covariates(np.asarray(m["train_ids"]), np.asarray(m["test_ids"]))
    tl_all = cov["cash"].to_numpy() & cov["bb"].to_numpy()
    idx, A, B, C = [], [], [], []
    for k in folds:
        va = np.asarray(m["folds"][k - 1]["valid"])
        idx.append(va)
        A.append(np.load(out / f"fold{k}_A_valid.npy"))
        b = np.load(PUSH / "runs" / "f5_v3" / f"fold{k}_seed42_valid.npy")
        B.append(b)
        C.append(np.mean([b] + [np.load(out / f"fold{k}_C_seed{s}_valid.npy") for s in SEEDS_C], 0))
    idx, A, B, C = map(np.concatenate, (idx, A, B, C))
    yy, tl = y[idx], tl_all[idx]
    res = {"folds": folds, "n_rows": int(len(idx)), "n_tl2": int(tl.sum()), "smoke": bool(a.smoke)}
    for name, (p, q) in {"C-A": (C, A), "B-A": (B, A), "C-B": (C, B)}.items():
        for lens, mk in (("tl2", tl), ("pooled", np.ones(len(idx), bool))):
            d = _dl(yy[mk], p[mk], q[mk])
            res[f"{name} {lens}"] = d
            log(f"{name} [{lens:6s}]: {d['delta']:+.5f} [{d['ci_low']:+.5f}, {d['ci_high']:+.5f}] p={d['p']:.3g} "
                f"({d['auc1']:.5f} vs {d['auc2']:.5f})")
    d = res["C-A tl2"]
    res["rule"] = "Phase 2 runs" if d["delta"] > 0 and d["p"] < 0.05 else "Phase 2 does not run"
    log("rule (C - A on TL2 > 0, p < 0.05):", res["rule"])
    if not a.smoke:
        (PUSH / "analysis" / "refit_proxy.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def main(a):
    out = PUSH / "runs" / ("smoke_refit_proxy" if a.smoke else "refit_proxy")
    out.mkdir(parents=True, exist_ok=True)
    y = np.asarray(meta()["y"], dtype=np.int32)
    v2 = pd.read_parquet(PUSH / "features_v2.parquet")
    folds = [1] if a.smoke else a.folds
    for k in folds:
        run_fold(k, out, y, v2, a)
    compare(folds, out, y, a)                     # smoke: printed only, not written
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args())
