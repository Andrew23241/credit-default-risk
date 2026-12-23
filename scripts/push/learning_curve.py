"""Ceiling test: how far can MORE ROWS of the same data take the fold-1 model? (diagnostic)

The fold-1 screen model (s_y_ll2 inputs: base v2 ll lpd ll2; U1-protocol LightGBM, LR 0.05, seed 42) is
refitted on stratified subsamples of the fold-1 fit rows (fractions below, seed 42; the cross-fitted
blocks stay as built from all fit rows) and scored on the full fold-1 validation rows, pooled and on
test-like-2 rows (cash loans with bureau_balance). A saturating power law AUROC(n) = a - b * n^(-c) is
fitted by least squares; a is the extrapolated AUROC with unlimited rows of the same kind. If a is
well below 0.81, no learner on these inputs reaches 0.81 by more data; new information is needed.
Writes results/push/analysis/learning_curve.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push import run_push as rp  # noqa: E402
from scripts.push.probe_residual import tl2_mask  # noqa: E402
from src.traditional_models import TunedLightGBMClassifier  # noqa: E402

FRACS = (0.0625, 0.125, 0.25, 0.5, 0.75, 1.0)


def power_law(n, a, b, c):
    return a - b * np.power(n, -c)


def fit_curve(n, auc):
    p0 = (max(auc) + 0.01, 1.0, 0.3)
    (a, b, c), cov = curve_fit(power_law, n, auc, p0=p0, bounds=([0.5, 0, 0.01], [1.0, 100, 2.0]), maxfev=20000)
    return {"a": float(a), "b": float(b), "c": float(c), "se_a": float(np.sqrt(cov[0, 0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="+", default=["base", "v2", "ll", "lpd", "ll2"])
    ap.add_argument("--fracs", type=float, nargs="+", default=list(FRACS))
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--n-jobs", type=int, default=16)
    a = ap.parse_args()
    m = rp.meta()
    y = np.asarray(m["y"], dtype=np.int32)
    train_ids, test_ids = np.asarray(m["train_ids"]), np.asarray(m["test_ids"])
    tr, va = np.asarray(m["folds"][0]["train"]), np.asarray(m["folds"][0]["valid"])
    v2 = pd.read_parquet(rp.PUSH / "features_v2.parquet") if "v2" in a.blocks else None
    mats = [rp.block_matrices(b, 1, (train_ids[tr], train_ids[va], test_ids), v2) for b in a.blocks]
    Xf = np.hstack([mb[0][0] for mb in mats]).astype(np.float32)
    Xv = np.hstack([mb[1][0] for mb in mats]).astype(np.float32)
    del mats, v2
    yf, yv = y[tr], y[va]
    tl = tl2_mask(train_ids, test_ids)[va]
    rng = np.random.default_rng(42)
    perm = {c: rng.permutation(np.flatnonzero(yf == c)) for c in (0, 1)}
    rows = []
    for f in sorted(a.fracs):
        sub = np.sort(np.r_[perm[0][: int(round(f * len(perm[0])))], perm[1][: int(round(f * len(perm[1])))]])
        t0 = time.perf_counter()
        mdl = TunedLightGBMClassifier(learning_rate=a.lr, random_state=42, fold=1, n_jobs=a.n_jobs)
        mdl.fit(Xf[sub], yf[sub])
        p = mdl.predict_proba(Xv)[:, 1]
        r = {"frac": f, "n_fit": int(len(sub)), "auroc": float(roc_auc_score(yv, p)),
             "auroc_tl2": float(roc_auc_score(yv[tl], p[tl])), "trees": int(mdl.refit_n_estimators_),
             "seconds": time.perf_counter() - t0}
        rows.append(r)
        print(f"[lc] frac {f:.4f} n {r['n_fit']}: AUROC {r['auroc']:.5f} TL2 {r['auroc_tl2']:.5f} "
              f"trees {r['trees']} {r['seconds']:.0f}s", flush=True)
    n = np.array([r["n_fit"] for r in rows], float)
    res = {"blocks": a.blocks, "lr": a.lr, "points": rows,
           "fit_pooled": fit_curve(n, np.array([r["auroc"] for r in rows])),
           "fit_tl2": fit_curve(n, np.array([r["auroc_tl2"] for r in rows]))}
    for k in ("fit_pooled", "fit_tl2"):
        fp = res[k]
        fp["at_2x_rows"] = float(power_law(2 * n.max(), fp["a"], fp["b"], fp["c"]))
        fp["at_10x_rows"] = float(power_law(10 * n.max(), fp["a"], fp["b"], fp["c"]))
        print(f"[lc] {k}: asymptote a = {fp['a']:.5f} (se {fp['se_a']:.5f}); 2x rows {fp['at_2x_rows']:.5f}; "
              f"10x rows {fp['at_10x_rows']:.5f}", flush=True)
    out = rp.PUSH / "analysis" / "learning_curve.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
