"""Build the SELL block (cross-fitted one-hop seller / product node risk) per outer fold.

Uses results/push/cache/meta.json. For fold k only the labels of outer-train applicants
(train_ids[folds[k-1].train]) are used; see src/seller_graph.py for the cross-fit protocol.
Writes results/push/sell/fold{k}_{fit,valid,test}.npy, fold{k}_names.json, diag_fold{k}.json.

Usage: python -m scripts.push.build_sell --folds 1 2 3 4 5 [--n-jobs 4] [--smoke]
  --smoke: ~4% of applicants (sampled by SK_ID_CURR), fold 1 only, written to
           results/push/smoke_sell/.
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

from src.seller_graph import fold_features, load_app, load_loans  # noqa: E402

PUSH = ROOT / "results" / "push"
SMOKE_FRAC = 0.04


def load_meta(smoke):
    m = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(m["y"], dtype=np.int32)
    train_ids = np.asarray(m["train_ids"], dtype=np.int64)
    test_ids = np.asarray(m["test_ids"], dtype=np.int64)
    folds = [{"train": np.asarray(f["train"]), "valid": np.asarray(f["valid"])} for f in m["folds"]]
    keep = None
    if smoke:
        rng = np.random.default_rng(0)
        ktr = rng.random(len(train_ids)) < SMOKE_FRAC
        kte = rng.random(len(test_ids)) < SMOKE_FRAC
        folds = [{p: f[p][ktr[f[p]]] for p in ("train", "valid")} for f in folds]
        test_ids = test_ids[kte]
        keep = np.concatenate([train_ids[ktr], test_ids])
    return y, train_ids, test_ids, folds, keep


def peak_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**30
    except Exception:  # pragma: no cover
        return float("nan")


def main(a):
    import os
    os.chdir(ROOT)
    out = PUSH / ("smoke_sell" if a.smoke else "sell")
    out.mkdir(parents=True, exist_ok=True)
    folds_run = [1] if a.smoke else a.folds
    t = time.perf_counter()
    y, train_ids, test_ids, folds, keep = load_meta(a.smoke)
    loans = load_loans(keep)
    X_app, cats = load_app(keep)
    print(f"loaded {len(loans)} loans, {len(X_app)} application rows in "
          f"{time.perf_counter() - t:.0f}s", flush=True)
    for k in folds_run:
        t0 = time.perf_counter()
        tr, va = folds[k - 1]["train"], folds[k - 1]["valid"]
        y_by_id = pd.Series(y[tr], index=train_ids[tr])
        F_fit, F_va, F_te, names, diag = fold_features(
            loans, X_app, cats, y_by_id, train_ids[tr], train_ids[va], test_ids,
            seed=42 + k, n_jobs=a.n_jobs)
        assert len(set(names)) == len(names)
        for p, F in (("fit", F_fit), ("valid", F_va), ("test", F_te)):
            np.save(out / f"fold{k}_{p}.npy", F.astype(np.float32))
        (out / f"fold{k}_names.json").write_text(json.dumps(names), encoding="utf-8")
        diag.update(fold=k, smoke=bool(a.smoke), n_features=len(names), peak_ram_gb=peak_gb(),
                    rows={"fit": len(F_fit), "valid": len(F_va), "test": len(F_te)})
        (out / f"diag_fold{k}.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")
        cov = diag["coverage"]
        print(f"fold {k}: {len(names)} sell features, {time.perf_counter() - t0:.0f}s "
              f"(app models {diag['seconds_app_models']:.0f}s) | app-only pair-model holdout AUC "
              f"{diag['pair_model_auc_mean']:.4f} (min {diag['pair_model_auc_min']:.4f}) | "
              f"coverage fit {cov['fit']:.3f} valid {cov['valid']:.3f} test {cov['test']:.3f} | "
              f"sd L_area_mean fit {diag['L_area_mean_sd']['fit']:.4f} "
              f"valid {diag['L_area_mean_sd']['valid']:.4f} test {diag['L_area_mean_sd']['test']:.4f} | "
              f"peak RAM {peak_gb():.2f} GB",
              flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
