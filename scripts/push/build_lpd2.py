"""Build block 'lpd2' (lender-policy distillation v2, src/lender_policy2.py) per outer fold.

No TARGET is read. Heads (insurance, x-sell vs walk-in, channel, seller industry, product
combination, first-due gap) are trained on approved priced Cash / Revolving previous
applications of the fold's outer-train applicants; fit applicants are scored by inner
cross-fitted heads (5 applicant groups), valid / test applicants by the full-fold heads.

Writes results/push/lpd2/fold{k}_{fit,valid,test}.npy, fold{k}_names.json, diag_fold{k}.json
(smoke: results/push/smoke_lpd2/, ~4% of applicants, fold 1 only).

Usage: python -m scripts.push.build_lpd2 --folds 1 2 3 4 5 [--n-jobs 4] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import lender_policy as lp  # noqa: E402
from src import lender_policy2 as lp2  # noqa: E402
from src.crossfit import PUSH, coverage, fold_parts, load_meta, save_block, smoke_ids  # noqa: E402

RAW = ROOT / "data" / "raw"


def _mem():
    try:
        import psutil
        m = psutil.Process().memory_info()
        peak = getattr(m, "peak_wset", None)  # Windows only
        return round(m.rss / 1e9, 2), (round(peak / 1e9, 2) if peak else None)
    except Exception:  # pragma: no cover
        return None, None


def _summ(cov):
    v = [x for x in cov.values() if x is not None]
    return f"min {min(v):.3f} mean {np.mean(v):.3f}" if v else "n/a"


def _means(F):
    return {n: (float(np.nanmean(F[:, j])) if np.isfinite(F[:, j]).any() else None)
            for j, n in enumerate(lp2.NAMES)}


def main(a):
    t_all = time.perf_counter()
    meta = load_meta()
    sample, folds = None, a.folds
    if a.smoke:
        sample = smoke_ids(np.concatenate([np.asarray(meta["train_ids"]),
                                           np.asarray(meta["test_ids"])]))
        folds = [1]
        print(f"SMOKE: {len(sample)} applicants, fold 1 only", flush=True)
    block = "smoke_lpd2" if a.smoke else "lpd2"

    t = time.perf_counter()
    apps = lp.load_applications(RAW, sample)
    rows, cur = lp2.build_tables(apps, RAW, sample)
    del apps
    past = lp2.past_profile(rows)
    print(f"lpd2 tables: rows {rows.shape} cur {cur.shape} past {past.shape} "
          f"{time.perf_counter() - t:.0f}s rss/peak {_mem()} GB", flush=True)

    for k in folds:
        t0 = time.perf_counter()
        parts = fold_parts(meta, k)
        if sample is not None:
            parts = tuple(p[np.isin(p, sample)] for p in parts)

        def log(msg):
            print(f"  fold {k}: {msg} at {time.perf_counter() - t0:.0f}s, rss/peak {_mem()} GB",
                  flush=True)

        F_fit, F_va, F_te, diag = lp2.fold_features(rows, cur, past, *parts, seed=42 + k,
                                                    n_jobs=a.n_jobs, log=log)
        F = (F_fit, F_va, F_te)
        d = save_block(block, k, *F, lp2.NAMES)
        diag["coverage"] = {p: coverage(f, lp2.NAMES) for p, f in zip(("fit", "valid", "test"), F)}
        diag["shapes"] = [list(f.shape) for f in F]
        diag["mean"] = {p: _means(f) for p, f in zip(("fit", "valid", "test"), F)}
        diag["seconds_total"] = time.perf_counter() - t0
        diag["rss_peak_gb"] = _mem()
        (d / f"diag_fold{k}.json").write_text(json.dumps(diag, indent=1, default=float),
                                              encoding="utf-8")
        s = []
        for h in lp2.BINARY:
            s.append(f"{h} AUROC {diag[h]['holdout_auroc']:.3f} (base {diag[h]['base_rate']:.3f})")
        for h in lp2.MULTI:
            s.append(f"{h} logloss {diag[h]['logloss']:.3f} vs prior {diag[h]['prior_logloss']:.3f}"
                     f" acc {diag[h]['acc']:.3f} vs maj {diag[h]['majority_rate']:.3f}")
        s.append(f"gap RMSE {diag['gap']['rmse']:.2f} vs const {diag['gap']['const_rmse']:.2f}")
        print(f"fold {k} lpd2: {len(lp2.NAMES)} cols, {diag['seconds_total']:.0f}s | "
              + " | ".join(s), flush=True)
        print(f"  leakage: train ids outside fit {diag['train_ids_outside_fit']}, in valid/test "
              f"{diag['train_ids_in_valid_or_test']}, own rows in inner heads "
              f"{sum(x['own_rows_in_training'] for x in diag['inner'])} | valid coverage "
              f"{_summ(diag['coverage']['valid'])}", flush=True)
    print(f"done in {time.perf_counter() - t_all:.0f}s, rss/peak {_mem()} GB, out {PUSH / block}",
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
