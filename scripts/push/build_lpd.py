"""Build the LPD blocks per outer fold (no TARGET is read):

  lpd  lender-policy distillation heads T1 (term) / T2 (yield group) / T3 (refusal) fitted on
       previous applications of the fold's outer-train applicants, scoring every current
       application (fit / valid / test rows all scored by the same model);
  aff  affordability / debt service (deterministic, except per-CREDIT_TYPE bureau rate
       medians fitted on outer-train applicants' bureau rows).

Writes results/push/<block>/fold{k}_{fit,valid,test}.npy, fold{k}_names.json and
diag_fold{k}.json (smoke: results/push/smoke_<block>/, ~4% of applicants, fold 1 only).

Usage: python -m scripts.push.build_lpd --folds 1 2 3 4 5 [--n-jobs 8] [--blocks lpd aff] [--smoke]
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

from src import affordability as aff  # noqa: E402
from src import lender_policy as lp  # noqa: E402
from src.crossfit import PUSH, coverage, fold_parts, frame_parts, load_meta, save_block, smoke_ids  # noqa: E402

RAW = ROOT / "data" / "raw"


def _rss():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1e9, 2)
    except Exception:  # pragma: no cover
        return None


def _summ(cov):
    v = [x for x in cov.values() if x is not None]
    return f"min {min(v):.3f} mean {np.mean(v):.3f}" if v else "n/a"


def _write_diag(block_dir, k, diag):
    block_dir.mkdir(parents=True, exist_ok=True)
    (block_dir / f"diag_fold{k}.json").write_text(json.dumps(diag, indent=1, default=float),
                                                  encoding="utf-8")


def main(a):
    t_all = time.perf_counter()
    meta = load_meta()
    sample = None
    folds = a.folds
    if a.smoke:
        sample = smoke_ids(np.concatenate([np.asarray(meta["train_ids"]),
                                           np.asarray(meta["test_ids"])]))
        folds = [1]
        print(f"SMOKE: {len(sample)} applicants, fold 1 only", flush=True)
    name = (lambda b: f"smoke_{b}") if a.smoke else (lambda b: b)

    t = time.perf_counter()
    if "lpd" in a.blocks:
        apps = lp.load_applications(RAW, sample)
        pit, cur, past = lp.build_pit_table(apps, RAW, sample)
        del apps
        print(f"lpd tables: pit {pit.shape} cur {cur.shape} past {past.shape} "
              f"{time.perf_counter() - t:.0f}s rss {_rss()} GB", flush=True)
    if "aff" in a.blocks:
        t = time.perf_counter()
        hc = aff.running_hc_loans(RAW, sample)
        hc_agg = aff.hc_obligations(hc)
        card = aff.card_payments(RAW, sample)
        bureau = aff.load_bureau(RAW, sample)
        income = aff.load_income(RAW, sample)
        print(f"aff tables: running HC loans {len(hc)} (applicants {len(hc_agg)}), cards "
              f"{len(card)}, bureau {len(bureau)}, {time.perf_counter() - t:.0f}s "
              f"rss {_rss()} GB", flush=True)
        del hc

    for k in folds:
        parts = fold_parts(meta, k)
        if sample is not None:
            parts = tuple(p[np.isin(p, sample)] for p in parts)
        fit_ids = parts[0]
        held = np.concatenate(parts[1:])
        if "lpd" in a.blocks:
            t0 = time.perf_counter()
            heads, diag = lp.fit_heads(pit, fit_ids, seed=42 + k, n_jobs=a.n_jobs)
            tfit = time.perf_counter() - t0
            used = heads["train_keys"]
            diag["train_ids_outside_fit"] = int((~np.isin(used, fit_ids)).sum())
            diag["train_ids_in_valid_or_test"] = int(np.isin(used, held).sum())
            F = [f.to_numpy(np.float32) for f in
                 (lp.score_current(heads, cur, past, ids) for ids in parts)]
            d = save_block(name("lpd"), k, *F, lp.NAMES)
            diag["coverage"] = {p: coverage(f, lp.NAMES) for p, f in zip(("fit", "valid", "test"), F)}
            diag["shapes"] = [list(f.shape) for f in F]
            diag["mean_valid"] = {n: float(np.nanmean(F[1][:, j])) if np.isfinite(F[1][:, j]).any()
                                  else None for j, n in enumerate(lp.NAMES)}
            diag["seconds_fit"], diag["seconds_total"] = tfit, time.perf_counter() - t0
            _write_diag(d, k, diag)
            t1, t2, t3 = diag["T1"], diag["T2"], diag["T3"]
            print(f"fold {k} lpd: {len(lp.NAMES)} cols, fit {tfit:.0f}s total "
                  f"{diag['seconds_total']:.0f}s | T1 top1 {t1['top1_acc']:.3f} vs majority "
                  f"{t1['majority_rate']:.3f} (cash {t1['top1_acc_cash']:.3f} vs "
                  f"{t1['majority_rate_cash']:.3f}, iters {t1['best_iter']}) | T2 logloss "
                  f"{t2['logloss']:.3f} vs prior {t2['prior_logloss']:.3f} | T3 AUROC "
                  f"{t3['auroc']:.3f} | valid coverage {_summ(diag['coverage']['valid'])} "
                  f"| rss {_rss()} GB", flush=True)
        if "aff" in a.blocks:
            t0 = time.perf_counter()
            fit = aff.fit_bureau_rates(bureau, fit_ids)
            bur = aff.bureau_obligations(bureau, fit)
            frame = aff.affordability_features(income, hc_agg, card, bur)
            F = frame_parts(frame, parts)
            d = save_block(name("aff"), k, *F, aff.NAMES)
            diag = {"bureau_rate_fit": fit,
                    "coverage": {p: coverage(f, aff.NAMES) for p, f in zip(("fit", "valid", "test"), F)},
                    "shapes": [list(f.shape) for f in F],
                    "median_valid": {n: float(np.nanmedian(F[1][:, j])) if np.isfinite(F[1][:, j]).any()
                                     else None for j, n in enumerate(aff.NAMES)},
                    "share_with_obligation_valid": float((F[1][:, aff.NAMES.index("aff_oblig")] > 0).mean()),
                    "seconds_total": time.perf_counter() - t0}
            _write_diag(d, k, diag)
            print(f"fold {k} aff: {len(aff.NAMES)} cols, {diag['seconds_total']:.0f}s | global "
                  f"bureau rate {fit['global_rate']:.4f}/month ({fit['n_rate_rows']} rows) | valid "
                  f"share with obligations {diag['share_with_obligation_valid']:.3f}, median DSR_in "
                  f"{diag['median_valid']['aff_dsr_in']:.3f} | coverage "
                  f"{_summ(diag['coverage']['valid'])}", flush=True)
    print(f"done in {time.perf_counter() - t_all:.0f}s, rss {_rss()} GB, out {PUSH}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--blocks", nargs="+", default=["lpd", "aff"], choices=["lpd", "aff"])
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
