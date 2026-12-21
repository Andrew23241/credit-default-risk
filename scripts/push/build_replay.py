"""Build the historical-replay blocks 'rp' (and optionally 'dec') per outer fold.

Step 1 (label-free, once): point-in-time history table, cached at results/push/pit/
(results/push/smoke_rp/pit/ for --smoke).
Step 2 (per fold k): replay model on labelled past loans of outer-train applicants only, inner
5-fold cross-fit grouped by applicant (src.crossfit/src.loan_level rule, seed 42 + k), two heads
(full terms for past loans, d0 features for the d = 0 score). Aggregates are written to
results/push/<block>/fold{k}_{fit,valid,test}.npy + fold{k}_names.json + diag_fold{k}.json, rows
in the cached U1 order (train_ids[folds[k-1].train], train_ids[folds[k-1].valid], test_ids).

TARGET use: only in the diagnostic univariate AUROC of the d = 0 score on outer-train rows of
fold k (no fitting).

Usage:
  python -m scripts.push.build_replay --folds 1 2 3 4 5 --n-jobs 8 [--arms rp dec]
  python -m scripts.push.build_replay --smoke --n-jobs 2 [--arms rp dec]
      (fold 1 only, applicants with SK_ID_CURR % 25 == 0 as in the other smoke blocks,
       writes results/push/smoke_rp/ and results/push/smoke_dec/)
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

from src.crossfit import PUSH, coverage, fold_parts, frame_parts, load_meta, save_block, smoke_ids  # noqa: E402
from src.pit_history import load_or_build  # noqa: E402
from src.replay import _auc, fold_block  # noqa: E402


def peak_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)
    except Exception:  # pragma: no cover
        return None


def main(a):
    meta = load_meta()
    train_ids = np.asarray(meta["train_ids"], dtype=np.int64)
    y_all = pd.Series(np.asarray(meta["y"], dtype=np.int32), index=train_ids)
    folds, ids = a.folds, None
    if a.smoke:
        ids = set(smoke_ids(np.concatenate([train_ids, np.asarray(meta["test_ids"])])).tolist())
        folds = folds[:1]
        pit_dir = PUSH / "smoke_rp" / "pit"
    else:
        pit_dir = PUSH / "pit"
    t0 = time.perf_counter()
    pit, pm = load_or_build(pit_dir, raw=ROOT / "data" / "raw", ids=ids, rebuild=a.rebuild_pit,
                            log=lambda s: print(s, flush=True), n_jobs=a.n_jobs)
    print(f"PIT table {pit.shape} ({time.perf_counter() - t0:.0f}s, peak RAM {peak_gb()} GB); "
          f"labelled loans {pm['n_labelled']}, running {pm['n_running']}, loan-label prevalence "
          f"{pm['loan_label_prevalence']:.4f}, own-loan payments before decision "
          f"{pm['own_loan_payment_before_decision']}, d0 term-imputer MAE "
          f"{pm.get('term_imputer_holdout_mae_months')} months; dec_drop {pm['dec_drop']}", flush=True)
    drop = set(pm["dec_drop"])
    fsets = {"rp": (pm["features"], pm["features_d0"]),
             "dec": ([f for f in pm["features"] if f not in drop],
                     [f for f in pm["features_d0"] if f not in drop])}
    for k in folds:
        parts = fold_parts(meta, k)
        if ids is not None:
            parts = tuple(p[np.isin(p, list(ids))] for p in parts)
        for arm in a.arms:
            t = time.perf_counter()
            feats, feats_d0 = fsets[arm]
            frame, info = fold_block(pit, feats, arm, parts[0], seed=42 + k, n_jobs=a.n_jobs,
                                     rounds=a.rounds, feats_d0=feats_d0)
            block = f"smoke_{arm}" if a.smoke else arm
            names = list(frame.columns)
            mats = frame_parts(frame, parts)
            out_dir = save_block(block, k, *mats, names)
            # diagnostic only: univariate AUROC of the d = 0 score vs TARGET on outer-train rows
            d0 = mats[0][:, names.index(f"{'rp' if arm == 'rp' else 'dc'}_d0_logit")]
            ok = np.isfinite(d0)
            info.update({"block": block, "fold": k, "n_features_model": len(feats),
                         "n_features_d0": len(feats_d0), "features_model": feats,
                         "features_d0": feats_d0, "names": names,
                         "d0_target_auc_outer_train": _auc(y_all.reindex(parts[0]).to_numpy()[ok], d0[ok]),
                         "coverage_fit": coverage(mats[0], names), "coverage_valid": coverage(mats[1], names),
                         "coverage_test": coverage(mats[2], names),
                         "n_rows": [len(p) for p in parts], "seconds": round(time.perf_counter() - t, 1),
                         "peak_ram_gb": peak_gb(), "pit_meta": {k_: v for k_, v in pm.items()
                                                                if k_ not in ("features", "features_d0")},
                         "smoke": bool(a.smoke)})
            (out_dir / f"diag_fold{k}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
            cv = [v for v in info["coverage_valid"].values() if v is not None]
            print(f"fold {k} [{block}]: {len(names)} cols, {info['seconds']:.0f}s "
                  f"(full-head fits {info['fit_seconds']}, d0-head fits {info.get('d0head_fit_seconds')}); "
                  f"train loans {info['n_train_rows']} prev {info['prevalence']:.4f}; loan AUC inner-OOF "
                  f"full {info['inner_oof_auc']} / d0 {info.get('d0head_inner_oof_auc')}, non-train-"
                  f"applicant loans full {info['holdout_auc_nontrain_applicants']} / d0 "
                  f"{info.get('d0head_holdout_auc_nontrain_applicants')}; d0-vs-TARGET AUC "
                  f"(outer-train, diag) {info['d0_target_auc_outer_train']}; valid coverage "
                  f"{min(cv, default=0):.3f}-{max(cv, default=0):.3f}; peak RAM {info['peak_ram_gb']} GB",
                  flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--arms", nargs="+", default=["rp"], choices=["rp", "dec"])
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--rounds", type=int, default=600)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--rebuild-pit", action="store_true")
    main(p.parse_args())
