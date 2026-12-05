"""Idea U5: seed-bagged U1 tuned LightGBM (pilot by default, NOT a final result).

Per outer fold: fit TunedLightGBMClassifier (src/traditional_models, cfgB) with S seeds on the
SAME encoder-only (E2-style) matrices from scripts/pilots/common.encoded_fold; the "single"
model is the first seed, the "bag" is the mean of the S predicted probabilities. Seeds change
bagging / feature_fraction and the inner early-stopping split (random_state + fold). Only
outer-train rows are used for fitting; the outer validation fold is only scored.

Reports per-fold and pooled-OOF AUROC with paired DeLong (bag vs single seed), and writes
OOF CSVs (SK_ID_CURR,TARGET,PREDICTION,fold, as run_experiments oof/) for single and bag.
Caveat: features are the pilot E2 encoder matrices, not run_experiments' preprocessing.

Run (pilot): .venv/Scripts/python.exe scripts/findings/u5_seed_bag.py
Full:        ... --sample-frac 1.0 --folds 1 2 3 4 5 --seeds 42 1 2 3 4 --n-jobs 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (encoded_fold, load_sample, pilot_run_dir,  # noqa: E402
                                   write_summary)
from src.metrics import delong_test  # noqa: E402
from src.traditional_models import tuned_lightgbm  # noqa: E402


def bag_predictions(Xtr, ytr, Xva, seeds, fold, n_jobs, model_factory=tuned_lightgbm):
    """Return (n_seeds, n_valid) probability matrix and per-seed fit info."""
    preds, infos = [], []
    for s in seeds:
        t = time.perf_counter()
        m = model_factory(random_state=int(s), fold=int(fold), n_jobs=n_jobs).fit(Xtr, ytr)
        preds.append(m.predict_proba(Xva)[:, 1])
        info = dict(getattr(m, "fit_info_", {}))
        info.update(seed=int(s), fold=int(fold), fit_seconds=time.perf_counter() - t)
        infos.append(info)
    return np.vstack(preds), infos


def compare(y, single, bag):
    d = delong_test(y, bag, single)
    return {"auroc_single": d["auc2"], "auroc_bag": d["auc1"], "delta_bag_minus_single":
            d["delta"], "se": d["se"], "z": d["z"], "p": d["p"],
            "ci_low": d["ci_low"], "ci_high": d["ci_high"], "n": int(len(y))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--folds", type=int, nargs="+", default=[1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    run_dir = Path(pilot_run_dir("u5_seed_bag", a.sample_frac, vars(a)))
    frame, y, splits = load_sample(a.sample_frac)
    ids = frame["SK_ID_CURR"].to_numpy()
    rows, fold_rows, oof = [], [], {"single": [], "bag": []}
    for f in a.folds:
        enc = encoded_fold(frame, y, splits, fold=f, sample_frac=a.sample_frac)
        tr, va = enc["train_idx"], enc["valid_idx"]
        P, infos = bag_predictions(enc["train"], y[tr], enc["valid"], a.seeds, f, a.n_jobs)
        rows += infos
        for s, p in zip(a.seeds, P):
            rows[-len(a.seeds) + list(a.seeds).index(s)]["valid_auroc"] = float(roc_auc_score(y[va], p))
        single, bag = P[0], P.mean(axis=0)
        fold_rows.append({"fold": f, **compare(y[va], single, bag),
                          "auroc_seed_mean": float(np.mean([roc_auc_score(y[va], p) for p in P])),
                          "auroc_seed_sd": float(np.std([roc_auc_score(y[va], p) for p in P], ddof=1))
                          if len(P) > 1 else float("nan")})
        for k, p in (("single", single), ("bag", bag)):
            oof[k].append(pd.DataFrame({"SK_ID_CURR": ids[va], "TARGET": y[va].astype(float),
                                        "PREDICTION": p, "fold": f}))
        print(fold_rows[-1], flush=True)
    (run_dir / "oof").mkdir(exist_ok=True)
    frames = {}
    for k in oof:
        frames[k] = pd.concat(oof[k], ignore_index=True)
        frames[k].to_csv(run_dir / "oof" / f"lightgbm_tuned_u1_{k if k=='single' else f'bag{len(a.seeds)}'}"
                         "_e2_features.csv", index=False)
    pd.DataFrame(rows).to_csv(run_dir / "per_seed.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(run_dir / "per_fold.csv", index=False)
    pooled = compare(frames["single"]["TARGET"].to_numpy(), frames["single"]["PREDICTION"].to_numpy(),
                     frames["bag"]["PREDICTION"].to_numpy())
    elapsed = time.perf_counter() - t0
    write_summary(run_dir, {"protocol": "pilot E2 encoder matrices; single = first seed",
                            "sample_frac": a.sample_frac, "folds": a.folds, "seeds": a.seeds,
                            "pooled_oof": pooled, "per_fold": fold_rows,
                            "fit_seconds_total": float(sum(r["fit_seconds"] for r in rows)),
                            "elapsed_seconds": elapsed, "run_dir": str(run_dir)})


if __name__ == "__main__":
    main()
