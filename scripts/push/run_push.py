"""Push experiments: cached U1 fold matrices + optional feature blocks -> U1-protocol LightGBM.

Blocks:  base (cached FoldFeatures matrix of U1), v2 (src/features_v2.py, label-free),
         ll (loan-level target propagation, src/loan_level.py, cross-fitted per fold).
Learner: TunedLightGBMClassifier (U1 protocol: inner 10 % early stopping seeded
         random_state + fold, refit round(best/0.9)); --lr overrides only the learning rate
         (0.05 for screening, 0.02 = U1 for final runs); optional extra params.
Outputs: results/push/runs/<tag>/fold{k}_seed{s}_{valid,test}.npy, metrics.csv, info.json.
Selection is by out-of-fold AUROC only; the Kaggle leaderboard is never read here.

Usage: python -m scripts.push.run_push --tag v2_lr05 --blocks base v2 --folds 1 --lr 0.05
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

from src.metrics import calculate_metrics  # noqa: E402
from src.traditional_models import TunedLightGBMClassifier  # noqa: E402

PUSH = ROOT / "results" / "push"
_META = None


def meta():
    global _META
    if _META is None:
        _META = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    return _META


def block_matrices(block, k, part_ids, v2=None, drop=()):
    """Return list of (matrix, names) for parts fit/valid/test of fold k."""
    if block == "base":
        names = json.loads((PUSH / "cache" / f"fold{k}_names.json").read_text(encoding="utf-8"))
        return [(np.load(PUSH / "cache" / f"fold{k}_{p}.npy"), names) for p in ("fit", "valid", "test")]
    if block == "v2":
        cols = [c for c in v2.columns if not any(c.startswith(d) for d in drop)]
        return [(v2.reindex(ids)[cols].to_numpy(dtype=np.float32), cols) for ids in part_ids]
    if block == "ll":
        names = json.loads((PUSH / "loanlevel" / f"fold{k}_names.json").read_text(encoding="utf-8"))
        return [(np.load(PUSH / "loanlevel" / f"fold{k}_{p}.npy"), names) for p in ("fit", "valid", "test")]
    d = PUSH / block  # generic cross-fitted block: results/push/<block>/fold{k}_{fit,valid,test}.npy
    if (d / f"fold{k}_names.json").exists():
        names = json.loads((d / f"fold{k}_names.json").read_text(encoding="utf-8"))
        return [(np.load(d / f"fold{k}_{p}.npy"), names) for p in ("fit", "valid", "test")]
    raise ValueError(block)


def main(a):
    m = meta()
    y = np.asarray(m["y"], dtype=np.int32)
    train_ids = np.asarray(m["train_ids"])
    test_ids = np.asarray(m["test_ids"])
    v2 = pd.read_parquet(PUSH / "features_v2.parquet") if "v2" in a.blocks else None
    out = PUSH / "runs" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    extra = json.loads(a.params) if a.params else {}
    rows, info = [], {"args": vars(a), "folds": {}}
    for k in a.folds:
        tr = np.asarray(m["folds"][k - 1]["train"])
        va = np.asarray(m["folds"][k - 1]["valid"])
        part_ids = (train_ids[tr], train_ids[va], test_ids)
        t0 = time.perf_counter()
        mats = [block_matrices(b, k, part_ids, v2, a.drop) for b in a.blocks]
        X = [np.hstack([mb[i][0] for mb in mats]).astype(np.float32) for i in range(3)]
        names = sum((mb[0][1] for mb in mats), [])
        if a.exclude:  # input-diverse "view" members: drop columns whose name matches the regex
            import re
            keep = [i for i, n in enumerate(names) if not re.search(a.exclude, n)]
            X = [x[:, keep] for x in X]
            names = [names[i] for i in keep]
        load_s = time.perf_counter() - t0
        for seed in a.seeds:
            t1 = time.perf_counter()
            model = TunedLightGBMClassifier(learning_rate=a.lr, random_state=seed, fold=k,
                                            n_jobs=a.n_jobs, **extra)
            model.fit(X[0], y[tr])
            pv = model.predict_proba(X[1])[:, 1]
            np.save(out / f"fold{k}_seed{seed}_valid.npy", pv.astype(np.float64))
            if a.test:
                np.save(out / f"fold{k}_seed{seed}_test.npy",
                        model.predict_proba(X[2])[:, 1].astype(np.float64))
            met = calculate_metrics(y[va], pv)
            rows.append({"fold": k, "seed": seed, "AUROC": met["AUROC"], "n_features": X[0].shape[1],
                         "trees": model.refit_n_estimators_, "fit_s": time.perf_counter() - t1,
                         "load_s": load_s})
            print(f"[{a.tag}] fold {k} seed {seed}: AUROC {met['AUROC']:.5f} "
                  f"features {X[0].shape[1]} trees {model.refit_n_estimators_} "
                  f"{time.perf_counter() - t1:.0f}s", flush=True)
            if a.importance and seed == a.seeds[0]:
                imp = pd.Series(model.booster_.feature_importance("gain") if hasattr(model, "booster_")
                                else model.model_.booster_.feature_importance("gain"), index=names)
                imp.sort_values(ascending=False).to_csv(out / f"fold{k}_importance.csv")
        info["folds"][k] = {"n_features": X[0].shape[1]}
        del X, mats
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False, mode="a",
                              header=not (out / "metrics.csv").exists())
    (out / "info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--blocks", nargs="+", default=["base"])
    p.add_argument("--folds", type=int, nargs="+", default=[1])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--params", default="", help="JSON of extra TunedLightGBMClassifier params")
    p.add_argument("--drop", nargs="*", default=[], help="v2 column prefixes to drop")
    p.add_argument("--exclude", default="", help="regex; drop matching columns of every block")
    p.add_argument("--test", action="store_true")
    p.add_argument("--importance", action="store_true")
    p.add_argument("--n-jobs", type=int, default=-1)
    main(p.parse_args())
