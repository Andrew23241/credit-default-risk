"""Full-data refit, Phase 2 members (pre-registered in docs/plan_beyond_u1.md, 2026-12-24).

Each member is refitted with exactly its five-fold configuration (blocks, learning rate, v2 prefix
drops, column-exclusion regex, learner; read from results/push/runs/<tag>/info.json), same U1-analogue
protocol (inner 10 % holdout seeded seed + fold, refit best / 0.9), on ALL labelled train rows
(pseudo-fold 6 blocks from build_full; fold index 6 seeds the inner holdout) and predicts the Kaggle
test rows. Seeds 42, 1, 2. Writes results/push/runs_full/<tag>/seed{s}_test.npy and info.json.
Rows of every block are aligned by their saved SK_ID_CURR arrays (fold6_ids_{fit,test}.npy).

Usage: python -m scripts.push.run_full [--tags ...] [--seeds 42 1 2] [--n-jobs 16] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push import run_linear  # noqa: E402,F401  (registers learner 'lin')
from scripts.push import run_member as rm  # noqa: E402
from src.traditional_models import TunedLightGBMClassifier  # noqa: E402

PUSH = ROOT / "results" / "push"
K = 6
DIRS = {"base": "cache", "ll": "loanlevel"}
TAGS = ["f5_v3", "f5_v2lllpd_lr02", "f5m_xgb", "f5m_cat", "f5m_lin", "f5v_hist", "f5v_noext"]


def log(*a):
    print(f"[run_full {time.strftime('%H:%M:%S')}]", *a, flush=True)


def config(tag):
    a = json.loads((PUSH / "runs" / tag / "info.json").read_text(encoding="utf-8"))["args"]
    return {"blocks": a["blocks"], "lr": a.get("lr"), "drop": a.get("drop") or [],
            "exclude": a.get("exclude") or "", "learner": a.get("learner")}


def block_ids(root, block):
    d = root / DIRS.get(block, block)
    return np.load(d / f"fold{K}_ids_fit.npy"), np.load(d / f"fold{K}_ids_test.npy")


def inputs(cfg, root, v2, meta, smoke):
    """(X_fit, X_test, y, names) on the common ids of the member's blocks."""
    tid, teid = np.asarray(meta["train_ids"], np.int64), np.asarray(meta["test_ids"], np.int64)
    y_all = pd.Series(np.asarray(meta["y"], np.int32), index=tid)
    fit_ids, test_ids = tid, teid
    for b in cfg["blocks"]:
        if b == "v2":
            continue
        fi, ti = block_ids(root, b)
        if smoke:
            fit_ids, test_ids = fit_ids[np.isin(fit_ids, fi)], test_ids[np.isin(test_ids, ti)]
        else:
            assert np.array_equal(fi, tid) and np.array_equal(ti, teid), f"block {b}: rows not in meta order"
    Xf, Xt, names = [], [], []
    for b in cfg["blocks"]:
        if b == "v2":
            cols = [c for c in v2.columns if not any(c.startswith(d) for d in cfg["drop"])]
            Xf.append(v2.reindex(fit_ids)[cols].to_numpy(np.float32))
            Xt.append(v2.reindex(test_ids)[cols].to_numpy(np.float32))
            names += cols
            continue
        d = root / DIRS.get(b, b)
        fi, ti = block_ids(root, b)
        pf = pd.Series(np.arange(len(fi)), index=fi).reindex(fit_ids).to_numpy()
        pt = pd.Series(np.arange(len(ti)), index=ti).reindex(test_ids).to_numpy()
        Xf.append(np.load(d / f"fold{K}_fit.npy", mmap_mode="r")[pf])
        Xt.append(np.load(d / f"fold{K}_test.npy", mmap_mode="r")[pt])
        names += json.loads((d / f"fold{K}_names.json").read_text(encoding="utf-8"))
    Xf, Xt = np.hstack(Xf).astype(np.float32), np.hstack(Xt).astype(np.float32)
    if cfg["exclude"]:
        keep = [i for i, n in enumerate(names) if not re.search(cfg["exclude"], n)]
        Xf, Xt, names = Xf[:, keep], Xt[:, keep], [names[i] for i in keep]
    return Xf, Xt, y_all.reindex(fit_ids).to_numpy(), names, test_ids


def fit_predict(cfg, X, y, Xt, seed, n_jobs, smoke):
    if cfg["learner"] is None:                   # LightGBM via run_push (U1 TunedLightGBMClassifier)
        m = TunedLightGBMClassifier(learning_rate=0.1 if smoke else cfg["lr"], random_state=seed, fold=K, n_jobs=n_jobs)
        m.fit(X, y)
        return m.predict_proba(Xt)[:, 1].astype(np.float64), m.refit_n_estimators_
    lr = rm.DEFAULT_LR[cfg["learner"]] if cfg["lr"] is None else cfg["lr"]
    m = rm.make_learner(cfg["learner"], lr, seed, K, n_jobs, smoke=smoke)
    m.fit(X, y)
    return m.predict(Xt).astype(np.float64), getattr(m, "refit_n_", None)


def main(a):
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    root = PUSH / "smoke_full" if a.smoke else PUSH
    v2 = pd.read_parquet(PUSH / "features_v2.parquet")
    for tag in a.tags:
        cfg = config(tag)
        out = PUSH / ("smoke_runs_full" if a.smoke else "runs_full") / tag
        out.mkdir(parents=True, exist_ok=True)
        todo = [s for s in a.seeds if not (out / f"seed{s}_test.npy").exists()]
        if not todo:
            log(f"{tag}: all seeds present")
            continue
        t0 = time.perf_counter()
        X, Xt, y, names, test_ids = inputs(cfg, root, v2, meta, a.smoke)
        log(f"{tag}: fit {X.shape} test {Xt.shape} positives {int(y.sum())} cfg {cfg} load {time.perf_counter() - t0:.0f}s")
        if a.smoke:
            np.save(out / "test_ids.npy", test_ids)
        info_f = out / "info.json"
        info = json.loads(info_f.read_text(encoding="utf-8")) if info_f.exists() else {"config": cfg, "seeds": {}}
        for s in todo:
            t1 = time.perf_counter()
            p, n = fit_predict(cfg, X, y, Xt, s, a.n_jobs, a.smoke)
            np.save(out / f"seed{s}_test.npy", p)
            info["seeds"][str(s)] = {"rounds": None if n is None else int(n), "seconds": round(time.perf_counter() - t1, 1),
                                     "n_fit": int(len(y)), "n_features": int(X.shape[1])}
            info_f.write_text(json.dumps(info, indent=1), encoding="utf-8")
            log(f"{tag} seed {s}: rounds {n} {time.perf_counter() - t1:.0f}s")
        del X, Xt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=TAGS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args())
