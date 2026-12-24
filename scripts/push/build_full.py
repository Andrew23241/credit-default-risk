"""Full-data refit, Phase 2 blocks (pre-registered in docs/plan_beyond_u1.md, 2026-12-24).

Pseudo-fold 6 = ALL labelled train rows as the fit part (no valid rows), the Kaggle test rows as the
test part. Each block is built by the same library calls as its per-fold builder (cache_folds,
build_loanlevel, build_lpd, build_ll2), with train labels cross-fitted for the fit rows exactly as
within an outer fold; seed 42 + 6. Writes <dir>/fold6_{fit,valid,test}.npy + fold6_names.json
(+ fold6_ids_{fit,test}.npy) for base (cache/), ll (loanlevel/), lpd/, ll2/; valid matrices have 0
rows. Every per-fold consumer iterates folds 1-5, so fold 6 is never picked up by them.
Smoke (code paths only): ~4 % of applicants, written under results/push/smoke_full/.

Usage: python -m scripts.push.build_full [--blocks base ll lpd ll2] [--n-jobs 8] [--smoke]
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

PUSH = ROOT / "results" / "push"
RAW = ROOT / "data" / "raw"
K = 6
DIRS = {"base": "cache", "ll": "loanlevel", "lpd": "lpd", "ll2": "ll2"}


def log(*a):
    print(f"[full {time.strftime('%H:%M:%S')}]", *a, flush=True)


def save(root, block, fit_ids, test_ids, F_fit, F_test, names):
    d = root / DIRS[block]
    d.mkdir(parents=True, exist_ok=True)
    F_fit, F_test = np.asarray(F_fit, np.float32), np.asarray(F_test, np.float32)
    assert F_fit.shape == (len(fit_ids), len(names)) and F_test.shape == (len(test_ids), len(names))
    np.save(d / f"fold{K}_fit.npy", F_fit)
    np.save(d / f"fold{K}_valid.npy", np.zeros((0, len(names)), np.float32))
    np.save(d / f"fold{K}_test.npy", F_test)
    np.save(d / f"fold{K}_ids_fit.npy", np.asarray(fit_ids, np.int64))
    np.save(d / f"fold{K}_ids_test.npy", np.asarray(test_ids, np.int64))
    (d / f"fold{K}_names.json").write_text(json.dumps(list(names)), encoding="utf-8")
    log(f"{block}: fit {F_fit.shape} test {F_test.shape} -> {d}")


def build_base(root, meta, smoke):
    import yaml
    from src.predict_kaggle import FoldFeatures, _aligned_features, _load_frames
    from src.predict_kaggle_u1 import _feature_params
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    train_frame, test_frame = _load_frames(None, 0.04 if smoke else 1.0)
    X_train, X_test = _aligned_features(train_frame, test_frame)
    y = train_frame["TARGET"].to_numpy(dtype=np.int32)
    ids = train_frame["SK_ID_CURR"].astype(np.int64).to_numpy()
    if not smoke:
        assert np.array_equal(ids, np.asarray(meta["train_ids"])) and np.array_equal(y, np.asarray(meta["y"]))
    feats = FoldFeatures(**_feature_params(config)).fit(X_train, y)
    X_fit, _ = feats.transform_training(X_train)
    feats.strip_training_cache()
    X_te, _ = feats.transform(X_test)
    width = np.asarray(X_fit).shape[1]
    names = [f"f{i}" for i in range(width)]
    for src in (feats.preprocessor_, feats.encoder_):
        cand = list(getattr(src, "feature_names_out_", []) or [])
        if len(cand) == width:
            names = cand
            break
    if not smoke:
        ref = json.loads((PUSH / "cache" / "fold1_names.json").read_text(encoding="utf-8"))
        assert names == ref, "base columns differ from the per-fold cache"
    save(root, "base", ids, test_frame["SK_ID_CURR"].to_numpy(), X_fit, X_te, names)


def parts(meta, smoke):
    from src.crossfit import smoke_ids
    tid, teid = np.asarray(meta["train_ids"], np.int64), np.asarray(meta["test_ids"], np.int64)
    y = np.asarray(meta["y"], np.int32)
    if smoke:
        keep = np.isin(tid, smoke_ids(tid))
        tid, y, teid = tid[keep], y[keep], smoke_ids(teid)
    return tid, teid, pd.Series(y, index=tid), np.zeros(0, np.int64)


def build_ll(root, meta, smoke):
    from src.loan_level import fold_features, load_tables
    fit_ids, test_ids, y_by_id, empty = parts(meta, smoke)
    mats, names = [[], []], []
    for name, table in load_tables().items():
        F_tr, _, F_te, nm = fold_features(table, name, y_by_id, fit_ids, empty, test_ids, seed=42 + K)
        mats[0].append(F_tr); mats[1].append(F_te); names += nm
    if not smoke:
        assert names == json.loads((PUSH / "loanlevel" / "fold1_names.json").read_text(encoding="utf-8"))
    save(root, "ll", fit_ids, test_ids, np.hstack(mats[0]), np.hstack(mats[1]), names)


def build_lpd(root, meta, smoke, n_jobs):
    from src import lender_policy as lp
    from src.crossfit import smoke_ids
    fit_ids, test_ids, _, _ = parts(meta, smoke)       # no TARGET is read for lpd
    sample = smoke_ids(np.r_[np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"])]) if smoke else None
    apps = lp.load_applications(RAW, sample)
    pit, cur, past = lp.build_pit_table(apps, RAW, sample)
    del apps
    heads, diag = lp.fit_heads(pit, fit_ids, seed=42 + K, n_jobs=n_jobs)
    F = [lp.score_current(heads, cur, past, ids).to_numpy(np.float32) for ids in (fit_ids, test_ids)]
    save(root, "lpd", fit_ids, test_ids, F[0], F[1], lp.NAMES)


def build_ll2(root, meta, smoke, n_jobs):
    from src import loan_level2 as l2
    from src.crossfit import smoke_ids
    from scripts.push.build_ll2 import _tables
    fit_ids, test_ids, y_by_id, empty = parts(meta, smoke)
    sample = smoke_ids(np.r_[np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"])]) if smoke else None
    mats, names = [[], []], []
    for n, table in _tables(["card", "inst"], sample).items():
        F_fit, _, F_te, nm, d = l2.fold_features(table, n, y_by_id, fit_ids, empty, test_ids, seed=42 + K,
                                                 n_jobs=n_jobs)
        mats[0].append(F_fit); mats[1].append(F_te); names += nm
        log(f"ll2 {n}: inner-OOF contract AUROC {d['inner_oof_contract_auroc']:.4f}")
    if not smoke:
        assert names == json.loads((PUSH / "ll2" / "fold1_names.json").read_text(encoding="utf-8"))
    save(root, "ll2", fit_ids, test_ids, np.hstack(mats[0]), np.hstack(mats[1]), names)


def main(a):
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    root = PUSH / "smoke_full" if a.smoke else PUSH
    for b in a.blocks:
        t0 = time.perf_counter()
        if b == "base":
            build_base(root, meta, a.smoke)
        elif b == "ll":
            build_ll(root, meta, a.smoke)
        elif b == "lpd":
            build_lpd(root, meta, a.smoke, a.n_jobs)
        elif b == "ll2":
            build_ll2(root, meta, a.smoke, a.n_jobs)
        log(f"{b} done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="+", default=["base", "ll", "lpd", "ll2"], choices=list(DIRS))
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args())
