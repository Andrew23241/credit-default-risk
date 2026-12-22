"""Build block 'knn2' per outer fold: cross-fitted neighbour target means (k = 50, 500) and
k-th-neighbour distances in three new similarity spaces (pp pricing / policy, hb history
behaviour, ls loan-level score); see src/knn_spaces.py for spaces and leakage protocol.

Inputs: results/push/cache/meta.json (ids, y, folds), data/raw/application_{train,test}.csv
(usecols), results/push/features_v2.parquet (columns), blocks results/push/lpd and
results/push/loanlevel (must exist for the requested folds). TARGET: only the fold's
outer-train rows. Writes results/push/knn2/fold{k}_{fit,valid,test}.npy, fold{k}_names.json,
diag_fold{k}.json (smoke: results/push/smoke_knn2/, ~4% of applicants, fold 1 only).

Usage: python -m scripts.push.build_knn2 --folds 1 2 3 4 5 [--n-jobs 6] [--smoke]
       [--spaces pp hb ls] [--held-ref all|complement] [--max-ref N]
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

from src import knn_spaces as ks  # noqa: E402
from src.crossfit import PUSH, coverage, fold_parts, inner_groups, load_meta, save_block, smoke_ids  # noqa: E402

RAW = ROOT / "data" / "raw"


def _rss():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1e9, 2)
    except Exception:  # pragma: no cover
        return None


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    m = np.isfinite(s)
    return float(roc_auc_score(y[m], s[m])) if m.any() and len(np.unique(y[m])) == 2 else None


def load_block_cols(block, k, cols, masks):
    """Columns `cols` of results/push/<block>/fold{k}_{fit,valid,test}.npy, rows masked."""
    d = PUSH / block
    names = json.loads((d / f"fold{k}_names.json").read_text(encoding="utf-8"))
    j = [names.index(c) for c in cols]
    out = []
    for p, m in zip(("fit", "valid", "test"), masks):
        A = np.load(d / f"fold{k}_{p}.npy", mmap_mode="r")
        if len(A) != len(m):
            raise ValueError(f"{block} fold{k}_{p}: {len(A)} rows vs {len(m)} expected")
        out.append(pd.DataFrame(np.asarray(A[np.flatnonzero(m)][:, j], dtype=np.float64),
                                columns=cols))
    return out


def main(a):
    t_all = time.perf_counter()
    meta = load_meta()
    tid = np.asarray(meta["train_ids"], dtype=np.int64)
    y_all = np.asarray(meta["y"], dtype=np.int32)
    folds = a.folds
    sample = None
    if a.smoke:
        sample = smoke_ids(np.concatenate([tid, np.asarray(meta["test_ids"], dtype=np.int64)]))
        folds = [1]
        print(f"SMOKE: {len(sample)} applicants, fold 1 only", flush=True)
    block = "smoke_knn2" if a.smoke else "knn2"

    t = time.perf_counter()
    app = pd.concat([pd.read_csv(RAW / f, usecols=ks.APP_COLS)
                     for f in ("application_train.csv", "application_test.csv")])
    if sample is not None:
        app = app[app["SK_ID_CURR"].isin(sample)]
    app = ks.app_frame(app)
    v2 = pd.read_parquet(PUSH / "features_v2.parquet", columns=ks.V2_COLS)
    if sample is not None:
        v2 = v2[v2.index.isin(sample)]
    v2 = ks.v2_frame(v2)
    print(f"inputs: app {app.shape} v2 {v2.shape} {time.perf_counter() - t:.0f}s "
          f"rss {_rss()} GB", flush=True)

    for k in folds:
        t0 = time.perf_counter()
        full = fold_parts(meta, k)
        masks = [np.isin(p, sample) if sample is not None else np.ones(len(p), bool)
                 for p in full]
        parts = [p[m] for p, m in zip(full, masks)]
        fit_ids = parts[0]
        y_fit = y_all[np.asarray(meta["folds"][k - 1]["train"], dtype=np.int64)][masks[0]]
        assert not np.isin(np.concatenate(parts[1:]), fit_ids).any()
        groups = inner_groups(fit_ids, seed=42 + k, n_inner=ks.N_INNER)
        held_groups = [np.random.default_rng(1042 + k + 7 * i).integers(0, ks.N_INNER, len(p))
                       for i, p in enumerate(parts[1:])]
        lpd = load_block_cols("lpd", k, ks.LPD_COLS, masks) if "pp" in a.spaces else None
        ll = load_block_cols("loanlevel", k, ks.LL_COLS, masks) if "ls" in a.spaces else None
        hb_cols, hb_cov = ks.select_hb(v2.reindex(fit_ids))
        diag = {"fold": k, "n": [int(len(p)) for p in parts], "base_rate_fit": float(y_fit.mean()),
                "inner_group_sizes": np.bincount(groups, minlength=ks.N_INNER).tolist(),
                "ks": list(ks.KS), "spaces": {}}
        mats, names = [[], [], []], []
        for sp in a.spaces:
            ts = time.perf_counter()
            frames, kinds = ks.space_frames(sp, parts, app=app, v2=v2, lpd=lpd, ll=ll,
                                            hb_cols=hb_cols)
            scaler = ks.SpaceScaler(kinds).fit(frames[0])
            X = [scaler.transform(f) for f in frames]
            del frames
            F_fit, F_held, info = ks.crossfit_knn(
                X[0], y_fit, groups, X[1:], ks=ks.KS, n_jobs=a.n_jobs, held_ref=a.held_ref,
                held_groups=held_groups, max_ref=a.max_ref, seed=4242 + k,
                algorithm=a.algorithm)
            nm = ks.names_for(sp)
            Fs = [F_fit, *F_held]
            for i, F in enumerate(Fs):
                mats[i].append(F)
            names += nm
            nk = len(ks.KS)
            sd = {"dims": len(scaler.cols_), "columns": scaler.cols_, "knn": info,
                  "seconds": round(time.perf_counter() - ts, 1),
                  # outer-train labels only: inner-cross-fitted value vs the row's own label
                  "fit_inner_oof_auroc": {nm[j]: _auc(y_fit, F_fit[:, j]) for j in range(nk)},
                  "mean": {p: {n: float(np.nanmean(F[:, j])) if len(F) else None
                               for j, n in enumerate(nm)}
                           for p, F in zip(("fit", "valid", "test"), Fs)},
                  "coverage": {p: coverage(F, nm) for p, F in zip(("fit", "valid", "test"), Fs)},
                  "scaler": scaler.summary()}
            if sp == "hb":
                sd["hb_selected"], sd["hb_coverage_fit"] = hb_cols, hb_cov
            diag["spaces"][sp] = sd
            au = sd["fit_inner_oof_auroc"]
            dm = sd["mean"]
            print(f"fold {k} {sp}: {sd['dims']} dims, {sd['seconds']:.0f}s (inner "
                  f"{info['seconds_inner']}, held {info.get('seconds_held')}) | fit inner-OOF "
                  f"AUROC " + " ".join(f"m{kk} {au[nm[j]]:.4f}" for j, kk in enumerate(ks.KS))
                  + " | mean d" + " ".join(
                      f"{kk} fit/valid/test {dm['fit'][nm[nk + j]]:.3f}/"
                      f"{dm['valid'][nm[nk + j]]:.3f}/{dm['test'][nm[nk + j]]:.3f}"
                      for j, kk in enumerate(ks.KS)) + f" | rss {_rss()} GB", flush=True)
        F = [np.hstack(m).astype(np.float32) for m in mats]
        d = save_block(block, k, *F, names)
        diag["shapes"] = [list(f.shape) for f in F]
        diag["seconds_total"] = round(time.perf_counter() - t0, 1)
        diag["rss_gb"] = _rss()
        (d / f"diag_fold{k}.json").write_text(json.dumps(diag, indent=1, default=float),
                                              encoding="utf-8")
        print(f"fold {k}: {len(names)} cols, {diag['seconds_total']:.0f}s, rss {_rss()} GB",
              flush=True)
    print(f"done in {time.perf_counter() - t_all:.0f}s, rss {_rss()} GB, out {PUSH / block}",
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--n-jobs", type=int, default=6)
    p.add_argument("--spaces", nargs="+", default=list(ks.SPACES), choices=list(ks.SPACES))
    p.add_argument("--held-ref", default="all", choices=["all", "complement"])
    p.add_argument("--max-ref", type=int, default=None)
    p.add_argument("--algorithm", default="brute", choices=["brute", "auto", "kd_tree", "ball_tree"])
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
