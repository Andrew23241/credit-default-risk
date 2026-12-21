"""Shared helpers for the push feature blocks (results/push/<block>/fold{k}_*.npy).

* load_meta / fold_parts: applicant ids per outer fold, in the cached U1 row order;
* inner_groups: applicant-grouped inner folds, identical to src.loan_level.fold_features
  (default_rng(seed).integers(0, n_inner, n_unique) indexed by the sorted unique ids);
* save_block: the generic block format read by scripts/push/run_push.py;
* smoke_ids: a deterministic ~4% applicant subsample for smoke runs;
* solve_rate: vectorised Newton solve of the annuity formula for the periodic rate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PUSH = ROOT / "results" / "push"


def load_meta(push=PUSH):
    return json.loads((Path(push) / "cache" / "meta.json").read_text(encoding="utf-8"))


def fold_parts(meta, k):
    """(fit_ids, valid_ids, test_ids) for outer fold k (1-based), in cache row order."""
    tid = np.asarray(meta["train_ids"], dtype=np.int64)
    f = meta["folds"][k - 1]
    return (tid[np.asarray(f["train"], dtype=np.int64)],
            tid[np.asarray(f["valid"], dtype=np.int64)],
            np.asarray(meta["test_ids"], dtype=np.int64))


def inner_groups(train_ids, seed=42, n_inner=5):
    """Inner fold (0..n_inner-1) of every entry of train_ids (ids may repeat, e.g. loan rows).

    Reproduces src.loan_level.fold_features: the draw is over the sorted unique ids."""
    ids = np.asarray(train_ids)
    uniq = np.unique(ids)
    g = np.random.default_rng(seed).integers(0, n_inner, len(uniq))
    return g[np.searchsorted(uniq, ids)]


def smoke_ids(ids, mod=25):
    """Deterministic ~1/mod applicant subsample (by SK_ID_CURR) for smoke runs."""
    ids = np.asarray(ids)
    return ids[ids % mod == 0]


def save_block(name, k, F_fit, F_valid, F_test, names, push=PUSH):
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError("duplicate column names")
    d = Path(push) / name
    d.mkdir(parents=True, exist_ok=True)
    for p, F in zip(("fit", "valid", "test"), (F_fit, F_valid, F_test)):
        F = np.asarray(F, dtype=np.float32)
        if F.ndim != 2 or F.shape[1] != len(names):
            raise ValueError(f"{p}: shape {F.shape} vs {len(names)} names")
        np.save(d / f"fold{k}_{p}.npy", F)
    (d / f"fold{k}_names.json").write_text(json.dumps(names), encoding="utf-8")
    return d


def frame_parts(frame, parts):
    """Reindex an applicant-indexed DataFrame onto each id array -> float32 matrices."""
    return [frame.reindex(ids).to_numpy(np.float32) for ids in parts]


def solve_rate(credit, annuity, n, steps=30):
    """Periodic rate r with annuity = credit * r / (1 - (1 + r) ** -n), vectorised.

    NaN when the inputs are missing / non-positive or annuity * n <= credit (no positive
    rate). f(r) = credit*r - annuity*(1 - (1+r)^-n) is convex with f(0) = 0 and f'(0) < 0,
    so Newton started at r0 = annuity/credit (where f > 0) decreases monotonically to the
    unique positive root."""
    C, A, N = np.broadcast_arrays(np.asarray(credit, dtype=np.float64),
                                  np.asarray(annuity, dtype=np.float64),
                                  np.asarray(n, dtype=np.float64))
    ok = (C > 0) & (A > 0) & (N > 0) & (A * N > C * (1 + 1e-9))
    ok &= np.isfinite(C) & np.isfinite(A) & np.isfinite(N)
    c, a, m = C[ok], A[ok], N[ok]
    r = a / c
    for _ in range(steps):
        q = (1.0 + r) ** (-m)
        f = c * r - a * (1.0 - q)
        fp = c - a * m * q / (1.0 + r)
        r = np.maximum(r - f / fp, 1e-12)
    out = np.full(C.shape, np.nan)
    out[ok] = r
    return out


def annuity_payment(principal, r, n):
    """Level payment of a loan (inverse of solve_rate); r -> 0 gives principal / n."""
    P, R, N = np.broadcast_arrays(np.asarray(principal, dtype=np.float64),
                                  np.asarray(r, dtype=np.float64), np.asarray(n, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pay = np.where(R > 1e-9, P * R / (1.0 - (1.0 + R) ** (-N)), P / N)
    return np.where((N > 0) & (P >= 0), pay, np.nan)


def annual(r):
    """Monthly periodic rate -> effective annual rate."""
    return (1.0 + np.asarray(r, dtype=np.float64)) ** 12 - 1.0


def coverage(F, names):
    """Share of non-NaN values per column (label-free sanity)."""
    F = np.asarray(F)
    if len(F) == 0:
        return {n: None for n in names}
    return {n: round(float(v), 4) for n, v in zip(names, np.isfinite(F).mean(0))}


def ids_frame(ids):
    return pd.Index(np.asarray(ids, dtype=np.int64), name="SK_ID_CURR")
