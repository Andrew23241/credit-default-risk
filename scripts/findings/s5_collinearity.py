"""Idea S5: collinearity cleanup (pilot by default, NOT a final result).

Question: can we drop redundant features (AVG/MODE/MEDI building triplets and near-duplicate
columns) and keep the same AUROC with a smaller, faster model?

Protocol (one outer fold of the fixed folds, encoder-only E2-style matrices from
scripts/pilots/common.encoded_fold):
  1. Triplets: every base name X with X_AVG, X_MODE and X_MEDI all present -> keep X_AVG,
     drop X_MODE and X_MEDI (the within-triplet Pearson r on train rows is reported).
  2. Correlated pairs: pairwise-complete Pearson |r| > --corr-threshold (default 0.98),
     computed on outer-TRAIN rows only (optionally a seeded subsample, --corr-max-rows), and
     only if the two columns' missingness patterns agree on >= --missing-agree of train rows
     (LightGBM uses NaN as information, so a column with a different NaN pattern is not
     redundant). Greedy, strongest pair first: keep the member with more non-missing train
     values (tie -> earlier column), drop the other. Exact duplicate columns fall out here.
  3. Fit the project's baseline LightGBM (scripts/pilots/common.baseline_lgbm, 300 trees,
     no early stopping) on all features and on the reduced set; score the outer validation
     fold only. Paired DeLong (reduced - full), fit seconds, and the baseline's gain share
     of the dropped columns.

Fit-time numbers are wall-clock on a shared machine (other jobs may be running): read the
ratio as indicative. Columns are handled by POSITION (encoder output has duplicate names).

Run (pilot): .venv/Scripts/python.exe scripts/findings/s5_collinearity.py
Smoke:       ... --sample-frac 0.02
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import delong_test  # noqa: E402

TRIPLET_RE = re.compile(r"^(?P<base>.+)_(?P<stat>AVG|MODE|MEDI)$")


def find_triplets(names):
    """Return list of (base, idx_avg, idx_mode, idx_medi) for complete triplets.

    Names starting with 'is_missing_' are skipped (missingness flags are left to the
    correlation step). If a name occurs more than once the first occurrence is used.
    """
    pos = {}
    for i, n in enumerate(names):
        n = str(n)
        if n.startswith("is_missing_"):
            continue
        m = TRIPLET_RE.match(n)
        if m:
            pos.setdefault((m["base"], m["stat"]), i)
    bases = sorted({b for b, _ in pos})
    out = []
    for b in bases:
        if all((b, s) in pos for s in ("AVG", "MODE", "MEDI")):
            out.append((b, pos[(b, "AVG")], pos[(b, "MODE")], pos[(b, "MEDI")]))
    return out


def pairwise_corr(X):
    """Pairwise-complete Pearson correlation of the columns of X (NaN = missing).

    Matrix form: for each pair only rows where both are finite are used. Columns are
    centred by their own nanmean first for numerical stability. Returns (r, n_overlap);
    r is NaN where the overlap has < 3 rows or zero variance.
    """
    X = np.asarray(X, dtype=np.float64)
    M = np.isfinite(X)
    mu = np.nanmean(np.where(M, X, np.nan), axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    Z = np.where(M, X - mu, 0.0)
    Mf = M.astype(np.float64)
    n = Mf.T @ Mf                       # n_ij overlap
    sx = Z.T @ Mf                       # sx[i, j] = sum of z_i over rows where j present (and i)
    sxx = (Z * Z).T @ Mf                # sum z_i^2 over overlap
    sxy = Z.T @ Z                       # sum z_i z_j (zeros outside overlap)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sx.T / n
        vx = sxx - sx * sx / n
        vy = vx.T
        r = cov / np.sqrt(vx * vy)
    bad = (n < 3) | ~(vx > 1e-12 * np.maximum(n, 1)) | ~(vy > 1e-12 * np.maximum(n, 1))
    r[bad] = np.nan
    np.fill_diagonal(r, 1.0)
    return np.clip(r, -1.0, 1.0), n


def missing_agreement(X):
    """Fraction of rows where columns i and j are both missing or both present."""
    M = np.isfinite(np.asarray(X, dtype=np.float64)).astype(np.float64)
    both_present = M.T @ M
    both_missing = (1 - M).T @ (1 - M)
    return (both_present + both_missing) / max(len(M), 1)


def select_drops(X, names, threshold=0.98, missing_agree=0.99, use_triplets=True):
    """Decide which column positions to drop. Uses only the rows of X passed in (train).

    Returns (drop_positions sorted, records list of dicts describing every drop).
    """
    X = np.asarray(X, dtype=np.float64)
    p = X.shape[1]
    nonmiss = np.isfinite(X).sum(axis=0)
    dropped, records = set(), []
    r, n_ov = pairwise_corr(X)
    agree = missing_agreement(X)
    if use_triplets:
        for base, ia, imo, ime in find_triplets(names):
            for j in (imo, ime):
                if j in dropped:
                    continue
                dropped.add(j)
                records.append(dict(rule="triplet", dropped_pos=j, dropped=str(names[j]),
                                    kept_pos=ia, kept=str(names[ia]), r=float(r[ia, j]),
                                    overlap_rows=int(n_ov[ia, j]),
                                    missing_agreement=float(agree[ia, j])))
    iu, ju = np.triu_indices(p, k=1)
    absr = np.abs(r[iu, ju])
    ok = np.isfinite(absr) & (absr > threshold) & (agree[iu, ju] >= missing_agree)
    order = np.argsort(-absr[ok], kind="stable")
    for i, j in zip(iu[ok][order], ju[ok][order]):
        i, j = int(i), int(j)
        if i in dropped or j in dropped:
            continue
        keep, drop = (i, j) if nonmiss[i] >= nonmiss[j] else (j, i)
        dropped.add(drop)
        records.append(dict(rule="corr", dropped_pos=drop, dropped=str(names[drop]),
                            kept_pos=keep, kept=str(names[keep]), r=float(r[i, j]),
                            overlap_rows=int(n_ov[i, j]), missing_agreement=float(agree[i, j])))
    return sorted(dropped), records


def fit_score(model, Xtr, ytr, Xva):
    t = time.perf_counter()
    model.fit(Xtr, ytr)
    secs = time.perf_counter() - t
    return model, model.predict_proba(Xva)[:, 1], secs


def compare(y, p_full, p_reduced):
    d = delong_test(y, p_reduced, p_full)
    return {"auroc_full": d["auc2"], "auroc_reduced": d["auc1"],
            "delta_reduced_minus_full": d["delta"], "se": d["se"], "z": d["z"], "p": d["p"],
            "ci_low": d["ci_low"], "ci_high": d["ci_high"], "n": int(len(y))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--corr-threshold", type=float, default=0.98)
    ap.add_argument("--missing-agree", type=float, default=0.99)
    ap.add_argument("--corr-max-rows", type=int, default=50000,
                    help="seeded subsample of TRAIN rows for the correlation matrix (RAM cap)")
    ap.add_argument("--no-triplets", action="store_true")
    a = ap.parse_args(argv)

    from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,
                                       pilot_run_dir, write_summary)
    t0 = time.perf_counter()
    run_dir = Path(pilot_run_dir("s5_collinearity", a.sample_frac, vars(a)))
    frame, y, splits = load_sample(a.sample_frac)
    enc = encoded_fold(frame, y, splits, fold=a.fold, sample_frac=a.sample_frac)
    Xtr, Xva, names = enc["train"], enc["valid"], enc["names"]
    ytr, yva = y[enc["train_idx"]], y[enc["valid_idx"]]

    rows = np.arange(len(Xtr))
    if a.corr_max_rows and len(rows) > a.corr_max_rows:
        rows = np.sort(np.random.default_rng(SEED).choice(rows, a.corr_max_rows, replace=False))
    t = time.perf_counter()
    drop, records = select_drops(Xtr[rows], names, a.corr_threshold, a.missing_agree,
                                 use_triplets=not a.no_triplets)
    select_secs = time.perf_counter() - t
    keep = np.setdiff1d(np.arange(Xtr.shape[1]), drop)
    pd.DataFrame(records).to_csv(run_dir / "dropped_features.csv", index=False)
    print(f"dropping {len(drop)} of {Xtr.shape[1]} columns "
          f"(triplet {sum(r['rule'] == 'triplet' for r in records)}, "
          f"corr {sum(r['rule'] == 'corr' for r in records)})", flush=True)

    m_full, p_full, s_full = fit_score(baseline_lgbm(n_jobs=a.n_jobs), Xtr, ytr, Xva)
    _, p_red, s_red = fit_score(baseline_lgbm(n_jobs=a.n_jobs), Xtr[:, keep], ytr, Xva[:, keep])
    gain = m_full.booster_.feature_importance(importance_type="gain")
    gain_share_dropped = float(gain[drop].sum() / gain.sum()) if gain.sum() > 0 else float("nan")
    used = np.flatnonzero(gain > 0)
    ids = frame["SK_ID_CURR"].to_numpy()[enc["valid_idx"]]
    (run_dir / "oof").mkdir(exist_ok=True)
    for tag, p in (("full", p_full), ("reduced", p_red)):
        pd.DataFrame({"SK_ID_CURR": ids, "TARGET": yva.astype(float), "PREDICTION": p,
                      "fold": a.fold}).to_csv(run_dir / "oof" / f"lightgbm_e2_{tag}.csv", index=False)

    summary = {
        "protocol": "pilot E2 encoder matrices, one outer fold; selection on outer-train rows only",
        "sample_frac": a.sample_frac, "fold": a.fold,
        "rows": {"outer_train": int(len(Xtr)), "valid": int(len(Xva)), "corr_rows": int(len(rows))},
        "corr_threshold": a.corr_threshold, "missing_agree": a.missing_agree,
        "triplets_used": not a.no_triplets,
        "n_features_full": int(Xtr.shape[1]), "n_features_reduced": int(len(keep)),
        "n_removed": int(len(drop)),
        "n_removed_triplet": int(sum(r["rule"] == "triplet" for r in records)),
        "n_removed_corr": int(sum(r["rule"] == "corr" for r in records)),
        "full_model_features_with_gain": int(len(used)),
        "gain_share_of_dropped_in_full_model": gain_share_dropped,
        "delong_reduced_vs_full": compare(yva, p_full, p_red),
        "fit_seconds_full": s_full, "fit_seconds_reduced": s_red,
        "fit_time_ratio_reduced_over_full": s_red / s_full if s_full > 0 else float("nan"),
        "selection_seconds": select_secs,
        "timing_note": "wall clock on a shared machine; indicative only",
        "elapsed_seconds": time.perf_counter() - t0, "run_dir": str(run_dir),
    }
    write_summary(run_dir, summary)
    return summary


if __name__ == "__main__":
    main()
