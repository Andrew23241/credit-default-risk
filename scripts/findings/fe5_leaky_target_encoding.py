"""Finding FE5: how much would a naive (leaky) target encoding inflate cross-validated AUROC?

Training pilot. The project's encoder (src/preprocessing.FoldCategoricalEncoder, fitted on
outer-train rows only) has exactly five label-derived columns:

  * four smoothed category target means ``<cat>__target_mean`` (ORGANIZATION_TYPE,
    OCCUPATION_TYPE, previous_most_recent_product_combination and the
    gender|education|income cohort; smoothing 20 towards the prior);
  * ``neighbors_target_mean_500``: the default rate of the 500 nearest neighbours in
    (EXT_SOURCE_1..3, CREDIT_ANNUITY_RATIO) space.

Every other encoder column (frequencies, group means, OOF EXT_SOURCE imputations) is
label-free, so leakage is isolated by REPLACING only those five columns of the fold-safe
matrix (scripts/pilots/common.encoded_fold) and refitting the same LightGBM
(src/traditional_models.lightgbm via common.baseline_lgbm) on the same rows.

Arms (outer folds from data/processed/folds.csv; every arm scored on the outer-valid rows):
  a_fold_safe  project way: inner-OOF encodings on outer-train rows; maps / kNN index fitted
               on outer-train only and applied to the validation rows.
  c_te         train-only but NOT OOF: target-mean maps fitted on the full outer-train and
               applied back to those same training rows (in-sample; each row sees its own
               label). Validation rows as in (a).
  c_knn        same for the kNN column: index on outer-train queried with outer-train rows
               (each row is its own nearest neighbour, so its label is in its own mean).
  c_both       c_te + c_knn.
  b_te         naive leaky: target-mean maps computed on ALL rows (outer-train + the
               validation fold's labels) and applied to every row.
  b_knn        kNN index over ALL rows incl. validation labels (validation rows include
               themselves and other validation rows among their 500 neighbours).
  b_both       b_te + b_knn.
  b_split      the "would it hold on Kaggle?" check: the validation fold is split
               (stratified, 50/50, seed 42+fold) into V_seen and V_unseen. Encodings use
               labels of outer-train + V_seen only; one model, scored separately on V_seen
               (labels leaked = what a naive CV would report) and V_unseen (labels never
               used = a true holdout, like the Kaggle test set). Every arm is also scored on
               the two halves so the a_fold_safe seen-unseen gap gives the noise baseline.

Outputs (run dir): fe5_fold_arms.csv (per fold x arm: AUROC on valid / V_seen / V_unseen),
fe5_summary_arms.csv (mean +- sd over folds, pooled OOF AUROC, inflation vs a with paired
DeLong on pooled OOF), fe5_oof_predictions.csv, parity.json (recomputed fold-safe validation
encodings vs the encoder's own output), summary.json.

No DAYS_*-derived calendar dates are used. Never writes to results/runs.

Run (pilot, 20% sample, all 5 folds):
  .venv/Scripts/python.exe scripts/findings/fe5_leaky_target_encoding.py --sample-frac 0.2
Smoke:
  .venv/Scripts/python.exe scripts/findings/fe5_leaky_target_encoding.py --sample-frac 0.03 --folds 1
Full data (uses the cached frac1.0 encoded folds in results/smoke/_pilot_cache):
  .venv/Scripts/python.exe scripts/findings/fe5_leaky_target_encoding.py --sample-frac 1.0 --n-jobs 4
  -> results/findings/fe5_leaky_te_full/
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KNN_COL = "neighbors_target_mean_500"
ARMS = ("a_fold_safe", "c_te", "c_knn", "c_both", "b_te", "b_knn", "b_both", "b_split")
FULL_OUT = ROOT / "results" / "findings" / "fe5_leaky_te_full"


# ----- pure helpers (tested on synthetic data) ------------------------------------------

def smoothed_target_map(values: pd.Series, y, prior: float, smoothing: float = 20.0) -> dict:
    """Same formula as FoldCategoricalEncoder._target_map: (sum + s*prior) / (count + s)."""
    stats = pd.DataFrame({"c": values.to_numpy(), "t": np.asarray(y, dtype=np.float64)}).groupby(
        "c", sort=False)["t"].agg(["sum", "count"])
    return ((stats["sum"] + smoothing * prior) / (stats["count"] + smoothing)).to_dict()


def apply_map(values: pd.Series, mapping: dict, prior: float) -> np.ndarray:
    return values.map(mapping).fillna(prior).to_numpy(dtype=np.float32)


def te_columns(categories: dict, y, fit_rows, apply_rows, smoothing=20.0) -> np.ndarray:
    """(len(apply_rows), n_categories) target means, maps fitted on ``fit_rows`` labels."""
    fit_rows = np.asarray(fit_rows)
    prior = float(np.asarray(y, dtype=np.float64)[fit_rows].mean())
    out = np.empty((len(apply_rows), len(categories)), dtype=np.float32)
    for j, values in enumerate(categories.values()):
        mapping = smoothed_target_map(values.iloc[fit_rows], np.asarray(y)[fit_rows], prior,
                                      smoothing)
        out[:, j] = apply_map(values.iloc[np.asarray(apply_rows)], mapping, prior)
    return out


def knn_target_mean(Z_fit: np.ndarray, y_fit, Z_query: np.ndarray, k: int = 500,
                    n_jobs: int = 2) -> np.ndarray:
    """Mean label of the k nearest fit rows (median impute + RobustScaler fitted on Z_fit),
    the FoldAdvancedFeatureEngineer recipe. A query row that is also a fit row finds itself."""
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import RobustScaler
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    fit = imputer.fit_transform(Z_fit).astype(np.float32)
    scaler = RobustScaler().fit(fit)
    nn = NearestNeighbors(n_neighbors=min(k, len(fit)), n_jobs=n_jobs).fit(
        scaler.transform(fit).astype(np.float32))
    query = scaler.transform(imputer.transform(Z_query)).astype(np.float32)
    y_fit = np.asarray(y_fit, dtype=np.float32)
    out = np.empty(len(query), dtype=np.float32)
    for start in range(0, len(query), 4096):
        idx = nn.kneighbors(query[start:start + 4096], return_distance=False)
        out[start:start + 4096] = y_fit[idx].mean(axis=1)
    return out


@contextlib.contextmanager
def patched(matrix: np.ndarray, columns, values):
    """Temporarily overwrite ``matrix[:, columns]`` with ``values`` (restored on exit)."""
    columns = list(columns)
    if not columns:
        yield matrix
        return
    saved = matrix[:, columns].copy()
    matrix[:, columns] = np.asarray(values, dtype=matrix.dtype).reshape(len(matrix), len(columns))
    try:
        yield matrix
    finally:
        matrix[:, columns] = saved


def split_seen(y_valid, fold: int, frac: float = 0.5) -> np.ndarray:
    """Boolean mask over validation rows: True = V_seen (labels leaked in b_split)."""
    y_valid = np.asarray(y_valid)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=42 + fold)
    seen_idx, _ = next(sss.split(np.zeros(len(y_valid)), y_valid))
    mask = np.zeros(len(y_valid), dtype=bool)
    mask[seen_idx] = True
    return mask


def safe_auc(y, p) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def arm_specs(te_idx, knn_idx, rep):
    """Per arm: list of (columns, train_values, valid_values) patches; None = keep (a)."""
    both = list(te_idx) + list(knn_idx)

    def hstack(a, b):
        return np.column_stack([a, b[:, None]])

    return {
        "a_fold_safe": [],
        "c_te": [(te_idx, rep["te_in_train"], None)],
        "c_knn": [(knn_idx, rep["knn_in_train"], None)],
        "c_both": [(both, hstack(rep["te_in_train"], rep["knn_in_train"]), None)],
        "b_te": [(te_idx, rep["te_all_train"], rep["te_all_valid"])],
        "b_knn": [(knn_idx, rep["knn_all_train"], rep["knn_all_valid"])],
        "b_both": [(both, hstack(rep["te_all_train"], rep["knn_all_train"]),
                    hstack(rep["te_all_valid"], rep["knn_all_valid"]))],
        "b_split": [(both, hstack(rep["te_seen_train"], rep["knn_seen_train"]),
                     hstack(rep["te_seen_valid"], rep["knn_seen_valid"]))],
    }


def build_replacements(categories, Z, y, train_idx, valid_idx, seen_mask, k=500, n_jobs=2):
    """All label-derived replacement columns for one outer fold (see module docstring)."""
    train_idx, valid_idx = np.asarray(train_idx), np.asarray(valid_idx)
    all_idx = np.concatenate([train_idx, valid_idx])
    seen_idx = np.concatenate([train_idx, valid_idx[seen_mask]])
    rep = {}
    rep["te_safe_valid"] = te_columns(categories, y, train_idx, valid_idx)
    rep["te_in_train"] = te_columns(categories, y, train_idx, train_idx)
    rep["te_all_train"] = te_columns(categories, y, all_idx, train_idx)
    rep["te_all_valid"] = te_columns(categories, y, all_idx, valid_idx)
    rep["te_seen_train"] = te_columns(categories, y, seen_idx, train_idx)
    rep["te_seen_valid"] = te_columns(categories, y, seen_idx, valid_idx)
    yf = np.asarray(y, dtype=np.float32)
    q = np.concatenate([train_idx, valid_idx])
    n_tr = len(train_idx)
    safe = knn_target_mean(Z[train_idx], yf[train_idx], Z[q], k, n_jobs)
    rep["knn_in_train"], rep["knn_safe_valid"] = safe[:n_tr], safe[n_tr:]
    leaky = knn_target_mean(Z[all_idx], yf[all_idx], Z[q], k, n_jobs)
    rep["knn_all_train"], rep["knn_all_valid"] = leaky[:n_tr], leaky[n_tr:]
    seen = knn_target_mean(Z[seen_idx], yf[seen_idx], Z[q], k, n_jobs)
    rep["knn_seen_train"], rep["knn_seen_valid"] = seen[:n_tr], seen[n_tr:]
    return rep


def run_arms(model_factory, Xtr, ytr, Xva, yva, te_idx, knn_idx, rep, seen_mask, arms=ARMS):
    """Fit one model per arm on the patched matrices; return {arm: validation scores}."""
    specs = arm_specs(te_idx, knn_idx, rep)
    preds, seconds = {}, {}
    for arm in arms:
        start = time.perf_counter()
        with contextlib.ExitStack() as stack:
            for cols, tr_vals, va_vals in specs[arm]:
                stack.enter_context(patched(Xtr, cols, tr_vals))
                if va_vals is not None:
                    stack.enter_context(patched(Xva, cols, va_vals))
            model = model_factory().fit(Xtr, ytr)
            preds[arm] = model.predict_proba(Xva)[:, 1]
        seconds[arm] = time.perf_counter() - start
    return preds, seconds


def fold_rows(fold, yva, preds, seen_mask, seconds):
    rows = []
    for arm, p in preds.items():
        rows.append({"fold": fold, "arm": arm, "n_valid": len(yva),
                     "auroc_valid": safe_auc(yva, p),
                     "auroc_seen": safe_auc(yva[seen_mask], p[seen_mask]),
                     "auroc_unseen": safe_auc(yva[~seen_mask], p[~seen_mask]),
                     "fit_seconds": seconds.get(arm, float("nan"))})
    return rows


def summarize(fold_df: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    from src.metrics import delong_test
    base = fold_df[fold_df.arm == "a_fold_safe"].set_index("fold")
    out = []
    for arm, g in fold_df.groupby("arm", sort=False):
        g = g.set_index("fold")
        d_valid = g["auroc_valid"] - base.loc[g.index, "auroc_valid"]
        gap = g["auroc_seen"] - g["auroc_unseen"]
        base_gap = base.loc[g.index, "auroc_seen"] - base.loc[g.index, "auroc_unseen"]
        row = {"arm": arm, "n_folds": len(g),
               "auroc_valid_mean": g["auroc_valid"].mean(),
               "auroc_valid_sd": g["auroc_valid"].std(ddof=1) if len(g) > 1 else float("nan"),
               "inflation_vs_a_mean": d_valid.mean(),
               "inflation_vs_a_sd": d_valid.std(ddof=1) if len(g) > 1 else float("nan"),
               "auroc_seen_mean": g["auroc_seen"].mean(),
               "auroc_unseen_mean": g["auroc_unseen"].mean(),
               "seen_minus_unseen_mean": gap.mean(),
               "seen_minus_unseen_minus_a_gap_mean": (gap - base_gap).mean()}
        if arm in oof and "a_fold_safe" in oof:
            y = oof["y"].to_numpy()
            row["auroc_pooled"] = safe_auc(y, oof[arm])
            if arm != "a_fold_safe":
                t = delong_test(y, oof[arm].to_numpy(), oof["a_fold_safe"].to_numpy())
                row.update(pooled_delta_vs_a=t["delta"], pooled_delta_ci_low=t["ci_low"],
                           pooled_delta_ci_high=t["ci_high"], pooled_delta_p=t["p"])
            for half, m in (("seen", oof["v_seen"].to_numpy(bool)),
                            ("unseen", ~oof["v_seen"].to_numpy(bool))):
                row[f"auroc_pooled_{half}"] = safe_auc(y[m], oof[arm].to_numpy()[m])
        out.append(row)
    return pd.DataFrame(out)


# ----- driver ----------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.n_jobs > 4:
        raise SystemExit("--n-jobs must be <= 4")

    from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,
                                       pilot_run_dir)
    from src.folds import ensure_folds_sha256
    from src.predict_kaggle import _features
    from src.preprocessing import FoldAdvancedFeatureEngineer, FoldCategoricalEncoder

    t0 = time.perf_counter()
    folds = [int(f) for f in args.folds.split(",") if f.strip()]
    if args.out:
        run_dir = Path(args.out)
        run_dir.mkdir(parents=True, exist_ok=True)
    elif args.sample_frac >= 1.0:
        run_dir = FULL_OUT
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = pilot_run_dir("fe5_leaky_te", args.sample_frac, vars(args))
    print(f"[fe5] out -> {run_dir}", flush=True)

    frame, y, splits = load_sample(args.sample_frac)
    X = _features(frame)
    categories = FoldCategoricalEncoder(random_state=SEED)._category_series(X)
    afe = FoldAdvancedFeatureEngineer(neighbor_count=args.k, random_state=SEED)
    afe.neighbor_columns_ = afe._neighbor_columns(X)
    Z = afe._neighbor_matrix(X)
    ids = frame["SK_ID_CURR"].to_numpy()

    fold_records, oof_parts, parity = [], [], {}
    for fold in folds:
        tf = time.perf_counter()
        enc = encoded_fold(frame, y, splits, fold=fold, sample_frac=args.sample_frac)
        names = enc["names"]
        te_idx = [names.index(f"{c}__target_mean") for c in categories]
        knn_idx = [names.index(KNN_COL)]
        tr, va = enc["train_idx"], enc["valid_idx"]
        Xtr, Xva = enc["train"], enc["valid"]
        ytr, yva = y[tr], y[va]
        seen = split_seen(yva, fold)
        rep = build_replacements(categories, Z, y, tr, va, seen, k=args.k,
                                 n_jobs=min(2, args.n_jobs))
        parity[f"fold{fold}"] = {
            "te_valid_max_abs_diff": float(np.nanmax(np.abs(Xva[:, te_idx] - rep["te_safe_valid"]))),
            "knn_valid_max_abs_diff": float(np.nanmax(np.abs(Xva[:, knn_idx[0]] - rep["knn_safe_valid"]))),
            "self_share_of_knn_mean": 1.0 / min(args.k, len(tr)),
        }
        print(f"[fe5] fold {fold} parity {parity[f'fold{fold}']}", flush=True)
        # Guard: the cached encoded matrix must line up row-for-row with this frame; a
        # mismatch (stale cache / different row order) would silently corrupt every arm.
        if parity[f"fold{fold}"]["te_valid_max_abs_diff"] > 1e-4:
            (run_dir / "parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
            raise SystemExit(f"[fe5] fold {fold}: target-mean parity failed "
                             f"({parity[f'fold{fold}']}); delete the stale _pilot_cache entry")
        if parity[f"fold{fold}"]["knn_valid_max_abs_diff"] > 1e-3:
            print(f"[fe5] WARNING fold {fold}: kNN parity diff "
                  f"{parity[f'fold{fold}']['knn_valid_max_abs_diff']:.4g} (neighbour ties?)",
                  flush=True)
        preds, secs = run_arms(lambda: baseline_lgbm(n_jobs=args.n_jobs), Xtr, ytr, Xva, yva,
                               te_idx, knn_idx, rep, seen)
        rows = fold_rows(fold, yva, preds, seen, secs)
        fold_records.extend(rows)
        for r in rows:
            print(f"[fe5] fold {fold} {r['arm']:12s} valid={r['auroc_valid']:.4f} "
                  f"seen={r['auroc_seen']:.4f} unseen={r['auroc_unseen']:.4f}", flush=True)
        part = pd.DataFrame({"SK_ID_CURR": ids[va], "fold": fold, "y": yva, "v_seen": seen})
        for arm, p in preds.items():
            part[arm] = p
        oof_parts.append(part)
        print(f"[fe5] fold {fold} done in {time.perf_counter() - tf:.0f}s", flush=True)
        pd.DataFrame(fold_records).to_csv(run_dir / "fe5_fold_arms.csv", index=False)

    fold_df = pd.DataFrame(fold_records)
    oof = pd.concat(oof_parts, ignore_index=True)
    oof.to_csv(run_dir / "fe5_oof_predictions.csv", index=False)
    summary_df = summarize(fold_df, oof)
    summary_df.to_csv(run_dir / "fe5_summary_arms.csv", index=False)
    (run_dir / "parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    summary = {"finding": "FE5 leaky target encoding", "sample_frac": args.sample_frac,
               "folds": folds, "k": args.k, "folds_sha256": ensure_folds_sha256(),
               "runtime_seconds": time.perf_counter() - t0,
               "arms": summary_df.to_dict(orient="records"), "parity": parity}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                          encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary_df[["arm", "auroc_valid_mean", "inflation_vs_a_mean", "auroc_seen_mean",
                          "auroc_unseen_mean", "seen_minus_unseen_mean"]].round(4))
    print(f"[fe5] total {time.perf_counter() - t0:.0f}s -> {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
