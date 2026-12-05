"""Finding N1: how much default risk is predicted purely by WHICH fields are empty?

Pilot protocol (scripts/pilots/common.py): stratified sample (default 20%), fixed outer fold
(default 1) from data/processed/folds.csv, all fits on outer-train rows only, scored on the
outer-validation rows.

Arms (all scored on the same validation rows):
  * baseline        - project LightGBM on the cached E2 encoded matrix (encoded_fold).
  * miss_ind        - same LightGBM config trained ONLY on 0/1 is-null indicators of every
                      column of the pre-encoding feature frame (``_features(frame)``: raw
                      application columns + loader-derived + external/aggregated features).
                      Indicator columns constant on outer-train rows are dropped.
  * miss_ind_no_ext - miss_ind without the EXT_SOURCE_* and engineered ext_source_* indicators
                      (case-insensitive prefix; robustness: is the signal
                      only "bureau score missing"?).
  * miss_count      - the per-row count of missing fields alone, used directly as the score;
                      its sign is fixed on outer-train rows (train AUROC < 0.5 -> negated).
  * miss_count_lgbm - LightGBM on the single count feature (allows non-monotone shape).

Tests: DeLong AUROC 95% CI per arm, single-AUC z test vs 0.5, and paired DeLong of each
missingness arm vs baseline (and miss_ind vs miss_count).

Caveat: the loader maps DAYS_EMPLOYED == 365243 to NaN (data_loader), so that indicator equals
the pensioner/unemployed flag - it is a coded value, not a truly empty field. Likewise NaNs
created by engineered ratios inherit their inputs' missingness. No DAYS_* calendar dates.

Run: .venv/Scripts/python.exe scripts/findings/n1_missingness_only.py
         [--sample-frac 0.2] [--fold 1] [--n-jobs 2]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (baseline_lgbm, encoded_fold, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.metrics import _delong_components, delong_test  # noqa: E402
from src.predict_kaggle import _features  # noqa: E402

Z95 = float(norm.ppf(0.975))


def missing_indicators(X: pd.DataFrame, train_idx, drop_prefixes=()):
    """0/1 is-null matrix (float32) and names; drops columns constant on the train rows.

    ``drop_prefixes`` match case-insensitively, so ("EXT_SOURCE",) also removes the engineered
    lower-case ext_source_* columns (products, ratios, mean/min/max/std) that inherit the
    EXT_SOURCE missingness pattern.
    """
    low = tuple(str(p).lower() for p in drop_prefixes)
    cols = [c for c in X.columns if not str(c).lower().startswith(low)] if low else list(X.columns)
    M = X[cols].isna().to_numpy(dtype=np.float32)
    rate = M[train_idx].mean(axis=0)
    keep = (rate > 0) & (rate < 1)
    return M[:, keep], [str(c) for c, k in zip(cols, keep) if k]


def auc_vs_half(y, s):
    """DeLong AUROC, 95% CI and two-sided z test of H0: AUROC = 0.5."""
    aucs, cov = _delong_components(np.asarray(y).astype(int), np.asarray(s, float)[None, :])
    auc, se = float(aucs[0]), float(np.sqrt(max(cov[0, 0], 0.0)))
    if se > 0:
        z = (auc - 0.5) / se
    else:  # degenerate (e.g. perfect separation): no sampling variance
        z = 0.0 if auc == 0.5 else float(np.sign(auc - 0.5) * np.inf)
    return {"auroc": auc, "se": se, "ci_low": auc - Z95 * se, "ci_high": auc + Z95 * se,
            "z_vs_half": float(z), "p_vs_half": float(2 * norm.sf(abs(z)))}


def oriented_count(count, train_idx, y_train):
    """Return (sign, score) so that higher score = riskier, sign chosen on train rows only."""
    tr = auc_vs_half(y_train, count[train_idx])["auroc"]
    sign = 1.0 if tr >= 0.5 else -1.0
    return sign, sign * count


def fit_predict(Xtr, ytr, Xva, n_jobs, **overrides):
    model = baseline_lgbm(n_jobs=n_jobs, **overrides).fit(Xtr, ytr)
    return model, model.predict_proba(Xva)[:, 1]


def run_arms(X: pd.DataFrame, y, train_idx, valid_idx, base_train=None, base_valid=None,
             n_jobs=2, lgbm_overrides=None):
    """Fit all arms; returns (preds dict, info dict). Baseline arm only if matrices given."""
    o = lgbm_overrides or {}
    ytr = y[train_idx]
    preds, info, timing = {}, {}, {}

    if base_train is not None:
        t = time.perf_counter()
        _, preds["baseline"] = fit_predict(base_train, ytr, base_valid, n_jobs, **o)
        timing["baseline"] = time.perf_counter() - t
        info["n_features_baseline"] = int(base_train.shape[1])

    M, names = missing_indicators(X, train_idx)
    t = time.perf_counter()
    model, preds["miss_ind"] = fit_predict(M[train_idx], ytr, M[valid_idx], n_jobs, **o)
    timing["miss_ind"] = time.perf_counter() - t
    gain = model.booster_.feature_importance(importance_type="gain")
    imp = pd.DataFrame({"indicator": names, "gain": gain,
                        "missing_rate_train": M[train_idx].mean(axis=0),
                        "default_rate_if_missing": [
                            float(ytr[M[train_idx, j] == 1].mean()) for j in range(M.shape[1])],
                        "default_rate_if_present": [
                            float(ytr[M[train_idx, j] == 0].mean()) for j in range(M.shape[1])]})
    imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
    info["n_indicators"] = len(names)
    info["n_columns_total"] = int(X.shape[1])

    Mx, names_x = missing_indicators(X, train_idx, drop_prefixes=("EXT_SOURCE",))
    t = time.perf_counter()
    _, preds["miss_ind_no_ext"] = fit_predict(Mx[train_idx], ytr, Mx[valid_idx], n_jobs, **o)
    timing["miss_ind_no_ext"] = time.perf_counter() - t
    info["n_indicators_no_ext"] = len(names_x)
    info["dropped_ext_indicators"] = sorted(set(names) - set(names_x))

    count = X.isna().sum(axis=1).to_numpy(dtype=np.float32)
    sign, oriented = oriented_count(count, train_idx, ytr)
    preds["miss_count"] = oriented[valid_idx]
    info["miss_count_sign"] = sign
    info["miss_count_mean_train_default"] = float(count[train_idx][ytr == 1].mean())
    info["miss_count_mean_train_nondefault"] = float(count[train_idx][ytr == 0].mean())
    t = time.perf_counter()
    _, preds["miss_count_lgbm"] = fit_predict(count[train_idx, None], ytr, count[valid_idx, None],
                                              n_jobs, **o)
    timing["miss_count_lgbm"] = time.perf_counter() - t
    info["fit_seconds"] = timing
    return preds, info, imp


def compare(yva, preds):
    arms = pd.DataFrame([{"arm": a, **auc_vs_half(yva, p)} for a, p in preds.items()])
    pairs = []
    ref = "baseline" if "baseline" in preds else None
    todo = [(a, ref) for a in preds if ref and a != ref] + [("miss_ind", "miss_count"),
                                                             ("miss_ind", "miss_ind_no_ext")]
    for a, b in todo:
        d = delong_test(yva, preds[a], preds[b])
        pairs.append({"arm": a, "vs": b, "auc_arm": d["auc1"], "auc_vs": d["auc2"],
                      "delta": d["delta"], "se": d["se"], "ci_low": d["ci_low"],
                      "ci_high": d["ci_high"], "p": d["p"]})
    pairs = pd.DataFrame(pairs)
    if ref:
        b_auc = float(arms.loc[arms["arm"] == ref, "auroc"].iloc[0])
        arms["share_of_baseline_lift"] = (arms["auroc"] - 0.5) / (b_auc - 0.5)
    return arms, pairs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args(argv)
    run_dir = pilot_run_dir("findings_n1_missingness_only", sample_frac=args.sample_frac,
                            args=vars(args))
    t0 = time.perf_counter()
    frame, y, splits = load_sample(args.sample_frac)
    enc = encoded_fold(frame, y, splits, args.fold, args.sample_frac)
    X = _features(frame)
    tr, va = enc["train_idx"], enc["valid_idx"]
    preds, info, imp = run_arms(X, y, tr, va, enc["train"], enc["valid"], n_jobs=args.n_jobs)
    yva = y[va]
    arms, pairs = compare(yva, preds)

    arms.to_csv(run_dir / "arms_auroc.csv", index=False)
    pairs.to_csv(run_dir / "delong_pairs.csv", index=False)
    imp.to_csv(run_dir / "indicator_importance.csv", index=False)
    pd.DataFrame({"row": va, "TARGET": yva, **preds}).to_csv(run_dir / "valid_predictions.csv",
                                                              index=False)
    summary = {
        "finding": "N1 missingness-only model vs full baseline",
        "sample_frac": args.sample_frac, "fold": args.fold, "n_train": int(len(tr)),
        "n_valid": int(len(va)), "valid_default_rate": float(yva.mean()),
        **info,
        "arms": arms.to_dict(orient="records"),
        "delong_pairs": pairs.to_dict(orient="records"),
        "top10_indicators_by_gain": imp.head(10).to_dict(orient="records"),
        "files": {"arms": "arms_auroc.csv", "pairs": "delong_pairs.csv",
                  "importance": "indicator_importance.csv",
                  "predictions": "valid_predictions.csv"},
        "caveats": [
            "Single fold of a sample: pilot evidence, not an official run.",
            "DAYS_EMPLOYED==365243 is mapped to NaN by the loader: its indicator is a coded "
            "pensioner/unemployed flag, not an empty field.",
            "Engineered/external features inherit missingness of their inputs, so indicators "
            "are correlated; gain importance is split among them.",
        ],
        "total_seconds": time.perf_counter() - t0,
    }
    write_summary(run_dir, summary)
    print("run_dir:", run_dir)
    return run_dir


if __name__ == "__main__":
    main()
