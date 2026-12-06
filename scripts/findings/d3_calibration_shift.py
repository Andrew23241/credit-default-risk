"""D3: is the final model (u1_bag3) still calibrated under the test-set coverage mix?

Analysis only, no training. H5 showed the test set differs from train mainly in relational-table
coverage (bureau_balance: ~30% of train vs ~87% of test applicants), and that importance-
reweighting the train OOF rows to the test coverage mix lowers AUROC by ~0.004. D3 asks the
same question for CALIBRATION.

Inputs (read only):
  * U1 OOF: results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv (u1_bag3)
  * U1 test predictions: .../kaggle_test_predictions.csv (u1_bag3; label-free check only)
  * coverage flags + weights from scripts/findings/h5_shift_coverage.py (imported read-only:
    coverage_flags() reads the cached flags parquet, coverage_weights() gives w(cell) =
    P_test(cell) / P_train(cell) over the joint 2^6 coverage patterns, or one table).

Reported, unweighted vs coverage-reweighted (joint 6-table pattern; bureau_balance only):
  * calibration-in-the-large: weighted mean PD vs weighted default rate (difference, ratio);
  * ECE with 10 equal-width bins (same definition as src.metrics.expected_calibration_error,
    extended to weights) and 20 equal-mass bins; Brier; calibration intercept/slope (weighted
    logistic regression of y on logit(p));
  * reliability table (deciles of p, weighted);
  * per-cell calibration (bureau_balance yes/no and the joint patterns with >= 1% test mass):
    if the model is calibrated within every cell, reweighting cannot break calibration-in-the-
    large -- this is the mechanism check;
  * per-fold values, and a paired row bootstrap 95% CI (weights held fixed) for
    reweighted - unweighted differences;
  * label-free test check: mean u1_bag3 PD on the real test set vs the reweighted train mean PD
    and reweighted train default rate.

The reweighting is an ESTIMATE that assumes P(y | x, cell) is the same in train and test; it is
not a test-set calibration measurement (test labels are unavailable). No calendar dates.
No Kaggle leaderboard. Output: results/findings/d3_calibration_shift/<UTC stamp>/.

Run:
  .venv/Scripts/python.exe scripts/findings/d3_calibration_shift.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.findings import c3_rashomon as c3  # noqa: E402  (read-only reuse)
from scripts.findings import h5_shift_coverage as h5  # noqa: E402  (read-only reuse)
from scripts.findings.d1_seed_rashomon_full import U1_OOF, U1_RUN, check_folds, peak_mb  # noqa: E402

U1_TEST = U1_RUN / "kaggle_test_predictions.csv"
EPS = 1e-6


# ----------------------------------------------------------------------------- metrics
def ece_uniform(y, p, w=None, n_bins=10):
    """Equal-width ECE; with w=None identical to src.metrics.expected_calibration_error."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    tot = w.sum()
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        wm = w[m].sum()
        if wm > 0:
            err += wm / tot * abs(np.average(y[m], weights=w[m]) - np.average(p[m], weights=w[m]))
    return float(err)


def ece_quantile(y, p, w=None, n_bins=20):
    """Equal-mass ECE: bins are (unweighted) quantiles of p, shared across weightings."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    wb = np.bincount(b, weights=w, minlength=len(edges) - 1)
    yb = np.bincount(b, weights=w * y, minlength=len(edges) - 1)
    pb = np.bincount(b, weights=w * p, minlength=len(edges) - 1)
    ok = wb > 0
    return float(np.sum(np.abs(yb[ok] - pb[ok])) / wb.sum())


def calib_slope_intercept(y, p, w=None):
    z = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y, sample_weight=w)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def calib_metrics(y, p, w=None, slope=True):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=float)
    mpd, dr = float(np.average(p, weights=w)), float(np.average(y, weights=w))
    out = {"mean_pd": mpd, "default_rate": dr, "pd_minus_dr": mpd - dr,
           "pd_over_dr": mpd / dr if dr > 0 else np.nan,
           "ece_uniform10": ece_uniform(y, p, w, 10), "ece_quantile20": ece_quantile(y, p, w, 20),
           "brier": float(np.average((p - y) ** 2, weights=w)),
           "ess": float(w.sum() ** 2 / (w ** 2).sum())}
    if slope:
        out["calib_intercept"], out["calib_slope"] = calib_slope_intercept(y, p, w)
    return out


def reliability(y, p, weights, n_bins=10):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for k in range(len(edges) - 1):
        m = b == k
        r = {"bin": k, "p_low": float(edges[k]), "p_high": float(edges[k + 1]), "n": int(m.sum())}
        for name, w in weights.items():
            ww = w[m]
            r[f"weight_share__{name}"] = float(ww.sum() / w.sum())
            r[f"mean_pd__{name}"] = float(np.average(p[m], weights=ww)) if ww.sum() > 0 else np.nan
            r[f"default_rate__{name}"] = (float(np.average(y[m], weights=ww))
                                          if ww.sum() > 0 else np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def cell_table(m, p, y, cols, test, min_test_share=0.01, test_pd=None):
    """Calibration within coverage cells (bureau_balance yes/no and frequent joint patterns).

    ``test_pd`` (Series indexed like ``test``, optional): mean model PD of the real test rows in
    the same cell (label-free), to check whether the test set differs WITHIN cells."""
    rows = []
    tpd = None if test_pd is None else test_pd.reindex(test.index).to_numpy(dtype=float)
    if "has_bureau_balance" in cols:
        for v in (True, False):
            msk = m["has_bureau_balance"].to_numpy() == v
            rows.append({"cell": f"bureau_balance={v}", "n_train": int(msk.sum()),
                         "train_share": float(msk.mean()),
                         "test_share": float((test["has_bureau_balance"] == v).mean()),
                         "mean_pd": float(p[msk].mean()), "default_rate": float(y[msk].mean()),
                         "test_mean_pd": (float(np.nanmean(tpd[(test["has_bureau_balance"] == v)
                                                                .to_numpy()]))
                                          if tpd is not None else np.nan)})
    key_tr = m[cols].astype(int).astype(str).agg("".join, axis=1).to_numpy()
    key_te = test[cols].astype(int).astype(str).agg("".join, axis=1)
    te_share = key_te.value_counts(normalize=True)
    for k, sh in te_share.items():
        if sh < min_test_share:
            continue
        msk = key_tr == k
        if not msk.any():
            continue
        rows.append({"cell": "pattern(" + ",".join(c.replace("has_", "") for c in cols) + ")=" + k,
                     "n_train": int(msk.sum()), "train_share": float(msk.mean()),
                     "test_share": float(sh), "mean_pd": float(p[msk].mean()),
                     "default_rate": float(y[msk].mean()),
                     "test_mean_pd": (float(np.nanmean(tpd[(key_te == k).to_numpy()]))
                                      if tpd is not None else np.nan)})
    df = pd.DataFrame(rows)
    df["pd_minus_dr"] = df["mean_pd"] - df["default_rate"]
    df["pd_over_dr"] = df["mean_pd"] / df["default_rate"]
    df["test_minus_train_mean_pd"] = df["test_mean_pd"] - df["mean_pd"]
    return df


# ----------------------------------------------------------------------------- driver
def build_weights(m, test, cols):
    w_joint, unc, patterns = h5.coverage_weights(m, test, cols)
    out = {"unweighted": np.ones(len(m)), "joint_6tables": w_joint}
    if "has_bureau_balance" in cols:
        out["bureau_balance_only"] = h5.coverage_weights(m, test, ["has_bureau_balance"])[0]
    return out, unc, patterns


def run(args):
    t0 = time.perf_counter()
    oof = pd.read_csv(args.oof, usecols=["SK_ID_CURR", "TARGET", "fold", args.score])
    if not args.skip_fold_check:
        check_folds(oof)
    flags = h5.coverage_flags() if args.flags is None else pd.read_parquet(args.flags)
    cols = [c for c in flags.columns if c.startswith("has_")]
    test = flags[flags["split"] == "test"]
    m = oof.merge(flags[cols], left_on="SK_ID_CURR", right_index=True, how="left")
    if m[cols].isna().any().any():
        raise ValueError("OOF contains SK_ID_CURR not in the coverage flags")
    m[cols] = m[cols].astype(bool)
    y = m["TARGET"].to_numpy().astype(int)
    p = m[args.score].to_numpy(dtype=float)
    fold = m["fold"].to_numpy()
    weights, unc, patterns = build_weights(m, test, cols)

    overall = pd.DataFrame([{"weighting": k, **calib_metrics(y, p, w)} for k, w in weights.items()])
    fold_rows = []
    for f in np.unique(fold):
        msk = fold == f
        sub = m[msk]
        wf, _, _ = build_weights(sub, test, cols)
        for k, w in wf.items():
            fold_rows.append({"fold": int(f), "weighting": k,
                              **calib_metrics(y[msk], p[msk], w, slope=False)})
    fold_df = pd.DataFrame(fold_rows)

    # paired bootstrap of (reweighted - unweighted), weights held fixed
    rng = np.random.default_rng(args.seed)
    n = len(y)
    keys = ["mean_pd", "default_rate", "pd_minus_dr", "pd_over_dr", "ece_uniform10",
            "ece_quantile20", "brier"]
    boot = {k: [] for k in weights if k != "unweighted"}
    for _ in range(args.n_boot):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        base = calib_metrics(y, p, cnt, slope=False)
        for k in boot:
            mm = calib_metrics(y, p, cnt * weights[k], slope=False)
            boot[k].append({kk: mm[kk] - base[kk] for kk in keys})
    diff_rows = []
    ov = overall.set_index("weighting")
    for k, lst in boot.items():
        bdf = pd.DataFrame(lst)
        for kk in keys:
            diff_rows.append({"weighting": k, "metric": kk, "reference": "unweighted",
                              "diff": float(ov.loc[k, kk] - ov.loc["unweighted", kk]),
                              "ci_low": float(np.percentile(bdf[kk], 2.5)),
                              "ci_high": float(np.percentile(bdf[kk], 97.5)),
                              "n_boot": args.n_boot})
    diff_df = pd.DataFrame(diff_rows)
    rel = reliability(y, p, weights)
    # label-free test-set check
    test_check, test_pd = {}, None
    if Path(args.test_pred).exists():
        tp = pd.read_csv(args.test_pred, usecols=["SK_ID_CURR", args.score])
        test_pd = tp.set_index("SK_ID_CURR")[args.score]
        tm = tp.merge(test[cols], left_on="SK_ID_CURR", right_index=True, how="left")
        test_check = {
            "test_pred_file": str(args.test_pred), "n_test": int(len(tp)),
            "test_mean_pd": float(tp[args.score].mean()),
            "train_mean_pd_unweighted": float(ov.loc["unweighted", "mean_pd"]),
            "train_mean_pd_reweighted_joint": float(ov.loc["joint_6tables", "mean_pd"]),
            "train_default_rate_reweighted_joint": float(ov.loc["joint_6tables",
                                                                "default_rate"]),
            "test_mean_pd_by_bureau_balance": {
                str(v): float(tm.loc[tm["has_bureau_balance"] == v, args.score].mean())
                for v in (True, False)} if "has_bureau_balance" in cols else {}}
        # expected test mean PD if the test differed from train ONLY in the coverage mix:
        # sum over cells of test share x train-OOF mean PD in that cell (label-free)
        key_tr = m[cols].astype(int).astype(str).agg("".join, axis=1)
        key_te = test[cols].astype(int).astype(str).agg("".join, axis=1)
        cell_pd = pd.Series(p, index=key_tr.to_numpy()).groupby(level=0).mean()
        te_share = key_te.value_counts(normalize=True)
        covered = te_share.index.isin(cell_pd.index)
        test_check["expected_test_mean_pd_if_only_coverage_shift"] = float(
            (te_share[covered] * cell_pd.reindex(te_share.index[covered])).sum()
            / te_share[covered].sum())
        test_check["test_minus_expected"] = (
            test_check["test_mean_pd"]
            - test_check["expected_test_mean_pd_if_only_coverage_shift"])
    cells = cell_table(m, p, y, cols, test, test_pd=test_pd)

    out = Path(args.out)
    overall.to_csv(out / "d3_overall.csv", index=False)
    fold_df.to_csv(out / "d3_per_fold.csv", index=False)
    diff_df.to_csv(out / "d3_diffs_vs_unweighted.csv", index=False)
    rel.to_csv(out / "d3_reliability_deciles.csv", index=False)
    cells.to_csv(out / "d3_cells.csv", index=False)
    patterns.to_csv(out / "d3_patterns.csv")
    pd.DataFrame({"SK_ID_CURR": m["SK_ID_CURR"], "TARGET": y, "fold": fold, args.score: p,
                  **{f"w__{k}": w for k, w in weights.items() if k != "unweighted"}}
                 ).to_csv(out / "d3_per_row_weights.csv", index=False)
    summary = {
        "experiment": "D3 calibration under H5 test-coverage reweighting (analysis only)",
        "oof_file": str(args.oof), "score": args.score, "n": int(n),
        "coverage_columns": cols, "test_mass_in_unseen_patterns": float(unc),
        "overall": overall.to_dict(orient="records"),
        "diffs_vs_unweighted": diff_df.to_dict(orient="records"),
        "test_check": test_check, "n_boot": args.n_boot,
        "caveats": [
            "Reweighted metrics are ESTIMATES under the assumption that P(y | x, coverage cell) "
            "is the same in train and test; they are not test-set calibration measurements.",
            "Weights only correct the coverage mix (6 has_<table> flags), not other shifts.",
            "Bootstrap CIs hold the weights fixed; effective sample size of the joint weighting "
            "is in d3_overall.csv (ess).",
            "test_mean_pd is a model prediction, not an observed default rate. A test mean PD "
            "below the coverage-only expectation means the test set also differs WITHIN "
            "coverage cells (the reweighting assumption is then incomplete)."],
        "total_seconds": time.perf_counter() - t0, "peak_memory_mb": peak_mb(),
        "out": str(out)}
    c3.write_json(out / "summary.json", summary)
    print(overall.round(5).to_string())
    print(diff_df.round(5).to_string())
    print(cells.round(4).to_string())
    print(test_check)
    print("out:", out)
    return out, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", default=str(U1_OOF))
    ap.add_argument("--test-pred", default=str(U1_TEST))
    ap.add_argument("--score", default="u1_bag3")
    ap.add_argument("--flags", default=None, help="coverage-flags parquet (default: H5 cache)")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "findings"))
    ap.add_argument("--skip-fold-check", action="store_true", help="tests only")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = str(c3.findings_dir("d3_calibration_shift", args.out_root))
    else:
        Path(args.out).mkdir(parents=True, exist_ok=True)
    return run(args)


if __name__ == "__main__":
    main()
