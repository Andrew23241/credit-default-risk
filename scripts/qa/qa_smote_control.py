"""Q&A Q6 control: is the H2 SMOTE AUROC loss caused by SMOTE or by its 40k-row cap / imputation?

H2 (scripts/findings/h2_imbalance_calibration.py, pooled in results/findings/h2_full_pooled)
trained its SMOTE arm differently from every other arm: NaNs median-imputed with the
training-fold medians, then a 40,000-row stratified subsample of the training fold, then
SMOTE 1:1. The 'none' arm it was compared with used the full training fold (~246k rows) and
native NaN handling. This script separates the three ingredients with control arms that use
the SAME machinery (H2's impute_median / resample / metrics / ece, baseline LightGBM params,
seed 42, the same cached E2 encoder matrices from scripts/pilots/common.py):

  none_full            full training fold, NaN-native, no correction   (= H2 'none')
  none_cap40k_nan      the same 40k stratified subsample H2's SMOTE used, NaN-native
  none_cap40k          the same 40k subsample, median-imputed (H2 medians), no resampling
  class_weight_cap40k  the same 40k subsample, median-imputed, class_weight='balanced'
  smote_cap40k         H2's SMOTE arm re-run (median impute -> 40k subsample -> SMOTE 1:1)
  none_cap120k         120k stratified subsample, median-imputed, no resampling
  smote_cap120k        median impute -> 120k subsample -> SMOTE 1:1

The 40k subsample is train_test_split(arange(n), train_size=cap, stratify=y,
random_state=42) on the training fold, exactly as inside H2's resample(). Validation rows are
never used for fitting anything (medians, subsample, SMOTE neighbours, models).

SMOTE diagnostics (training fold only): imblearn returns the original rows first and the
synthetic rows appended, so the model's in-sample mean PD on real vs synthetic rows, a
3-fold cross-validated real-positive vs synthetic adversarial AUROC, off-grid values in
binary / integer-valued columns, and the share of squared Euclidean distance carried by the
largest-variance columns (SMOTE's kNN runs on unscaled features) are reported.

Per fold: metrics per arm, paired DeLong for the comparisons below. Pooled: fold mean / sd
and the approximate inverse-variance fixed-effect combination of per-fold DeLong deltas,
computed with h2_pool_folds.pool_delong (same method as H2), plus pooled-OOF AUROC.

Usage:
  .venv/Scripts/python.exe -m scripts.qa.qa_smote_control --folds 1 2 3 4 5 --pool
  (smoke: --sample-frac 0.2 --folds 1 --caps-scale 0.2 --out <scratch dir>)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.findings.h2_imbalance_calibration import impute_median, metrics, resample  # noqa: E402
from scripts.findings.h2_pool_folds import pool_delong  # noqa: E402
from scripts.pilots.common import SEED, CACHE_DIR, baseline_lgbm, encoded_fold  # noqa: E402
from src.folds import ensure_folds_sha256, get_folds  # noqa: E402
from src.metrics import delong_test  # noqa: E402

DEFAULT_OUT = ROOT / "results" / "findings" / "qa_smote_control" / "20261214T000000Z"
ARMS = ["none_full", "none_cap40k_nan", "none_cap40k", "class_weight_cap40k", "smote_cap40k",
        "none_cap120k", "smote_cap120k"]
# (name, arm_a, arm_b): delta = AUROC(arm_a) - AUROC(arm_b) on the same validation rows
COMPARISONS = [
    ("h2_smote40k_vs_none_full", "smote_cap40k", "none_full"),
    ("size_only_nan_40k_vs_full", "none_cap40k_nan", "none_full"),
    ("imputation_only_at_40k", "none_cap40k", "none_cap40k_nan"),
    ("size_plus_imputation_40k_vs_full", "none_cap40k", "none_full"),
    ("smote_itself_at_40k", "smote_cap40k", "none_cap40k"),
    ("class_weight_at_40k", "class_weight_cap40k", "none_cap40k"),
    ("smote_itself_at_120k", "smote_cap120k", "none_cap120k"),
    ("size_plus_imputation_120k_vs_full", "none_cap120k", "none_full"),
    ("smote_120k_vs_none_full", "smote_cap120k", "none_full"),
]
METRIC_COLS = ["auroc", "pr_auc", "brier", "ece10", "mean_pred", "observed_rate",
               "pd_p50", "pd_p90", "pd_p99", "pd_max", "share_pd_gt_0_5"]


def parse_arm(arm, caps_scale=1.0):
    """arm name -> (treatment, cap or None, impute)."""
    treat, _, rest = arm.partition("_cap") if "_cap" in arm else (arm.rsplit("_full", 1)[0], "", "")
    if not rest:
        return treat, None, False
    cap = int(int(rest.split("k")[0]) * 1000 * caps_scale)
    impute = not rest.endswith("_nan")
    return treat, cap, impute


def load_ids_targets(sample_frac):
    """(frame[SK_ID_CURR, TARGET], y, splits) in the same row order as load_application().

    load_application reads application_train.csv, applies the same groupby(TARGET).sample
    (random_state=42) when sample_frac < 1, and only LEFT-merges relational features
    afterwards, so row order depends on these two columns alone. The encoded matrices come
    from the cache (built by the H2 runs), so the heavy relational feature build is skipped.
    Reproducing H2's fold-1 SMOTE AUROC exactly (its 40k subsample depends on y order) is
    the end-to-end check of this.
    """
    frame = pd.read_csv(ROOT / "data" / "raw" / "application_train.csv",
                        usecols=["SK_ID_CURR", "TARGET"])
    if sample_frac < 1.0:
        frame = frame.groupby("TARGET", group_keys=False).sample(
            frac=sample_frac, random_state=42).reset_index(drop=True)
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    return frame, y, get_folds(frame, y)


def cap_index(y, cap):
    """Identical to the subsample inside h2_imbalance_calibration.resample()."""
    sub, _ = train_test_split(np.arange(len(y)), train_size=cap, stratify=y, random_state=SEED)
    return sub


def pd_dist(p):
    p = np.asarray(p, float)
    return {"pd_p50": float(np.quantile(p, 0.5)), "pd_p90": float(np.quantile(p, 0.9)),
            "pd_p99": float(np.quantile(p, 0.99)), "pd_max": float(p.max()),
            "share_pd_gt_0_5": float(np.mean(p > 0.5))}


def missing_structure(Xtr):
    nan = np.isnan(Xtr)
    col_rate = nan.mean(axis=0)
    return {"n_columns": int(Xtr.shape[1]), "share_cells_nan": float(nan.mean()),
            "share_rows_any_nan": float(nan.any(axis=1).mean()),
            "share_columns_any_nan": float((col_rate > 0).mean()),
            "share_columns_nan_ge_50pct": float((col_rate >= 0.5).mean()),
            "share_columns_nan_ge_60pct": float((col_rate >= 0.6).mean())}


def smote_diagnostics(Xr, yr, X_cap, y_cap, model, names, n_jobs):
    """Real vs synthetic rows inside one SMOTE training set (training fold only)."""
    n_real = len(y_cap)
    real, syn = Xr[:n_real], Xr[n_real:]
    out = {"originals_first_and_identical": bool(np.array_equal(real, X_cap)
                                                 and np.array_equal(yr[:n_real], y_cap)),
           "n_real": int(n_real), "n_real_pos": int(y_cap.sum()), "n_synthetic": int(len(syn)),
           "synthetic_all_label_1": bool(np.all(yr[n_real:] == 1))}
    p_in = model.predict_proba(Xr)[:, 1]
    out.update({"insample_mean_pd_real_rows": float(p_in[:n_real].mean()),
                "insample_mean_pd_real_pos": float(p_in[:n_real][y_cap == 1].mean()),
                "insample_mean_pd_real_neg": float(p_in[:n_real][y_cap == 0].mean()),
                "insample_mean_pd_synthetic": float(p_in[n_real:].mean()),
                "insample_real_rows_observed_rate": float(y_cap.mean())})
    # adversarial: can a tree model tell a synthetic positive from a real positive?
    real_pos = real[y_cap == 1]
    Xa = np.vstack([real_pos, syn]); ya = np.r_[np.zeros(len(real_pos)), np.ones(len(syn))]
    oof = np.zeros(len(ya))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xa, ya):
        m = baseline_lgbm(n_jobs=n_jobs, class_weight=None).fit(Xa[tr], ya[tr])
        oof[te] = m.predict_proba(Xa[te])[:, 1]
    out["adversarial_auroc_synthetic_vs_real_pos_3fold"] = float(roc_auc_score(ya, oof))
    # off-grid values: columns that are binary / integer-valued among the real (imputed) rows
    nun = np.array([np.unique(real[:, j]).size for j in range(real.shape[1])])
    is_int = np.all(np.isclose(real, np.round(real)), axis=0)
    binary = np.flatnonzero(nun <= 2)
    integer = np.flatnonzero(is_int & (nun > 2))
    off_bin = np.zeros(len(syn), dtype=int)
    for j in binary:
        off_bin += ~np.isin(syn[:, j], np.unique(real[:, j]))
    off_int = np.zeros(len(syn), dtype=int)
    for j in integer:
        off_int += ~np.isclose(syn[:, j], np.round(syn[:, j]))
    out.update({"n_binary_columns": int(len(binary)), "n_integer_columns": int(len(integer)),
                "share_synthetic_rows_offgrid_binary": float(np.mean(off_bin > 0)),
                "median_offgrid_binary_cols_per_synthetic_row": float(np.median(off_bin)),
                "share_synthetic_rows_offgrid_integer": float(np.mean(off_int > 0)),
                "share_synthetic_rows_offgrid_any": float(np.mean((off_bin + off_int) > 0))})
    # SMOTE's kNN uses unscaled Euclidean distance on the minority rows
    var = real_pos.var(axis=0).astype(np.float64)
    order = np.argsort(var)[::-1]
    tot = var.sum()
    out.update({"share_sq_distance_top1_column": float(var[order[0]] / tot),
                "share_sq_distance_top5_columns": float(var[order[:5]].sum() / tot),
                "top5_variance_columns": [str(names[j]) for j in order[:5]]})
    return out


def run_fold(fold, a, frame, y, splits, out):
    t_fold = time.perf_counter()
    enc = encoded_fold(frame, y, splits, fold=fold, sample_frac=a.sample_frac)
    Xtr, Xva, names = enc["train"], enc["valid"], enc["names"]
    ytr, yva = y[enc["train_idx"]], y[enc["valid_idx"]]
    ids = frame["SK_ID_CURR"].to_numpy()[enc["valid_idx"]]
    diag = {"fold": fold, "n_train": int(len(ytr)), "n_valid": int(len(yva)),
            "missing_structure_train": missing_structure(Xtr), "arms": {}}
    Xtr_imp = Xva_imp = None
    preds, rows = {}, []
    for arm in a.arms:
        t = time.perf_counter()
        treat, cap, imp = parse_arm(arm, a.caps_scale)
        if imp and Xtr_imp is None:
            Xtr_imp, Xva_imp = impute_median(Xtr, Xva)
        Xfit, Xev = (Xtr_imp, Xva_imp) if imp else (Xtr, Xva)
        info = {"treatment": treat, "cap": cap, "median_imputed": imp}
        if treat == "smote":
            Xr, yr, rinfo = resample("smote", Xfit, ytr, np.random.default_rng(SEED), smote_cap=cap)
            info.update(rinfo)
        else:
            if cap is not None and len(ytr) > cap:
                sub = cap_index(ytr, cap); Xr, yr = Xfit[sub], ytr[sub]
            else:
                Xr, yr = Xfit, ytr
            info.update(n_out=int(len(yr)), pos_out=int(yr.sum()))
        model = baseline_lgbm(n_jobs=a.n_jobs,
                              class_weight="balanced" if treat == "class_weight" else None)
        model.fit(Xr, yr)
        p = model.predict_proba(Xev)[:, 1]
        preds[arm] = p
        if treat == "smote":
            sub = cap_index(ytr, cap) if len(ytr) > cap else np.arange(len(ytr))
            info["diagnostics"] = smote_diagnostics(Xr, yr, Xfit[sub], ytr[sub], model, names,
                                                    a.n_jobs)
        info["seconds"] = time.perf_counter() - t
        diag["arms"][arm] = info
        r = {"fold": fold, "arm": arm, "n_train_rows": int(len(yr)),
             "n_train_pos": int(yr.sum()), **metrics(yva, p), **pd_dist(p),
             "seconds": info["seconds"]}
        rows.append(r)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        del Xr, yr, model
    comps = []
    for name, a1, a2 in COMPARISONS:
        if a1 in preds and a2 in preds:
            d = delong_test(yva, preds[a1], preds[a2])
            comps.append({"fold": fold, "comparison": name, "arm_a": a1, "arm_b": a2,
                          "auroc_a": d["auc1"], "auroc_b": d["auc2"], "delta": d["delta"],
                          "ci_low": d["ci_low"], "ci_high": d["ci_high"], "p": d["p"]})
    pd.DataFrame(rows).to_csv(out / f"fold{fold}_arms.csv", index=False)
    pd.DataFrame(comps).to_csv(out / f"fold{fold}_delong.csv", index=False)
    pr = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": yva, "fold": fold, **preds})
    pr.to_csv(out / f"fold{fold}_valid_preds.csv.gz", index=False)
    diag["seconds"] = time.perf_counter() - t_fold
    (out / f"fold{fold}_diag.json").write_text(json.dumps(diag, indent=2, default=float),
                                               encoding="utf-8")
    print(pd.DataFrame(comps)[["comparison", "delta", "p"]].to_string(index=False), flush=True)
    print(f"fold {fold} done in {diag['seconds']:.0f}s", flush=True)


def pool(out, folds, args, folds_sha):
    arms = pd.concat([pd.read_csv(out / f"fold{f}_arms.csv") for f in folds], ignore_index=True)
    dl = pd.concat([pd.read_csv(out / f"fold{f}_delong.csv") for f in folds], ignore_index=True)
    preds = pd.concat([pd.read_csv(out / f"fold{f}_valid_preds.csv.gz") for f in folds],
                      ignore_index=True)
    diags = {f: json.loads((out / f"fold{f}_diag.json").read_text(encoding="utf-8")) for f in folds}
    rows = []
    for arm, g in arms.groupby("arm", sort=False):
        r = {"arm": arm, "n_folds": int(g["fold"].nunique()),
             "n_train_rows_mean": float(g["n_train_rows"].mean()),
             "n_train_pos_mean": float(g["n_train_pos"].mean())}
        for m in METRIC_COLS:
            r[f"{m}_mean"] = float(g[m].mean())
            r[f"{m}_sd"] = float(g[m].std(ddof=1)) if len(g) > 1 else np.nan
        if arm in preds:
            r["pooled_oof_auroc"] = float(roc_auc_score(preds["TARGET"], preds[arm]))
        rows.append(r)
    arms_pooled = pd.DataFrame(rows)
    # same fixed-effect combination as H2: pool_delong expects arm / delong_* columns
    long = dl.rename(columns={"comparison": "arm", "delta": "delong_delta_vs_none",
                              "p": "delong_p", "ci_low": "delong_ci_low",
                              "ci_high": "delong_ci_high"})
    dl_pooled = pool_delong(long)
    pooled_oof = []
    for name, a1, a2 in COMPARISONS:
        if a1 in preds and a2 in preds:
            d = delong_test(preds["TARGET"].to_numpy(), preds[a1].to_numpy(), preds[a2].to_numpy())
            pooled_oof.append({"comparison": name, "pooled_oof_delta": d["delta"],
                               "pooled_oof_ci_low": d["ci_low"], "pooled_oof_ci_high": d["ci_high"],
                               "pooled_oof_p": d["p"]})
    dl_pooled = dl_pooled.merge(pd.DataFrame(pooled_oof), left_on="arm", right_on="comparison",
                                how="left").drop(columns="comparison").rename(columns={"arm": "comparison"})
    smote_diag = {}
    for arm in [x for x in args.arms if x.startswith("smote")]:
        keys = [k for k, v in diags[folds[0]]["arms"][arm]["diagnostics"].items()
                if isinstance(v, (int, float, bool))]
        smote_diag[arm] = {k: float(np.mean([diags[f]["arms"][arm]["diagnostics"][k] for f in folds]))
                           for k in keys}
        smote_diag[arm]["top5_variance_columns_fold1"] = \
            diags[folds[0]]["arms"][arm]["diagnostics"]["top5_variance_columns"]
    miss = {k: float(np.mean([diags[f]["missing_structure_train"][k] for f in folds]))
            for k in diags[folds[0]]["missing_structure_train"]}
    arms_pooled.to_csv(out / "pooled_arms.csv", index=False)
    dl_pooled.to_csv(out / "pooled_delong.csv", index=False)
    arms.to_csv(out / "per_fold_arms.csv", index=False)
    dl.to_csv(out / "per_fold_delong.csv", index=False)
    summary = {
        "question": "Q6: why does SMOTE lose ~0.0155 AUROC while keeping ECE low in H2?",
        "inputs": {"encoded_matrices": f"results/smoke/_pilot_cache/frac{args.sample_frac}_fold*_"
                                       f"{folds_sha[:12]}.npz (E2 encoder, scripts/pilots/common.py)",
                   "raw_labels": "data/raw/application_train.csv (usecols SK_ID_CURR, TARGET)",
                   "folds": "data/processed/folds.csv",
                   "reference_h2": "results/findings/h2_full_pooled/"},
        "method": __doc__,
        "args": vars(args), "folds": folds, "folds_sha256": folds_sha,
        "n_valid_pooled": int(len(preds)),
        "n_train_per_fold": {f: diags[f]["n_train"] for f in folds},
        "train_rows_per_arm_fold1": {a: diags[folds[0]]["arms"][a].get("n_out")
                                     for a in args.arms},
        "missing_structure_train_fold_mean": miss,
        "smote_diagnostics_fold_mean": smote_diag,
        "seconds_per_fold": {f: diags[f]["seconds"] for f in folds},
        "seconds_total_folds": float(sum(diags[f]["seconds"] for f in folds)),
        "pooled_arms": arms_pooled.to_dict(orient="records"),
        "pooled_delong": dl_pooled.to_dict(orient="records"),
        "caveats": [
            "One subsample per fold (seed 42); subsample-to-subsample variation not measured.",
            "Fixed-effect DeLong combination treats folds as independent although training "
            "sets overlap (same approximation as H2).",
            "Baseline (default) LightGBM params, not the tuned U1 model.",
            "SMOTE variants (SMOTENC, Borderline, scaled kNN) not tested.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(arms_pooled[["arm", "n_train_rows_mean", "auroc_mean", "auroc_sd", "pooled_oof_auroc",
                       "brier_mean", "ece10_mean", "mean_pred_mean"]].to_string(index=False))
    print(dl_pooled[["comparison", "delta_mean", "approx_fixed_effect_delta",
                     "approx_fixed_effect_ci_low", "approx_fixed_effect_ci_high",
                     "approx_fixed_effect_p", "n_folds_sig_neg", "pooled_oof_delta"]].to_string(index=False))
    print(json.dumps(smote_diag, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample-frac", type=float, default=1.0)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--caps-scale", type=float, default=1.0,
                    help="multiply the 40k/120k caps (smoke tests only)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--pool", action="store_true", help="pool folds 1-5 after running")
    ap.add_argument("--pool-only", action="store_true")
    a = ap.parse_args(argv)
    if a.n_jobs > 4:
        raise SystemExit("n_jobs must be <= 4")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    folds_sha = ensure_folds_sha256()
    t0 = time.perf_counter()
    with threadpool_limits(limits=a.n_jobs):
        if not a.pool_only:
            for f in a.folds:
                c = CACHE_DIR / f"frac{a.sample_frac}_fold{f}_{folds_sha[:12]}.npz"
                if not c.exists():
                    raise SystemExit(f"missing cached encoder matrix {c}; build it with the H2 "
                                     "script first (this script never fits the encoder)")
            frame, y, splits = load_ids_targets(a.sample_frac)
            print(f"loaded {len(y)} rows in {time.perf_counter() - t0:.0f}s", flush=True)
            for f in a.folds:
                if (out / f"fold{f}_diag.json").exists():
                    print(f"fold {f} exists, skipping", flush=True); continue
                run_fold(f, a, frame, y, splits, out)
        if a.pool or a.pool_only:
            pool(out, [1, 2, 3, 4, 5] if a.pool_only else sorted(a.folds), a, folds_sha)
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
