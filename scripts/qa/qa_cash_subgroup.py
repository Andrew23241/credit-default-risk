"""Q&A Q5: calibration and the 80%-approval cut-off for Cash vs Revolving loans (analysis only).

No training. Inputs (read-only):
  * U1 3-seed bag OOF: results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv
  * U1 3-seed bag test predictions: same dir, kaggle_test_predictions.csv (no labels)
  * NAME_CONTRACT_TYPE from data/raw/application_train.csv / application_test.csv
  * coverage flags from scripts/findings/h5_shift_coverage.py (cached parquet, read-only reuse)

Computes
  1. per contract type (ALL / Cash / Revolving) on train OOF: n, default rate, AUROC with
     DeLong 95% CI, ECE (10 equal-width bins, src.metrics), bootstrap 95% CI of ECE, Brier,
     mean PD vs observed, calibration intercept/slope, per-fold ECE;
  2. the 80%-approval operating point exactly as scripts/make_metrics_table.py defines it
     (fold k: 80% quantile of the other four folds' OOF scores; approve if p < t), plus a
     single global OOF 80% quantile; approval rate, bad rate among approved and share of
     defaulters rejected, per contract type;
  3. importance reweighting of OOF rows to the test CONTRACT mix (and to contract x coverage
     cells, for comparison with the H5 coverage-only -0.0040), for the bag and seed 42;
  4. test set (no labels): approval rate at the same cut-offs and mean PD per contract type;
  5. reliability table (10 quantile bins per contract type) for the figure.

Output: results/findings/qa_cash_subgroup/20261214T000000Z/
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import _delong_components, expected_calibration_error  # noqa: E402
from scripts.make_metrics_table import crossfit_approval_thresholds  # noqa: E402
from scripts.findings import h5_shift_coverage as h5  # noqa: E402
from scripts.findings.d3_calibration_shift import calib_metrics, ece_uniform  # noqa: E402
from scripts.findings.d1_seed_rashomon_full import check_folds  # noqa: E402

U1 = ROOT / "results/runs/20261205T174713Z_predict_kaggle_u1"
OOF = U1 / "kaggle_oof_predictions.csv"
TEST = U1 / "kaggle_test_predictions.csv"
RAW = ROOT / "data/raw"
FOLDS = ROOT / "data/processed/folds.csv"
OUT = ROOT / "results/findings/qa_cash_subgroup/20261214T000000Z"
BAG, S42 = "u1_bag3", "u1_seed42"
N_BOOT = 200
SEED = 20261214
GROUPS = ("ALL", "Cash loans", "Revolving loans")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def auc_ci(y, p):
    aucs, cov = _delong_components(y, np.asarray(p, dtype=float)[None, :])
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    a = float(aucs[0])
    z = norm.ppf(0.975)
    return a, se, a - z * se, a + z * se


def boot_ece(y, p, rng, n_boot=N_BOOT):
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = expected_calibration_error(y[idx], p[idx])
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def mask_of(df, g):
    return np.ones(len(df), bool) if g == "ALL" else (df["NAME_CONTRACT_TYPE"] == g).to_numpy()


def group_metrics(m, rng):
    y = m["TARGET"].to_numpy(int)
    p = m[BAG].to_numpy(float)
    fold = m["fold"].to_numpy(int)
    rows = []
    for g in GROUPS:
        k = mask_of(m, g)
        a, se, lo, hi = auc_ci(y[k], p[k])
        cm = calib_metrics(y[k], p[k])
        ece = expected_calibration_error(y[k], p[k])
        assert abs(ece - cm["ece_uniform10"]) < 1e-12
        e_lo, e_hi = boot_ece(y[k], p[k], rng)
        fold_ece = [expected_calibration_error(y[k & (fold == f)], p[k & (fold == f)])
                    for f in range(1, 6)]
        fold_mpd_dr = [float(p[k & (fold == f)].mean() - y[k & (fold == f)].mean())
                       for f in range(1, 6)]
        rows.append({"group": g, "n": int(k.sum()), "n_default": int(y[k].sum()),
                     "share_train": float(k.mean()), "auroc": a, "auroc_se": se,
                     "auroc_ci_low": lo, "auroc_ci_high": hi,
                     "ece10": ece, "ece10_boot_ci_low": e_lo, "ece10_boot_ci_high": e_hi,
                     "ece10_fold_mean": float(np.mean(fold_ece)),
                     "ece10_fold_min": float(np.min(fold_ece)),
                     "ece10_fold_max": float(np.max(fold_ece)),
                     "pd_minus_dr_fold_min": float(np.min(fold_mpd_dr)),
                     "pd_minus_dr_fold_max": float(np.max(fold_mpd_dr)),
                     **{k2: v for k2, v in cm.items() if k2 != "ece_uniform10"}})
    return pd.DataFrame(rows)


def approve_stats(y, p, thr, fold=None):
    """approve if p < threshold; thr is a float or {fold: threshold}."""
    if isinstance(thr, dict):
        t = np.array([thr[int(f)] for f in fold])
    else:
        t = np.full(len(p), thr)
    appr = p < t
    out = {"n": int(len(p)), "approval_rate": float(appr.mean())}
    if y is not None:
        out["bad_rate_approved"] = float(y[appr].mean()) if appr.any() else np.nan
        out["bad_rate_rejected"] = float(y[~appr].mean()) if (~appr).any() else np.nan
        out["defaulters_rejected_share"] = float((~appr)[y == 1].mean())
    return out


def reweight_block(m, flags_cols, test_flags, test_contract):
    """Importance weights to the test contract mix and to contract x coverage cells."""
    y = m["TARGET"].to_numpy(int)
    tr_share = m["NAME_CONTRACT_TYPE"].value_counts(normalize=True)
    te_share = test_contract.value_counts(normalize=True)
    w_contract = m["NAME_CONTRACT_TYPE"].map(te_share / tr_share).to_numpy(float)
    # joint contract x 6 coverage flags (h5.coverage_weights on 7 boolean columns)
    tr7 = m[flags_cols].copy()
    tr7["is_cash"] = (m["NAME_CONTRACT_TYPE"] == "Cash loans").to_numpy()
    te7 = test_flags[flags_cols].copy()
    te7["is_cash"] = (test_contract.reindex(te7.index) == "Cash loans").to_numpy()
    cols7 = flags_cols + ["is_cash"]
    w_joint7, unc7, _ = h5.coverage_weights(tr7, te7, cols7)
    w_cov6, unc6, _ = h5.coverage_weights(m[flags_cols], test_flags[flags_cols], flags_cols)
    weights = {"unweighted": np.ones(len(m)), "contract_mix": w_contract,
               "coverage_6tables": w_cov6, "coverage_6tables_x_contract": w_joint7}
    rows, fold_rows = [], []
    fold = m["fold"].to_numpy(int)
    for col in (BAG, S42):
        p = m[col].to_numpy(float)
        base = roc_auc_score(y, p)
        for name, w in weights.items():
            cm = calib_metrics(y, p, w, slope=False)
            rows.append({"score": col, "weighting": name, "auroc": float(roc_auc_score(y, p, sample_weight=w)),
                         "auroc_minus_unweighted": float(roc_auc_score(y, p, sample_weight=w) - base),
                         "ece10": cm["ece_uniform10"], "mean_pd": cm["mean_pd"],
                         "default_rate": cm["default_rate"], "pd_minus_dr": cm["pd_minus_dr"],
                         "brier": cm["brier"], "ess": cm["ess"]})
            for f in range(1, 6):
                k = fold == f
                fold_rows.append({"score": col, "weighting": name, "fold": f,
                                  "auroc_minus_unweighted": float(
                                      roc_auc_score(y[k], p[k], sample_weight=w[k]) - roc_auc_score(y[k], p[k]))})
    return pd.DataFrame(rows), pd.DataFrame(fold_rows), weights, {"uncovered_6": unc6, "uncovered_7": unc7}


def reliability(m, n_bins=10):
    rows = []
    for g in ("Cash loans", "Revolving loans"):
        sub = m[m["NAME_CONTRACT_TYPE"] == g]
        p = sub[BAG].to_numpy(float)
        y = sub["TARGET"].to_numpy(int)
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
        for i in range(len(edges) - 1):
            k = b == i
            n, obs = int(k.sum()), float(y[k].mean())
            # Wilson 95% interval
            z = 1.959964
            den = 1 + z * z / n
            c = (obs + z * z / (2 * n)) / den
            h = z * np.sqrt(obs * (1 - obs) / n + z * z / (4 * n * n)) / den
            rows.append({"group": g, "bin": i + 1, "n": n, "mean_pd": float(p[k].mean()),
                         "observed_rate": obs, "wilson_low": c - h, "wilson_high": c + h})
    return pd.DataFrame(rows)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    oof = pd.read_csv(OOF, usecols=["SK_ID_CURR", "TARGET", "fold", S42, BAG])
    check_folds(oof)
    ct_tr = pd.read_csv(RAW / "application_train.csv", usecols=["SK_ID_CURR", "NAME_CONTRACT_TYPE"])
    ct_te = pd.read_csv(RAW / "application_test.csv", usecols=["SK_ID_CURR", "NAME_CONTRACT_TYPE"])
    m = oof.merge(ct_tr, on="SK_ID_CURR", how="left", validate="1:1")
    assert m["NAME_CONTRACT_TYPE"].notna().all() and len(m) == 307511

    flags = h5.coverage_flags()
    fcols = [c for c in flags.columns if c.startswith("has_")]
    m = m.merge(flags[fcols], left_on="SK_ID_CURR", right_index=True, how="left")
    assert not m[fcols].isna().any().any()
    m[fcols] = m[fcols].astype(bool)
    test_flags = flags[flags["split"] == "test"].copy()
    test_flags[fcols] = test_flags[fcols].astype(bool)
    test_contract = ct_te.set_index("SK_ID_CURR")["NAME_CONTRACT_TYPE"]

    # 1. per-group metrics
    gm = group_metrics(m, rng)
    gm.to_csv(OUT / "group_metrics.csv", index=False)

    # 2. 80%-approval operating point (train OOF)
    y = m["TARGET"].to_numpy(int)
    p = m[BAG].to_numpy(float)
    fold = m["fold"].to_numpy(int)
    thr_cf = crossfit_approval_thresholds(p, fold)          # same definition as the report table
    thr_global = float(np.quantile(p, 0.80))
    appr_rows = []
    for rule, thr in (("crossfit_per_fold", thr_cf), ("global_oof_q80", thr_global)):
        for g in GROUPS:
            k = mask_of(m, g)
            appr_rows.append({"split": "train_oof", "rule": rule, "group": g,
                              **approve_stats(y[k], p[k], thr, fold[k])})
    # per-fold approval for cash loans under the cross-fitted rule
    fold_appr = []
    for f in range(1, 6):
        for g in GROUPS:
            k = mask_of(m, g) & (fold == f)
            fold_appr.append({"fold": f, "group": g, "threshold": thr_cf[f],
                              "approval_rate": float((p[k] < thr_cf[f]).mean())})
    pd.DataFrame(fold_appr).to_csv(OUT / "approval_by_fold.csv", index=False)

    # 4. test set (no labels)
    te = pd.read_csv(TEST, usecols=["SK_ID_CURR", BAG]).merge(ct_te, on="SK_ID_CURR", how="left",
                                                              validate="1:1")
    assert te["NAME_CONTRACT_TYPE"].notna().all() and len(te) == 48744
    pt = te[BAG].to_numpy(float)
    thr_mean_cf = float(np.mean(list(thr_cf.values())))
    test_rows = []
    for rule, thr in (("global_oof_q80", thr_global), ("mean_of_crossfit_fold_thresholds", thr_mean_cf),
                      ("min_crossfit_fold_threshold", float(min(thr_cf.values()))),
                      ("max_crossfit_fold_threshold", float(max(thr_cf.values())))):
        for g in GROUPS:
            k = mask_of(te, g)
            appr_rows.append({"split": "test", "rule": rule, "group": g, "threshold": thr,
                              **approve_stats(None, pt[k], thr)})
    appr = pd.DataFrame(appr_rows)
    appr.loc[appr["rule"] == "global_oof_q80", "threshold"] = thr_global
    appr.to_csv(OUT / "approval.csv", index=False)

    for g in GROUPS:
        ktr, kte = mask_of(m, g), mask_of(te, g)
        test_rows.append({"group": g, "n_train": int(ktr.sum()), "n_test": int(kte.sum()),
                          "share_train": float(ktr.mean()), "share_test": float(kte.mean()),
                          "train_default_rate": float(y[ktr].mean()),
                          "train_oof_mean_pd": float(p[ktr].mean()),
                          "test_mean_pd": float(pt[kte].mean()),
                          "test_minus_train_mean_pd": float(pt[kte].mean() - p[ktr].mean()),
                          "train_oof_median_pd": float(np.median(p[ktr])),
                          "test_median_pd": float(np.median(pt[kte])),
                          "test_share_pd_ge_0_5": float((pt[kte] >= 0.5).mean()),
                          "train_share_pd_ge_0_5": float((p[ktr] >= 0.5).mean())})
    pd.DataFrame(test_rows).to_csv(OUT / "train_vs_test_pd.csv", index=False)

    # 3. reweighting to the test contract mix (+ coverage x contract)
    rw, rw_fold, weights, unc = reweight_block(m, fcols, test_flags, test_contract)
    # weighted approval under the cross-fitted rule: expected test approval if only that mix shifted
    t_row = np.array([thr_cf[int(f)] for f in fold])
    rw["approval_rate_crossfit"] = np.nan
    for name, w in weights.items():
        val = float(np.average(p < t_row, weights=w))
        rw.loc[(rw["weighting"] == name) & (rw["score"] == BAG), "approval_rate_crossfit"] = val
    rw.to_csv(OUT / "reweighting.csv", index=False)
    rw_fold.to_csv(OUT / "reweighting_by_fold.csv", index=False)

    rel = reliability(m)
    rel.to_csv(OUT / "reliability_quantile10.csv", index=False)

    # follow-up numbers: alternative cut-offs (label-free on test)
    k_cash_tr = mask_of(m, "Cash loans")
    k_cash_te = mask_of(te, "Cash loans")
    thr_cash_cf = {f: float(np.quantile(p[k_cash_tr & (fold != f)], 0.80)) for f in range(1, 6)}
    t_cash = np.array([thr_cash_cf[int(f)] for f in fold[k_cash_tr]])
    alt = {"test_q80_all": float(np.quantile(pt, 0.80)),
           "test_q80_cash": float(np.quantile(pt[k_cash_te], 0.80)),
           "train_cash_only_crossfit_q80": thr_cash_cf,
           "train_cash_approval_at_cash_only_crossfit": float((p[k_cash_tr] < t_cash).mean()),
           "train_cash_bad_rate_approved_at_cash_only_crossfit": float(y[k_cash_tr][p[k_cash_tr] < t_cash].mean()),
           "test_cash_approval_at_mean_cash_only_threshold": float(
               (pt[k_cash_te] < np.mean(list(thr_cash_cf.values()))).mean())}
    (OUT / "alt_thresholds.json").write_text(json.dumps(alt, indent=2), encoding="utf-8")
    print(json.dumps(alt, indent=1))

    # 6. is the higher test approval an artefact of averaging the 5 fold models on test?
    #    Score test rows with each fold model alone; rows of the npz are in the same order as
    #    kaggle_test_predictions.csv (checked: the fold mean reproduces the csv column).
    npz = np.load(U1 / "kaggle_test_predictions_by_fold.npz")
    by_fold = np.asarray(npz[BAG], dtype=float)            # shape (5, n_test), fold 1..5 in order
    assert by_fold.shape == (5, len(te))
    max_abs_diff_mean = float(np.max(np.abs(by_fold.mean(axis=0) - pt)))
    assert max_abs_diff_mean < 1e-6, max_abs_diff_mean
    fm_rows = []
    for i, f in enumerate(range(1, 6)):
        pf = by_fold[i]
        own_q80 = float(np.quantile(p[fold == f], 0.80))   # 80% quantile of this model's own OOF fold
        for rule, thr in (("crossfit_fold_threshold", thr_cf[f]), ("own_oof_fold_q80", own_q80),
                          ("global_oof_q80", thr_global)):
            for g in GROUPS:
                k = mask_of(te, g)
                fm_rows.append({"fold_model": f, "rule": rule, "threshold": float(thr), "group": g,
                                "n_test": int(k.sum()), "approval_rate": float((pf[k] < thr).mean()),
                                "test_mean_pd": float(pf[k].mean())})
    fm = pd.DataFrame(fm_rows)
    fm.to_csv(OUT / "fold_model_test_approval.csv", index=False)
    print(fm[fm["group"] == "Cash loans"])

    summary = {
        "question": "Q5: Cash-loan subgroup ECE and approval rate at the 80% cut-off",
        "inputs": {"oof": str(OOF.relative_to(ROOT).as_posix()), "test": str(TEST.relative_to(ROOT).as_posix()),
                   "contract_type": ["data/raw/application_train.csv:NAME_CONTRACT_TYPE",
                                     "data/raw/application_test.csv:NAME_CONTRACT_TYPE"],
                   "coverage_flags": "results/smoke/_pilot_cache/h5_coverage_flags.parquet (scripts/findings/h5_shift_coverage.py)"},
        "score": BAG,
        "method": ("No training. ECE = src.metrics.expected_calibration_error (10 equal-width bins, "
                   "weighted by bin share). AUROC CI = DeLong. ECE CI = nonparametric bootstrap "
                   f"({N_BOOT} reps, rows resampled within group). 80% cut-off = "
                   "scripts/make_metrics_table.crossfit_approval_thresholds (fold k: 0.80 quantile of "
                   "other four folds' OOF scores; approve if p < t); also global OOF 0.80 quantile. "
                   "Test: no labels; approval rate and mean PD only, at the global cut-off and the "
                   "mean/min/max of the five cross-fitted cut-offs. Reweighting: importance weights "
                   "P_test(cell)/P_train(cell) for contract type, 6 coverage flags (as H5/D3), and "
                   "contract x 6 coverage flags. Fold-model check: each of the 5 fold models "
                   "(kaggle_test_predictions_by_fold.npz:u1_bag3) scored alone on test, approval at its "
                   "cross-fitted cut-off, at the 80% quantile of its own OOF fold, and at the global cut-off "
                   "(fold_model_test_approval.csv)."),
        "fold_model_npz": str((U1 / "kaggle_test_predictions_by_fold.npz").relative_to(ROOT).as_posix()),
        "fold_model_mean_vs_csv_max_abs_diff": max_abs_diff_mean,
        "n_train": int(len(m)), "n_test": int(len(te)),
        "folds_sha256": sha256(FOLDS),
        "thresholds": {"crossfit_per_fold": thr_cf, "global_oof_q80": thr_global,
                       "mean_crossfit": thr_mean_cf},
        "uncovered_test_mass": unc,
        "group_metrics": gm.set_index("group")[["n", "share_train", "default_rate", "mean_pd", "auroc",
                                                "auroc_ci_low", "auroc_ci_high", "ece10",
                                                "ece10_boot_ci_low", "ece10_boot_ci_high",
                                                "brier"]].to_dict(orient="index"),
        "n_boot": N_BOOT, "rng_seed": SEED,
        "caveats": ["test ECE cannot be computed: Kaggle test labels are not available",
                    "reweighted metrics are importance-weighted estimates assuming P(y|x) fixed within cells",
                    "NAME_CONTRACT_TYPE is a model feature; the model already conditions on it"],
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(gm.T)
    print(appr)
    print(pd.DataFrame(test_rows).T)
    print(rw)
    print(rw_fold.groupby(["score", "weighting"])["auroc_minus_unweighted"].agg(["min", "max"]))
    print(pd.DataFrame(fold_appr))
    print(rel)
    print(json.dumps(summary["thresholds"], indent=1), summary["seconds"])


if __name__ == "__main__":
    main()
