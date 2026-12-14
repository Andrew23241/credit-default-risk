"""Q&A (Q1/Q3/Q9): how does the model do for applicants with little or no credit history?

Analysis only - no model is trained. Inputs are saved out-of-fold (OOF) predictions on the
fixed 5 folds plus SK_ID_CURR presence/counts in the six relational tables (ID columns only;
data/raw is read-only).

History groups (train and test applicants, label-free definitions):
  all               every applicant
  no_bureau         no row in bureau.csv (no Credit Bureau record)
  no_previous       no row in previous_application.csv (no earlier Home Credit application)
  no_bureau_no_prev no bureau row AND no previous application
  no_history        no row in ANY of bureau, bureau_balance (via bureau), previous_application,
                    POS_CASH_balance, installments_payments, credit_card_balance
  thin_1_2          1 <= (#bureau rows + #previous_application rows) <= 2
  full_history      >=1 bureau row AND >=1 previous application AND total rows >= 3
  bin_*             mutually exclusive bins of total = #bureau + #previous rows

For each group: n and share (train, test), default rate, EXT_SOURCE missingness, U1 bag
pooled-OOF AUROC with DeLong 95% CI, PR-AUC, ECE (10 equal-width bins, src.metrics), mean
predicted PD, and the report's 80%-approval operating point (per-fold cut-off = 80% quantile
of the other four folds' OOF scores over ALL applicants, scripts/make_metrics_table.py).

Q3: paired DeLong E1 vs E0 (and E3 vs E0) of the full-data ablation OOF within each group;
U1 bag vs default LightGBM (R6 'lightgbm') within each group; univariate AUROC of EXT_SOURCE_*
and age (sign fixed a priori: higher EXT score / older = lower risk).

Usage:
  .venv/Scripts/python.exe -m scripts.qa.thin_file
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.metrics import _delong_components, delong_test, expected_calibration_error  # noqa: E402
from make_metrics_table import crossfit_approval_thresholds  # noqa: E402

RAW = ROOT / "data" / "raw"
U1 = ROOT / "results/runs/20261205T174713Z_predict_kaggle_u1"
R6 = ROOT / "results/runs/20261205T065127Z_predict_kaggle"
ABL = ROOT / "results/runs/20261205T065127Z_ablation_e0_e9/oof"
FOLDS = ROOT / "data/processed/folds.csv"
OUT = ROOT / "results/findings/qa_thin_file/20261214T000000Z"

EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
GROUP_ORDER = ["all", "full_history", "thin_1_2", "no_previous", "no_bureau",
               "no_bureau_no_prev", "no_history"]
BIN_EDGES = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 10**9)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def history_table():
    cols = ["SK_ID_CURR", *EXT, "DAYS_BIRTH"]
    tr = pd.read_csv(RAW / "application_train.csv", usecols=cols + ["TARGET"])
    te = pd.read_csv(RAW / "application_test.csv", usecols=cols)
    app = pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)
    app = app.set_index("SK_ID_CURR")
    bur = pd.read_csv(RAW / "bureau.csv", usecols=["SK_ID_CURR", "SK_ID_BUREAU"])
    app["n_bureau"] = bur["SK_ID_CURR"].value_counts().reindex(app.index).fillna(0).astype(int)
    prev = pd.read_csv(RAW / "previous_application.csv", usecols=["SK_ID_CURR"])
    app["n_previous"] = prev["SK_ID_CURR"].value_counts().reindex(app.index).fillna(0).astype(int)
    for name, fname in (("pos_cash", "POS_CASH_balance.csv"),
                        ("installments", "installments_payments.csv"),
                        ("credit_card", "credit_card_balance.csv")):
        ids = pd.read_csv(RAW / fname, usecols=["SK_ID_CURR"])["SK_ID_CURR"].unique()
        app[f"has_{name}"] = app.index.isin(ids)
    bb = pd.read_csv(RAW / "bureau_balance.csv", usecols=["SK_ID_BUREAU"])["SK_ID_BUREAU"].unique()
    app["has_bureau_balance"] = app.index.isin(
        bur.loc[bur["SK_ID_BUREAU"].isin(bb), "SK_ID_CURR"].unique())
    app["n_total"] = app["n_bureau"] + app["n_previous"]
    any_hist = ((app["n_bureau"] > 0) | (app["n_previous"] > 0) | app["has_pos_cash"]
                | app["has_installments"] | app["has_credit_card"] | app["has_bureau_balance"])
    groups = {
        "all": np.ones(len(app), dtype=bool),
        "no_bureau": (app["n_bureau"] == 0).to_numpy(),
        "no_previous": (app["n_previous"] == 0).to_numpy(),
        "no_bureau_no_prev": (app["n_total"] == 0).to_numpy(),
        "no_history": (~any_hist).to_numpy(),
        "thin_1_2": app["n_total"].between(1, 2).to_numpy(),
        "full_history": ((app["n_bureau"] > 0) & (app["n_previous"] > 0)
                         & (app["n_total"] >= 3)).to_numpy(),
    }
    for lo, hi in BIN_EDGES:
        label = f"bin_{lo}" if lo == hi else (f"bin_{lo}_{hi}" if hi < 10**9 else f"bin_{lo}plus")
        groups[label] = app["n_total"].between(lo, hi).to_numpy()
    return app, groups


def auc_ci(y, p):
    aucs, cov = _delong_components(y, np.asarray(p, dtype=np.float64)[None, :])
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    return float(aucs[0]), se, float(aucs[0] - 1.96 * se), float(min(1.0, aucs[0] + 1.96 * se))


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    app, groups = history_table()

    # ---------------- train OOF frame, aligned on SK_ID_CURR ----------------
    u1 = pd.read_csv(U1 / "kaggle_oof_predictions.csv").set_index("SK_ID_CURR")
    folds = pd.read_csv(FOLDS).set_index("SK_ID_CURR")["fold"]
    assert (u1["fold"] == folds.reindex(u1.index)).all(), "U1 folds differ from folds.csv"
    r6 = pd.read_csv(R6 / "kaggle_oof_predictions.csv", usecols=["SK_ID_CURR", "fold", "lightgbm"]
                     ).set_index("SK_ID_CURR")
    assert (r6["fold"] == u1["fold"].reindex(r6.index)).all()
    frame = u1[["TARGET", "fold", "u1_bag3"]].join(r6[["lightgbm"]], how="left")
    for stage in ("e0", "e1", "e2", "e3"):
        e = pd.read_csv(ABL / f"ablation_{stage}.csv").set_index("SK_ID_CURR")
        assert (e["fold"] == frame["fold"].reindex(e.index)).all(), f"{stage} folds differ"
        frame[stage] = e["oof"].reindex(frame.index)
    assert frame.notna().all().all() and len(frame) == 307511
    train_app = app[app["split"] == "train"].reindex(frame.index)
    assert (train_app["TARGET"].to_numpy() == frame["TARGET"].to_numpy()).all()

    y = frame["TARGET"].to_numpy(int)
    fold = frame["fold"].to_numpy(int)
    p = frame["u1_bag3"].to_numpy(float)
    thr = crossfit_approval_thresholds(p, fold, 0.80)       # same definition as the report
    t_row = np.array([thr[k] for k in fold])
    approved = p < t_row                                     # rejected iff p >= threshold

    test_pred = pd.read_csv(U1 / "kaggle_test_predictions.csv",
                            usecols=["SK_ID_CURR", "u1_bag3"]).set_index("SK_ID_CURR")["u1_bag3"]
    is_train = (app["split"] == "train").to_numpy()
    idx_train = pd.Index(app.index[is_train])
    pos = idx_train.get_indexer(frame.index)                 # map group masks onto frame order
    test_app = app[~is_train]
    test_p = test_pred.reindex(test_app.index).to_numpy(float)
    test_thr_all = float(np.quantile(p, 0.80))               # full-OOF 80% cut-off, test only
    n_train_all, n_test_all = int(is_train.sum()), int((~is_train).sum())

    rows, deltas, univ, perfold = [], [], [], []
    for name, mask_all in groups.items():
        m = mask_all[is_train][pos]
        mt = mask_all[~is_train]
        yg, pg = y[m], p[m]
        ext = train_app.loc[m, EXT]
        ext_t = test_app.loc[mt, EXT]
        row = {"group": name, "n_train": int(m.sum()), "share_train": m.sum() / n_train_all,
               "n_test": int(mt.sum()), "share_test": mt.sum() / n_test_all,
               "n_default": int(yg.sum()), "default_rate": float(yg.mean())}
        for c in EXT:
            row[f"miss_{c}_train"] = float(ext[c].isna().mean())
            row[f"miss_{c}_test"] = float(ext_t[c].isna().mean())
        row["miss_all_EXT_train"] = float(ext.isna().all(axis=1).mean())
        row["miss_all_EXT_test"] = float(ext_t.isna().all(axis=1).mean())
        all_miss = ext.isna().all(axis=1).to_numpy()
        row["n_all_EXT_missing_train"] = int(all_miss.sum())
        row["n_default_all_EXT_missing_train"] = int(yg[all_miss].sum())
        auc, se, lo, hi = auc_ci(yg, pg)
        per = [roc_auc_score(yg[fold[m] == k], pg[fold[m] == k]) for k in range(1, 6)
               if len(np.unique(yg[fold[m] == k])) == 2]
        row.update({"u1_auroc": auc, "u1_auroc_se_delong": se, "u1_auroc_ci_low": lo,
                    "u1_auroc_ci_high": hi, "u1_auroc_fold_mean": float(np.mean(per)),
                    "u1_auroc_fold_sd": float(np.std(per, ddof=1)),
                    "u1_pr_auc": float(average_precision_score(yg, pg)),
                    "u1_pr_auc_over_base_rate": float(average_precision_score(yg, pg) / yg.mean()),
                    "u1_ece": expected_calibration_error(yg, pg),
                    "u1_mean_pd": float(pg.mean()),
                    # calibration-in-the-large: observed vs expected defaults (Poisson-binomial)
                    "u1_expected_defaults": float(pg.sum()),
                    "u1_calib_large_z": float((yg.sum() - pg.sum())
                                              / np.sqrt(np.sum(pg * (1 - pg)))),
                    "u1_approval_rate_at80": float(approved[m].mean()),
                    "u1_default_rate_among_approved": float(yg[approved[m]].mean()),
                    "u1_share_defaulters_rejected": float((~approved[m])[yg == 1].mean()),
                    "test_mean_pd_u1": float(np.mean(test_p[mt])),
                    "test_share_above_oof80_cutoff": float(np.mean(test_p[mt] >= test_thr_all))})
        rows.append(row)
        for k in range(1, 6):
            fm = fold[m] == k
            perfold.append({"group": name, "fold": k, "n": int(fm.sum()),
                            "u1_auroc": float(roc_auc_score(yg[fm], pg[fm]))})
        for a, b, label in (("e1", "e0", "E1_minus_E0_six_tables"),
                            ("e3", "e0", "E3_minus_E0_tables_temporal_missing"),
                            ("u1_bag3", "lightgbm", "U1bag_minus_defaultLGBM_R6"),
                            ("u1_bag3", "e0", "U1bag_minus_E0")):
            d = delong_test(yg, frame[a].to_numpy(float)[m], frame[b].to_numpy(float)[m])
            deltas.append({"group": name, "comparison": label, "n": int(m.sum()), **d})
        # univariate rankers, sign fixed a priori (higher EXT / older -> lower risk)
        feats = {**{c: -train_app.loc[m, c].to_numpy(float) for c in EXT},
                 "EXT_mean_available": -train_app.loc[m, EXT].mean(axis=1).to_numpy(float),
                 "AGE (=-DAYS_BIRTH)": train_app.loc[m, "DAYS_BIRTH"].to_numpy(float)}
        for fname, score in feats.items():
            ok = ~np.isnan(score)
            if ok.sum() < 50 or len(np.unique(yg[ok])) < 2:
                continue
            auc_f, se_f, lo_f, hi_f = auc_ci(yg[ok], score[ok])
            auc_u1_same, _, _, _ = auc_ci(yg[ok], pg[ok])
            if fname == "EXT_mean_available":   # how much beyond the external scores alone?
                d = delong_test(yg[ok], pg[ok], score[ok])
                deltas.append({"group": name, "comparison": "U1bag_minus_EXTmean_only",
                               "n": int(ok.sum()), **d})
            univ.append({"group": name, "feature": fname, "n_nonmissing": int(ok.sum()),
                         "coverage": float(ok.mean()), "auroc": auc_f, "ci_low": lo_f,
                         "ci_high": hi_f, "u1_auroc_same_rows": auc_u1_same})

    gt = pd.DataFrame(rows)
    gt.to_csv(OUT / "groups.csv", index=False)
    pd.DataFrame(deltas).to_csv(OUT / "deltas.csv", index=False)
    pd.DataFrame(univ).to_csv(OUT / "univariate.csv", index=False)
    pd.DataFrame(perfold).to_csv(OUT / "u1_perfold.csv", index=False)

    # overlap of definitions (train): how much of no_bureau_no_prev is no_history, etc.
    ov = {f"{a}&{b}": int((groups[a] & groups[b] & is_train).sum())
          for a in GROUP_ORDER for b in GROUP_ORDER if a < b}
    summary = {
        "inputs": {"u1_oof": str((U1 / "kaggle_oof_predictions.csv").relative_to(ROOT)),
                   "u1_test": str((U1 / "kaggle_test_predictions.csv").relative_to(ROOT)),
                   "r6_oof": str((R6 / "kaggle_oof_predictions.csv").relative_to(ROOT)) + ":lightgbm",
                   "ablation_oof": [str((ABL / f"ablation_{s}.csv").relative_to(ROOT))
                                    for s in ("e0", "e1", "e2", "e3")],
                   "raw": ["application_train.csv", "application_test.csv", "bureau.csv",
                           "bureau_balance.csv", "previous_application.csv",
                           "POS_CASH_balance.csv", "installments_payments.csv",
                           "credit_card_balance.csv"]},
        "method": ("No training. History groups from SK_ID_CURR presence/counts in the six "
                   "relational tables. AUROC CI = DeLong variance (src.metrics._delong_components), "
                   "normal 95%. Paired DeLong (src.metrics.delong_test) on identical rows. ECE = "
                   "src.metrics.expected_calibration_error (10 equal-width bins). 80%-approval "
                   "operating point = scripts/make_metrics_table.crossfit_approval_thresholds over "
                   "all 307,511 OOF rows (per-fold cut-off from other four folds), then evaluated "
                   "inside each group. Test: shares, EXT missingness and U1 bag test PD only "
                   "(no labels). Univariate AUROC signs fixed a priori."),
        "n_train": n_train_all, "n_test": n_test_all,
        "folds_sha256": sha256(FOLDS),
        "approve80_thresholds_by_fold": thr,
        "overall_approval_rate": float(approved.mean()),
        "overall_default_rate_among_approved": float(y[approved].mean()),
        "group_overlaps_train": ov,
        "seconds": round(time.time() - t0, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(gt.T.to_string())
    print(pd.DataFrame(deltas).to_string())
    print(pd.DataFrame(univ).to_string())
    print(json.dumps({k: v for k, v in summary.items() if k != "inputs"}, indent=1))


if __name__ == "__main__":
    main()
