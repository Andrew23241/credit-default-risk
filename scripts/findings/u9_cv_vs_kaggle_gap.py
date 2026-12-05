"""Idea 8 / U9: descriptive CV-vs-Kaggle gap table, related to the H5 coverage shift.

DESCRIPTIVE ONLY. Kaggle public/private scores are read from tables/kaggle_submissions.csv and
are never used to choose models, weights or thresholds.

For each OOF source (pre-audit backup, smoke runs, or the full R6 run) the script computes
  cv_auroc            = roc_auc_score over the OOF rows
  cov_reweighted_auroc = weighted AUROC with H5 joint coverage-pattern importance weights
                         (scripts/findings/h5_shift_coverage.coverage_weights; an estimate that
                         assumes P(x,y | coverage cell) is equal in train and test)
and joins the Kaggle scores for the matching (model, submission_stage) row. Gaps:
  gap_public/private = kaggle - cv_auroc ; gap_private_vs_reweighted = private - cov_reweighted.
Rows without Kaggle scores are kept as a template (NaN) to fill after R6 + late submission.

Usage
  python scripts/findings/u9_cv_vs_kaggle_gap.py                 # default sources (smoke + pre-audit)
  python scripts/findings/u9_cv_vs_kaggle_gap.py --r6-oof <run>/kaggle_oof_predictions.csv --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts" / "findings", ROOT / "scripts" / "pilots"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from h5_shift_coverage import coverage_flags, coverage_weights, _auc  # noqa: E402

KAGGLE = ROOT / "tables" / "kaggle_submissions.csv"
TOP10 = ROOT / "tables" / "kaggle_top10_private_lb.csv"
R6_COLS = {"lightgbm": "LightGBM", "dual": "Dual-Manifold prototype",
           "hybrid": "Hybrid prototype-GBDT", "stacked": "Stacked L2 (logit OOF, cross-fitted)"}

DEFAULT_SOURCES = [
    # (kaggle model name, stage, oof path, prediction column, scope note)
    ("LightGBM", "pre-audit", "results_backup_pre_p0/oof_predictions/lightgbm_all_features.csv",
     "PREDICTION", "full 307,511 OOF (pre-audit backup)"),
    ("Dual-Manifold prototype", "pre-audit",
     "results_backup_pre_p0/oof_predictions/dual-manifold_prototype_oof-calibrated.csv",
     None, "5% smoke OOF (not the uploaded model's full OOF)"),
    ("Hybrid prototype-GBDT", "pre-audit",
     "results_backup_pre_p0/oof_predictions/hybrid_prototype-gbdt_oof_stack.csv",
     None, "5% smoke OOF (not the uploaded model's full OOF)"),
]
SMOKE_R6 = "results/smoke/20261205T005826Z_predict_kaggle/kaggle_oof_predictions.csv"


def _load(path, col):
    df = pd.read_csv(ROOT / path)
    y = next(c for c in ("TARGET", "y", "target") if c in df.columns)
    if col is None:
        cands = [c for c in df.columns if c not in ("SK_ID_CURR", y, "fold")]
        col = "PREDICTION" if "PREDICTION" in cands else cands[-1]
    return pd.DataFrame({"SK_ID_CURR": df["SK_ID_CURR"].astype(np.int64),
                         "y": df[y].astype(int), "oof": df[col].astype(float)}), col


def score(path, col, flags):
    oof, col = _load(path, col)
    cols = [c for c in flags.columns if c.startswith("has_")]
    m = oof.merge(flags[cols], left_on="SK_ID_CURR", right_index=True, how="inner")
    test = flags[flags["split"] == "test"]
    w, unc, _ = coverage_weights(m, test, cols)
    return {"pred_column": col, "n_oof": len(m), "cv_auroc": _auc(m["y"], m["oof"]),
            "cov_reweighted_auroc": _auc(m["y"], m["oof"], w),
            "cov_ess": float(w.sum() ** 2 / (w ** 2).sum()), "test_mass_unseen": unc}


def build(sources, flags):
    kag = pd.read_csv(KAGGLE)
    rows = []
    for model, stage, path, col, note in sources:
        r = {"model": model, "stage": stage, "oof_path": path, "scope": note}
        if (ROOT / path).exists():
            r.update(score(path, col, flags))
        k = kag[(kag["model"] == model) & (kag["submission_stage"] == stage)]
        if len(k):
            k = k.iloc[0]
            r.update({"cv_auroc_recorded": k["cv_auroc_oof"], "public_lb": k["public_lb"],
                      "private_lb": k["private_lb"]})
        rows.append(r)
    t = pd.DataFrame(rows)
    for c in ("cv_auroc", "cov_reweighted_auroc", "public_lb", "private_lb"):
        if c not in t:
            t[c] = np.nan
    t["gap_public_minus_cv"] = t["public_lb"] - t["cv_auroc"]
    t["gap_private_minus_cv"] = t["private_lb"] - t["cv_auroc"]
    t["gap_private_minus_reweighted"] = t["private_lb"] - t["cov_reweighted_auroc"]
    t["cv_minus_reweighted"] = t["cv_auroc"] - t["cov_reweighted_auroc"]
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r6-oof", default=SMOKE_R6, help="predict_kaggle OOF (stage post-fix)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    sources = list(DEFAULT_SOURCES)
    scope = "full R6 OOF" if "smoke" not in a.r6_oof else "smoke OOF (5%), NOT the uploaded model"
    sources += [(name, "post-fix", a.r6_oof, c, scope) for c, name in R6_COLS.items()]
    if a.out:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    else:
        from common import pilot_run_dir
        out = Path(pilot_run_dir("findings_u9_cv_vs_kaggle_gap", sample_frac=0.05, args=vars(a)))
    flags = coverage_flags()
    t = build(sources, flags)
    t.to_csv(out / "cv_vs_kaggle_gap.csv", index=False)
    paired = t.dropna(subset=["cv_auroc", "private_lb"])
    paired = paired[paired["n_oof"] > 300000] if "n_oof" in paired else paired
    summary = {"descriptive_only": "Kaggle scores are never used for selection",
               "n_rows": len(t), "n_full_data_pairs_cv_and_private": len(paired),
               "top10_private_range": [float(pd.read_csv(TOP10)["private_lb_auc"].min()),
                                       float(pd.read_csv(TOP10)["private_lb_auc"].max())],
               "rows": t.drop(columns=["oof_path"]).to_dict(orient="records")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(t.drop(columns=["oof_path", "scope"]).to_string())
    print("out:", out)


if __name__ == "__main__":
    main()
