"""Full multi-criterion metric table for the final models (analysis only, no training).

Plan section 1 asks for AUROC, Gini, PR-AUC, Brier, KS, plus F1 / Sensitivity / Specificity
at a threshold chosen on training data. This script computes all of them, plus ECE,
precision, balanced accuracy and MCC, from saved out-of-fold (OOF) predictions.

Threshold-free metrics come from the pooled OOF (307,511 rows), with fold mean +- sd of AUROC.
Threshold metrics use two operating points. Neither looks at the labels of the rows it scores:

* ``f1``: for run_experiments (R1) models, the per-fold threshold R1 itself chose on an inner
  holdout of the outer-train fold (``fold_metrics.csv``, threshold_source=inner_*). For the
  other runs, the threshold for fold k maximises F1 on the pooled OOF rows of the other four
  folds (cross-fitted).
* ``approve80``: for fold k, the score quantile that approves 80% of the other four folds'
  OOF rows, applied to fold k (cross-fitted).

Outputs: tables/main_metrics_full.csv and report/latex/tables/main_metrics.tex.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import calculate_metrics, choose_threshold, threshold_metrics  # noqa: E402

R1 = ROOT / "results/runs/20261205T113854Z_run_experiments_baselines"
R6 = ROOT / "results/runs/20261205T065127Z_predict_kaggle"
U1 = ROOT / "results/runs/20261205T174713Z_predict_kaggle_u1"

# (label, file, column, R1 fold_metrics model name or None)
MODELS = [
    ("U1 3-seed bag (single-model reference)", U1 / "kaggle_oof_predictions.csv", "u1_bag3", None),
    ("U1 tuned LightGBM, seed 42", R1 / "oof/lightgbm_tuned_u1_all_features.csv", "PREDICTION",
     "LightGBM tuned (U1) (All Features)"),
    ("Stacked L2 (R6)", R6 / "kaggle_oof_predictions.csv", "stacked", None),
    ("XGBoost", R1 / "oof/xgboost_all_features.csv", "PREDICTION", "XGBoost (All Features)"),
    ("LightGBM (default)", R1 / "oof/lightgbm_all_features.csv", "PREDICTION",
     "LightGBM (All Features)"),
    ("CatBoost", R1 / "oof/catboost_all_features.csv", "PREDICTION", "CatBoost (All Features)"),
    ("Logistic regression", R1 / "oof/logistic_regression_all_features.csv", "PREDICTION",
     "Logistic Regression (All Features)"),
    ("Hybrid prototype-GBDT (R6)", R6 / "kaggle_oof_predictions.csv", "hybrid", None),
    ("Dual-manifold prototype (R6)", R6 / "kaggle_oof_predictions.csv", "dual", None),
]


def r1_inner_thresholds(model_name, fold_metrics_path=R1 / "fold_metrics.csv"):
    table = pd.read_csv(fold_metrics_path)
    rows = table[(table["model"] == model_name) & (table["threshold_rule"] == "f1")
                 & table["threshold_source"].astype(str).str.startswith("inner")]
    if len(rows) != 5:
        return None
    return {int(f): float(t) for f, t in zip(rows["fold"], rows["threshold"])}


def crossfit_f1_thresholds(y, p, fold):
    return {int(k): choose_threshold(y[fold != k], p[fold != k], rule="f1")
            for k in np.unique(fold)}


def crossfit_approval_thresholds(p, fold, approve=0.80):
    """Score cut-off so that `approve` of the other folds' rows fall below it (approved)."""
    return {int(k): float(np.quantile(p[fold != k], approve)) for k in np.unique(fold)}


def apply_thresholds(y, p, fold, thresholds):
    """Pooled confusion counts with each fold scored at its own threshold."""
    counts = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    for k, t in thresholds.items():
        m = threshold_metrics(y[fold == k], p[fold == k], t)
        for key in counts:
            counts[key] += m[key]
    tp, fp, tn, fn = (counts[k] for k in ("TP", "FP", "TN", "FN"))
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "F1": 2 * tp / (2 * tp + fp + fn),
        "Sensitivity": sens, "Specificity": spec, "Precision": prec,
        "BalancedAcc": (sens + spec) / 2,
        "MCC": (tp * tn - fp * fn) / denom if denom else float("nan"),
        "FlagRate": (tp + fp) / (tp + fp + tn + fn),
        **counts,
    }


def model_row(label, path, column, r1_name):
    frame = pd.read_csv(path)
    y = frame["TARGET"].to_numpy(dtype=int)
    p = frame[column].to_numpy(dtype=float)
    fold = frame["fold"].to_numpy(dtype=int)
    folds_auc = [calculate_metrics(y[fold == k], p[fold == k])["AUROC"] for k in np.unique(fold)]
    row = {"model": label, "source": f"{path.relative_to(ROOT).as_posix()}:{column}",
           "n": int(len(y)), **{k: v for k, v in calculate_metrics(y, p).items() if k != "KS_grid"},
           "AUROC_fold_mean": float(np.mean(folds_auc)),
           "AUROC_fold_sd": float(np.std(folds_auc, ddof=1))}
    f1_thresholds = r1_inner_thresholds(r1_name) if r1_name else None
    row["f1_threshold_source"] = "inner_holdout_R1" if f1_thresholds else "crossfit_other_folds"
    f1_thresholds = f1_thresholds or crossfit_f1_thresholds(y, p, fold)
    for prefix, thresholds in (("f1", f1_thresholds),
                               ("approve80", crossfit_approval_thresholds(p, fold))):
        for key, value in apply_thresholds(y, p, fold, thresholds).items():
            row[f"{prefix}_{key}"] = value
    return row


def latex_table(table: pd.DataFrame) -> str:
    cols = [("AUROC", "AUROC"), ("Gini", "Gini"), ("PR-AUC", "PR-AUC"), ("KS", "KS"),
            ("Brier", "Brier"), ("ECE", "ECE"), ("f1_F1", "F1"),
            ("f1_Sensitivity", "Sens."), ("f1_Specificity", "Spec."),
            ("f1_MCC", "MCC"), ("approve80_Sensitivity", "Sens.@80\\%")]
    best_high = {"AUROC", "Gini", "PR-AUC", "KS", "f1_F1", "f1_Sensitivity", "f1_Specificity",
                 "f1_MCC", "approve80_Sensitivity"}
    lines = [
        "% Generated by scripts/make_metrics_table.py from tables/main_metrics_full.csv; do not edit.",
        "\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{All evaluation criteria for the final models (pooled out-of-fold, 307{,}511 "
        "applicants, fixed 5 folds). F1, sensitivity, specificity and MCC use a per-fold F1 "
        "threshold chosen without the scored fold's labels (R1 inner holdout, otherwise the "
        "other four folds); Sens.@80\\% is the share of defaulters rejected when 80\\% of "
        "applicants are approved (cut-off from the other four folds). Bold: best per column "
        "(lowest for Brier and ECE).}",
        "\\label{tab:res-all-metrics}",
        "\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
        "Model & " + " & ".join(name for _, name in cols) + " \\\\", "\\midrule",
    ]
    best = {c: (table[c].max() if c in best_high else table[c].min()) for c, _ in cols}
    for _, r in table.iterrows():
        cells = []
        for c, _ in cols:
            text = f"{r[c]:.4f}" if c in {"AUROC", "Gini", "Brier", "ECE"} else f"{r[c]:.3f}"
            cells.append(f"\\textbf{{{text}}}" if np.isclose(r[c], best[c]) else text)
        lines.append(r["model"].replace("%", "\\%") + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-csv", default=str(ROOT / "tables/main_metrics_full.csv"))
    parser.add_argument("--out-tex", default=str(ROOT / "report/latex/tables/main_metrics.tex"))
    args = parser.parse_args(argv)
    table = pd.DataFrame([model_row(*m) for m in MODELS])
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    Path(args.out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_tex).write_text(latex_table(table), encoding="utf-8")
    show = ["model", "AUROC", "Gini", "PR-AUC", "KS", "Brier", "ECE", "f1_F1",
            "f1_Sensitivity", "f1_Specificity", "f1_MCC", "approve80_Sensitivity",
            "f1_threshold_source"]
    print(table[show].round(4).to_string(index=False))
    print(f"wrote {args.out_csv} and {args.out_tex}")


if __name__ == "__main__":
    main()
