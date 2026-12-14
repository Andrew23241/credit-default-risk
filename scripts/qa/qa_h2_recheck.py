"""Q&A (questions 4 and 8): paired per-fold re-reading of the H2 full-data imbalance table.

Input: results/findings/h2_full_pooled/h2_per_fold_long.csv (5 folds, full data, default
300-tree LightGBM learner; per-row predictions were not saved, so only per-fold metrics).
In H2 the 'Platt' columns come from a DIFFERENT model than the raw columns: each arm is refit
on a stratified 80% of the outer-train rows and the Platt map is fitted on the other 20%
(scripts/findings/h2_imbalance_calibration.py), so auroc_platt == auroc_inner80_raw.

Computes, per fold, paired differences (class_weight - none) of:
  raw AUROC, 80%-refit AUROC (= post-Platt AUROC), raw ECE, post-Platt ECE, post-Platt Brier,
and a paired t statistic over the 5 folds (descriptive; folds share training rows).
Output: results/findings/qa_h2_recheck/20261214T000000Z/{paired_folds.csv, summary.json}
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "findings" / "h2_full_pooled" / "h2_per_fold_long.csv"
OUT = ROOT / "results" / "findings" / "qa_h2_recheck" / "20261214T000000Z"
METRICS = ["auroc", "auroc_platt", "ece10", "ece10_platt", "brier_platt", "pr_auc"]


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC)
    assert (df["auroc_platt"] - df["auroc_inner80_raw"]).abs().max() < 1e-12
    rows, summ = [], {}
    for arm in ["class_weight", "ros", "rus", "smote"]:
        a = df[df["arm"] == arm].set_index("fold").sort_index()
        b = df[df["arm"] == "none"].set_index("fold").sort_index()
        for m in METRICS:
            d = (a[m] - b[m])
            t = stats.ttest_rel(a[m], b[m])
            for f, v in d.items():
                rows.append({"arm": arm, "metric": m, "fold": int(f), "diff_vs_none": float(v)})
            summ[f"{arm}:{m}"] = {"arm_mean": float(a[m].mean()), "none_mean": float(b[m].mean()),
                                  "diff_mean": float(d.mean()), "diff_sd": float(d.std(ddof=1)),
                                  "n_folds_arm_better": int((d < 0).sum() if m.startswith(("ece", "brier"))
                                                            else (d > 0).sum()),
                                  "paired_t": float(t.statistic), "paired_t_p": float(t.pvalue)}
    # Within-arm: does Platt lower AUROC because of the 80% refit (not because of Platt)?
    within = {}
    for arm in ["none", "class_weight"]:
        a = df[df["arm"] == arm]
        within[arm] = {"auroc_full_refit_mean": float(a["auroc"].mean()),
                       "auroc_80pct_refit_mean": float(a["auroc_inner80_raw"].mean()),
                       "auroc_platt_mean": float(a["auroc_platt"].mean()),
                       "ece10_raw_mean": float(a["ece10"].mean()),
                       "ece10_platt_mean": float(a["ece10_platt"].mean()),
                       "ece10_platt_sd": float(a["ece10_platt"].std(ddof=1)),
                       "brier_raw_mean": float(a["brier"].mean()),
                       "brier_platt_mean": float(a["brier_platt"].mean())}
    # Cross comparison asked by the TAs: class_weight AFTER Platt vs none WITHOUT Platt.
    cw = df[df["arm"] == "class_weight"].set_index("fold").sort_index()
    nn = df[df["arm"] == "none"].set_index("fold").sort_index()
    for m_cw, m_none in (("ece10_platt", "ece10"), ("brier_platt", "brier"), ("auroc_platt", "auroc")):
        d = cw[m_cw] - nn[m_none]
        t = stats.ttest_rel(cw[m_cw], nn[m_none])
        for f, v in d.items():
            rows.append({"arm": "class_weight_platt_vs_none_raw", "metric": m_cw, "fold": int(f),
                         "diff_vs_none": float(v)})
        summ[f"class_weight_{m_cw}_vs_none_{m_none}"] = {
            "cw_mean": float(cw[m_cw].mean()), "none_mean": float(nn[m_none].mean()),
            "diff_mean": float(d.mean()), "diff_sd": float(d.std(ddof=1)),
            "per_fold": [float(x) for x in d], "paired_t": float(t.statistic),
            "paired_t_p": float(t.pvalue)}
        print(f"class_weight {m_cw} vs none {m_none}", json.dumps(summ[f"class_weight_{m_cw}_vs_none_{m_none}"]))
    pd.DataFrame(rows).to_csv(OUT / "paired_folds.csv", index=False)
    summary = {"inputs": [str(SRC.relative_to(ROOT))],
               "method": ("paired per-fold differences arm - none on the H2 full-data per-fold "
                          "metrics; paired t over 5 folds (descriptive, folds overlap in training rows). "
                          "auroc_platt equals auroc_inner80_raw (Platt is monotone; the post-Platt "
                          "model is an 80% refit)."),
               "n": 307511, "n_folds": 5, "learner": "default LightGBM (300 trees, lr 0.05, 31 leaves)",
               "folds_sha256": json.loads((ROOT / "results" / "findings" / "h2_full_pooled" /
                                           "summary.json").read_text())["folds_sha256"],
               "paired": summ, "within_arm": within, "seconds": time.perf_counter() - t0}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k in ["class_weight:auroc", "class_weight:auroc_platt", "class_weight:ece10_platt",
              "class_weight:brier_platt"]:
        print(k, json.dumps(summ[k]))
    print(json.dumps(within, indent=2))


if __name__ == "__main__":
    main()
