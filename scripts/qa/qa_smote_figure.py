"""Figure for Q6: fold-mean AUROC vs real training rows, no resampling vs SMOTE 1:1.

Reads results/findings/qa_smote_control/20261214T000000Z/pooled_arms.csv (written by
qa_smote_control.py --pool-only); writes docs/qa/figs/qa_smote_auroc_vs_size.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "findings" / "qa_smote_control" / "20261214T000000Z" / "pooled_arms.csv"
OUT = ROOT / "docs" / "qa" / "figs" / "qa_smote_auroc_vs_size.png"
REAL_ROWS = {"none_full": 246008, "none_cap120k": 120000, "none_cap40k": 40000,
             "smote_cap120k": 120000, "smote_cap40k": 40000}


def main():
    a = pd.read_csv(SRC).set_index("arm")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    series = [("No resampling (median-imputed caps; full fold NaN-native)",
               ["none_cap40k", "none_cap120k", "none_full"], "#0072B2", "o", "-"),
              ("SMOTE 1:1 on the same real rows", ["smote_cap40k", "smote_cap120k"],
               "#D55E00", "s", "--")]
    for label, arms, colour, marker, ls in series:
        x = [REAL_ROWS[k] for k in arms]
        y = [a.loc[k, "auroc_mean"] for k in arms]
        e = [a.loc[k, "auroc_sd"] for k in arms]
        ax.errorbar(x, y, yerr=e, color=colour, marker=marker, ms=8, lw=2, ls=ls,
                    capsize=4, label=label)
    ax.errorbar([40000], [a.loc["none_cap40k_nan", "auroc_mean"]],
                yerr=[a.loc["none_cap40k_nan", "auroc_sd"]], color="#0072B2", marker="o",
                ms=9, mfc="none", mew=1.5, ls="none", capsize=4,
                label="No resampling, 40k, NaN-native (no imputation)")
    ax.set_xscale("log")
    ax.set_xticks([40000, 120000, 246008])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticklabels(["40k", "120k", "246k (full fold)"])
    ax.set_xlabel("Real (non-synthetic) training rows per fold")
    ax.set_ylabel("AUROC on the validation fold (mean +/- SD, 5 folds)")
    ax.set_title("SMOTE's AUROC loss comes from the 40k training cap,\n"
                 "not from SMOTE: at equal real rows the two curves overlap", fontsize=11)
    ax.grid(axis="y", color="#dddddd", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.text(0.01, 0.01, "Default LightGBM (300 trees, no class weights), seed 42, "
             "fixed 5 folds, 307,511 rows.\nSource: " + SRC.relative_to(ROOT).as_posix(),
             fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(OUT)


if __name__ == "__main__":
    main()
