"""Figure for the thin-file Q&A slide (reads results/findings/qa_thin_file/<run>/*.csv).

Left: U1 bag pooled-OOF AUROC by history group with DeLong 95% CI, annotated with n.
Right: six-table gain (E1 - E0 AUROC, paired DeLong 95% CI) in the same groups.

Usage: .venv/Scripts/python.exe -m scripts.qa.thin_file_figure
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/findings/qa_thin_file/20261214T000000Z"
OUT = ROOT / "docs/qa/figs/qa_thin_file_auroc.png"

ORDER = [("all", "All applicants"),
         ("full_history", "Full history (bureau + previous, >=3 rows)"),
         ("thin_1_2", "Thin file (1-2 bureau+previous rows)"),
         ("no_bureau", "No Credit Bureau record"),
         ("no_previous", "No previous Home Credit application"),
         ("no_history", "No record in any of the six tables")]
NL = chr(10)
BLUE, ORANGE, INK, MUTED ="#257de0", "#f47230", "#191919", "#666666"


def main():
    g = pd.read_csv(RUN / "groups.csv").set_index("group")
    d = pd.read_csv(RUN / "deltas.csv")
    d = d[d["comparison"] == "E1_minus_E0_six_tables"].set_index("group")
    keys = [k for k, _ in ORDER][::-1]
    labels = [lab for _, lab in ORDER][::-1]
    ypos = range(len(keys))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True,
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    for y, k in zip(ypos, keys):
        r = g.loc[k]
        ax1.plot([r.u1_auroc_ci_low, r.u1_auroc_ci_high], [y, y], color=BLUE, lw=2,
                 solid_capstyle="round")
        ax1.plot(r.u1_auroc, y, "o", color=BLUE, ms=8, mec="white", mew=1)
        ax1.text(r.u1_auroc_ci_high + 0.002, y, f"{r.u1_auroc:.3f}", va="center", ha="left",
                 fontsize=8.5, color=INK,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
        e = d.loc[k]
        ax2.plot([e.ci_low, e.ci_high], [y, y], color=ORANGE, lw=2, solid_capstyle="round")
        ax2.plot(e.delta, y, "o", color=ORANGE, ms=8, mec="white", mew=1)
        ptxt = "p<1e-10" if e.p < 1e-10 else f"p={e.p:.2g}"
        ax2.text(e.delta, y + 0.22, f"{e.delta:+.4f} ({ptxt})", va="bottom", ha="center",
                 fontsize=8.5, color=INK)
    overall = g.loc["all", "u1_auroc"]
    ax1.axvline(overall, color=MUTED, lw=1, ls="--", alpha=0.45, zorder=0)
    ax1.text(overall, len(keys) - 0.45, f"overall {overall:.3f}", ha="center", va="bottom",
             fontsize=7.5, color=MUTED,
             bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    ax2.axvline(0, color=MUTED, lw=1, zorder=0)
    ticks = [lab + NL + f"n={int(g.loc[k, 'n_train']):,}, {int(g.loc[k, 'n_default']):,} defaults"
             for k, lab in zip(keys, labels)]
    ax1.set_yticks(list(ypos), ticks, fontsize=8.5)
    ax1.set_ylim(-0.5, len(keys) - 0.1)
    ax1.set_xlim(0.76, 0.88)
    ax2.set_xlim(-0.012, 0.033)
    ax2.set_xticks([-0.01, 0.0, 0.01, 0.02, 0.03])
    ax1.set_xlabel("AUROC of final model U1 (DeLong 95% CI)")
    ax2.set_xlabel("AUROC(E1) - AUROC(E0) (paired DeLong 95% CI)")
    ax1.set_title("Ranking quality by credit-history group", fontsize=10, color=INK)
    ax2.set_title("Gain from the six relational tables", fontsize=10, color=INK)
    for ax in (ax1, ax2):
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Thin files are ranked about as well as average, no-bureau applicants slightly worse, "
                 "no-history not worse (wide CI);" + NL + "the six-table gain needs at least one record",
                 fontsize=10.5, color=INK)
    fig.text(0.01, 0.01, "Train applicants, pooled out-of-fold, fixed 5 folds. E0 = application + "
             "external, E1 = + six-table aggregates (default LightGBM ablation learner). "
             "Source: results/findings/qa_thin_file/20261214T000000Z.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(OUT)


if __name__ == "__main__":
    main()
