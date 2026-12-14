"""Figure for Q&A Q5: reliability by contract type (train OOF) and approval rate at the 80% cut-off.

Reads only the CSVs written by scripts/qa/qa_cash_subgroup.py.
Output: docs/qa/figs/qa_cash_subgroup.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/findings/qa_cash_subgroup/20261214T000000Z"
OUT = ROOT / "docs/qa/figs/qa_cash_subgroup.png"
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#bdbdbd", "#191919", "#666666"


def main():
    rel = pd.read_csv(RES / "reliability_quantile10.csv")
    gm = pd.read_csv(RES / "group_metrics.csv").set_index("group")
    appr = pd.read_csv(RES / "approval.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    plt.rcParams.update({"font.size": 10})

    ax1.plot([0, 0.35], [0, 0.35], color=GREY, lw=1.2, ls="--", zorder=1, label="Perfect calibration")
    for g, col, mk in (("Cash loans", BLUE, "o"), ("Revolving loans", ORANGE, "s")):
        d = rel[rel["group"] == g]
        lab = f"{g} (n={int(gm.loc[g, 'n']):,}; ECE {gm.loc[g, 'ece10']:.4f})"
        ax1.errorbar(d["mean_pd"], d["observed_rate"],
                     yerr=[d["observed_rate"] - d["wilson_low"], d["wilson_high"] - d["observed_rate"]],
                     color=col, marker=mk, ms=7, lw=2, capsize=2, mec="white", mew=1.2, zorder=3)
        ax1.plot([], [], color=col, marker=mk, ms=7, lw=2, mec="white", mew=1.2, label=lab)
    ax1.set_xlim(0, 0.34)
    ax1.set_ylim(0, 0.34)
    ax1.set_xlabel("Mean predicted PD in bin (U1 3-seed bag, train OOF)", color=INK)
    ax1.set_ylabel("Observed default rate in bin (95% Wilson CI)", color=INK)
    ax1.set_title("Reliability by contract type (10 quantile bins each)", color=INK, fontsize=11)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=False)
    ax1.grid(color="#eeeeee", lw=0.8)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    def val(split, rule, group):
        r = appr[(appr["split"] == split) & (appr["rule"] == rule) & (appr["group"] == group)]
        return float(r["approval_rate"].iloc[0])

    groups = ["ALL", "Cash loans", "Revolving loans"]
    tr = [val("train_oof", "crossfit_per_fold", g) for g in groups]
    te = [val("test", "global_oof_q80", g) for g in groups]
    ns_te = {"ALL": 48744, "Cash loans": 48305, "Revolving loans": 439}
    ytick = list(range(len(groups)))[::-1]
    ax2.axvline(80, color=INK2, lw=1, ls=":", zorder=1)
    ax2.text(80.2, 2.55, "80% target", ha="left", va="center", fontsize=8.5, color=INK2)
    for yv, g, a, b in zip(ytick, groups, tr, te):
        ax2.plot([a * 100, b * 100], [yv, yv], color=GREY, lw=2, zorder=2)
        ax2.plot(a * 100, yv, "o", color=INK, ms=10, mec=INK, mew=1.5, zorder=3)
        ax2.plot(b * 100, yv, "D", color="white", ms=9, mec=INK, mew=1.8, zorder=3)
        ax2.text(a * 100 - 0.6, yv, f"{a * 100:.1f}%", ha="right", va="center", fontsize=9, color=INK)
        ax2.text(b * 100 + 0.6, yv, f"{b * 100:.1f}%", ha="left", va="center", fontsize=9, color=INK)
    ax2.plot([], [], "o", color=INK, mec=INK, ls="none", ms=9,
             label="Train OOF (labels known; cross-fitted cut-off)")
    ax2.plot([], [], "D", color="white", mec=INK, mew=1.8, ls="none", ms=8,
             label="Kaggle test (no labels; global cut-off 0.1192)")
    ax2.set_yticks(ytick)
    ax2.set_yticklabels([f"All applicants\n(test n={ns_te['ALL']:,})",
                         f"Cash loans\n(test n={ns_te['Cash loans']:,})",
                         f"Revolving loans\n(test n={ns_te['Revolving loans']:,})"])
    ax2.set_ylim(-0.5, 3.2)
    ax2.set_xlim(74, 98)
    ax2.set_xlabel("Approval rate at the same cut-off (%)", color=INK)
    ax2.set_title("Approval rate at the 80% cut-off (PD < 0.119)", color=INK, fontsize=11)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=False)
    ax2.grid(axis="x", color="#eeeeee", lw=0.8)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    fig.suptitle("In train OOF, cash loans are as calibrated as the whole sample (ECE 0.0018 vs 0.0020);\n"
                 "the same cut-off approves 79.1% of cash applicants (train) and 81.4% (test, no labels)",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(OUT)


if __name__ == "__main__":
    main()
