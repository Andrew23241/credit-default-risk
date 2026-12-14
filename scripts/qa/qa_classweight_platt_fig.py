"""Figure for Q4/Q8: H2 full data, paired per-fold differences of class weight + Platt.

Input: results/findings/h2_full_pooled/h2_per_fold_long.csv (5 folds, default LightGBM).
Output: docs/qa/figs/qa_classweight_platt_h2.png

Each dot is one fold: (class weight + Platt) minus a baseline on the same fold, for
AUROC, Brier and ECE (10 bins). Two baselines:
  * no weights, raw (full refit)          -> what slide 35 implicitly compares against
  * no weights + Platt (same 80% refit)   -> the matched comparison
Sign convention is flipped where needed so that "above zero = class weight + Platt better".
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "findings" / "h2_full_pooled" / "h2_per_fold_long.csv"
OUT = ROOT / "docs" / "qa" / "figs" / "qa_classweight_platt_h2.png"

df = pd.read_csv(SRC)
cw = df[df["arm"] == "class_weight"].set_index("fold").sort_index()
no = df[df["arm"] == "none"].set_index("fold").sort_index()

# (label, cw column, none column, sign so that positive = cw+Platt better, scale, unit)
panels = [
    ("AUROC", "auroc_platt", "auroc", "auroc_platt", +1, 1e3, "x 10^-3"),
    ("Brier", "brier_platt", "brier", "brier_platt", -1, 1e4, "x 10^-4"),
    ("ECE (10 bins)", "ece10_platt", "ece10", "ece10_platt", -1, 1e3, "x 10^-3"),
]
baselines = [("vs no weights, raw", "#0072B2", "o"), ("vs no weights + Platt\n(matched 80% refit)", "#D55E00", "s")]

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
rng = np.random.default_rng(0)
for ax, (name, cw_col, none_raw, none_platt, sign, scale, unit) in zip(axes, panels):
    for j, (blabel, color, marker) in enumerate(baselines):
        base_col = none_raw if j == 0 else none_platt
        d = sign * (cw[cw_col] - no[base_col]) * scale
        n_better = int((d > 0).sum())
        x = j + rng.uniform(-0.08, 0.08, size=len(d))
        ax.scatter(x, d, color=color, marker=marker, s=40, edgecolor="black", linewidth=0.5, zorder=3)
        ax.plot([j - 0.25, j + 0.25], [d.mean()] * 2, color=color, linewidth=2, zorder=2)
        ax.annotate(f"better in {n_better}/5", (j, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, -12), textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(0, color="grey", linewidth=1, linestyle="--", zorder=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([b[0] for b in baselines], fontsize=8)
    ax.set_xlim(-0.6, 1.6)
    ax.set_title(name, fontsize=10)
    ax.set_ylabel(f"cw + Platt advantage ({unit})\nabove 0 = class weight + Platt better", fontsize=8)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.25 * (ymax - ymin))
fig.suptitle("Class weight + Platt: ECE slightly better, but Brier worse in 5/5 folds and AUROC not better\n"
             "(H2, default LightGBM, 307,511 rows, 5 fixed folds; dot = one fold, bar = mean of 5 folds)",
             fontsize=10)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200)
print(OUT)
