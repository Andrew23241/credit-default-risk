"""Generate high-resolution repository architecture diagrams."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUT = Path("docs/diagrams")
COLORS = {
    "ink": "#18232B",
    "muted": "#52616B",
    "paper": "#F5F7F6",
    "blue": "#DCECF5",
    "green": "#DDEFE4",
    "gold": "#F7E8C9",
    "coral": "#F3DAD4",
    "line": "#56717D",
    "white": "#FFFFFF",
}


def add_box(ax, x, y, width, height, title, body, color, title_size=12, body_size=9):
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.5, edgecolor=COLORS["line"], facecolor=color,
    )
    ax.add_patch(box)
    ax.text(x + width / 2, y + height * 0.72, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=COLORS["ink"])
    ax.text(x + width / 2, y + height * 0.37, body, ha="center", va="center",
            fontsize=body_size, color=COLORS["muted"], linespacing=1.35)


def arrow(ax, start, end, label=None, label_offset=(0, 0), color=None):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16,
                                 linewidth=1.6, color=color or COLORS["line"]))
    if label:
        ax.text((start[0] + end[0]) / 2 + label_offset[0],
                (start[1] + end[1]) / 2 + label_offset[1], label,
                ha="center", va="center", fontsize=8, color=COLORS["muted"])


def pipeline_diagram():
    fig, ax = plt.subplots(figsize=(16, 5.2), facecolor=COLORS["paper"])
    ax.set_facecolor(COLORS["paper"])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.04, 0.91, "HOME CREDIT DEFAULT RISK | END-TO-END PIPELINE",
            fontsize=17, fontweight="bold", color=COLORS["ink"])
    y, h, w = 0.40, 0.34, 0.145
    xs = [0.035, 0.215, 0.395, 0.575, 0.755]
    add_box(ax, xs[0], y, w, h, "INPUT", "Application train\n6 relational tables", COLORS["blue"])
    add_box(ax, xs[1], y, w, h, "FEATURE ENGINEERING", "Applicant-level aggregates\nWorld Bank | ILOSTAT | OECD", COLORS["gold"])
    add_box(ax, xs[2], y, w, h, "FOLD-LOCAL PREP", "Winsorize | impute | scale\nrank features | preserve mask", COLORS["green"])
    add_box(ax, xs[3], y, w, h, "MODELS", "Dual-Manifold prototypes\nLightGBM | XGBoost | CatBoost", COLORS["coral"])
    add_box(ax, xs[4], y, w, h, "DECISIONS", "Calibrated risk score\ncase explanation | Streamlit", COLORS["blue"])
    for i in range(len(xs) - 1):
        arrow(ax, (xs[i] + w + 0.006, y + h / 2), (xs[i + 1] - 0.006, y + h / 2))
    ax.text(0.50, 0.20, "Stratified 5-fold evaluation  |  AUROC · PR-AUC · Brier · KS  |  OOF audits and business-impact curves",
            ha="center", fontsize=10, color=COLORS["muted"])
    fig.savefig(OUT / "pipeline_architecture.png", dpi=320, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def prototype_diagram():
    fig, ax = plt.subplots(figsize=(16, 9), facecolor=COLORS["paper"])
    ax.set_facecolor(COLORS["paper"])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.04, 0.95, "DUAL-MANIFOLD PROTOTYPE CLASSIFIER",
            fontsize=18, fontweight="bold", color=COLORS["ink"])
    add_box(ax, 0.04, 0.70, 0.21, 0.16, "BORROWER VECTOR", "Observed values x + mask m_x\nMissing values stay unobserved", COLORS["blue"])
    add_box(ax, 0.34, 0.70, 0.30, 0.16, "MISSING-AWARE DISTANCE", "I = m_x ⊙ m_c on shared fields\nOverlap L1 | L2 | Cosine", COLORS["gold"])
    arrow(ax, (0.25, 0.78), (0.34, 0.78), "compare", (0, 0.04))

    add_box(ax, 0.08, 0.38, 0.38, 0.20, "SUB-MODEL 1 | BALANCED", "K centers for y=0 and K for y=1\nSupervised K-Means / K-Medians\nEM soft center updates", COLORS["green"])
    add_box(ax, 0.54, 0.38, 0.38, 0.20, "SUB-MODEL 2 | NORMALITY", "Fit K centers using y=0 only\nPer-center radial spread σ_k\nLarge standardized distance = outlier", COLORS["coral"])
    arrow(ax, (0.42, 0.70), (0.29, 0.59), "class proximity", (-0.03, 0.02))
    arrow(ax, (0.56, 0.70), (0.70, 0.59), "normal deviation", (0.04, 0.02))

    add_box(ax, 0.71, 0.70, 0.25, 0.16, "DOMAIN EXPERT PERSONAS", "Risk officer adds / weights\nborrower archetypes in C₀ or C₁", COLORS["gold"])
    arrow(ax, (0.74, 0.70), (0.45, 0.59), "inject into C₀ / C₁", (-0.01, 0.03))
    add_box(ax, 0.28, 0.09, 0.44, 0.19, "DISTANCES + OOF STACK", "Learned / persona distances + GBDT probabilities\nLogistic stacking → isotonic calibration", COLORS["blue"])
    arrow(ax, (0.29, 0.38), (0.40, 0.29), "class score", (-0.01, 0.02))
    arrow(ax, (0.70, 0.38), (0.60, 0.29), "outlier + GBDT scores", (0.03, 0.02))
    ax.text(0.50, 0.035, "Balanced prototypes represent both classes despite the 91.9% / 8.1% training imbalance.",
            ha="center", fontsize=10, color=COLORS["muted"])
    fig.savefig(OUT / "prototype_model_architecture.png", dpi=320, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline_diagram()
    prototype_diagram()
    print(f"Saved architecture diagrams to {OUT}")


if __name__ == "__main__":
    main()