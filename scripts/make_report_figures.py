"""Report figures built from finished CSV tables only (no model fitting, no heavy imports).

Figures written to report/latex/figures/:
  fig_ablation_full.png        R4 official full-data ablation E0-E9 and G1-G3 (AUROC per stage, E3 reference line)
  fig_teammate_stage1_4.png    Teammate Stage 1-4 pooled OOF AUROC, grouped by stage

Usage:
  .venv/Scripts/python.exe scripts/make_report_figures.py
  .venv/Scripts/python.exe scripts/make_report_figures.py --ablation-csv <path> --teammate-csv <path>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "report" / "latex" / "figures"
DEFAULT_ABLATION = ROOT / "results" / "runs" / "20261205T065127Z_ablation_e0_e9" / "ablation_e0_e9.csv"
DEFAULT_TEAMMATE = ROOT / "tables" / "teammate_stage1_4" / "summary_key_columns.csv"

# Validated categorical slots (light surface) and neutral text inks.
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def fig_ablation(csv_path: Path, out: Path) -> None:
    df = pd.read_csv(csv_path)
    df = df[df["stage"] != "G0"].reset_index(drop=True)  # G0 duplicates E3 (not recomputed)
    e3 = float(df.loc[df["stage"] == "E3", "AUROC"].iloc[0])

    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    x = list(range(len(df)))
    colors = [BLUE if s.startswith("E") else ORANGE for s in df["stage"]]
    ax.axhline(e3, color=TEXT2, lw=1, ls="--", zorder=1)
    ax.text(-0.4, e3 - 0.0006, "E3 reference", color=TEXT2, fontsize=7, ha="left", va="top")
    n_e = int(df["stage"].str.startswith("E").sum())
    ax.plot(x[:n_e], df["AUROC"].iloc[:n_e], color=BLUE, lw=1, alpha=0.5, zorder=2)
    ax.scatter(x, df["AUROC"], c=colors, s=40, zorder=3, edgecolors="white", linewidths=1.5)
    for xi, (auc, s, d, p) in enumerate(zip(df["AUROC"], df["stage"], df["delta_AUROC"], df["delong_p"])):
        ax.annotate(f"{auc:.4f}", (xi, auc), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=6.5, color=TEXT)
        if pd.notna(d):
            sig = "*" if p < 0.05 else ""
            dtxt = f"{d:+.5f}" if abs(d) < 5e-5 else f"{d:+.4f}"
            ax.annotate(f"{dtxt}{sig}", (xi, auc), textcoords="offset points", xytext=(0, -12),
                        ha="center", fontsize=6, color=TEXT2)
    ax.axvline(n_e - 0.5, color=GRID, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(df["stage"])
    ax.set_ylabel("Pooled OOF AUROC")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    lo = df["AUROC"].min()
    ax.set_ylim(lo - 0.003, df["AUROC"].max() + 0.0025)
    ax.set_title("Full-data ablation (307,511 rows, 5 folds): E stages cumulative, G stages = E3 + block",
                 fontsize=8.5, color=TEXT, loc="left")
    ax.text(0.0, -0.17, "Grey text: ΔAUROC vs previous stage (G: vs E3); * DeLong p < 0.05.",
            transform=ax.transAxes, fontsize=6.5, color=TEXT2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="E0–E9 (cumulative)"),
                       Line2D([], [], marker="o", ls="", color=ORANGE, label="G1–G3 (E3 + block)")],
              loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_teammate(csv_path: Path, out: Path) -> None:
    df = pd.read_csv(csv_path)
    stage_order = [
        "Stage 1 - Baseline",
        "Stage 2 - Literature-inspired",
        "Stage 3 - Feature selection",
        "Stage 3 - RUS ratio",
        "Stage 3 - Application-only vs Multi-table",
        "Stage 4 - Combination",
        "Stage 3/4 - Ensemble",
    ]
    model_color = {"LightGBM": BLUE, "XGBoost": ORANGE, "Ensemble": AQUA}
    capped = {"Logistic Regression", "Decision Tree", "Random Forest"}

    rows, labels, colors, group_spans = [], [], [], []
    y = 0
    for st in stage_order:
        g = df[df["stage"] == st].sort_values("oof_roc_auc", ascending=False)
        if g.empty:
            continue
        start = y
        for _, r in g.iterrows():
            rows.append((y, r["oof_roc_auc"]))
            lab = r["experiment"] + (" †" if r["model"] in capped else "")
            labels.append(lab)
            colors.append(model_color.get(r["model"], GRAY))
            y += 1
        group_spans.append((st, start, y - 1))
        y += 1.6  # gap between stages (room for the stage header)
    missing = set(df["stage"]) - set(stage_order)
    if missing:
        raise ValueError(f"unmapped stages: {missing}")

    fig, ax = plt.subplots(figsize=(7.2, 9.6), dpi=200)
    ys = [r[0] for r in rows]
    xs = [r[1] for r in rows]
    ax.hlines(ys, 0.70, xs, color=GRID, lw=0.8, zorder=1)
    ax.scatter(xs, ys, c=colors, s=28, zorder=3, edgecolors="white", linewidths=1.2)
    for yi, xi in rows:
        ax.text(xi + 0.0015, yi, f"{xi:.4f}", va="center", fontsize=6, color=TEXT)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=6.5)
    for st, a, b in group_spans:
        ax.text(0.70, a - 0.9, st, fontsize=7.5, fontweight="bold", color=TEXT, va="bottom")
    ax.invert_yaxis()
    ax.set_xlim(0.70, 0.80)
    ax.set_xlabel("Pooled OOF AUROC (5-fold; fold assignment unconfirmed)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=m) for m, c in
                       [("LightGBM", BLUE), ("XGBoost", ORANGE), ("50:50 / weighted ensemble", AQUA),
                        ("LR / DT / RF", GRAY)]],
              loc="lower left", fontsize=7, frameon=False)
    ax.set_title("Teammate Stage 1–4 experiments (pooled 5-fold OOF AUROC, received 2026-12-05)",
                 fontsize=8.5, color=TEXT, loc="left")
    fig.text(0.01, 0.005, "† LR / DT / RF trained on at most 60k / 100k / 100k rows per fold. "
             "SMOTENC rows use a 40,000-row stratified subset. Fold match with folds.csv unconfirmed.",
             fontsize=6, color=TEXT2)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation-csv", type=Path, default=DEFAULT_ABLATION)
    ap.add_argument("--teammate-csv", type=Path, default=DEFAULT_TEAMMATE)
    ap.add_argument("--out-dir", type=Path, default=FIG_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (fig_ablation, args.ablation_csv, args.out_dir / "fig_ablation_full.png"),
        (fig_teammate, args.teammate_csv, args.out_dir / "fig_teammate_stage1_4.png"),
    ]
    for fn, src, out in jobs:
        fn(src, out)
        print(f"wrote {_rel(out)} from {_rel(src)}")


if __name__ == "__main__":
    main()
