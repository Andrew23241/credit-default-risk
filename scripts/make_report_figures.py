"""Report figures built from finished CSV tables only (no model fitting, no heavy imports).

Figures written to report/latex/figures/:
  fig_ablation_full.png        R4 official full-data ablation E0-E9 and G1-G3 (AUROC per stage, E3 reference line)
  fig_teammate_stage1_4.png    Teammate Stage 1-4 pooled OOF AUROC, grouped by stage
  fig_main_comparison.png      R1 LR/LGBM/XGB/Cat/U1 + U1 3-seed bag + R6 Dual/Hybrid/Stacked pooled OOF AUROC, DeLong 95% CI
  fig_cv_vs_lb.png             CV (pooled OOF) AUROC vs Kaggle private LB (descriptive only)
  fig_rashomon_subgroups.png   C3 ambiguity ratio by subgroup (4-GBM set)
  fig_archetype_recall.png     C2 recall at 80% approval vs segment default rate per defaulter archetype
  fig_profit_curves.png        U8 profit vs approval rate, U1 vs default LightGBM (margin 5%, LGD 75%)
  fig_shift_folds.png          H5 per-fold coverage-reweighted AUROC gap, U1 vs default LightGBM
  fig_ext_subgroups.png        F2 AUROC with / without EXT_SOURCE columns by subgroup

The only computation beyond reading tables is the single-model DeLong CI in
fig_main_comparison (src.metrics._delong_components on saved OOF prediction CSVs).

Usage:
  .venv/Scripts/python.exe scripts/make_report_figures.py
  .venv/Scripts/python.exe scripts/make_report_figures.py --ablation-csv <path> --teammate-csv <path>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.metrics import _delong_components  # noqa: E402
FIG_DIR = ROOT / "report" / "latex" / "figures"
DEFAULT_ABLATION = ROOT / "results" / "runs" / "20261205T065127Z_ablation_e0_e9" / "ablation_e0_e9.csv"
DEFAULT_TEAMMATE = ROOT / "tables" / "teammate_stage1_4" / "summary_key_columns.csv"
R1_DIR = ROOT / "results" / "runs" / "20261205T113854Z_run_experiments_baselines"
R6_OOF = ROOT / "results" / "runs" / "20261205T065127Z_predict_kaggle" / "kaggle_oof_predictions.csv"
U1_RUN = ROOT / "results" / "runs" / "20261205T174713Z_predict_kaggle_u1"
U1_OOF = U1_RUN / "kaggle_oof_predictions.csv"
U1_SUMMARY = U1_RUN / "summary.json"
POSTHOC_SUMMARY = ROOT / "results" / "runs" / "20261205T164039Z_posthoc_full" / "summary.json"
KAGGLE_TABLE = ROOT / "tables" / "kaggle_submissions.csv"
C3_SUBGROUPS = ROOT / "results" / "findings" / "c3_rashomon_full" / "20261205T164228Z" / "c3_full_subgroups.csv"
C2_ARCHETYPES = ROOT / "results" / "findings" / "c2_defaulter_archetypes_full" / "archetypes.csv"
C2_SUMMARY = ROOT / "results" / "findings" / "c2_defaulter_archetypes_full" / "summary.json"
U8_CURVES = ROOT / "results" / "runs" / "20261205T161458Z_u8_profit_curve_full" / "profit_curves.csv"
U8_SUMMARY = ROOT / "results" / "runs" / "20261205T161458Z_u8_profit_curve_full" / "profit_summary.csv"
H5_DIR = ROOT / "results" / "findings" / "h5_shift_coverage_full"
F2_SUBGROUPS = ROOT / "results" / "runs" / "20261205T125721Z_findings_f2_ext_source_dependence" / "subgroups.csv"
U1 = "lightgbm_tuned_u1_all_features"
LGBM = "lightgbm_all_features"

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


# ---------------------------------------------------------------------------
# Checkpoint C figures
# ---------------------------------------------------------------------------

def _style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _auroc_delong_ci(y, p, alpha=0.05):
    aucs, cov = _delong_components(np.asarray(y), np.asarray(p, dtype=np.float64)[None, :])
    auc = float(aucs[0])
    se = float(np.sqrt(max(float(cov[0, 0]), 0.0)))
    z = float(norm.ppf(1 - alpha / 2))
    return auc, auc - z * se, auc + z * se


def fig_main_comparison(out: Path) -> list[str]:
    """Pooled OOF AUROC + single-model DeLong 95% CI, recomputed from the saved OOF files."""
    specs = [  # (label, run, file, column)
        ("Logistic regression", "R1", R1_DIR / "oof" / "logistic_regression_all_features.csv", "PREDICTION"),
        ("LightGBM (default)", "R1", R1_DIR / "oof" / "lightgbm_all_features.csv", "PREDICTION"),
        ("XGBoost", "R1", R1_DIR / "oof" / "xgboost_all_features.csv", "PREDICTION"),
        ("CatBoost", "R1", R1_DIR / "oof" / "catboost_all_features.csv", "PREDICTION"),
        ("U1 tuned LightGBM (seed 42)", "R1", R1_DIR / "oof" / f"{U1}.csv", "PREDICTION"),
        ("U1 tuned LightGBM, 3-seed bag", "U1", U1_OOF, "u1_bag3"),
        ("Dual-manifold prototype", "R6", R6_OOF, "dual"),
        ("Hybrid prototype-GBDT", "R6", R6_OOF, "hybrid"),
        ("Stacked L2 logit", "R6", R6_OOF, "stacked"),
    ]
    cache: dict[Path, pd.DataFrame] = {}
    rows = []
    for label, run, path, col in specs:
        if path not in cache:
            cache[path] = pd.read_csv(path)
        df = cache[path]
        if len(df) != 307511:
            raise ValueError(f"{path}: expected 307,511 OOF rows, got {len(df)}")
        auc, lo, hi = _auroc_delong_ci(df["TARGET"].astype(int).values, df[col].values)
        rows.append({"label": label, "run": run, "source": f"{_rel(path)}:{col}", "auroc": auc, "lo": lo, "hi": hi})
    res = pd.DataFrame(rows).sort_values("auroc").reset_index(drop=True)

    # Cross-check against the post-hoc run where the same source column was analysed.
    post = json.loads(POSTHOC_SUMMARY.read_text(encoding="utf-8"))["models"]
    checks = []
    for key, m in post.items():
        src = m["source"].replace("\\", "/")
        hit = res[res["source"] == src]
        if not hit.empty:
            d = abs(float(hit["auroc"].iloc[0]) - m["auroc"])
            dl = abs(float(hit["lo"].iloc[0]) - m["auroc_ci_delong"][0])
            if d > 1e-9 or dl > 1e-6:
                raise ValueError(f"DeLong CI mismatch vs posthoc for {key}: dAUC={d}, dLo={dl}")
            checks.append(key)
    # Cross-check the U1 bag against the U1 run's own summary.json.
    u1s = json.loads(U1_SUMMARY.read_text(encoding="utf-8"))
    bag = res[res["source"] == f"{_rel(U1_OOF)}:u1_bag3"]
    if len(bag) != 1 or abs(float(bag["auroc"].iloc[0]) - u1s["oof_auroc_u1_bag3"]) > 1e-9:
        raise ValueError("U1 bag AUROC does not match summary.json oof_auroc_u1_bag3")
    checks.append(f"u1_bag3 (vs {_rel(U1_SUMMARY)} oof_auroc_u1_bag3)")

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    y = np.arange(len(res))
    run_color = {"R1": BLUE, "R6": ORANGE, "U1": AQUA}
    col = [run_color[r] for r in res["run"]]
    ax.hlines(y, res["lo"], res["hi"], color=col, lw=2, zorder=2)
    ax.scatter(res["auroc"], y, c=col, s=36, zorder=3, edgecolors="white", linewidths=1.5)
    for yi, (a, lo, hi) in enumerate(zip(res["auroc"], res["lo"], res["hi"])):
        ax.text(hi + 0.002, yi, f"{a:.4f} [{lo:.4f}, {hi:.4f}]", va="center", fontsize=6.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(res["label"], fontsize=7.5)
    ax.set_xlabel("Pooled 5-fold OOF AUROC (DeLong 95% CI), 307,511 rows")
    ax.set_xlim(res["lo"].min() - 0.005, res["hi"].max() + 0.035)
    _style(ax, "x")
    ax.legend(handles=[Line2D([], [], marker="o", ls="-", color=BLUE, label="R1 baselines run"),
                       Line2D([], [], marker="o", ls="-", color=AQUA, label="U1 predict_kaggle run"),
                       Line2D([], [], marker="o", ls="-", color=ORANGE, label="R6 predict_kaggle run")],
              loc="upper left", fontsize=7, frameon=False)
    fig.text(0.01, 0.005, "Single-model CIs; overlapping intervals do not imply a non-significant difference "
             "(paired DeLong tests are reported in the text).", fontsize=6, color=TEXT2)
    ax.set_title("Main comparison on fixed folds (full data)", fontsize=8.5, color=TEXT, loc="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    lines = [f"{r.label}: {r.auroc:.5f} [{r.lo:.5f}, {r.hi:.5f}] from {r.source}" for r in res.itertuples()]
    lines.append(f"cross-checked vs {_rel(POSTHOC_SUMMARY)} for: {', '.join(checks)}")
    return lines


def fig_cv_vs_lb(out: Path) -> list[str]:
    df = pd.read_csv(KAGGLE_TABLE)
    post = df[df["submission_stage"] == "post-fix"].copy()
    pre = df[(df["submission_stage"] == "pre-audit") & (df["model"] == "LightGBM")].copy()
    if post["cv_auroc_oof"].isna().any() or pre.empty or pre["cv_auroc_oof"].isna().any():
        raise ValueError("missing CV AUROC in kaggle_submissions.csv rows used for the plot")
    is_u1 = post["model"].str.startswith("LightGBM tuned U1")
    u1_bag = post[is_u1 & post["model"].str.contains("bag")]
    u1_seed = post[is_u1 & ~post["model"].str.contains("bag")]
    other = post[~is_u1]
    if len(u1_bag) != 1 or len(u1_seed) != 3:
        raise ValueError("expected 1 U1 bag row and 3 U1 single-seed rows in kaggle_submissions.csv")
    zlo, zhi = 0.765, 0.795
    if max(post["cv_auroc_oof"].max(), post["private_lb"].max()) >= zhi:
        raise ValueError("a post-fix point falls outside the zoom box; widen it")
    fig, (ax, az) = plt.subplots(1, 2, figsize=(7.2, 3.8), dpi=200)
    full_labels = {"Hybrid prototype-GBDT": (6, -6, "left"), "Dual-Manifold prototype": (6, -6, "left")}
    zoom_labels = {"Stacked L2 logit": (6, -3, "left"), "XGBoost": (-6, 2, "right"),
                   "LightGBM": (6, -4, "left"), "CatBoost": (6, -4, "left")}
    for a, (lo, hi), labs, pre_off, zoom in [(ax, (0.68, 0.80), full_labels, (-17, -3, "right"), False),
                                             (az, (zlo, zhi), zoom_labels, (6, -8, "left"), True)]:
        a.plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls="--", zorder=1)
        a.scatter(other["cv_auroc_oof"], other["private_lb"], c=BLUE, s=40, zorder=3,
                  edgecolors="white", linewidths=1.5)
        a.scatter(u1_seed["cv_auroc_oof"], u1_seed["private_lb"], c=AQUA, s=30, marker="D", zorder=3,
                  edgecolors="white", linewidths=1.0)
        a.scatter(u1_bag["cv_auroc_oof"], u1_bag["private_lb"], c=AQUA, s=110, marker="*", zorder=4,
                  edgecolors="white", linewidths=0.8)
        a.scatter(pre["cv_auroc_oof"], pre["private_lb"], c=ORANGE, s=40, marker="s", zorder=3,
                  edgecolors="white", linewidths=1.5)
        for r in other.itertuples():
            if r.model in labs:
                dx, dy, ha = labs[r.model]
                a.annotate(r.model, (r.cv_auroc_oof, r.private_lb), textcoords="offset points",
                           xytext=(dx, dy), fontsize=6.5, color=TEXT, ha=ha)
        for r in pre.itertuples():
            a.annotate("LightGBM, pre-audit", (r.cv_auroc_oof, r.private_lb), textcoords="offset points",
                       xytext=pre_off[:2], ha=pre_off[2], fontsize=6.5, color=TEXT)
        if zoom:
            b = u1_bag.iloc[0]
            arrow = dict(arrowstyle="-", color=TEXT2, lw=0.6, shrinkA=1, shrinkB=4)
            a.annotate("U1 3-seed bag (CV pick)", (b.cv_auroc_oof, b.private_lb), textcoords="offset points",
                       xytext=(-30, 14), ha="right", va="center", fontsize=6.5, color=TEXT, arrowprops=arrow)
            s0 = u1_seed.sort_values("cv_auroc_oof").iloc[0]
            a.annotate("U1 single seeds (3, overlapping)", (s0.cv_auroc_oof, s0.private_lb),
                       textcoords="offset points", xytext=(-30, -2), ha="right", va="center", fontsize=6.5,
                       color=TEXT, arrowprops=arrow)
            a.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
            a.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
        a.set_xlim(lo, hi)
        a.set_ylim(lo, hi)
        a.set_aspect("equal")
        a.set_xlabel("CV AUROC (pooled 5-fold OOF)")
        _style(a, "both")
    ax.add_patch(matplotlib.patches.Rectangle((zlo, zlo), zhi - zlo, zhi - zlo, fill=False, ec=TEXT2, lw=0.8))
    ax.set_ylabel("Kaggle private leaderboard AUROC")
    ax.set_title("All late submissions", fontsize=8.5, color=TEXT, loc="left")
    az.set_title("Zoom: boxed region", fontsize=8.5, color=TEXT, loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="post-fix submissions"),
                       Line2D([], [], marker="*", ls="", ms=9, color=AQUA, label="U1 3-seed bag (CV pick)"),
                       Line2D([], [], marker="D", ls="", ms=4.5, color=AQUA, label="U1 single seeds"),
                       Line2D([], [], marker="s", ls="", color=ORANGE, label="pre-audit LightGBM")],
              loc="upper left", fontsize=7, frameon=False)
    fig.text(0.01, 0.005, "Descriptive only: the Kaggle leaderboard was never used for model selection "
             "(CV pick fixed by the pre-registered OOF rule before upload). Dashed line: y = x.",
             fontsize=6.3, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return [f"{r.model} ({r.submission_stage}): CV {r.cv_auroc_oof:.6f}, private {r.private_lb:.5f}"
            for r in pd.concat([pre, post]).itertuples()] + [f"from {_rel(KAGGLE_TABLE)} cols cv_auroc_oof, private_lb"]


def fig_rashomon_subgroups(out: Path, set_name: str = "gbm_only") -> list[str]:
    df = pd.read_csv(C3_SUBGROUPS)
    df = df[(df["set"] == set_name) & (df["group"] != "XNA")].copy()  # CODE_GENDER XNA has n=4
    sets = pd.read_csv(C3_SUBGROUPS.with_name("c3_full_sets.csv"))
    overall_amb = float(sets.loc[sets["set"] == set_name, "ambiguity"].iloc[0])
    attr_order = [("age_band", ["<25", "25-34", "35-44", "45-54", "55-64", "65+"], "Age"),
                  ("CODE_GENDER", ["F", "M"], "Gender"),
                  ("NAME_CONTRACT_TYPE", ["Cash loans", "Revolving loans"], "Contract"),
                  ("thin_file", ["thick", "thin"], "EXT file")]
    rows, ylab, y, ys, heads = [], [], 0.6, [], []
    for attr, groups, head in attr_order:
        heads.append((head, y))
        y += 0.9
        for g in groups:
            r = df[(df["attribute"] == attr) & (df["group"] == g)]
            if len(r) != 1:
                raise ValueError(f"C3 subgroup missing: {attr}={g}")
            rows.append(r.iloc[0])
            ys.append(y)
            ylab.append(f"{g} (n={int(r['n'].iloc[0]):,})")
            y += 1
        y += 0.4
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=200)
    vals = [float(r["ambiguity_ratio"]) for r in rows]
    ax.axvline(1.0, color=TEXT2, lw=1, ls="--", zorder=1)
    ax.hlines(ys, 1.0, vals, color=[ORANGE if v > 1 else BLUE for v in vals], lw=2, zorder=2)
    ax.scatter(vals, ys, c=[ORANGE if v > 1 else BLUE for v in vals], s=30, zorder=3,
               edgecolors="white", linewidths=1.2)
    for yi, v, r in zip(ys, vals, rows):
        ax.text(max(v, 1.0) + 0.03, yi, f"{v:.2f}x ({100 * float(r['ambiguity']):.1f}%)",
                va="center", fontsize=6.5, color=TEXT)
    for head, yh in heads:
        ax.text(0.02, yh, head, fontsize=7.5, fontweight="bold", color=TEXT, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels(ylab, fontsize=7)
    ax.set_ylim(y - 0.2, -0.2)
    ax.set_xlim(0, 2.1)
    ax.set_xlabel("Ambiguity ratio (subgroup ambiguity / overall ambiguity)")
    _style(ax, "x")
    ax.set_title("Model multiplicity by subgroup: 4 GBMs, 80% approval", fontsize=8.5, color=TEXT, loc="left")
    fig.text(0.01, 0.005, "Ambiguity = share of applicants whose approve/reject decision differs among the 4 GBMs\n"
             "(U1 seed 42, LightGBM, XGBoost, CatBoost; R1 OOF; per-model cross-fitted 80% approval cut-offs).\n"
             f"In brackets: subgroup ambiguity. Overall ambiguity {100 * overall_amb:.2f}% (c3_full_sets.csv, set {set_name}).",
             fontsize=6, color=TEXT2)
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return [f"{a}={g}: ratio {v:.4f}" for a, g, v in zip([r['attribute'] for r in rows], [r['group'] for r in rows], vals)] + \
        [f"from {_rel(C3_SUBGROUPS)} set={set_name}, cols ambiguity_ratio, ambiguity, n"]


def fig_archetype_recall(out: Path) -> list[str]:
    df = pd.read_csv(C2_ARCHETYPES)
    summ = json.loads(C2_SUMMARY.read_text(encoding="utf-8"))
    overall = float(summ["overall_recall_at_threshold"])
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    ax.axhline(overall, color=TEXT2, lw=1, ls="--", zorder=1)
    ax.text(0.155, overall + 0.008, f"overall recall {overall:.3f}", fontsize=6.5, color=TEXT2, ha="right")
    col = np.where(df["missed"].astype(bool), ORANGE, BLUE)
    sizes = 12 + 140 * df["n_defaulters"] / df["n_defaulters"].max()
    ax.vlines(df["default_rate_mapped"], df["recall_ci_low"], df["recall_ci_high"], color=col, lw=1, alpha=0.6, zorder=2)
    ax.scatter(df["default_rate_mapped"], df["recall_at_threshold"], s=sizes, c=col, zorder=3,
               edgecolors="white", linewidths=1.2)
    # Text positions (data coords) chosen to avoid the point cloud; labels name the archetype (C2 'name' col, shortened).
    labels = {2: ("pensioner/unemployed, bureau history", (0.075, 0.300)),
              8: ("revolving loan, low annuity", (0.075, 0.335)),
              11: ("higher-educated, car, high income", (0.075, 0.370)),
              16: ("pensioner/unemployed, no bureau history", (0.075, 0.405)),
              13: ("poor region rating, home owner", (0.118, 0.790)),
              14: ("single, no bureau, missing EXT scores", (0.124, 0.690))}
    for r in df.itertuples():
        if r.archetype in labels:
            txt, xy = labels[r.archetype]
            ax.annotate(txt, (r.default_rate_mapped, r.recall_at_threshold), xytext=xy, textcoords="data",
                        fontsize=6, color=TEXT, va="center",
                        arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6, shrinkA=1, shrinkB=4))
    ax.set_ylim(0.27, 0.82)
    ax.set_xlabel("Default rate of applicants mapped to the archetype")
    ax.set_ylabel("Recall of the archetype's defaulters at 80% approval")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _style(ax, "both")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=ORANGE, label="missed (recall < overall - 0.10)"),
                       Line2D([], [], marker="o", ls="", color=BLUE, label="other archetypes")],
              loc="upper left", fontsize=7, frameon=False)
    ax.set_title(f"U1 (seed 42, R1 OOF) recall by defaulter archetype ({len(df)} archetypes, full data)",
                 fontsize=8.5, color=TEXT, loc="left")
    fig.text(0.01, 0.005, "Marker area proportional to the number of defaulters mapped to the archetype "
             f"({int(df['n_defaulters'].min()):,} to {int(df['n_defaulters'].max()):,}); bars = 95% CI of recall.",
             fontsize=6, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return [f"from {_rel(C2_ARCHETYPES)} cols default_rate_mapped, recall_at_threshold, recall_ci_low/high, "
            f"n_defaulters, missed; overall recall {overall:.4f} from {_rel(C2_SUMMARY)} overall_recall_at_threshold"]


def fig_profit_curves(out: Path, margin: float = 0.05, lgd: float = 0.75) -> list[str]:
    cur = pd.read_csv(U8_CURVES)
    summ = pd.read_csv(U8_SUMMARY)
    sel = lambda d, m: d[(d["model"] == m) & np.isclose(d["margin"], margin) & np.isclose(d["lgd"], lgd)]  # noqa: E731
    u1 = sel(cur, U1).sort_values("approval_rate")
    lg = sel(cur, LGBM).sort_values("approval_rate")
    if len(u1) == 0 or len(lg) == 0 or not np.allclose(u1["approval_rate"].values, lg["approval_rate"].values):
        raise ValueError("U8 curves missing or approval grids differ")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.0, 4.6), dpi=200, sharex=True,
                                  gridspec_kw={"height_ratios": [2.2, 1]})
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.plot(lg["approval_rate"], lg["profit"] / 1e9, color=ORANGE, lw=2, label="LightGBM (default)")
    ax.plot(u1["approval_rate"], u1["profit"] / 1e9, color=BLUE, lw=2, label="U1 tuned LightGBM (seed 42)")
    pts = []
    for m, c in [(U1, BLUE), (LGBM, ORANGE)]:
        r = sel(summ, m).iloc[0]
        ax.scatter([r["opt_approval_rate_insample"]], [r["max_profit_insample"] / 1e9], c=c, s=30, zorder=3,
                   edgecolors="white", linewidths=1.2)
        pts.append(f"{m}: in-sample max {r['max_profit_insample'] / 1e9:.3f} bn at {r['opt_approval_rate_insample']:.2f}")
    ax.set_ylabel("Profit (billions,\nAMT_CREDIT currency units)")
    _style(ax, "y")
    ax.legend(loc="lower left", fontsize=7, frameon=False)
    ax.set_title(f"Illustrative profit curve (margin {margin:.0%}, LGD {lgd:.0%}; OOF, full data)",
                 fontsize=8.5, color=TEXT, loc="left")
    diff = (u1["profit"].values - lg["profit"].values) / 1e6
    ax2.axhline(0, color=TEXT2, lw=0.8)
    ax2.plot(u1["approval_rate"], diff, color=TEXT, lw=1.5)
    ax2.set_ylabel("U1 - LightGBM\n(millions)")
    ax2.set_xlabel("Approval rate (share of applicants approved, ranked by predicted PD)")
    ax2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _style(ax2, "y")
    fig.text(0.01, 0.005, "Assumed economics (not facts): +margin x AMT_CREDIT per approved non-defaulter, "
             "-LGD x AMT_CREDIT per approved defaulter.\nDots: in-sample (oracle) optimum. "
             "One of 4 assumption cells in U8 (margin 5/15%, LGD 45/75%).", fontsize=6, color=TEXT2)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return [f"from {_rel(U8_CURVES)} rows margin={margin}, lgd={lgd}, cols approval_rate, profit; "
            f"dots from {_rel(U8_SUMMARY)} cols opt_approval_rate_insample, max_profit_insample"] + pts


def fig_shift_folds(out: Path) -> list[str]:
    recs, notes = {}, []
    for m in (U1, LGBM):
        p = H5_DIR / m / "summary.json"
        s = json.loads(p.read_text(encoding="utf-8"))
        recs[m] = s
        notes.append(f"{m}: per_fold[].auroc / joint_reweighted_auroc and pooled joint_gap from {_rel(p)}")
    folds = [f["fold"] for f in recs[U1]["per_fold"]]
    if folds != [f["fold"] for f in recs[LGBM]["per_fold"]]:
        raise ValueError("H5 fold lists differ")
    labels = [f"Fold {f}" for f in folds] + ["Pooled"]
    gaps = {}
    for m, s in recs.items():
        g = [f["joint_reweighted_auroc"] - f["auroc"] for f in s["per_fold"]]
        g.append(s["joint_reweighted_auroc"] - s["overall_auroc"])
        gaps[m] = np.array(g)
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=200)
    x = np.arange(len(labels))
    w = 0.36
    for off, m, c, name in [(-w / 2, U1, BLUE, "U1 tuned LightGBM (seed 42)"), (w / 2, LGBM, ORANGE, "LightGBM (default)")]:
        ax.bar(x + off, gaps[m] * 1000, width=w - 0.04, color=c, label=name, zorder=2)
        for xi, v in zip(x + off, gaps[m] * 1000):
            ax.text(xi, v - 0.15, f"{v:.1f}", ha="center", va="top", fontsize=6, color=TEXT)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.axvline(len(folds) - 0.5, color=GRID, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"Reweighted $-$ unweighted AUROC ($\times 10^{-3}$)")
    ax.set_ylim(min(gaps[U1].min(), gaps[LGBM].min()) * 1000 - 1.5, 0.5)
    _style(ax, "y")
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    ax.set_title("Estimated AUROC change when OOF rows are reweighted to test coverage",
                 fontsize=8.5, color=TEXT, loc="left")
    fig.text(0.01, 0.005, "Importance weights on the 6-table coverage pattern (train vs Kaggle test). "
             "An estimate under covariate shift, not a test score.", fontsize=5.8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return notes + [f"{m} gaps x1e-3: " + ", ".join(f"{v * 1000:.2f}" for v in g) for m, g in gaps.items()]


def fig_ext_subgroups(out: Path, min_n: int = 1000) -> list[str]:
    df = pd.read_csv(F2_SUBGROUPS)
    dropped = df[df["n"] < min_n]
    df = df[df["n"] >= min_n].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    y = np.arange(len(df))
    ax.hlines(y, df["auroc_without_ext"], df["auroc_with_ext"], color=GRID, lw=2.5, zorder=1)
    ax.scatter(df["auroc_with_ext"], y, c=BLUE, s=32, zorder=3, edgecolors="white", linewidths=1.2,
               label="with EXT_SOURCE columns")
    ax.scatter(df["auroc_without_ext"], y, c=ORANGE, s=32, zorder=3, edgecolors="white", linewidths=1.2,
               label="without (52 EXT-derived columns removed)")
    for yi, r in enumerate(df.itertuples()):
        ax.text(r.auroc_with_ext + 0.002, yi, f"loss {r.delta_with_minus_without:.4f} "
                f"[{r.ci_low:.4f}, {r.ci_high:.4f}]", va="center", fontsize=6, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s} (n={n:,})" for s, n in zip(df["subgroup"], df["n"])], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlim(df["auroc_without_ext"].min() - 0.005, df["auroc_with_ext"].max() + 0.03)
    ax.set_xlabel("Pooled OOF AUROC within subgroup (baseline LightGBM, E2 features)")
    _style(ax, "x")
    ax.legend(loc="lower left", fontsize=6.5, frameon=False, bbox_to_anchor=(0, 1.0), ncol=2,
              borderaxespad=0.2)
    ax.set_title("EXT_SOURCE dependence by subgroup (full data)",
                 fontsize=8.5, color=TEXT, loc="left", pad=16)
    note = ("Text: AUROC loss (with - without) and DeLong 95% CI. Omitted (n < 1,000): " + "; ".join(f"{s} (n={n})" for s, n in zip(dropped["subgroup"], dropped["n"]))) \
        if len(dropped) else ""
    fig.text(0.01, 0.005, note, fontsize=6, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return [f"from {_rel(F2_SUBGROUPS)} cols subgroup, n, auroc_with_ext, auroc_without_ext, "
            f"delta_with_minus_without, ci_low, ci_high", note]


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
    new_jobs = [
        (fig_main_comparison, "fig_main_comparison.png"),
        (fig_cv_vs_lb, "fig_cv_vs_lb.png"),
        (fig_rashomon_subgroups, "fig_rashomon_subgroups.png"),
        (fig_archetype_recall, "fig_archetype_recall.png"),
        (fig_profit_curves, "fig_profit_curves.png"),
        (fig_shift_folds, "fig_shift_folds.png"),
        (fig_ext_subgroups, "fig_ext_subgroups.png"),
    ]
    for fn, name in new_jobs:
        out = args.out_dir / name
        lines = fn(out)
        print(f"wrote {_rel(out)}")
        for ln in lines:
            if ln:
                print(f"    {ln}")


if __name__ == "__main__":
    main()
