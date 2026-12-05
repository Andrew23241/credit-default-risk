"""H3: do ablation gains shrink as training data grows?  Pure analysis, no training.

Collects every ablation_e0_e9.csv under results/smoke/*ablation_e0_e9*/ and
results/runs/*ablation_e0_e9*/, plus delta/DeLong blocks from matching pilot
summaries (U1, U3, external legacy-vs-rebuilt), and writes a long CSV, a markdown
summary and a log-x figure.  Every number is copied from those files.

Usage:  python scripts/findings/h3_gain_shrinkage.py [--out-dir DIR] [--fig PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STAGES = [f"E{i}" for i in range(1, 10)] + ["G1", "G2", "G3"]
PILOT_PATTERNS = {"U1": "*pilot_u1_*", "U3": "*pilot_u3_*", "external": "*external_legacy_vs_rebuilt*"}


def n_labelled_rows(root: Path = ROOT) -> int:
    return int(pd.read_csv(root / "data/processed/folds.csv", usecols=["fold"]).shape[0])


def train_rows(n_total: int, frac: float, n_splits: int = 5) -> int:
    """Rows a model trains on in one outer fold (k-1)/k of the sample."""
    return int(round(n_total * frac * (n_splits - 1) / n_splits))


def ablation_rows(run_dir: Path, n_total: int) -> list[dict]:
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    args = meta.get("args", {})
    s = args.get("settings", {})
    frac = float(meta.get("sample_frac", args.get("sample_frac", 1.0)))
    df = pd.read_csv(run_dir / "ablation_e0_e9.csv")
    out = []
    for _, r in df.iterrows():
        if r["stage"] not in STAGES:
            continue
        out.append(dict(
            source="ablation", run_id=run_dir.name, path=str((run_dir / "ablation_e0_e9.csv").relative_to(ROOT)),
            method=r["stage"], description=r["description"], compare_to=r.get("compare_to"),
            sample_frac=frac, n_folds=int(r["n_folds"]), max_folds=args.get("max_folds"),
            n_estimators=s.get("n_estimators"), prototype_fit_rows=s.get("prototype_fit_rows"),
            train_rows=train_rows(n_total, frac), AUROC=r["AUROC"],
            delta_AUROC=r["delta_AUROC"], ci_low=r["delta_ci_low"], ci_high=r["delta_ci_high"],
            p=r["delong_p"], official=meta.get("official")))
    return out


def find_delta_blocks(obj, path=""):
    """Yield (json_path, dict) for every dict carrying 'delta' and 'p'."""
    if isinstance(obj, dict):
        if "delta" in obj and "p" in obj:
            yield path, obj
        for k, v in obj.items():
            yield from find_delta_blocks(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from find_delta_blocks(v, f"{path}[{i}]")


def pilot_rows(run_dir: Path, method: str, n_total: int) -> list[dict]:
    sp = run_dir / "summary.json"
    if not sp.exists():
        return []
    summ = json.loads(sp.read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    frac = float(meta.get("sample_frac", 1.0))
    rows_info = summ.get("rows", {}) if isinstance(summ.get("rows"), dict) else {}
    tr = rows_info.get("outer_train") or rows_info.get("train") or train_rows(n_total, frac)
    args = meta.get("args", {}) or {}
    out = []
    for jp, b in find_delta_blocks(summ):
        out.append(dict(
            source="pilot", run_id=run_dir.name, path=f"{sp.relative_to(ROOT)}::{jp}",
            method=method, description=jp, compare_to=None, sample_frac=frac,
            n_folds=args.get("n_folds", args.get("max_folds", 1)), max_folds=args.get("max_folds"),
            n_estimators=args.get("n_estimators"), prototype_fit_rows=None, train_rows=int(tr),
            AUROC=b.get("auc_variant", b.get("auc1")), delta_AUROC=b["delta"],
            ci_low=b.get("ci_low"), ci_high=b.get("ci_high"), p=b["p"], official=meta.get("official")))
    return out


def config_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Flag ablation runs whose trees/folds differ from the full-data reference."""
    df = df.copy()
    ref = df[(df.source == "ablation") & (df.sample_frac == 1.0)]
    ref_trees = ref.n_estimators.dropna().unique().tolist()
    ref_folds = ref.n_folds.dropna().unique().tolist()
    flags = []
    for _, r in df.iterrows():
        f = []
        if r.source == "pilot":
            f.append("pilot: single outer fold, own baseline/config")
        else:
            if ref_trees and r.n_estimators not in ref_trees:
                f.append(f"trees={r.n_estimators} vs {ref_trees}")
            if ref_folds and r.n_folds not in ref_folds:
                f.append(f"folds={r.n_folds} vs {ref_folds}")
        flags.append("; ".join(f))
    df["config_flag"] = flags
    df["comparable_to_full"] = df["config_flag"] == ""
    return df


def make_figure(df: pd.DataFrame, fig_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    abl = df[df.source == "ablation"].dropna(subset=["delta_AUROC"])
    # Okabe-Ito colourblind-safe palette
    pal = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
    marks = ["o", "s", "^", "D", "v", "P", "X", "*"]
    methods = [m for m in STAGES if m in set(abl.method)]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for i, m in enumerate(methods):
        d = abl[abl.method == m].sort_values("train_rows")
        c, mk = pal[i % len(pal)], marks[(i // len(pal)) % len(marks)]
        ax.errorbar(d.train_rows, d.delta_AUROC,
                    yerr=[d.delta_AUROC - d.ci_low, d.ci_high - d.delta_AUROC],
                    color=c, marker=mk, ms=5, lw=1.3, capsize=2, label=m)
        hollow = d[~d.comparable_to_full]
        ax.scatter(hollow.train_rows, hollow.delta_AUROC, s=60, facecolors="white",
                   edgecolors=c, marker=mk, zorder=3)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Training rows per outer fold (log scale)")
    ax.set_ylabel("Delta AUROC vs previous stage (95% CI)")
    ax.set_title("Ablation stage gains by training-set size\n(hollow = trees/folds differ from full-data run)", fontsize=10)
    ax.legend(ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def md_table(t: pd.DataFrame, index: bool = True) -> str:
    t = t.reset_index() if index else t
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(map(str, t.columns)) + " |"
    sep = "|" + "---|" * len(t.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def markdown(df: pd.DataFrame) -> str:
    lines = ["# H3: gains vs training size", "",
             "All numbers copied from the files in column `path`. Hollow/flagged rows have different trees/folds "
             "from the full-data run, so their deltas mix sample size with model capacity.", ""]
    abl = df[df.source == "ablation"]
    piv = abl.pivot_table(index="method", columns="train_rows", values="delta_AUROC", aggfunc="first")
    piv = piv.reindex([m for m in STAGES if m in piv.index])
    lines += ["## Ablation delta_AUROC by training rows", "", md_table(piv), ""]
    cfg = abl.groupby("run_id")[["sample_frac", "n_folds", "n_estimators", "prototype_fit_rows", "train_rows", "config_flag"]].first()
    lines += ["## Ablation run configs", "", md_table(cfg), ""]
    pil = df[df.source == "pilot"][["method", "run_id", "description", "train_rows", "delta_AUROC", "ci_low", "ci_high", "p"]]
    if len(pil):
        lines += ["## Pilot delta blocks (single fold, own baselines)", "", md_table(pil, index=False), ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--fig", default=str(ROOT / "report/latex/figures/fig_gain_vs_n.png"))
    a = ap.parse_args(argv)
    n_total = n_labelled_rows()
    rows = []
    for base in ("results/smoke", "results/runs"):
        for d in sorted((ROOT / base).glob("*ablation_e0_e9*")):
            if (d / "ablation_e0_e9.csv").exists() and (d / "run_meta.json").exists():
                rows += ablation_rows(d, n_total)
    for method, pat in PILOT_PATTERNS.items():
        for d in sorted((ROOT / "results/smoke").glob(pat)):
            rows += pilot_rows(d, method, n_total)
    df = config_flags(pd.DataFrame(rows))
    if a.out_dir:
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
    else:
        sys.path.insert(0, str(ROOT / "scripts/pilots"))
        from common import pilot_run_dir
        out = Path(pilot_run_dir("h3_gain_shrinkage", sample_frac=1.0, args={"analysis_only": True}))
    df.to_csv(out / "h3_gain_shrinkage.csv", index=False)
    (out / "h3_gain_shrinkage.md").write_text(markdown(df), encoding="utf-8")
    make_figure(df, Path(a.fig))
    print(out)
    return out


if __name__ == "__main__":
    main()
