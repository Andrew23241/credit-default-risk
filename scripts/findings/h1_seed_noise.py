"""Finding H1: method gains vs seed noise (Checkpoint C pilot, NOT a final result).

Protocol (scripts/pilots/common.py): 20% stratified sample, fixed outer fold 1, cached
E2-style encoder matrices. Trains the baseline LightGBM (src/traditional_models.lightgbm)
and the U1 tuned config (TunedLightGBMClassifier, cfgB) with several seeds. The seed drives
bagging / feature_fraction and, for U1, the inner early-stopping holdout split.
Data, fold and encoder are fixed, so the spread is pure training-seed noise.

Compares 2x seed SD against
  (a) fold SDs in the full-data ablation (AUROC_fold_std),
  (b) top-method gaps in tables/teammate_stage1_4/summary_key_columns.csv,
  (c) ablation deltas E3..E9, G1..G3 (delta_AUROC).

Run: .venv/Scripts/python.exe scripts/findings/h1_seed_noise.py [--seeds 42 1 2 3 4] [--n-jobs 2]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (baseline_lgbm, encoded_fold, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.traditional_models import tuned_lightgbm  # noqa: E402

ABLATION = ROOT / "results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv"
TEAMMATE = ROOT / "tables/teammate_stage1_4/summary_key_columns.csv"
DELTA_STAGES = ["E3", "E4", "E5", "E6", "E7", "E8", "E9", "G1", "G2", "G3"]


def seed_stats(df):
    """Per-model mean / SD (ddof=1) / range of AUROC across seeds."""
    g = df.groupby("model")["auroc"]
    return pd.DataFrame({"n_seeds": g.size(), "mean": g.mean(), "sd": g.std(ddof=1),
                         "min": g.min(), "max": g.max()}).reset_index()


def md_table(df):
    """Markdown table without the optional 'tabulate' dependency."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.6g}" if isinstance(v, float) else str(v)
                                       for v in row) + " |")
    return chr(10).join(lines)


def compare_to_threshold(values, threshold):
    """Count |values| smaller than threshold."""
    v = np.abs(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    return int((v < threshold).sum()), int(v.size)


def teammate_gaps(df, top=10):
    """Gaps of each top-k method (by fold-mean AUROC) to the best one, excluding the best."""
    d = df.dropna(subset=["roc_auc_fold_mean"]).sort_values("roc_auc_fold_mean", ascending=False)
    d = d.head(top)
    best = d["roc_auc_fold_mean"].iloc[0]
    out = d.iloc[1:][["experiment", "roc_auc_fold_mean"]].copy()
    out["gap_to_best"] = best - out["roc_auc_fold_mean"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5, 6])
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    args = ap.parse_args()

    run_dir = Path(pilot_run_dir("h1_seed_noise", sample_frac=args.sample_frac, args=vars(args)))
    frame, y, splits = load_sample(args.sample_frac)
    data = encoded_fold(frame, y, splits, fold=args.fold, sample_frac=args.sample_frac)
    Xtr, Xva = data["train"], data["valid"]
    ytr, yva = y[data["train_idx"]], y[data["valid_idx"]]

    rows = []
    for seed in args.seeds:
        for name in ("baseline_lgbm", "u1_tuned_lgbm"):
            t = time.perf_counter()
            if name == "baseline_lgbm":
                m = baseline_lgbm(n_jobs=args.n_jobs, random_state=seed)
            else:
                m = tuned_lightgbm(random_state=seed, fold=args.fold, n_jobs=args.n_jobs)
            m.fit(Xtr, ytr)
            auc = float(roc_auc_score(yva, m.predict_proba(Xva)[:, 1]))
            info = getattr(m, "fit_info_", {})
            rows.append({"model": name, "seed": seed, "auroc": auc,
                         "refit_n_estimators": info.get("refit_n_estimators"),
                         "inner_auc": info.get("inner_auc"),
                         "fit_seconds": time.perf_counter() - t})
            print(rows[-1], flush=True)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(run_dir / "h1_per_seed.csv", index=False)
    stats = seed_stats(per_seed)
    stats.to_csv(run_dir / "h1_seed_stats.csv", index=False)

    abl = pd.read_csv(ABLATION)
    deltas = abl.set_index("stage").loc[DELTA_STAGES, ["compare_to", "delta_AUROC"]]
    tm = teammate_gaps(pd.read_csv(TEAMMATE))
    fold_sd = abl["AUROC_fold_std"].dropna()

    comp = []
    for _, s in stats.iterrows():
        thr = 2 * s["sd"]
        nd, td = compare_to_threshold(deltas["delta_AUROC"], thr)
        nt, tt = compare_to_threshold(tm["gap_to_best"], thr)
        comp.append({"seed_model": s["model"], "seed_sd": s["sd"], "two_seed_sd": thr,
                     "ablation_fold_sd_median": float(fold_sd.median()),
                     "ablation_fold_sd_min": float(fold_sd.min()),
                     "ablation_fold_sd_max": float(fold_sd.max()),
                     "ablation_deltas_below_2sd": nd, "ablation_deltas_total": td,
                     "teammate_top10_gaps_below_2sd": nt, "teammate_top10_gaps_total": tt})
    comp = pd.DataFrame(comp)
    comp.to_csv(run_dir / "h1_comparison.csv", index=False)

    ref = stats.set_index("model")
    detail = deltas.reset_index().rename(columns={"delta_AUROC": "value"})
    detail["source"] = "ablation_delta"
    detail = detail.rename(columns={"stage": "item"})
    tm2 = tm.rename(columns={"experiment": "item", "gap_to_best": "value"})[["item", "value"]]
    tm2["source"] = "teammate_gap_to_best"
    detail = pd.concat([detail, tm2], ignore_index=True)
    for mname in ref.index:
        detail[f"below_2sd_{mname}"] = detail["value"].abs() < 2 * ref.loc[mname, "sd"]
    detail.to_csv(run_dir / "h1_items.csv", index=False)

    md = ["# H1: method gains vs seed noise (pilot, 20% sample, fold 1)", "",
          "## Seed statistics (h1_seed_stats.csv)", "", md_table(stats), "",
          "## Comparison (h1_comparison.csv)", "", md_table(comp), "",
          "## Items (h1_items.csv)", "", md_table(detail), "",
          "Caveat: seed SD is measured on a 20% sample (validation fold ~1/5 the full-data "
          "size, app+external features only); deltas/fold SDs come from full-data runs."]
    (run_dir / "h1_summary.md").write_text("\n".join(md), encoding="utf-8")
    write_summary(run_dir, {"run_dir": str(run_dir), "seeds": args.seeds,
                            "seed_stats": stats.to_dict(orient="records"),
                            "comparison": comp.to_dict(orient="records")})


if __name__ == "__main__":
    main()
