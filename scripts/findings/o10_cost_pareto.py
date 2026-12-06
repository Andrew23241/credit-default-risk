"""O10: compute cost vs performance (Pareto) over every full-data model that logged timings.

Analysis only: no training, no inference. Reads saved timing logs and saved OOF predictions,
recomputes pooled OOF AUROC and Brier from the OOF files (so every row uses the same metric
definition), and marks the Pareto front (less fit time, higher AUROC).

Time axis = ``fit_seconds_total``: model fit only, summed over the 5 outer folds. It excludes
the shared feature-engineering pipeline, which is logged separately where available
(``feature_seconds_total``). Definitions differ slightly by source; see ``time_definition``.

Sources (each optional; a missing source is skipped and noted in summary.json):
  R1  run_experiments_baselines   fold_metrics.csv Fit_seconds, oof/*.csv PREDICTION
  R6  predict_kaggle              kaggle_fold_timings.csv model_fit_s, kaggle_oof_predictions.csv
  U1  predict_kaggle_u1           fit_info.csv fit_seconds/feature_seconds, kaggle_oof_predictions.csv
  R4  ablation_e0_e9              ablation_e0_e9.csv fit_seconds/feature_seconds (fold means)
                                  and rss_mb_max, oof/ablation_<stage>.csv
  F2/F4 findings runs             summary.json fit_seconds (5-fold totals), oof/f*_oof.csv
  R2  run_experiments_prototypes  fold_metrics.csv Fit_seconds (only models with 5 folds)
  H2  h2_full_pooled              h2_per_fold_long.csv seconds (two fits per arm) - fold-mean
                                  AUROC only (no per-row OOF saved): tabled, NOT on the front.

Outputs: cost_pareto.csv, summary.json, fig_cost_pareto.png in --out.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"
DEFAULTS = {
    "r1": RUNS / "20261205T113854Z_run_experiments_baselines",
    "r6": RUNS / "20261205T065127Z_predict_kaggle",
    "u1": RUNS / "20261205T174713Z_predict_kaggle_u1",
    "r4": RUNS / "20261205T065127Z_ablation_e0_e9",
    "f2": RUNS / "20261205T125721Z_findings_f2_ext_source_dependence",
    "f4": RUNS / "20261205T125722Z_findings_f4_interpretability_cost",
    "r2": RUNS / "20261205T182126Z_run_experiments_prototypes_knn",
    "h2": ROOT / "results" / "findings" / "h2_full_pooled",
    # SK_ID_CURR/TARGET source for the label-free ablation OOF files
    "labels": RUNS / "20261205T174713Z_predict_kaggle_u1" / "kaggle_oof_predictions.csv",
}
OUT = ROOT / "results" / "findings" / "o10_cost_pareto_full"
HARDWARE = ("12th Gen Intel Core i7-12700, 20 logical / 12 physical cores, 39.65 GB RAM "
            "(run_meta.json env), Windows 11, Python 3.14. Shared machine: several full-data "
            "jobs ran concurrently, so wall-clock timings are noisy (see timing_noise_checks).")
FAMILY_STYLE = {  # fixed categorical order (dataviz reference palette), marker = 2nd encoding
    "R1 baselines": ("#257de0", "o"),
    "R6 Kaggle pipeline": ("#f47230", "s"),
    "U1 seed bag": ("#00b894", "D"),
    "R4 ablation": ("#f2a600", "^"),
    "F2/F4 findings": ("#ee7fac", "v"),
    "R2 prototypes": ("#008a17", "P"),
    "H2 imbalance (fold mean)": ("#6a4ce2", "X"),
}


# Selective direct labels (text, dx, dy in points); unlisted rows stay unlabelled.
LABELS = {
    "Logistic Regression (Top-20 Features)": ("LR top-20", 8, -14),
    "LightGBM (Top-80 Features)": ("LightGBM top-80", -30, 16),
    "XGBoost (Top-80 Features)": ("XGBoost top-80", 4, -22),
    "LightGBM tuned (U1) (Top-40 Features)": ("U1 top-40", 6, -18),
    "R6 lightgbm": ("LightGBM (default)", -70, 18),
    "R4 G1 E3 + shrinkage-LDA score": ("R4 G1 (300 trees)", 6, -26),
    "U1 u1_seed42": ("U1 seed 42", -8, -30),
    "U1 u1_bag3 (3-seed bag)": ("U1 3-seed bag", -20, 12),
    "R6 stacked (L2 LR on all R6 models)": ("R6 stack", -10, -18),
    "R6 hybrid": ("Hybrid prototype-GBDT", -120, 0),
    "R6 dual": ("Dual-manifold prototype", -128, -4),
    "Balanced Prototype supervised overlap_l2 K30": ("R2 balanced prototype", -118, 4),
    "F2 no_ext": ("no EXT_SOURCE", -78, -4),
    "F4 woe_oof": ("WoE scorecard", 6, -12),
}


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _pooled(y, p):
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    return float(roc_auc_score(y[ok], p[ok])), float(brier_score_loss(y[ok], p[ok])), int(ok.sum())


def _row(family, source, model, y=None, p=None, **kw):
    r = {"family": family, "source": str(source), "model": model}
    if y is not None:
        r["auroc_pooled_oof"], r["brier_pooled_oof"], r["n_oof"] = _pooled(y, p)
        r["auroc_kind"] = "pooled_oof"
    r.update(kw)
    return r


def load_r1(d, family="R1 baselines"):
    d = Path(d)
    fm = pd.read_csv(d / "fold_metrics.csv")
    rows = []
    for model, g in fm.groupby("model", sort=False):
        if g["fold"].nunique() != 5:
            continue
        oof_path = d / "oof" / f"{_slug(model)}.csv"
        if not oof_path.exists():
            continue
        oof = pd.read_csv(oof_path)
        rows.append(_row(
            family, d.name, model, oof["TARGET"], oof["PREDICTION"],
            auroc_fold_mean=float(g["AUROC"].mean()),
            fit_seconds_total=float(g["Fit_seconds"].sum()),
            inference_seconds_total=float(g["Inference_seconds"].sum()),
            time_definition="model.fit on prebuilt fold matrix, sum of 5 folds",
            time_source=f"{d.name}/fold_metrics.csv:Fit_seconds",
            metric_source=f"{d.name}/oof/{oof_path.name}:PREDICTION"))
    return rows


def load_r6(d, family="R6 Kaggle pipeline"):
    d = Path(d)
    t = pd.read_csv(d / "kaggle_fold_timings.csv")
    oof = pd.read_csv(d / "kaggle_oof_predictions.csv")
    feat_cols = ["encoder_fit_s", "preprocessor_fit_s", "transform_train_valid_s"]
    per_fold_feat = t.groupby("fold")[feat_cols].first().sum(axis=1)
    feat_total = float(per_fold_feat.sum())
    rows, fit_by_model = [], {}
    for model, g in t.groupby("model", sort=False):
        fit_by_model[model] = float(g["model_fit_s"].sum())
        rows.append(_row(
            family, d.name, f"R6 {model}", oof["TARGET"], oof[model],
            fit_seconds_total=fit_by_model[model],
            feature_seconds_total=feat_total,
            inference_seconds_total=float(g["valid_inference_s"].sum()),
            time_definition="FoldPipeline model.fit, sum of 5 folds; feature pipeline shared "
                            "by all R6 models (encoder+preprocessor+transform)",
            time_source=f"{d.name}/kaggle_fold_timings.csv:model_fit_s",
            metric_source=f"{d.name}/kaggle_oof_predictions.csv:{model}"))
    if "stacked" in oof.columns and fit_by_model:
        rows.append(_row(
            family, d.name, "R6 stacked (L2 LR on all R6 models)", oof["TARGET"], oof["stacked"],
            fit_seconds_total=float(sum(fit_by_model.values())),
            feature_seconds_total=feat_total,
            time_definition="sum of base-model fits (" + ",".join(fit_by_model) + "); "
                            "stacker fit not logged (LR on 5 columns, negligible)",
            time_source=f"{d.name}/kaggle_fold_timings.csv:model_fit_s (sum over models)",
            metric_source=f"{d.name}/kaggle_oof_predictions.csv:stacked"))
    return rows


def load_u1(d, family="U1 seed bag"):
    d = Path(d)
    fi = pd.read_csv(d / "fit_info.csv")
    oof = pd.read_csv(d / "kaggle_oof_predictions.csv")
    feat_total = float(fi.groupby("fold")["feature_seconds"].first().sum())
    rows = []
    for model, g in fi.groupby("model", sort=False):
        rows.append(_row(
            family, d.name, f"U1 {model}", oof["TARGET"], oof[model],
            fit_seconds_total=float(g["fit_seconds"].sum()),
            feature_seconds_total=feat_total,
            time_definition="inner-ES fit + refit, sum of 5 folds",
            time_source=f"{d.name}/fit_info.csv:fit_seconds",
            metric_source=f"{d.name}/kaggle_oof_predictions.csv:{model}"))
    bag = [c for c in oof.columns if c.endswith("_bag3") or c.startswith("u1_bag")]
    if bag:
        rows.append(_row(
            family, d.name, f"U1 {bag[0]} (3-seed bag)", oof["TARGET"], oof[bag[0]],
            fit_seconds_total=float(fi["fit_seconds"].sum()),
            feature_seconds_total=feat_total,
            time_definition="sum of the 3 seeds' fits (inner-ES fit + refit), 5 folds",
            time_source=f"{d.name}/fit_info.csv:fit_seconds (sum over seeds)",
            metric_source=f"{d.name}/kaggle_oof_predictions.csv:{bag[0]}"))
    return rows


def load_r4(d, labels, family="R4 ablation"):
    """``labels``: CSV with SK_ID_CURR, TARGET (ablation OOF files carry no label)."""
    d = Path(d)
    tab = pd.read_csv(d / "ablation_e0_e9.csv")
    timings = json.loads((d / "ablation_timings.json").read_text()) \
        if (d / "ablation_timings.json").exists() else {}
    rows = []
    for _, r in tab.iterrows():
        stage = str(r["stage"])
        oof_path = d / "oof" / f"ablation_{stage.lower()}.csv"
        if stage == "G0" or not oof_path.exists():  # G0 = E3 reference, not recomputed
            continue
        oof = pd.read_csv(oof_path)
        if "TARGET" not in oof.columns:
            lab = pd.read_csv(labels, usecols=["SK_ID_CURR", "TARGET"])
            oof = oof.merge(lab, on="SK_ID_CURR", how="left", validate="one_to_one")
            if oof["TARGET"].isna().any():
                raise KeyError(f"labels missing for {oof['TARGET'].isna().sum()} ablation rows")
        n_folds = int(r.get("n_folds", 5))
        fit_total = float(r["fit_seconds"]) * n_folds
        feat_total = float(r["feature_seconds"]) * n_folds
        if stage == "E9":  # stacker alone is ~0 s; it needs the E8 base models and features
            e8 = tab[tab["stage"] == "E8"]
            if len(e8):
                fit_total += float(e8["fit_seconds"].iloc[0]) * n_folds
                feat_total += float(e8["feature_seconds"].iloc[0]) * n_folds
        rows.append(_row(
            family, d.name, f"R4 {stage} {r['description']}", oof["TARGET"], oof["oof"],
            fit_seconds_total=fit_total,
            feature_seconds_total=feat_total,
            inference_seconds_total=float(r["inference_valid_seconds"]) * n_folds,
            rss_mb=float(r["rss_mb_max"]),
            memory_definition="process RSS right after the stage, max over folds (includes "
                              "the fold feature cache); whole-run peak working set "
                              f"{timings.get('process_peak_mb', float('nan')):.0f} MB",
            time_definition="fold-mean fit_seconds x n_folds (LightGBM, 300 trees; E8 = "
                            "LGBM+XGB+Cat; E9 = E8 base fits + stacker, E8 features); feature_seconds = cumulative "
                            "feature blocks for the stage",
            time_source=f"{d.name}/ablation_e0_e9.csv:fit_seconds,feature_seconds,rss_mb_max",
            metric_source=f"{d.name}/oof/{oof_path.name}:oof"))
    return rows


def load_findings(f2_dir, f4_dir, family="F2/F4 findings"):
    rows = []
    for d, arms, label in ((f2_dir, ["baseline", "no_ext"], "F2"),
                           (f4_dir, ["free_lgbm", "monotone_lgbm", "woe_oof", "lgbm_top30"], "F4")):
        if d is None or not Path(d).exists():
            continue
        d = Path(d)
        summ = json.loads((d / "summary.json").read_text())
        oof_path = next((d / "oof").glob("*.csv"))
        oof = pd.read_csv(oof_path)
        for arm in arms:
            if arm not in oof.columns or arm not in summ.get("fit_seconds", {}):
                continue
            rows.append(_row(
                family, d.name, f"{label} {arm}", oof["TARGET"], oof[arm],
                fit_seconds_total=float(summ["fit_seconds"][arm]),
                time_definition="fit + predict of the arm, sum of 5 folds (summary.json)",
                time_source=f"{d.name}/summary.json:fit_seconds.{arm}",
                metric_source=f"{d.name}/oof/{oof_path.name}:{arm}"))
    return rows


def load_h2(d, family="H2 imbalance (fold mean)"):
    d = Path(d)
    h = pd.read_csv(d / "h2_per_fold_long.csv")
    rows = []
    for arm, g in h.groupby("arm", sort=False):
        if g["fold"].nunique() != 5:
            continue
        rows.append(_row(
            family, d.name, f"H2 {arm}",
            auroc_fold_mean=float(g["auroc"].mean()),
            brier_fold_mean=float(g["brier"].mean()),
            auroc_kind="fold_mean (no per-row OOF saved)",
            fit_seconds_total=float(g["seconds"].sum()),
            time_definition="TWO LightGBM fits per arm (full + inner-80% for Platt) + scoring, "
                            "sum of 5 folds; not comparable 1:1 with other rows",
            time_source=f"{d.name}/h2_per_fold_long.csv:seconds",
            metric_source=f"{d.name}/h2_per_fold_long.csv:auroc,brier (fold mean)"))
    return rows


def pareto_front(time_s, score):
    """Boolean mask: no other point has time <= and score >= with at least one strict."""
    t = np.asarray(time_s, dtype=float); s = np.asarray(score, dtype=float)
    ok = np.isfinite(t) & np.isfinite(s)
    out = np.zeros(len(t), dtype=bool)
    for i in np.flatnonzero(ok):
        dom = ok & (t <= t[i]) & (s >= s[i]) & ((t < t[i]) | (s > s[i]))
        out[i] = not dom.any()
    return out


def build_table(paths):
    rows, skipped = [], {}
    loaders = [("r1", lambda: load_r1(paths["r1"])), ("r6", lambda: load_r6(paths["r6"])),
               ("u1", lambda: load_u1(paths["u1"])), ("r4", lambda: load_r4(paths["r4"], paths["labels"])),
               ("f2f4", lambda: load_findings(paths.get("f2"), paths.get("f4"))),
               ("r2", lambda: load_r1(paths["r2"], family="R2 prototypes")),
               ("h2", lambda: load_h2(paths["h2"]))]
    for key, fn in loaders:
        try:
            rows += fn()
        except (FileNotFoundError, KeyError, StopIteration, TypeError) as exc:
            skipped[key] = f"{type(exc).__name__}: {exc}"
    tab = pd.DataFrame(rows)
    for c in ("auroc_pooled_oof", "brier_pooled_oof", "auroc_fold_mean", "fit_seconds_total",
              "feature_seconds_total", "rss_mb"):
        if c not in tab.columns:
            tab[c] = np.nan
    pooled = tab["auroc_kind"].eq("pooled_oof")
    tab["fit_hours_total"] = tab["fit_seconds_total"] / 3600
    tab["on_pareto_auroc"] = False
    tab.loc[pooled, "on_pareto_auroc"] = pareto_front(
        tab.loc[pooled, "fit_seconds_total"], tab.loc[pooled, "auroc_pooled_oof"])
    tab["on_pareto_brier"] = False
    tab.loc[pooled, "on_pareto_brier"] = pareto_front(
        tab.loc[pooled, "fit_seconds_total"], -tab.loc[pooled, "brier_pooled_oof"])
    return tab.sort_values("fit_seconds_total").reset_index(drop=True), skipped


def timing_noise_checks(tab):
    """Same model timed in two runs -> spread of wall-clock on the shared machine."""
    checks = []
    def get(model):
        m = tab[tab["model"] == model]
        return m.iloc[0] if len(m) else None
    for a, b, why in [("LightGBM tuned (U1) (All Features)", "U1 u1_seed42",
                       "same U1 config/seed; R1 vs U1 Kaggle run"),
                      ("LightGBM (All Features)", "R6 lightgbm",
                       "same default LightGBM; R1 vs R6"),
                      ("F2 baseline", "F4 free_lgbm",
                       "identical model and OOF (F2/F4 share the baseline); separate timings")]:
        ra, rb = get(a), get(b)
        if ra is None or rb is None:
            continue
        checks.append({"a": a, "b": b, "why": why,
                       "fit_seconds_a": float(ra["fit_seconds_total"]),
                       "fit_seconds_b": float(rb["fit_seconds_total"]),
                       "ratio_a_over_b": float(ra["fit_seconds_total"] / rb["fit_seconds_total"]),
                       "auroc_a": float(ra["auroc_pooled_oof"]),
                       "auroc_b": float(rb["auroc_pooled_oof"])})
    return checks


def plot(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=200)
    for fam, (color, marker) in FAMILY_STYLE.items():
        g = tab[tab["family"] == fam]
        if g.empty:
            continue
        pooled = g["auroc_kind"].eq("pooled_oof")
        y = np.where(pooled, g["auroc_pooled_oof"], g["auroc_fold_mean"])
        hollow = fam.startswith("H2")
        ax.scatter(g["fit_seconds_total"], y, s=46, marker=marker,
                   facecolors="none" if hollow else color, edgecolors=color if hollow else "white",
                   linewidths=1.4 if hollow else 0.8, label=fam, zorder=3)
    front = tab[tab["on_pareto_auroc"]].sort_values("fit_seconds_total")
    ax.step(front["fit_seconds_total"], front["auroc_pooled_oof"], where="post",
            color="#191919", lw=1.2, ls="--", zorder=2, label="Pareto front (pooled OOF rows)")
    for _, r in tab.iterrows():
        if r["model"] not in LABELS:
            continue
        text, dx, dy = LABELS[r["model"]]
        y = r["auroc_pooled_oof"] if r["auroc_kind"] == "pooled_oof" else r["auroc_fold_mean"]
        ax.annotate(text, (r["fit_seconds_total"], y), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7, color="#191919",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5))
    ax.set_xscale("log")
    ax.set_xlabel("Model fit time, sum over 5 folds (seconds, log scale)")
    ax.set_ylabel("AUROC (pooled OOF; H2 = fold mean)")
    lo = np.nanmin(np.where(tab["auroc_kind"].eq("pooled_oof"), tab["auroc_pooled_oof"],
                            tab["auroc_fold_mean"]))
    ax.set_ylim(max(0.5, lo - 0.01), None)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Compute cost vs AUROC, full data (307,511 rows, 5 folds)", fontsize=11,
                 loc="left", color="#191919")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.text(0.01, 0.005, "Timings: i7-12700 (20 logical CPUs), 40 GB RAM, shared machine with "
             "concurrent jobs; model fit only (feature pipeline excluded).", fontsize=6.5,
             color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=Path, default=v)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    paths = {k: getattr(a, k) for k in DEFAULTS}
    tab, skipped = build_table(paths)
    a.out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(a.out / "cost_pareto.csv", index=False)
    plot(tab, a.out / "fig_cost_pareto.png")
    pooled = tab[tab["auroc_kind"].eq("pooled_oof")]
    best = pooled.loc[pooled["auroc_pooled_oof"].idxmax()] if len(pooled) else None
    summary = {
        "finding": "O10 compute cost vs performance (Pareto)",
        "hardware": HARDWARE,
        "inputs": {k: str(v) for k, v in paths.items()},
        "skipped_sources": skipped,
        "n_rows": int(len(tab)), "n_pooled_rows": int(len(pooled)),
        "pareto_front_auroc": tab.loc[tab["on_pareto_auroc"],
                                      ["model", "fit_seconds_total", "auroc_pooled_oof",
                                       "brier_pooled_oof"]].to_dict("records"),
        "pareto_front_brier": tab.loc[tab["on_pareto_brier"],
                                      ["model", "fit_seconds_total", "brier_pooled_oof"]
                                      ].to_dict("records"),
        "best_auroc": None if best is None else {
            "model": best["model"], "auroc": float(best["auroc_pooled_oof"]),
            "fit_seconds_total": float(best["fit_seconds_total"])},
        "timing_noise_checks": timing_noise_checks(tab),
        "caveats": [
            "fit_seconds are wall-clock on a shared machine with up to 3-4 concurrent full-data "
            "jobs; the same model timed in two runs differs by up to the ratios in "
            "timing_noise_checks. Read the x axis to within a factor of ~2-3.",
            "Time = model fit only; feature engineering (shared, ~1e3-1e4 s) is excluded and "
            "listed separately where logged (feature_seconds_total).",
            "n_jobs differs by run (R1 6, R6 config.yaml 4, U1 4, R4 4, F2/F4 4), so the R1-vs-R6 "
            "and R1-vs-U1 timing_noise_checks mix concurrency noise with an n_jobs difference.",
            "R1 rows are fitted on a prebuilt fold matrix (feature build not logged per model), "
            "while R6/U1 feature pipelines cost 2,274 s / 5,231 s over 5 folds; the cheap R1 "
            "top-k points therefore look cheaper end-to-end than they are.",
            "Pooled OOF AUROC penalises models whose score scale drifts across folds (e.g. R2 "
            "balanced prototype: pooled vs fold-mean differ; see auroc_fold_mean).",
            "Peak memory is logged only by R4 (rss_mb, process_peak_mb); other runs did not "
            "log memory.",
            "H2 rows: fold-mean AUROC (no per-row OOF saved) and seconds cover two fits; tabled "
            "and plotted hollow, excluded from the Pareto front.",
            "R2 is still running: only models with all 5 folds in fold_metrics.csv are included.",
        ],
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                        encoding="utf-8")
    cols = ["model", "fit_seconds_total", "auroc_pooled_oof", "brier_pooled_oof",
            "on_pareto_auroc"]
    print(tab[cols].to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("skipped_sources", "best_auroc",
                                              "timing_noise_checks")}, indent=1, default=str))
    return summary


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
