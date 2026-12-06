"""I7: metric choice under class imbalance -- ANALYSIS ONLY (no training).

Input: saved OOF predictions only.
  * U1 3-seed bag: results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv
    (columns TARGET, fold, u1_bag3);
  * optional R1 baselines (``--r1-dir``): results/runs/20261205T113854Z_run_experiments_baselines/
    oof/<model>_all_features.csv (columns TARGET, PREDICTION, fold), for a richer ranking.

Trivial baselines (all "cross-fitted": anything learned for outer fold k uses folds != k only):
  * all_negative        -- p = 0 for everyone, predicts "no default" for all;
  * prior_constant      -- p = default rate of the other 4 folds (0.5 threshold -> all negative);
  * random_uniform      -- p ~ U(0, 1) (fixed seed), thresholded at 0.5;
  * random_at_prior_rate-- same random scores, flagging the other-fold default rate as positive.

Real models are scored at two thresholds: the default 0.5 and a cross-fitted F1 threshold
(src.metrics.choose_threshold(rule='f1') on the other 4 folds' OOF, applied to fold k).

Metrics per row: accuracy, balanced accuracy, AUROC, PR-AUC (average precision; no-skill =
prevalence), F1, MCC, precision, sensitivity, specificity, Brier, Brier skill score (vs the
prior_constant row), log loss (probabilities clipped to [1e-15, 1-1e-15]; the all_negative
row's log loss is therefore driven by the clip, see caveat in summary.json). Rows are ranked by
accuracy, MCC and AUROC to show how accuracy puts a trivial model near the top.

Figure: fig_metric_choice.png -- ROC and precision-recall curves of u1_bag3 with their
no-skill lines (diagonal; horizontal at the prevalence) and the 0.5 / F1 operating points.

No calendar dates. data/raw untouched. Output: results/findings/i7_metric_choice_full/<UTC stamp>/.

Run:
  .venv/Scripts/python.exe scripts/findings/i7_metric_choice.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             roc_curve)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import choose_threshold  # noqa: E402  (read-only import)

U1_OOF = ROOT / "results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv"
R1_OOF_DIR = ROOT / "results/runs/20261205T113854Z_run_experiments_baselines/oof"
R1_MODELS = ("logistic_regression", "lightgbm", "xgboost", "catboost", "lightgbm_tuned_u1")
EPS = 1e-15
METRICS = ("accuracy", "balanced_accuracy", "AUROC", "PR_AUC", "F1", "MCC", "precision",
           "sensitivity", "specificity", "brier", "brier_skill", "log_loss", "positive_rate")


# ----------------------------------------------------------------------------- metrics
def hard_metrics(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(bool)
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    tn = float(np.sum(~pred & (y == 0)))
    fn = float(np.sum(~pred & (y == 1)))
    n = tp + fp + tn + fn
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0  # sklearn convention: 0 if undefined
    return {"accuracy": (tp + tn) / n, "balanced_accuracy": (sens + spec) / 2,
            "F1": 0.0 if np.isnan(f1) else f1, "MCC": float(mcc), "precision": prec,
            "sensitivity": sens, "specificity": spec, "positive_rate": (tp + fp) / n,
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


def prob_metrics(y, p):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    pc = np.clip(p, EPS, 1 - EPS)
    constant = np.ptp(p) == 0
    return {"AUROC": 0.5 if constant else float(roc_auc_score(y, p)),
            "PR_AUC": float(y.mean()) if constant else float(average_precision_score(y, p)),
            "brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))}


# ----------------------------------------------------------------------------- cross-fitting
def crossfit_prior(y, fold):
    out = np.empty(len(y), dtype=np.float64)
    for k in np.unique(fold):
        out[fold == k] = y[fold != k].mean()
    return out


def crossfit_f1_threshold(y, p, fold):
    """Per-row threshold: F1-optimal on the other folds' OOF predictions."""
    thr = np.empty(len(y), dtype=np.float64)
    per_fold = {}
    for k in np.unique(fold):
        t = choose_threshold(y[fold != k], p[fold != k], rule="f1")
        thr[fold == k] = t
        per_fold[int(k)] = float(t)
    return thr, per_fold


def crossfit_rate_threshold(p, rate_rows, fold):
    """Flag the top ``rate`` share of scores, rate/threshold from other folds' scores."""
    thr = np.empty(len(p), dtype=np.float64)
    for k in np.unique(fold):
        m = fold == k
        thr[m] = np.quantile(p[~m], 1 - rate_rows[m][0])
    return thr


def row(name, kind, threshold_rule, y, p, pred, extra=None):
    r = {"model": name, "kind": kind, "threshold_rule": threshold_rule}
    r.update(prob_metrics(y, p))
    r.update(hard_metrics(y, pred))
    if extra:
        r.update(extra)
    return r


def build_table(y, fold, models, seed=0):
    """models: dict name -> OOF probability array (real models)."""
    y = np.asarray(y).astype(int)
    fold = np.asarray(fold)
    rows, thresholds = [], {}
    prior = crossfit_prior(y, fold)
    zeros = np.zeros(len(y))
    rows.append(row("all_negative", "trivial", "none (always 0)", y, zeros, zeros > 0))
    rows.append(row("prior_constant", "trivial", "0.5", y, prior, prior >= 0.5))
    rnd = np.random.default_rng(seed).random(len(y))
    rows.append(row("random_uniform", "trivial", "0.5", y, rnd, rnd >= 0.5))
    rthr = crossfit_rate_threshold(rnd, prior, fold)
    rows.append(row("random_at_prior_rate", "trivial", "top prior-rate (cross-fitted)", y, rnd,
                    rnd >= rthr))
    for name, p in models.items():
        p = np.asarray(p, dtype=np.float64)
        rows.append(row(name, "model", "0.5", y, p, p >= 0.5, {"threshold_mean": 0.5}))
        thr, per_fold = crossfit_f1_threshold(y, p, fold)
        thresholds[name] = per_fold
        rows.append(row(name, "model", "F1 (cross-fitted)", y, p, p >= thr,
                        {"threshold_mean": float(np.mean(list(per_fold.values())))}))
    df = pd.DataFrame(rows)
    ref = df.loc[df["model"] == "prior_constant", "brier"].iloc[0]
    df["brier_skill"] = 1 - df["brier"] / ref
    for m, asc in (("accuracy", False), ("MCC", False), ("AUROC", False)):
        df[f"rank_{m}"] = df[m].rank(ascending=asc, method="min").astype(int)
    return df, thresholds


# ----------------------------------------------------------------------------- figure
def make_figure(y, p, thr_f1, path, label="U1 (3-seed bag, OOF)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, grey, ink, ink2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
    y = np.asarray(y).astype(int)
    prev = y.mean()
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax in axes:
        ax.grid(color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grey)
        ax.tick_params(colors=ink2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    a = axes[0]
    a.plot(fpr, tpr, color=blue, lw=2, label=f"{label}: AUROC = {auc:.4f}")
    a.plot([0, 1], [0, 1], ls="--", color=grey, lw=1.5, label="no skill: AUROC = 0.5")
    a.set_xlabel("False positive rate (1 - specificity)", color=ink)
    a.set_ylabel("True positive rate (sensitivity)", color=ink)
    a.set_title("ROC curve", color=ink, loc="left")
    b = axes[1]
    b.plot(rec, prec, color=blue, lw=2, label=f"{label}: PR-AUC = {ap:.4f}")
    b.axhline(prev, ls="--", color=grey, lw=1.5, label=f"no skill: PR-AUC = prevalence = {prev:.4f}")
    b.set_xlabel("Recall (sensitivity)", color=ink)
    b.set_ylabel("Precision", color=ink)
    b.set_title("Precision-recall curve", color=ink, loc="left")
    # operating points: 0.5 and cross-fitted F1 threshold
    for t_arr, name, col, mk in ((np.full(len(y), 0.5), "threshold 0.5", orange, "o"),
                                 (thr_f1, "F1 threshold (cross-fitted)", ink, "s")):
        h = hard_metrics(y, p >= t_arr)
        a.plot(1 - h["specificity"], h["sensitivity"], mk, ms=8, color=col,
               markeredgecolor="white", markeredgewidth=1.5, label=name)
        if h["TP"] + h["FP"]:
            b.plot(h["sensitivity"], h["precision"], mk, ms=8, color=col,
                   markeredgecolor="white", markeredgewidth=1.5, label=name)
    for ax in axes:
        ax.legend(loc="lower right" if ax is a else "upper right", frameon=False, fontsize=8.5,
                  labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def check_folds(df):
    from scripts.findings.d1_seed_rashomon_full import check_folds as _cf
    return _cf(df)


def load_models(oof_path, r1_dir):
    u1 = pd.read_csv(oof_path)
    base = u1[["SK_ID_CURR", "TARGET", "fold"]].copy()
    models = {"u1_bag3": u1["u1_bag3"].to_numpy()}
    sources = {"u1_bag3": f"{oof_path}:u1_bag3"}
    if r1_dir:
        for m in R1_MODELS:
            f = Path(r1_dir) / f"{m}_all_features.csv"
            if not f.exists():
                continue
            r = pd.read_csv(f, usecols=["SK_ID_CURR", "TARGET", "fold", "PREDICTION"])
            r = base[["SK_ID_CURR"]].merge(r, on="SK_ID_CURR", how="left")
            if r["PREDICTION"].isna().any() or not np.array_equal(
                    r["TARGET"].astype(int).to_numpy(), base["TARGET"].astype(int).to_numpy()) \
                    or not np.array_equal(r["fold"].to_numpy(), base["fold"].to_numpy()):
                raise ValueError(f"R1 OOF {f} does not align with U1 OOF (ids/target/fold)")
            models[f"r1_{m}"] = r["PREDICTION"].to_numpy()
            sources[f"r1_{m}"] = f"{f}:PREDICTION"
    return base, models, sources


def to_markdown(df):
    cols = ["model", "threshold_rule", "accuracy", "rank_accuracy", "balanced_accuracy", "AUROC",
            "PR_AUC", "F1", "MCC", "rank_MCC", "brier", "brier_skill", "log_loss",
            "positive_rate"]
    d = df[cols].copy()
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.to_list()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--oof", default=str(U1_OOF))
    ap.add_argument("--r1-dir", default=str(R1_OOF_DIR), help="'' to skip R1 baselines")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "findings"))
    ap.add_argument("--skip-fold-check", action="store_true", help="tests only")
    args = ap.parse_args(argv)
    t0 = time.time()
    out = Path(args.out) if args.out else (
        Path(args.out_root) / "i7_metric_choice_full" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True, exist_ok=True)

    base, models, sources = load_models(args.oof, args.r1_dir)
    if not args.skip_fold_check:
        check_folds(base)
    y = base["TARGET"].astype(int).to_numpy()
    fold = base["fold"].to_numpy()
    df, thresholds = build_table(y, fold, models, seed=args.seed)
    df.to_csv(out / "metric_table.csv", index=False)
    (out / "metric_table.md").write_text(to_markdown(df), encoding="utf-8")

    p = models["u1_bag3"]
    thr_rows = np.empty(len(y))
    for k, t in thresholds["u1_bag3"].items():
        thr_rows[fold == k] = t
    make_figure(y, p, thr_rows, out / "fig_metric_choice.png")

    u = df[df["model"] == "u1_bag3"].set_index("threshold_rule")
    triv = df[df["kind"] == "trivial"].set_index("model")
    summary = {
        "n": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean()),
        "sources": sources, "seed_random": args.seed,
        "u1_f1_thresholds_by_fold": thresholds["u1_bag3"],
        "u1_accuracy_at_0.5": float(u.loc["0.5", "accuracy"]),
        "u1_accuracy_at_f1": float(u.loc["F1 (cross-fitted)", "accuracy"]),
        "u1_f1_at_0.5": float(u.loc["0.5", "F1"]),
        "u1_f1_at_f1": float(u.loc["F1 (cross-fitted)", "F1"]),
        "u1_sensitivity_at_0.5": float(u.loc["0.5", "sensitivity"]),
        "u1_sensitivity_at_f1": float(u.loc["F1 (cross-fitted)", "sensitivity"]),
        "all_negative_accuracy": float(triv.loc["all_negative", "accuracy"]),
        "all_negative_rank_accuracy": int(triv.loc["all_negative", "rank_accuracy"]),
        "n_rows_ranked": int(len(df)),
        "caveats": [
            "all_negative log loss depends on the 1e-15 probability clip (true value is infinite).",
            "MCC is set to 0 when undefined (no predicted positives), as in sklearn.",
            "Threshold-free metrics (AUROC, PR-AUC, Brier, log loss) are identical for a "
            "model's 0.5 and F1 rows; only hard-label metrics differ.",
            "R1 baselines are the R1 run's OOF (same folds); their probabilities may be "
            "differently calibrated, which moves their 0.5-threshold accuracy.",
        ],
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(to_markdown(df))
    print(json.dumps({k: v for k, v in summary.items() if k != "caveats"}, indent=2))
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
