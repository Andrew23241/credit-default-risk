"""Pilot F3: Mondrian (class-conditional) split-conformal reject option.

Single outer fold (fold 1) of a 20% stratified sample; cached E2 encoder matrices.
  * Baseline LightGBM (project config, seed 42) fitted on fold-1 outer-train rows.
  * The fold-1 outer VALIDATION rows are split 50/50 stratified into a calibration half
    and an evaluation half; repeated for 20 random splits (seeds 42..61). Split 0 (seed 42)
    is the "primary" split.
  * Nonconformity s(x, c) = 1 - p(c | x). Per class c, calibration scores of rows with
    y = c give a conformal p-value  pv_c(x) = (#{s_i >= s(x, c)} + 1) / (n_c + 1);
    c is in the prediction set iff pv_c(x) > alpha. This gives class-conditional coverage
    >= 1 - alpha (marginal over calibration draws).
  * Set {0} -> auto-approve, {1} -> auto-reject, {0,1} -> manual review, {} -> empty.
  * Plain-threshold baselines, with thresholds set from CALIBRATION-half score quantiles:
      (a) matched: approve the lowest a% / reject the highest r% where a, r are the
          conformal approve/reject shares on the calibration half;
      (b) symmetric: auto-decide bottom X/2% and top X/2%, X = conformal singleton share.

The conformal wrapper does not change the scores, so the AUROC of the "variant" equals the
baseline's by construction (DeLong delta is identically 0); the baseline AUROC and its
DeLong self-comparison are reported only for protocol completeness.

Single-fold 20% numbers are noisy: this is a cost/benefit pilot, not a result.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.metrics import calculate_metrics, delong_test  # noqa: E402

N_JOBS = 4
SAMPLE_FRAC = 0.2
FOLD = 1
ALPHAS = [0.05, 0.10, 0.20]
N_SPLITS = 20


def stratified_half(y, seed):
    rng = np.random.default_rng(seed)
    cal = np.zeros(len(y), dtype=bool)
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        cal[idx[: len(idx) // 2]] = True
    return cal


def conformal_pvalues(p_cal, y_cal, p_new):
    """Mondrian p-values for classes 0 and 1; returns array (n_new, 2)."""
    out = np.empty((len(p_new), 2))
    for c in (0, 1):
        prob_c_cal = p_cal[y_cal == c] if c == 1 else 1 - p_cal[y_cal == c]
        s_cal = np.sort(1 - prob_c_cal)
        s_new = 1 - (p_new if c == 1 else 1 - p_new)
        n_ge = len(s_cal) - np.searchsorted(s_cal, s_new, side="left")
        out[:, c] = (n_ge + 1) / (len(s_cal) + 1)
    return out


def decision_stats(y, approve, reject, review, empty=None):
    n = len(y)
    n_app, n_rej = int(approve.sum()), int(reject.sum())
    def_app = int(y[approve].sum())
    nondef_rej = int((y[reject] == 0).sum())
    auto = n_app + n_rej
    row = {
        "share_singleton": auto / n,
        "share_approve": n_app / n,
        "share_reject": n_rej / n,
        "share_review": float(review.sum()) / n,
        "default_rate_approved": def_app / n_app if n_app else np.nan,
        "n_defaulters_approved": def_app,
        "share_of_defaulters_approved": def_app / max(int(y.sum()), 1),
        "nondefault_rate_rejected": nondef_rej / n_rej if n_rej else np.nan,
        "auto_error_rate": (def_app + nondef_rej) / auto if auto else np.nan,
    }
    if empty is not None:
        row["share_empty"] = float(empty.sum()) / n
    return row


def conformal_eval(p_cal, y_cal, p_ev, y_ev, alpha):
    pv = conformal_pvalues(p_cal, y_cal, p_ev)
    in0, in1 = pv[:, 0] > alpha, pv[:, 1] > alpha
    approve, reject = in0 & ~in1, in1 & ~in0
    review, empty = in0 & in1, ~in0 & ~in1
    row = decision_stats(y_ev, approve, reject, review, empty)
    row["coverage_class0"] = float(in0[y_ev == 0].mean())
    row["coverage_class1"] = float(in1[y_ev == 1].mean())
    row["coverage_marginal"] = float(np.where(y_ev == 1, in1, in0).mean())
    # shares on calibration half (in-sample, used only to set threshold-baseline quantiles)
    pv_cal = conformal_pvalues(p_cal, y_cal, p_cal)
    c0, c1 = pv_cal[:, 0] > alpha, pv_cal[:, 1] > alpha
    a_cal, r_cal = float((c0 & ~c1).mean()), float((c1 & ~c0).mean())
    # implied score thresholds on eval half (conformal is monotone in p)
    row["max_p_approved"] = float(p_ev[approve].max()) if approve.any() else np.nan
    row["min_p_rejected"] = float(p_ev[reject].min()) if reject.any() else np.nan
    return row, a_cal, r_cal


def threshold_eval(p_cal, p_ev, y_ev, a_share, r_share):
    lo = np.quantile(p_cal, a_share) if a_share > 0 else -np.inf
    hi = np.quantile(p_cal, 1 - r_share) if r_share > 0 else np.inf
    approve = p_ev <= lo
    reject = (p_ev > hi) & ~approve
    review = ~approve & ~reject
    return decision_stats(y_ev, approve, reject, review)


def main():
    t0 = time.perf_counter()
    run_dir = pilot_run_dir("f3_conformal_reject", SAMPLE_FRAC,
                            args={"fold": FOLD, "alphas": ALPHAS, "n_splits": N_SPLITS})
    frame, y, splits = load_sample(SAMPLE_FRAC)
    enc = encoded_fold(frame, y, splits, fold=FOLD, sample_frac=SAMPLE_FRAC)
    ytr, yva = y[enc["train_idx"]], y[enc["valid_idx"]]
    print(f"train {enc['train'].shape}, valid {enc['valid'].shape}, valid pos rate {yva.mean():.4f}")

    fit_start = time.perf_counter()
    model = baseline_lgbm(n_jobs=N_JOBS)
    model.fit(enc["train"], ytr)
    p = model.predict_proba(enc["valid"])[:, 1]
    fit_seconds = time.perf_counter() - fit_start
    base_metrics = calculate_metrics(yva, p)
    print(f"baseline LightGBM fold-1 valid AUROC {base_metrics['AUROC']:.4f} ({fit_seconds:.1f}s)")

    rows = []
    eval_aucs = []
    for k in range(N_SPLITS):
        cal = stratified_half(yva, SEED + k)
        p_cal, y_cal, p_ev, y_ev = p[cal], yva[cal], p[~cal], yva[~cal]
        eval_aucs.append(calculate_metrics(y_ev, p_ev)["AUROC"])
        for alpha in ALPHAS:
            conf, a_cal, r_cal = conformal_eval(p_cal, y_cal, p_ev, y_ev, alpha)
            rows.append({"split": k, "alpha": alpha, "method": "conformal_mondrian", **conf})
            rows.append({"split": k, "alpha": alpha, "method": "threshold_matched",
                         **threshold_eval(p_cal, p_ev, y_ev, a_cal, r_cal)})
            x = a_cal + r_cal
            rows.append({"split": k, "alpha": alpha, "method": "threshold_symmetric",
                         **threshold_eval(p_cal, p_ev, y_ev, x / 2, x / 2)})
    df = pd.DataFrame(rows)
    df.to_csv(Path(run_dir) / "per_split.csv", index=False)

    metric_cols = [c for c in df.columns if c not in ("split", "alpha", "method")]
    agg = df.groupby(["method", "alpha"])[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(Path(run_dir) / "summary_by_alpha.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    show = ["share_singleton", "share_approve", "share_reject", "share_review", "share_empty",
            "coverage_class0", "coverage_class1", "default_rate_approved",
            "n_defaulters_approved", "nondefault_rate_rejected", "auto_error_rate"]
    for m in ["conformal_mondrian", "threshold_matched", "threshold_symmetric"]:
        sub = agg[agg.method == m]
        print(f"\n=== {m} (mean / std over {N_SPLITS} splits; eval half n={int((~cal).sum())}) ===")
        for _, r in sub.iterrows():
            parts = [f"{c}={r[c + '_mean']:.4f}+-{r[c + '_std']:.4f}"
                     for c in show if c + "_mean" in r and not pd.isna(r[c + "_mean"])]
            print(f"alpha={r['alpha']}: " + ", ".join(parts))

    # primary split (seed 42) DeLong self-comparison, protocol completeness only
    cal0 = stratified_half(yva, SEED)
    dl = delong_test(yva[~cal0], p[~cal0], p[~cal0])

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conf_agg = agg[agg.method == "conformal_mondrian"].sort_values("alpha")
    al = conf_agg["alpha"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ink, ink2 = "#191919", "#666666"
    ax = axes[0]
    for col, lab, color, mk in [("coverage_class0", "Coverage, non-defaulters (y=0)", "#257de0", "o"),
                                ("coverage_class1", "Coverage, defaulters (y=1)", "#f47230", "s")]:
        ax.errorbar(al, conf_agg[col + "_mean"], yerr=conf_agg[col + "_std"], color=color,
                    marker=mk, markersize=8, lw=2, capsize=4, label=lab)
    ax.plot(al, 1 - al, color=ink2, ls="--", lw=1.2, label="Target 1 - alpha")
    ax.set_title("Per-class coverage vs alpha", color=ink)
    ax.set_ylabel("Coverage (eval half)")
    ax2 = axes[1]
    for col, lab, color, mk in [("share_singleton", "Singleton (auto decision)", "#257de0", "o"),
                                ("share_review", "{0,1} (manual review)", "#f47230", "s"),
                                ("share_empty", "Empty set", "#00b894", "^")]:
        ax2.errorbar(al, conf_agg[col + "_mean"], yerr=conf_agg[col + "_std"], color=color,
                     marker=mk, markersize=8, lw=2, capsize=4, label=lab)
    ax2.set_title("Prediction-set shares vs alpha", color=ink)
    ax2.set_ylabel("Share of eval-half applicants")
    for a in axes:
        a.set_xlabel("alpha")
        a.set_xticks(ALPHAS)
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=9)
    fig.suptitle(f"F3 pilot: Mondrian conformal, LightGBM, fold 1 of 20% sample; mean +- std over "
                 f"{N_SPLITS} cal/eval splits (noisy pilot)", fontsize=10, color=ink)
    fig.tight_layout()
    fig_path = Path(run_dir) / "conformal_vs_alpha.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = {
        "pilot": "F3 conformal reject option",
        "note": "single-fold 20% sample, noisy; conformal wrapper leaves scores unchanged so "
                "variant AUROC == baseline AUROC (DeLong delta 0 by construction)",
        "fold": FOLD, "sample_frac": SAMPLE_FRAC, "n_train": int(len(ytr)),
        "n_valid": int(len(yva)), "n_eval_half": int((~cal0).sum()),
        "n_eval_half_pos": int(yva[~cal0].sum()),
        "baseline_valid_metrics": base_metrics,
        "baseline_eval_half_auroc_mean": float(np.mean(eval_aucs)),
        "baseline_eval_half_auroc_std": float(np.std(eval_aucs, ddof=1)),
        "delong_primary_split_self": dl,
        "fit_seconds": fit_seconds,
        "conformal_and_threshold_by_alpha": agg.to_dict(orient="records"),
        "figure": str(fig_path),
        "total_seconds": time.perf_counter() - t0,
    }
    write_summary(run_dir, summary)
    print(f"\nrun_dir: {run_dir}\ntotal seconds {time.perf_counter() - t0:.1f}")


if __name__ == "__main__":
    main()
