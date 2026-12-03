"""Post-hoc significance, fairness, business-impact, and case analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from tqdm.auto import tqdm

from .folds import fold_assignment
from .metrics import calculate_metrics
from .results_log import RunContext, slugify

DEFAULT_OOF_DIR = Path("results/oof_predictions")


def _ordered_prediction_files(paths):
    def rank(path):
        stem = slugify(path.stem)
        if stem == "hybrid_prototype_gbdt_oof_stack":
            return 0
        if stem == "dual_manifold_prototype_oof_calibrated":
            return 1
        if stem.startswith("lightgbm") and "all_features" in stem:
            return 2
        if stem == "lightgbm_internal_only":
            return 3
        return 4

    return sorted(paths, key=lambda path: (rank(path), path.stem))


def _read_application_columns(columns):
    path = Path("data/raw/application_train.csv")
    if not path.is_file():
        raise FileNotFoundError(f"Post-hoc audits require real application data: {path}")
    available = pd.read_csv(path, nrows=0).columns
    selected = [column for column in columns if column in available]
    return pd.read_csv(path, usecols=selected)


def _bootstrap_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(a) - np.asarray(b)
    if len(diff) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    means = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(200)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def compute_statistical_significance(oof_dir=DEFAULT_OOF_DIR, ctx=None):
    """Paired fold-level tests between named models.

    Model identity is the slug of the OOF file stem (so "LightGBM (All Features)" matches
    lightgbm_all_features.csv). Fold metrics are written to posthoc_fold_metrics.csv in the
    run dir -- results/fold_metrics.csv (written by run_experiments) is never overwritten.
    Files whose row set differs from the reference file are refused and listed in
    posthoc_excluded_files.csv instead of being skipped silently; a requested comparison
    whose model is missing is reported with status "missing".
    """
    ctx = ctx or RunContext("posthoc", sample_frac=1.0, smoke=False)
    oof_dir = Path(oof_dir)
    predictions = sorted(oof_dir.glob("*.csv"))
    if not predictions:
        pd.DataFrame().to_csv(ctx.path("statistical_significance.csv"), index=False)
        return
    reference = pd.read_csv(predictions[0], usecols=["SK_ID_CURR", "TARGET"])
    y = reference["TARGET"].to_numpy()
    # Fold labels come from the fixed data/processed/folds.csv (joined on SK_ID_CURR).
    fold_of_row = fold_assignment(reference)
    folds = [(np.flatnonzero(fold_of_row != k), np.flatnonzero(fold_of_row == k)) for k in range(1, 6)]
    reconstructed = []
    excluded = []
    for path in tqdm(predictions, desc="Post-hoc prediction files", unit="model"):
        prediction = pd.read_csv(path)
        if len(prediction) != len(y) or not np.array_equal(
                prediction["SK_ID_CURR"].to_numpy(), reference["SK_ID_CURR"].to_numpy()):
            excluded.append({"file": path.name, "rows": len(prediction),
                             "reference_rows": len(y),
                             "reason": "row set differs from reference OOF file"})
            print(f"[WARN] post-hoc refuses {path.name}: {len(prediction)} rows vs "
                  f"{len(y)} in {predictions[0].name}")
            continue
        for fold_number, (_, test) in enumerate(folds, start=1):
            metrics = calculate_metrics(y[test], prediction["PREDICTION"].to_numpy()[test])
            reconstructed.append({"model": slugify(path.stem), "file": path.name,
                                  "fold": fold_number, **metrics})
    fold_metrics = pd.DataFrame(reconstructed)
    fold_metrics.to_csv(ctx.path("posthoc_fold_metrics.csv"), index=False)
    pd.DataFrame(excluded, columns=["file", "rows", "reference_rows", "reason"]).to_csv(
        ctx.path("posthoc_excluded_files.csv"), index=False)
    candidates = [
        ("LightGBM Internal Only", "LightGBM +All 3 External Sources"),
        ("Dual-Manifold Prototype OOF-Calibrated", "LightGBM (All Features)"),
        ("Hybrid Prototype-GBDT OOF Stack", "LightGBM (All Features)"),
    ]
    rows = []
    for left_name, right_name in candidates:
        left = fold_metrics.loc[fold_metrics["model"] == slugify(left_name)] if len(fold_metrics) else fold_metrics
        right = fold_metrics.loc[fold_metrics["model"] == slugify(right_name)] if len(fold_metrics) else fold_metrics
        if left.empty or right.empty:
            missing = [name for name, part in ((left_name, left), (right_name, right)) if part.empty]
            print(f"[WARN] comparison {left_name} vs. {right_name}: missing {missing}")
            rows.append({"Comparison": f"{left_name} vs. {right_name}",
                         "Status": "missing: " + "; ".join(missing)})
            continue
        common = left.merge(right, on="fold", suffixes=("_left", "_right"))
        if len(common) < 2:
            rows.append({"Comparison": f"{left_name} vs. {right_name}",
                         "Status": f"only {len(common)} paired folds"})
            continue
        for metric_name in ("AUROC", "PR-AUC", "Brier", "KS"):
            a = common[f"{metric_name}_left"].to_numpy(dtype=float)
            b = common[f"{metric_name}_right"].to_numpy(dtype=float)
            diff = a - b
            ci_low, ci_high = _bootstrap_ci(a, b)
            t_test = ttest_rel(a, b)
            try:
                wilcoxon_test = wilcoxon(a, b)
                wilcoxon_p = float(wilcoxon_test.pvalue)
            except ValueError:
                wilcoxon_p = float("nan")
            p_value = float(t_test.pvalue)
            marker = "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
            rows.append({
                "Comparison": f"{left_name} vs. {right_name}",
                "Status": "ok",
                "Metric": metric_name,
                "Mean Diff": float(diff.mean()),
                "95% CI Low": ci_low,
                "95% CI High": ci_high,
                "t-stat": float(t_test.statistic),
                "p-value": p_value,
                "Wilcoxon p-value": wilcoxon_p,
                "Significance": marker,
                "Paired Folds": len(common),
            })
    pd.DataFrame(rows).to_csv(ctx.path("statistical_significance.csv"), index=False)
    ctx.publish("statistical_significance.csv")


def run_subgroup_audit(oof_dir=DEFAULT_OOF_DIR, ctx=None):
    frame = _read_application_columns([
        "SK_ID_CURR", "TARGET", "CODE_GENDER", "DAYS_BIRTH",
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    ])
    ctx = ctx or RunContext("posthoc", sample_frac=1.0, smoke=False)
    candidates = _ordered_prediction_files(Path(oof_dir).glob("*.csv"))
    if not candidates:
        return
    predictions = pd.read_csv(candidates[0]).merge(
        frame[["SK_ID_CURR", "TARGET"] + [
            c for c in ("CODE_GENDER", "DAYS_BIRTH", "EXT_SOURCE_1",
                        "EXT_SOURCE_2", "EXT_SOURCE_3")
            if c in frame
        ]],
        on=["SK_ID_CURR", "TARGET"],
        how="left",
    )
    if "EXT_SOURCE_1" in predictions:
        missing_count = predictions[[c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
                                     if c in predictions]].isna().sum(axis=1)
        predictions["credit_file_tier"] = np.where(missing_count >= 2, "Thin-File", "Thick-File")
    if "DAYS_BIRTH" in predictions:
        age = (-predictions["DAYS_BIRTH"] / 365.25).clip(lower=0)
        predictions["age_bracket"] = pd.cut(
            age, [-np.inf, 30, 45, 60, np.inf],
            labels=["<30", "30-45", "45-60", "60+"],
        )
    rows = []
    for column in tqdm(("credit_file_tier", "age_bracket", "CODE_GENDER"),
                       desc="Fairness cohort groups", unit="cohort"):
        if column not in predictions:
            continue
        for cohort, data in predictions.groupby(column, observed=True):
            from .metrics import calculate_metrics
            metrics = calculate_metrics(data["TARGET"], data["PREDICTION"])
            approved = data["PREDICTION"] < np.quantile(data["PREDICTION"], 0.80)
            rows.append({
                "Cohort": column,
                "Group": str(cohort),
                "Rows": len(data),
                "AUROC": metrics["AUROC"],
                "PR-AUC": metrics["PR-AUC"],
                "Brier": metrics["Brier"],
                "False Positive Rejection Rate": float(
                    ((data["PREDICTION"] >= np.quantile(data["PREDICTION"], 0.80))
                     & (data["TARGET"] == 0)).mean()
                ),
            })
    pd.DataFrame(rows).to_csv(ctx.path("subgroup_fairness_audit.csv"), index=False)
    ctx.publish("subgroup_fairness_audit.csv")

    if "credit_file_tier" in predictions:
        data = pd.DataFrame(rows)
        thin = data[data["Cohort"] == "credit_file_tier"]
        if not thin.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(thin["Group"], thin["AUROC"], yerr=0)
            ax.set_ylabel("AUROC")
            ax.set_title("Credit-file thickness subgroup comparison")
            fig.tight_layout()
            fig.savefig(ctx.path("figures/fig6_thin_file_subgroup_comparison.png"), dpi=300)
            plt.close(fig)
            ctx.publish("figures/fig6_thin_file_subgroup_comparison.png")


def simulate_business_impact(oof_dir=DEFAULT_OOF_DIR, ctx=None):
    ctx = ctx or RunContext("posthoc", sample_frac=1.0, smoke=False)
    candidate_files = _ordered_prediction_files(Path(oof_dir).glob("*.csv"))
    if not candidate_files:
        return
    frame = _read_application_columns(["SK_ID_CURR", "TARGET", "AMT_CREDIT"])
    rows = []
    approval_rates = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    for path in tqdm(candidate_files[:4], desc="Business-impact models", unit="model"):
        predictions = pd.read_csv(path).merge(frame, on=["SK_ID_CURR", "TARGET"], how="left")
        for approval_rate in approval_rates:
            cutoff = np.quantile(predictions["PREDICTION"], approval_rate)
            approved = predictions["PREDICTION"] <= cutoff
            defaults = predictions.loc[approved, "TARGET"]
            ead = predictions.loc[approved, "AMT_CREDIT"].fillna(0)
            recall = float(defaults.sum() / max(predictions["TARGET"].sum(), 1))
            portfolio_default = float(defaults.mean()) if len(defaults) else float("nan")
            rows.append({
                "Model": path.stem,
                "Approval Rate": approval_rate,
                "Captured Default Recall": recall,
                "Portfolio Default Rate Approved": portfolio_default,
                "Expected Loss Saved": float((predictions.loc[~approved, "TARGET"]
                                              * predictions.loc[~approved, "AMT_CREDIT"].fillna(0)
                                              * 0.60).sum()),
            })
    pd.DataFrame(rows).to_csv(ctx.path("business_impact_curve.csv"), index=False)
    ctx.publish("business_impact_curve.csv")

    data = pd.DataFrame(rows)
    if not data.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        for model, group in data.groupby("Model"):
            ax.plot(group["Approval Rate"], group["Portfolio Default Rate Approved"],
                    marker="o", label=model)
        ax.set_xlabel("Approval rate")
        ax.set_ylabel("Approved-loan default rate")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(ctx.path("figures/fig7_business_loss_curve.png"), dpi=300)
        plt.close(fig)
        ctx.publish("figures/fig7_business_loss_curve.png")


def explain_applicant_cases(oof_dir=DEFAULT_OOF_DIR, ctx=None):
    ctx = ctx or RunContext("posthoc", sample_frac=1.0, smoke=False)
    candidates = _ordered_prediction_files(Path(oof_dir).glob("*.csv"))
    if not candidates:
        return
    predictions = pd.read_csv(candidates[0])
    merged = predictions.merge(
        _read_application_columns([
            "SK_ID_CURR", "TARGET", "AMT_CREDIT", "AMT_INCOME_TOTAL",
            "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        ]),
        on=["SK_ID_CURR", "TARGET"],
        how="left",
    )
    true_positive = merged[(merged["TARGET"] == 1) & (merged["PREDICTION"] >= 0.5)].head(1)
    ext_columns = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in merged]
    thin = (merged[ext_columns].isna().sum(axis=1) >= 2) if ext_columns else pd.Series(False, index=merged.index)
    true_negative = merged[(merged["TARGET"] == 0) & (merged["PREDICTION"] < 0.5) & thin].head(1)
    false_negative = merged[(merged["TARGET"] == 1) & (merged["PREDICTION"] < 0.5)].head(1)
    cases = []
    for case_name, case in (
        ("True Positive", true_positive),
        ("True Negative Thin-File Save", true_negative),
        ("False Negative Error Analysis", false_negative),
    ):
        if case.empty:
            continue
        record = case.iloc[0].to_dict()
        cases.append({
            "case": case_name,
            "SK_ID_CURR": int(record["SK_ID_CURR"]),
            "TARGET": int(record["TARGET"]),
            "PREDICTION": float(record["PREDICTION"]),
            "AMT_CREDIT": float(record.get("AMT_CREDIT", 0)),
            "AMT_INCOME_TOTAL": float(record.get("AMT_INCOME_TOTAL", 0)),
            "missing_ext_source_count": int(sum(
                pd.isna(record.get(column)) for column in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
            )),
        })
    ctx.path("case_studies.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    markdown = "\n".join(
        f"- **{item['case']}**: applicant `{item['SK_ID_CURR']}`, "
        f"prediction={item['PREDICTION']:.3f}, target={item['TARGET']}."
        for item in cases
    )
    ctx.path("case_studies.md").write_text(markdown, encoding="utf-8")
    ctx.publish("case_studies.json")
    ctx.publish("case_studies.md")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof-dir", default=str(DEFAULT_OOF_DIR),
                        help="OOF directory (results/oof_predictions or <run_dir>/oof)")
    parser.add_argument("--smoke", action="store_true",
                        help="write only into results/smoke/<run_id>/, never publish")
    args = parser.parse_args(argv)
    official_source = Path(args.oof_dir).resolve() == DEFAULT_OOF_DIR.resolve()
    ctx = RunContext("posthoc", sample_frac=1.0 if official_source else 0.0,
                     smoke=args.smoke or not official_source, args=args)
    print(f"Run directory: {ctx.run_dir} (official={ctx.official})")
    tasks = (
        ("Significance", compute_statistical_significance),
        ("Subgroups", run_subgroup_audit),
        ("Business impact", simulate_business_impact),
        ("Case studies", explain_applicant_cases),
    )
    for label, task in tqdm(tasks, desc="Post-hoc analyses", unit="task"):
        tqdm.write(f"Running {label}")
        task(args.oof_dir, ctx)
    print(f"Saved post-hoc analysis outputs to {ctx.run_dir}")


if __name__ == "__main__":
    main()
