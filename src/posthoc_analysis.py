"""Post-hoc significance, fairness, business-impact, and case analysis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.model_selection import StratifiedKFold
from tqdm.auto import tqdm

from .metrics import calculate_metrics


def _ordered_prediction_files(paths):
    def rank(path):
        stem = path.stem.lower()
        if stem == "hybrid_prototype-gbdt_oof_stack":
            return 0
        if stem == "dual-manifold_prototype_oof-calibrated":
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


def compute_statistical_significance():
    result_dir = Path("results")
    fold_path = result_dir / "fold_metrics.csv"
    oof_dir = result_dir / "oof_predictions"
    predictions = sorted(oof_dir.glob("*.csv"))
    if not predictions:
        pd.DataFrame().to_csv(result_dir / "statistical_significance.csv", index=False)
        return
    y = pd.read_csv(predictions[0], usecols=["TARGET"])["TARGET"].to_numpy()
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    reconstructed = []
    for path in tqdm(predictions, desc="Post-hoc prediction files", unit="model"):
        prediction = pd.read_csv(path)
        if len(prediction) != len(y):
            continue
        for fold_number, (_, test) in enumerate(folds, start=1):
            metrics = calculate_metrics(y[test], prediction["PREDICTION"].to_numpy()[test])
            reconstructed.append({"model": path.stem.replace("_", " "),
                                  "fold": fold_number, **metrics})
    fold_metrics = pd.DataFrame(reconstructed)
    fold_metrics.to_csv(fold_path, index=False)
    candidates = [
        ("LightGBM Internal Only", "LightGBM +All 3 External Sources"),
        ("Dual-Manifold Prototype OOF-Calibrated", "LightGBM (All Features)"),
        ("Hybrid Prototype-GBDT OOF Stack", "LightGBM (All Features)"),
    ]
    rows = []
    normalize = lambda value: str(value).lower().replace("_", " ")
    for left_name, right_name in candidates:
        left = fold_metrics.loc[fold_metrics["model"].map(normalize) == normalize(left_name)]
        right = fold_metrics.loc[fold_metrics["model"].map(normalize) == normalize(right_name)]
        if left.empty or right.empty:
            continue
        common = left.merge(right, on="fold", suffixes=("_left", "_right"))
        if len(common) < 2:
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
    pd.DataFrame(rows).to_csv(result_dir / "statistical_significance.csv", index=False)


def run_subgroup_audit():
    frame = _read_application_columns([
        "SK_ID_CURR", "TARGET", "CODE_GENDER", "DAYS_BIRTH",
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    ])
    oof_dir = Path("results/oof_predictions")
    candidates = _ordered_prediction_files(oof_dir.glob("*.csv"))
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
    pd.DataFrame(rows).to_csv("results/subgroup_fairness_audit.csv", index=False)

    if "credit_file_tier" in predictions:
        data = pd.DataFrame(rows)
        thin = data[data["Cohort"] == "credit_file_tier"]
        if not thin.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(thin["Group"], thin["AUROC"], yerr=0)
            ax.set_ylabel("AUROC")
            ax.set_title("Credit-file thickness subgroup comparison")
            fig.tight_layout()
            fig.savefig("results/figures/fig6_thin_file_subgroup_comparison.png", dpi=300)
            plt.close(fig)


def simulate_business_impact():
    oof_dir = Path("results/oof_predictions")
    candidate_files = _ordered_prediction_files(oof_dir.glob("*.csv"))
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
    pd.DataFrame(rows).to_csv("results/business_impact_curve.csv", index=False)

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
        fig.savefig("results/figures/fig7_business_loss_curve.png", dpi=300)
        plt.close(fig)


def explain_applicant_cases():
    oof_dir = Path("results/oof_predictions")
    candidates = _ordered_prediction_files(oof_dir.glob("*.csv"))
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
    Path("results").mkdir(exist_ok=True)
    Path("results/case_studies.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    markdown = "\n".join(
        f"- **{item['case']}**: applicant `{item['SK_ID_CURR']}`, "
        f"prediction={item['PREDICTION']:.3f}, target={item['TARGET']}."
        for item in cases
    )
    Path("results/case_studies.md").write_text(markdown, encoding="utf-8")


def main():
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    tasks = (
        ("Significance", compute_statistical_significance),
        ("Subgroups", run_subgroup_audit),
        ("Business impact", simulate_business_impact),
        ("Case studies", explain_applicant_cases),
    )
    for label, task in tqdm(tasks, desc="Post-hoc analyses", unit="task"):
        tqdm.write(f"Running {label}")
        task()
    print("Saved post-hoc analysis outputs to results/")


if __name__ == "__main__":
    main()
