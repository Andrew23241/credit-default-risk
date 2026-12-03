"""Comprehensive internal and external exploratory analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.feature_selection import mutual_info_classif
from sklearn.tree import DecisionTreeClassifier, _tree, export_text
from tqdm.auto import tqdm

from .data_loader import load_application
from .external_data import add_external_features
from .folds import ensure_folds_sha256, get_folds
from .results_log import RunContext


def _wilson_interval(defaults, rows, z=1.96):
    rate = defaults / rows
    denominator = 1 + z * z / rows
    center = (rate + z * z / (2 * rows)) / denominator
    half_width = z * np.sqrt(
        rate * (1 - rate) / rows + z * z / (4 * rows * rows)
    ) / denominator
    return center - half_width, center + half_width


def _iconic_cohorts(frame):
    cohorts = {}
    age = -pd.to_numeric(frame.get("DAYS_BIRTH"), errors="coerce") / 365.25
    cohorts["Age"] = pd.cut(
        age, [-np.inf, 25, 35, 45, 55, 65, np.inf],
        labels=["<25", "25-35", "35-45", "45-55", "55-65", "65+"],
        right=False,
    )

    employment_years = -pd.to_numeric(frame.get("DAYS_EMPLOYED"), errors="coerce") / 365.25
    employment = pd.cut(
        employment_years, [-np.inf, 1, 3, 5, 10, np.inf],
        labels=["<1 yr", "1-3 yrs", "3-5 yrs", "5-10 yrs", "10+ yrs"],
        right=False,
    ).astype(object)
    sentinel = frame.get(
        "is_unemployed_pensioner", pd.Series(0, index=frame.index)
    ).eq(1)
    employment.loc[sentinel] = "Unemployed/Pensioner"
    cohorts["Employment tenure"] = employment

    for column, label in (("credit_to_income", "Credit-to-income decile"),
                          ("annuity_to_income", "Annuity-to-income decile")):
        if column in frame:
            deciles = pd.qcut(
                pd.to_numeric(frame[column], errors="coerce"),
                q=10, labels=False, duplicates="drop",
            )
            cohorts[label] = deciles.map(lambda value: f"D{int(value) + 1}" if pd.notna(value) else "Missing")

    score = pd.to_numeric(frame.get("ext_source_mean"), errors="coerce")
    score_bins = pd.qcut(score, q=4, labels=False, duplicates="drop")
    tier_labels = ["Lowest score", "Low-mid score", "High-mid score", "Highest score"]
    cohorts["EXT_SOURCE risk tier"] = score_bins.map(
        lambda value: tier_labels[min(int(value), 3)] if pd.notna(value) else "Missing"
    )
    source_columns = [column for column in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
                      if column in frame]
    missing_count = frame[source_columns].isna().sum(axis=1) if source_columns else 3
    cohorts["Credit-file thickness"] = np.where(missing_count >= 2, "Thin-File", "Thick-File")

    for column, label in (("NAME_INCOME_TYPE", "Income type"),
                          ("NAME_EDUCATION_TYPE", "Education level"),
                          ("NAME_CONTRACT_TYPE", "Contract type")):
        if column in frame:
            cohorts[label] = frame[column].fillna("Missing").astype(str)
    return {name: pd.Series(values, index=frame.index).astype("object").fillna("Missing")
            for name, values in cohorts.items()}


def _plot_iconic_default_rates(frame, figure_dir):
    cohorts = _iconic_cohorts(frame)
    figure, axes = plt.subplots(5, 2, figsize=(18, 22))
    for axis, (name, cohort) in zip(axes.ravel(), cohorts.items()):
        summary = pd.DataFrame({"cohort": cohort, "TARGET": frame["TARGET"]}).groupby(
            "cohort", observed=True, dropna=False
        )["TARGET"].agg(rows="size", defaults="sum")
        summary = summary.loc[summary["rows"] > 0]
        lower, upper = _wilson_interval(summary["defaults"].to_numpy(), summary["rows"].to_numpy())
        rate = summary["defaults"] / summary["rows"]
        positions = np.arange(len(summary))
        axis.bar(positions, summary["rows"], color="#6f8f86", alpha=0.78)
        axis.set_ylabel("Applicants", color="#46635b")
        axis.set_xticks(positions)
        axis.set_xticklabels(summary.index.astype(str), rotation=30, ha="right")
        axis.set_title(name)
        rate_axis = axis.twinx()
        rate_axis.errorbar(
            positions, rate, yerr=np.vstack((rate.to_numpy() - lower, upper - rate.to_numpy())),
            fmt="o", color="#ad4e3b", capsize=3, markersize=4,
        )
        rate_axis.set_ylabel("Default rate (95% CI)", color="#ad4e3b")
        rate_axis.set_ylim(0, min(1.0, max(0.25, float(upper.max()) * 1.2)))
    for axis in axes.ravel()[len(cohorts):]:
        axis.set_visible(False)
    figure.suptitle("Applicant cohorts: sample volume and default rate", y=1.0, fontsize=15)
    figure.tight_layout()
    figure.savefig(figure_dir / "fig_eda5_iconic_features_default_rates.png", dpi=240)
    plt.close(figure)


def _write_iconic_tree_rules(frame, result_dir):
    features = pd.DataFrame(index=frame.index)
    if "DAYS_BIRTH" in frame:
        features["age_years"] = -pd.to_numeric(frame["DAYS_BIRTH"], errors="coerce") / 365.25
    if "DAYS_EMPLOYED" in frame:
        features["employment_years"] = -pd.to_numeric(frame["DAYS_EMPLOYED"], errors="coerce") / 365.25
    for column, name in (("credit_to_income", "credit_to_income_ratio"),
                         ("annuity_to_income", "annuity_to_income_ratio"),
                         ("ext_source_mean", "ext_source_mean")):
        if column in frame:
            features[name] = pd.to_numeric(frame[column], errors="coerce")
    if features.empty:
        (result_dir / "eda_iconic_tree_rules.txt").write_text(
            "No iconic numeric features were available.\n", encoding="utf-8"
        )
        return
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median()).astype(np.float32)
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    tree = DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=max(1, len(frame) // 100),
        class_weight="balanced", random_state=42,
    ).fit(features, y)
    leaf_rows = {}
    for row_index, node in enumerate(tree.apply(features)):
        values = leaf_rows.setdefault(int(node), [0, 0])
        values[0] += 1
        values[1] += int(y[row_index])

    rules = []
    tree_ = tree.tree_

    def collect(node, conditions):
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            feature = features.columns[tree_.feature[node]]
            threshold = tree_.threshold[node]
            collect(tree_.children_left[node], conditions + [f"{feature} <= {threshold:.4g}"])
            collect(tree_.children_right[node], conditions + [f"{feature} > {threshold:.4g}"])
        else:
            rows, defaults = leaf_rows.get(node, (0, 0))
            rate = defaults / rows if rows else float("nan")
            path = " AND ".join(conditions) if conditions else "All applicants"
            rules.append(f"{path} -> {rate:.1%} default rate ({defaults}/{rows})")

    collect(0, [])
    text = [
        "Depth-3 decision-tree benchmark on iconic demographic and financial features.",
        "Descriptive fit on the loaded application sample; rates are in-sample, not CV estimates.",
        "", "Tree structure:", export_text(tree, feature_names=list(features.columns)),
        "Observed leaf segments:", *rules, "",
    ]
    (result_dir / "eda_iconic_tree_rules.txt").write_text("\n".join(text), encoding="utf-8")


def run(args):
    raw_dir = Path("data/raw")
    smoke = bool(getattr(args, "smoke", False))
    ctx = RunContext("eda", sample_frac=args.sample_frac, smoke=smoke, args=args, seed=42,
                     folds_sha256=ensure_folds_sha256())
    result_dir = ctx.run_dir / "eda"
    figure_dir = ctx.run_dir / "figures" / "eda"
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    frame = add_external_features(load_application(sample_frac=args.sample_frac))
    y = frame["TARGET"].to_numpy()
    numeric = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore").select_dtypes(
        include=[np.number]
    )

    row_counts = []
    application_path = raw_dir / "application_train.csv"
    row_counts.append({"table": "application_train", "rows": len(frame) if not application_path.exists() else len(pd.read_csv(application_path, usecols=["SK_ID_CURR"]))})
    for name in tqdm(("bureau", "bureau_balance", "previous_application", "POS_CASH_balance",
                      "installments_payments", "credit_card_balance"),
                     desc="EDA relational row counts", unit="table"):
        path = raw_dir / f"{name}.csv"
        row_counts.append({
            "table": name,
            "rows": sum(1 for _ in open(path, "rb")) - 1 if path.exists() else 0,
        })
    summary = pd.DataFrame(row_counts)
    summary["target_default_rate"] = float(np.mean(y))
    summary.to_csv(result_dir / "eda_summary_stats.csv", index=False)

    missing = frame.isna().mean().sort_values(ascending=False).head(25)
    missing_default = frame.loc[y == 1].isna().mean().reindex(missing.index)
    missing_control = frame.loc[y == 0].isna().mean().reindex(missing.index)
    missingness = pd.DataFrame({
        "feature": frame.columns,
        "missing_all": frame.isna().mean().to_numpy(),
        "missing_y0": frame.loc[y == 0].isna().mean().to_numpy(),
        "missing_y1": frame.loc[y == 1].isna().mean().to_numpy(),
    })
    missingness["gap_y1_minus_y0"] = missingness["missing_y1"] - missingness["missing_y0"]
    missingness["absolute_gap"] = missingness["gap_y1_minus_y0"].abs()
    missingness.sort_values("absolute_gap", ascending=False).to_csv(
        result_dir / "eda_missingness_gaps.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = np.arange(len(missing))
    ax.barh(y_pos - 0.18, missing_control.values, height=0.36, label="Non-defaulters")
    ax.barh(y_pos + 0.18, missing_default.values, height=0.36, label="Defaulters")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(missing.index)
    ax.invert_yaxis()
    ax.set_xlabel("Missing fraction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "fig_eda1_target_and_missingness.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()
    for ax, column in zip(axes, ("DAYS_EMPLOYED", "AMT_INCOME_TOTAL",
                                 "AMT_CREDIT", "EXT_SOURCE_1")):
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce").replace(365243, np.nan)
            values = values.replace([np.inf, -np.inf], np.nan).dropna()
            if len(values):
                lower, upper = values.quantile([0.01, 0.99])
                ax.hist(values.clip(lower, upper), bins=40, alpha=0.7)
            ax.set_title(column)
    fig.tight_layout()
    fig.savefig(figure_dir / "fig_eda2_outliers_and_distributions.png", dpi=300)
    plt.close(fig)

    external_columns = [
        column for column in numeric.columns
        if column.startswith("ext_") or column.startswith("applicant_")
        or column.startswith("net_disposable")
        or column == "annuity_to_net_disposable_income"
    ]
    external_rows = []
    if external_columns:
        finite = numeric[external_columns].replace([np.inf, -np.inf], np.nan)
        finite = finite.fillna(0.0)
        mi = mutual_info_classif(
            finite.fillna(finite.median()).to_numpy(),
            y,
            random_state=42,
        )
        for column, mi_score in zip(external_columns, mi):
            series = pd.to_numeric(frame[column], errors="coerce")
            valid = series.notna()
            correlation = (series[valid].corr(pd.Series(y)[valid])
                           if series[valid].nunique() > 1 else float("nan"))
            external_rows.append({
                "feature": column,
                "point_biserial_correlation": correlation,
                "mutual_information": mi_score,
            })
    pd.DataFrame(external_rows).to_csv(
        result_dir / "eda_external_correlations.csv", index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, column in zip(axes, external_columns[:2]):
        if column in frame:
            data = pd.DataFrame({"feature": pd.to_numeric(frame[column], errors="coerce"), "target": y})
            data["bin"] = pd.qcut(data["feature"], q=10, duplicates="drop")
            grouped = data.groupby("bin", observed=True)["target"].mean()
            ax.plot(np.arange(len(grouped)), grouped.values, marker="o")
            ax.set_title(column)
    fig.tight_layout()
    fig.savefig(figure_dir / "fig_eda3_external_data_eda.png", dpi=300)
    plt.close(fig)

    iconic_names = [
        "TARGET", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        "DAYS_BIRTH", "DAYS_EMPLOYED", "AMT_CREDIT", "AMT_ANNUITY",
        "AMT_GOODS_PRICE", "credit_to_income", "ext_macro_stress_index",
        "ext_occ_wage_index", "applicant_income_to_ext_occ_ratio",
        "net_disposable_income_after_col",
    ]
    iconic = pd.DataFrame(index=frame.index)
    for column in iconic_names:
        if column in frame:
            display_name = "CREDIT_TO_INCOME_RATIO" if column == "credit_to_income" else column
            iconic[display_name] = pd.to_numeric(frame[column], errors="coerce")
    iconic = iconic.replace([np.inf, -np.inf], np.nan)
    correlations_pearson = iconic.corr(method="pearson", min_periods=10)
    correlations_spearman = iconic.corr(method="spearman", min_periods=10)
    mi_columns = [column for column in iconic.columns if column != "TARGET"
                  and iconic[column].nunique(dropna=True) > 1]
    mi_rows = []
    if mi_columns:
        mi_frame = iconic[mi_columns].fillna(iconic[mi_columns].median()).fillna(0.0)
        mi_values = mutual_info_classif(
            mi_frame.to_numpy(dtype=np.float32), y, random_state=42,
        )
        mi_rows = [{"feature": column, "mutual_information": float(score)}
                   for column, score in zip(mi_columns, mi_values)]
    pd.DataFrame(mi_rows).sort_values(
        "mutual_information", ascending=False
    ).to_csv(result_dir / "eda_iconic_feature_mutual_information.csv", index=False)
    figure, axes = plt.subplots(1, 3, figsize=(20, 8), gridspec_kw={"width_ratios": [1, 1, 0.75]})
    sns.heatmap(correlations_pearson, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 7}, square=True,
                ax=axes[0], cbar=False)
    axes[0].set_title("Pearson correlation", fontsize=12)
    sns.heatmap(correlations_spearman, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 7}, square=True,
                ax=axes[1], cbar=True)
    axes[1].set_title("Spearman correlation", fontsize=12)
    for axis in axes[:2]:
        axis.tick_params(axis="x", labelrotation=45, labelsize=7)
        axis.tick_params(axis="y", labelrotation=0, labelsize=7)
    if mi_rows:
        mi_frame = pd.DataFrame(mi_rows).sort_values("mutual_information")
        axes[2].barh(mi_frame["feature"], mi_frame["mutual_information"], color="#6f8f86")
    axes[2].set_title("Mutual information with TARGET", fontsize=12)
    axes[2].set_xlabel("Mutual information")
    axes[2].tick_params(axis="y", labelsize=8)
    figure.tight_layout()
    figure.savefig(figure_dir / "fig_eda4_correlation_heatmap.png", dpi=260)
    plt.close(figure)

    _plot_iconic_default_rates(frame, figure_dir)
    _write_iconic_tree_rules(frame, result_dir)

    folds = get_folds(frame, y)
    split_rows = []
    for fold, (_, test) in tqdm(
        enumerate(folds, 1), total=len(folds),
        desc="EDA split consistency", unit="fold",
    ):
        split_rows.append({"fold": fold, "target_default_rate": float(y[test].mean())})
        for column in numeric.columns[:40]:
            train_mask = np.ones(len(y), dtype=bool)
            train_mask[test] = False
            a = pd.to_numeric(numeric[column], errors="coerce").to_numpy()[train_mask]
            b = pd.to_numeric(numeric[column], errors="coerce").to_numpy()[test]
            a = a[np.isfinite(a)]
            b = b[np.isfinite(b)]
            if len(a) and len(b):
                statistic = ks_2samp(a, b).statistic
                split_rows[-1][f"ks_{column}"] = float(statistic)
    pd.DataFrame(split_rows).to_csv(result_dir / "eda_split_consistency.csv", index=False)
    ctx.publish("eda")
    ctx.publish("figures")
    print(f"Saved EDA outputs to {result_dir} and {figure_dir} (published={ctx.official})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
