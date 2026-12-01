"""Comprehensive internal and external exploratory analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold

from .data_loader import load_application
from .external_data import add_external_features


def run(args):
    raw_dir = Path("data/raw")
    result_dir = Path("results/eda")
    figure_dir = Path("results/figures/eda")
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
    for name in ("bureau", "bureau_balance", "previous_application", "POS_CASH_balance",
                 "installments_payments", "credit_card_balance"):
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

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    split_rows = []
    for fold, (_, test) in enumerate(cv.split(numeric, y), 1):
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
    print(f"Saved EDA outputs to {result_dir} and {figure_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    run(parser.parse_args())
