"""Train vs Kaggle-test distribution shift on raw application columns (audit R3.3-6).

Read-only on ``data/raw``: only ``application_train.csv`` and ``application_test.csv`` are
read, with ``usecols``. Nothing is fitted on labels except the descriptive train default
rate per contract type. Outputs go to a run directory created by
``results_log.make_run_dir`` (``results/smoke/<stamp>_eda_shift/`` for ``--smoke`` or
sampled runs, ``results/runs/<stamp>_eda_shift/`` for full official runs):

* ``eda_train_test_shift.csv``  per cohort (all / Cash loans / Revolving loans) and feature:
  rows, missing share, median, two-sample KS on observed values;
* ``eda_train_test_shares.csv`` contract-type shares and train default rates, DAYS_EMPLOYED
  sentinel share, thin-file share, test shares in train-quartile EXT_SOURCE-mean tiers;
* ``fig_eda_train_test_shift.png`` one three-panel figure;
* ``eda_shift_summary.json`` headline numbers.

Usage: ``python -m src.eda_shift [--sample-frac 1.0] [--smoke]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .results_log import make_run_dir

RAW_DIR = Path("data/raw")
DAYS_EMPLOYED_SENTINEL = 365243
EXT_COLUMNS = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
USECOLS = ["SK_ID_CURR", "NAME_CONTRACT_TYPE", "AMT_INCOME_TOTAL", "AMT_CREDIT",
           "AMT_ANNUITY", "DAYS_BIRTH", "DAYS_EMPLOYED", *EXT_COLUMNS]
FEATURES = ("credit_to_income", "annuity_to_income", "age_years", "employment_years",
            *EXT_COLUMNS, "ext_source_mean")
CONTRACT_TYPES = ("Cash loans", "Revolving loans")

# Reference palette (dataviz skill, categorical slots 1-2) and neutral text inks.
TRAIN_COLOR, TEST_COLOR = "#257de0", "#f47230"
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"


def load_frames(raw_dir: Path = RAW_DIR, sample_frac: float = 1.0):
    """Raw train/test application columns; train sampled stratified like data_loader."""
    if not 0 < sample_frac <= 1:
        raise ValueError("sample_frac must be in (0, 1]")
    train = pd.read_csv(raw_dir / "application_train.csv", usecols=[*USECOLS, "TARGET"])
    test = pd.read_csv(raw_dir / "application_test.csv", usecols=USECOLS)
    if sample_frac < 1:
        train = train.groupby("TARGET", group_keys=False).sample(
            frac=sample_frac, random_state=42).reset_index(drop=True)
        test = test.sample(frac=sample_frac, random_state=42).reset_index(drop=True)
    return train, test


def derive(frame: pd.DataFrame) -> pd.DataFrame:
    """Row-wise derived features; the DAYS_EMPLOYED sentinel becomes NaN plus a flag."""
    out = pd.DataFrame(index=frame.index)
    out["contract_type"] = frame["NAME_CONTRACT_TYPE"]
    income = frame["AMT_INCOME_TOTAL"].where(frame["AMT_INCOME_TOTAL"] > 0)
    out["credit_to_income"] = frame["AMT_CREDIT"] / income
    out["annuity_to_income"] = frame["AMT_ANNUITY"] / income
    out["age_years"] = -frame["DAYS_BIRTH"] / 365.25
    sentinel = frame["DAYS_EMPLOYED"].eq(DAYS_EMPLOYED_SENTINEL)
    out["days_employed_sentinel"] = sentinel.astype(float)
    out["employment_years"] = (-frame["DAYS_EMPLOYED"].where(~sentinel)) / 365.25
    for column in EXT_COLUMNS:
        out[column] = frame[column]
    ext = frame[list(EXT_COLUMNS)]
    out["ext_missing_count"] = ext.isna().sum(axis=1)
    out["thin_file"] = (out["ext_missing_count"] >= 2).astype(float)
    out["ext_source_mean"] = ext.mean(axis=1, skipna=True)  # NaN when all three missing
    if "TARGET" in frame:
        out["TARGET"] = frame["TARGET"]
    return out


def feature_shift_table(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cohorts = [("all", None), *[(name, name) for name in CONTRACT_TYPES]]
    for cohort, contract in cohorts:
        tr = train if contract is None else train[train["contract_type"] == contract]
        te = test if contract is None else test[test["contract_type"] == contract]
        for feature in FEATURES:
            a, b = tr[feature], te[feature]
            a_obs, b_obs = a.dropna().to_numpy(), b.dropna().to_numpy()
            if len(a_obs) and len(b_obs):
                ks = ks_2samp(a_obs, b_obs)
                ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
            else:
                ks_stat = ks_p = np.nan
            rows.append({
                "cohort": cohort, "feature": feature,
                "n_train": len(a), "n_test": len(b),
                "train_missing_share": float(a.isna().mean()) if len(a) else np.nan,
                "test_missing_share": float(b.isna().mean()) if len(b) else np.nan,
                "train_median": float(np.median(a_obs)) if len(a_obs) else np.nan,
                "test_median": float(np.median(b_obs)) if len(b_obs) else np.nan,
                "ks_statistic": ks_stat, "ks_pvalue": ks_p,
            })
    return pd.DataFrame(rows)


def share_table(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(section, level, train_value, test_value, train_default_rate=np.nan, n_train=None,
            n_test=None):
        rows.append({"section": section, "level": level, "train_share": train_value,
                     "test_share": test_value, "train_default_rate": train_default_rate,
                     "n_train": n_train, "n_test": n_test})

    for contract in sorted(set(train["contract_type"]) | set(test["contract_type"])):
        in_train = train["contract_type"] == contract
        in_test = test["contract_type"] == contract
        add("contract_type", contract, float(in_train.mean()), float(in_test.mean()),
            float(train.loc[in_train, "TARGET"].mean()) if in_train.any() else np.nan,
            int(in_train.sum()), int(in_test.sum()))
    for flag in ("days_employed_sentinel", "thin_file"):
        add(flag, "share", float(train[flag].mean()), float(test[flag].mean()),
            float(train.loc[train[flag] == 1, "TARGET"].mean()),
            int(train[flag].sum()), int(test[flag].sum()))
    for column in EXT_COLUMNS:
        add("missing", column, float(train[column].isna().mean()),
            float(test[column].isna().mean()),
            float(train.loc[train[column].isna(), "TARGET"].mean()),
            int(train[column].isna().sum()), int(test[column].isna().sum()))
    # Test shares in EXT_SOURCE-mean tiers whose edges are train quartiles (observed rows).
    edges = np.nanquantile(train["ext_source_mean"], [0.25, 0.5, 0.75])
    bins = [-np.inf, *edges, np.inf]
    labels = ["Q1_lowest", "Q2", "Q3", "Q4_highest"]
    tr_tier = pd.cut(train["ext_source_mean"], bins, labels=labels)
    te_tier = pd.cut(test["ext_source_mean"], bins, labels=labels)
    for label in labels:
        add("ext_source_mean_train_quartile_tier", label,
            float((tr_tier == label).sum() / tr_tier.notna().sum()),
            float((te_tier == label).sum() / te_tier.notna().sum()),
            float(train.loc[tr_tier == label, "TARGET"].mean()),
            int((tr_tier == label).sum()), int((te_tier == label).sum()))
    return pd.DataFrame(rows)


def _style(ax):
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.title.set_color(TEXT_PRIMARY)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def make_figure(train, test, shares, shift, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [0.8, 1.1, 1.0], "wspace": 0.45})
    width = 0.38

    # (A) contract-type shares
    ax = axes[0]
    contract = shares[shares["section"] == "contract_type"].reset_index(drop=True)
    x = np.arange(len(contract))
    ax.bar(x - width / 2 - 0.01, contract["train_share"] * 100, width, color=TRAIN_COLOR,
           label="Train (application_train)")
    ax.bar(x + width / 2 + 0.01, contract["test_share"] * 100, width, color=TEST_COLOR,
           label="Kaggle test (application_test)")
    for i, row in contract.iterrows():
        ax.text(i - width / 2, row["train_share"] * 100 + 1.5, f"{row['train_share']:.1%}",
                ha="center", fontsize=8, color=TEXT_PRIMARY)
        ax.text(i + width / 2, row["test_share"] * 100 + 1.5, f"{row['test_share']:.1%}",
                ha="center", fontsize=8, color=TEXT_PRIMARY)
    ax.set_xticks(x, contract["level"])
    ax.set_ylabel("Share of applicants (%)")
    ax.set_ylim(0, 110)
    ax.set_title("A. Contract type", loc="left", fontsize=11)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _style(ax)

    # (B) ECDF of credit-to-income
    ax = axes[1]
    for frame, color, name in ((train, TRAIN_COLOR, "Train"), (test, TEST_COLOR, "Kaggle test")):
        values = np.sort(frame["credit_to_income"].dropna().to_numpy())
        ax.plot(values, np.arange(1, len(values) + 1) / len(values), color=color,
                linewidth=2, label=name)
    row = shift[(shift["cohort"] == "all") & (shift["feature"] == "credit_to_income")].iloc[0]
    ax.set_xscale("log")
    ax.set_xlim(0.3, 30)
    ax.set_xlabel("AMT_CREDIT / AMT_INCOME_TOTAL (log scale)")
    ax.set_ylabel("Cumulative share")
    ax.set_title(f"B. Credit-to-income ECDF (KS = {row['ks_statistic']:.3f}; medians "
                 f"{row['train_median']:.2f} vs {row['test_median']:.2f})", loc="left",
                 fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.6)
    _style(ax)

    # (C) missingness / sentinel / thin-file shares
    ax = axes[2]
    items = [("missing", c, f"{c} missing") for c in EXT_COLUMNS] + [
        ("days_employed_sentinel", "share", "DAYS_EMPLOYED = 365243"),
        ("thin_file", "share", "Thin file (>= 2 EXT missing)"),
    ]
    picked = [shares[(shares["section"] == s) & (shares["level"] == lvl)].iloc[0]
              for s, lvl, _ in items]
    y = np.arange(len(items))[::-1]
    ax.barh(y + width / 2 + 0.01, [r["train_share"] * 100 for r in picked], width,
            color=TRAIN_COLOR, label="Train")
    ax.barh(y - width / 2 - 0.01, [r["test_share"] * 100 for r in picked], width,
            color=TEST_COLOR, label="Kaggle test")
    for yi, r in zip(y, picked):
        ax.text(r["train_share"] * 100 + 0.8, yi + width / 2, f"{r['train_share']:.1%}",
                va="center", fontsize=8, color=TEXT_PRIMARY)
        ax.text(r["test_share"] * 100 + 0.8, yi - width / 2, f"{r['test_share']:.1%}",
                va="center", fontsize=8, color=TEXT_PRIMARY)
    ax.set_yticks(y, [label for _, _, label in items])
    ax.set_xlabel("Share of applicants (%)")
    ax.set_xlim(0, 70)
    ax.set_title("C. Missingness and sentinel shares", loc="left", fontsize=11)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _style(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9,
               labelcolor=TEXT_PRIMARY)
    fig.suptitle("Home Credit train vs Kaggle test: distribution shift (raw application columns)",
                 y=1.08, fontsize=12, color=TEXT_PRIMARY)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(sample_frac: float = 1.0, smoke: bool = False, raw_dir: Path = RAW_DIR,
        args=None) -> Path:
    run_dir = make_run_dir("eda_shift", sample_frac=sample_frac, smoke=smoke, args=args)
    train_raw, test_raw = load_frames(Path(raw_dir), sample_frac)
    train, test = derive(train_raw), derive(test_raw)
    shift = feature_shift_table(train, test)
    shares = share_table(train, test)
    shift.to_csv(run_dir / "eda_train_test_shift.csv", index=False)
    shares.to_csv(run_dir / "eda_train_test_shares.csv", index=False)
    make_figure(train, test, shares, shift, run_dir / "fig_eda_train_test_shift.png")
    overall = shift[shift["cohort"] == "all"].set_index("feature")
    summary = {
        "n_train": int(len(train)), "n_test": int(len(test)), "sample_frac": sample_frac,
        "contract_shares": shares[shares["section"] == "contract_type"].set_index("level")[
            ["train_share", "test_share", "train_default_rate"]].to_dict(orient="index"),
        "largest_ks_feature": str(overall["ks_statistic"].idxmax()),
        "largest_ks": float(overall["ks_statistic"].max()),
        "ks_by_feature": overall["ks_statistic"].round(4).to_dict(),
        "medians": overall[["train_median", "test_median"]].round(4).to_dict(orient="index"),
    }
    (run_dir / "eda_shift_summary.json").write_text(json.dumps(summary, indent=2),
                                                     encoding="utf-8")
    print(f"Wrote {run_dir}")
    print(json.dumps(summary, indent=2))
    return run_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--smoke", action="store_true",
                        help="write to results/smoke/ even for a full-data run")
    parser.add_argument("--raw-dir", default=str(RAW_DIR))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run(args.sample_frac, args.smoke, Path(args.raw_dir), args=args)


if __name__ == "__main__":
    main()
