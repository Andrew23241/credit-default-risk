"""Load and aggregate Home Credit relational tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_application(n_rows: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Create schema-matched smoke-test data when Kaggle files are unavailable."""
    rng = np.random.default_rng(seed)
    n = int(n_rows)
    income = rng.lognormal(np.log(18000), 0.55, n)
    credit = income * rng.uniform(2.0, 8.0, n)
    annuity = credit * rng.uniform(0.03, 0.12, n)
    population = rng.uniform(0.01, 1.0, n)
    score = (
        -0.000012 * income
        - 0.000004 * credit
        + 0.00055 * annuity
        + rng.normal(0, 0.8, n)
    )
    probability = 1 / (1 + np.exp(-(-1.2 + score)))
    target = rng.binomial(1, probability)
    occupations = np.array(
        ["Laborers", "Sales staff", "Core staff", "Managers",
         "Accountants", "Drivers", "Medicine staff", "Security staff"]
    )
    frame = pd.DataFrame({
        "SK_ID_CURR": np.arange(100000, 100000 + n),
        "TARGET": target,
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "DAYS_EMPLOYED": rng.choice([-400, -1200, -4000, -8000, 365243], n,
                                    p=[0.15, 0.25, 0.25, 0.25, 0.10]),
        "DAYS_BIRTH": -rng.integers(7000, 22000, n),
        "REGION_POPULATION_RELATIVE": population,
        "REGION_RATING_CLIENT": rng.integers(1, 4, n),
        "OCCUPATION_TYPE": rng.choice(occupations, n),
        "NAME_INCOME_TYPE": rng.choice(["Working", "Commercial associate",
                                        "State servant", "Pensioner"], n),
        "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents",
                                        "Municipal apartment", "Rented apartment"], n),
        "EXT_SOURCE_1": rng.uniform(0, 1, n),
        "EXT_SOURCE_2": rng.uniform(0, 1, n),
        "EXT_SOURCE_3": rng.uniform(0, 1, n),
    })
    frame.loc[rng.random(n) < 0.08, "EXT_SOURCE_1"] = np.nan
    frame.loc[rng.random(n) < 0.12, "EXT_SOURCE_3"] = np.nan
    return frame


def _aggregate_bureau(bureau: pd.DataFrame) -> pd.DataFrame:
    balance = bureau.groupby("SK_ID_CURR").agg(
        bureau_credit_count=("SK_ID_BUREAU", "size"),
        bureau_debt=("AMT_CREDIT_SUM_DEBT", "sum"),
        bureau_credit_limit=("AMT_CREDIT_SUM_LIMIT", "sum"),
        bureau_overdue_count=("CREDIT_DAY_OVERDUE", lambda x: (x > 0).sum()),
    )
    balance["bureau_debt_to_credit"] = (
        balance["bureau_debt"] / balance["bureau_credit_limit"].replace(0, np.nan)
    )
    return balance


def load_application(raw_dir: str | Path = "data/raw",
                     sample_frac: float = 1.0) -> pd.DataFrame:
    """Load application data and optional relational aggregates."""
    raw_dir = Path(raw_dir)
    application_path = raw_dir / "application_train.csv"
    if application_path.exists():
        frame = pd.read_csv(application_path)
        if sample_frac < 1.0:
            frame = frame.groupby("TARGET", group_keys=False).sample(
                frac=sample_frac,
                random_state=42,
            ).reset_index(drop=True)
    else:
        frame = generate_synthetic_application(
            n_rows=max(400, int(4000 * sample_frac)),
        )

    if "DAYS_EMPLOYED" in frame:
        frame["DAYS_EMPLOYED"] = frame["DAYS_EMPLOYED"].replace(365243, np.nan)

    bureau_path = raw_dir / "bureau.csv"
    if bureau_path.exists():
        bureau = pd.read_csv(bureau_path)
        frame = frame.merge(_aggregate_bureau(bureau), on="SK_ID_CURR", how="left")

    if {"AMT_INCOME_TOTAL", "AMT_ANNUITY", "AMT_CREDIT"}.issubset(frame):
        frame["annuity_to_income"] = frame["AMT_ANNUITY"] / frame["AMT_INCOME_TOTAL"].replace(0, np.nan)
        frame["credit_to_income"] = frame["AMT_CREDIT"] / frame["AMT_INCOME_TOTAL"].replace(0, np.nan)
    if {"EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"}.issubset(frame):
        sources = frame[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
        frame["ext_source_mean"] = sources.mean(axis=1)
        frame["ext_source_min"] = sources.min(axis=1)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    args = parser.parse_args()
    print(load_application(sample_frac=args.sample_frac).head())
