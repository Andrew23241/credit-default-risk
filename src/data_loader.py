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
    return balance.reset_index()


def _aggregate_previous(previous: pd.DataFrame) -> pd.DataFrame:
    if "SK_ID_CURR" not in previous:
        return pd.DataFrame(index=[] )
    return previous.groupby("SK_ID_CURR").agg(
        previous_application_count=("SK_ID_PREV", "size"),
        previous_approved_count=("NAME_CONTRACT_STATUS", lambda x: (x == "Approved").sum()),
        previous_refused_count=("NAME_CONTRACT_STATUS", lambda x: (x == "Refused").sum()),
        previous_credit_mean=("AMT_CREDIT", "mean"),
        previous_annuity_mean=("AMT_ANNUITY", "mean"),
        previous_days_decision_mean=("DAYS_DECISION", "mean"),
    ).reset_index()


def _aggregate_installments(installments: pd.DataFrame) -> pd.DataFrame:
    if "SK_ID_CURR" not in installments:
        return pd.DataFrame(index=[] )
    working = installments.copy()
    working["payment_ratio"] = (
        working["AMT_PAYMENT"] / working["AMT_INSTALMENT"].replace(0, np.nan)
    )
    working["dpd"] = (working["DAYS_ENTRY_PAYMENT"] - working["DAYS_INSTALMENT"]).clip(lower=0)
    return working.groupby("SK_ID_CURR").agg(
        installment_payment_ratio_mean=("payment_ratio", "mean"),
        installment_dpd_mean=("dpd", "mean"),
        installment_late_count=("dpd", lambda x: (x > 0).sum()),
    ).reset_index()


def _aggregate_pos_cash(pos: pd.DataFrame) -> pd.DataFrame:
    if "SK_ID_CURR" not in pos:
        return pd.DataFrame(index=[] )
    return pos.groupby("SK_ID_CURR").agg(
        pos_completed_count=("NAME_CONTRACT_STATUS", lambda x: (x == "Completed").sum()),
        pos_dpd_mean=("SK_DPD", "mean"),
        pos_dpd_def_mean=("SK_DPD_DEF", "mean"),
    ).reset_index()


def _aggregate_credit_card(card: pd.DataFrame) -> pd.DataFrame:
    if "SK_ID_CURR" not in card:
        return pd.DataFrame(index=[] )
    card = card.copy()
    card["utilization"] = (
        card["AMT_BALANCE"] / card["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    )
    return card.groupby("SK_ID_CURR").agg(
        card_utilization_mean=("utilization", "mean"),
        card_drawings_mean=("AMT_DRAWINGS_CURRENT", "mean"),
        card_dpd_mean=("SK_DPD", "mean"),
    ).reset_index()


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

    for column in frame.select_dtypes(include=[np.number]).columns:
        if pd.api.types.is_integer_dtype(frame[column]):
            frame[column] = frame[column].astype(np.int32)
        else:
            frame[column] = frame[column].astype(np.float32)

    if sample_frac >= 1.0:
        bureau_path = raw_dir / "bureau.csv"
        if bureau_path.exists():
            bureau = pd.read_csv(
                bureau_path,
                usecols=["SK_ID_CURR", "SK_ID_BUREAU", "AMT_CREDIT_SUM_DEBT",
                         "AMT_CREDIT_SUM_LIMIT", "CREDIT_DAY_OVERDUE"],
            )
            frame = frame.merge(_aggregate_bureau(bureau), on="SK_ID_CURR", how="left")

        previous_path = raw_dir / "previous_application.csv"
        previous_map = None
        if previous_path.exists():
            previous = pd.read_csv(
                previous_path,
                usecols=["SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS",
                         "AMT_CREDIT", "AMT_ANNUITY", "DAYS_DECISION"],
            )
            frame = frame.merge(
                _aggregate_previous(previous), on="SK_ID_CURR", how="left"
            )
            previous_map = previous[["SK_ID_PREV", "SK_ID_CURR"]]

        pos_path = raw_dir / "POS_CASH_balance.csv"
        if pos_path.exists():
            pos = pd.read_csv(
                pos_path,
                usecols=["SK_ID_CURR", "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF"],
            )
            frame = frame.merge(_aggregate_pos_cash(pos), on="SK_ID_CURR", how="left")

        installments_path = raw_dir / "installments_payments.csv"
        if installments_path.exists() and previous_map is not None:
            installments = pd.read_csv(
                installments_path,
                usecols=["SK_ID_PREV", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
                         "AMT_INSTALMENT", "AMT_PAYMENT"],
            ).merge(
                previous_map, on="SK_ID_PREV", how="left"
            )
            frame = frame.merge(
                _aggregate_installments(installments),
                on="SK_ID_CURR",
                how="left",
            )

        card_path = raw_dir / "credit_card_balance.csv"
        if card_path.exists():
            card = pd.read_csv(
                card_path,
                usecols=["SK_ID_CURR", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
                         "AMT_DRAWINGS_CURRENT", "SK_DPD"],
            )
            frame = frame.merge(_aggregate_credit_card(card), on="SK_ID_CURR", how="left")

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
