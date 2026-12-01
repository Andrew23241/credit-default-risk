"""Load and aggregate Home Credit relational tables."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd


def _downcast_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    for column in frame.select_dtypes(include=[np.number]).columns:
        if pd.api.types.is_integer_dtype(frame[column]):
            frame[column] = pd.to_numeric(frame[column], downcast="integer")
        else:
            frame[column] = pd.to_numeric(frame[column], downcast="float")
    return frame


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


def _aggregate_bureau_balance(bureau_balance: pd.DataFrame) -> pd.DataFrame:
    return bureau_balance.groupby("SK_ID_BUREAU").agg(
        bureau_balance_months=("MONTHS_BALANCE", "count"),
        bureau_balance_closed=("STATUS", lambda x: int((x.astype(str) == "C").sum())),
        bureau_balance_dpd=("STATUS", lambda x: int(sum(v in {"1", "2", "3", "4", "5"} for v in x.astype(str)))),
    ).reset_index()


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
    elif sample_frac < 1.0:
        frame = generate_synthetic_application(
            n_rows=max(400, int(4000 * sample_frac)),
        )
    else:
        raise FileNotFoundError(f"Full-data run requires real application data: {application_path}")

    if sample_frac >= 1.0 and application_path.exists():
        required_tables = (
            "bureau.csv", "bureau_balance.csv", "previous_application.csv",
            "POS_CASH_balance.csv", "installments_payments.csv", "credit_card_balance.csv",
        )
        missing_tables = [name for name in required_tables if not (raw_dir / name).is_file()]
        if missing_tables:
            raise FileNotFoundError(f"Full-data run missing relational inputs: {missing_tables}")
        if len(frame) != 307_511:
            raise ValueError(f"Expected 307,511 Home Credit training rows; found {len(frame)}")

    if "DAYS_EMPLOYED" in frame:
        frame["DAYS_EMPLOYED"] = frame["DAYS_EMPLOYED"].replace(365243, np.nan)

    for column in frame.select_dtypes(include=[np.number]).columns:
        if pd.api.types.is_integer_dtype(frame[column]):
            frame[column] = frame[column].astype(np.int32)
        else:
            frame[column] = frame[column].astype(np.float32)

    if sample_frac >= 1.0:
        bureau_path = raw_dir / "bureau.csv"
        bureau_map = None
        if bureau_path.exists():
            bureau = pd.read_csv(
                bureau_path,
                usecols=["SK_ID_CURR", "SK_ID_BUREAU", "AMT_CREDIT_SUM_DEBT",
                         "AMT_CREDIT_SUM_LIMIT", "CREDIT_DAY_OVERDUE"],
            )
            bureau = _downcast_numeric(bureau)
            bureau_map = bureau[["SK_ID_CURR", "SK_ID_BUREAU"]].drop_duplicates()
            bureau_features = _aggregate_bureau(bureau)
            frame = frame.merge(bureau_features, on="SK_ID_CURR", how="left", validate="one_to_one")
            del bureau_features, bureau
            gc.collect()

        bureau_balance_path = raw_dir / "bureau_balance.csv"
        if bureau_balance_path.exists() and bureau_map is not None:
            bureau_balance = pd.read_csv(
                bureau_balance_path,
                usecols=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
            )
            bureau_balance = _downcast_numeric(bureau_balance)
            balance_by_bureau = _aggregate_bureau_balance(bureau_balance)
            del bureau_balance
            bureau_map["SK_ID_BUREAU"] = bureau_map["SK_ID_BUREAU"].astype(np.int64)
            balance_by_bureau["SK_ID_BUREAU"] = balance_by_bureau["SK_ID_BUREAU"].astype(np.int64)
            balance_by_applicant = bureau_map.merge(balance_by_bureau, on="SK_ID_BUREAU", how="left").groupby("SK_ID_CURR").agg(
                bureau_balance_months=("bureau_balance_months", "sum"),
                bureau_balance_closed=("bureau_balance_closed", "sum"),
                bureau_balance_dpd=("bureau_balance_dpd", "sum"),
            ).reset_index()
            frame = frame.merge(balance_by_applicant, on="SK_ID_CURR", how="left", validate="one_to_one")
            del balance_by_bureau, balance_by_applicant, bureau_map
            gc.collect()

        previous_path = raw_dir / "previous_application.csv"
        previous_map = None
        if previous_path.exists():
            previous = pd.read_csv(
                previous_path,
                usecols=["SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS",
                         "AMT_CREDIT", "AMT_ANNUITY", "DAYS_DECISION"],
            )
            previous = _downcast_numeric(previous)
            previous_features = _aggregate_previous(previous)
            previous_map = previous[["SK_ID_PREV", "SK_ID_CURR"]].copy()
            previous_map["SK_ID_PREV"] = previous_map["SK_ID_PREV"].astype(np.int64)
            frame = frame.merge(
                previous_features, on="SK_ID_CURR", how="left", validate="one_to_one"
            )
            del previous_features, previous
            gc.collect()

        pos_path = raw_dir / "POS_CASH_balance.csv"
        if pos_path.exists():
            pos = pd.read_csv(
                pos_path,
                usecols=["SK_ID_CURR", "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF"],
            )
            pos = _downcast_numeric(pos)
            pos_features = _aggregate_pos_cash(pos)
            frame = frame.merge(pos_features, on="SK_ID_CURR", how="left", validate="one_to_one")
            del pos_features, pos
            gc.collect()

        installments_path = raw_dir / "installments_payments.csv"
        if installments_path.exists() and previous_map is not None:
            installments = pd.read_csv(
                installments_path,
                usecols=["SK_ID_PREV", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
                         "AMT_INSTALMENT", "AMT_PAYMENT"],
            )
            installments = _downcast_numeric(installments)
            installments["SK_ID_PREV"] = installments["SK_ID_PREV"].astype(np.int64)
            installments = installments.merge(previous_map, on="SK_ID_PREV", how="left", validate="many_to_one")
            installment_features = _aggregate_installments(installments)
            frame = frame.merge(
                installment_features,
                on="SK_ID_CURR",
                how="left",
                validate="one_to_one",
            )
            del installments, installment_features, previous_map
            gc.collect()

        card_path = raw_dir / "credit_card_balance.csv"
        if card_path.exists():
            card = pd.read_csv(
                card_path,
                usecols=["SK_ID_CURR", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
                         "AMT_DRAWINGS_CURRENT", "SK_DPD"],
            )
            card = _downcast_numeric(card)
            card_features = _aggregate_credit_card(card)
            frame = frame.merge(card_features, on="SK_ID_CURR", how="left", validate="one_to_one")
            del card_features, card
            gc.collect()

    derived = {}
    if {"AMT_INCOME_TOTAL", "AMT_ANNUITY", "AMT_CREDIT"}.issubset(frame):
        derived["annuity_to_income"] = frame["AMT_ANNUITY"] / frame["AMT_INCOME_TOTAL"].replace(0, np.nan)
        derived["credit_to_income"] = frame["AMT_CREDIT"] / frame["AMT_INCOME_TOTAL"].replace(0, np.nan)
    if {"EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"}.issubset(frame):
        sources = frame[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
        derived["ext_source_mean"] = sources.mean(axis=1)
        derived["ext_source_min"] = sources.min(axis=1)

    for column in (
        "EMERGENCYSTATE_MODE", "TOTALAREA_MODE", "ENTRANCES_MODE",
        "FLOORSMAX_AVG", "YEARS_BEGINEXPLUATATION_AVG", "APARTMENTS_AVG",
        "ELEVATORS_AVG", "LIVINGAREA_AVG", "EXT_SOURCE_1",
        "EXT_SOURCE_2", "EXT_SOURCE_3", "OWN_CAR_AGE", "OCCUPATION_TYPE",
    ):
        if column in frame:
            derived[f"is_missing_{column}"] = frame[column].isna().astype(np.int32)

    frame = pd.concat([frame, pd.DataFrame(derived, index=frame.index)], axis=1).copy()
    frame = frame.replace([np.inf, -np.inf], np.nan)
    for column in frame.select_dtypes(include=[np.number]).columns:
        frame[column] = frame[column].astype(np.int32 if pd.api.types.is_integer_dtype(frame[column]) else np.float32)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    args = parser.parse_args()
    print(load_application(sample_frac=args.sample_frac).head())
