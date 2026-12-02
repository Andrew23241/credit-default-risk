"""Load and aggregate Home Credit relational tables."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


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


def _windowed_means(frame: pd.DataFrame, time_column: str,
                    metrics: dict[str, str], prefix: str,
                    month_offsets: bool = False) -> pd.DataFrame:
    windows = {
        "6m": frame[time_column].ge(-6 if month_offsets else -180),
        "12m": frame[time_column].ge(-12 if month_offsets else -365),
        "historical": frame[time_column].lt(-12 if month_offsets else -365),
    }
    output = {}
    for window, mask in windows.items():
        grouped = frame.loc[mask].groupby("SK_ID_CURR", sort=False)
        for metric, name in metrics.items():
            output[f"{prefix}_{name}_{window}_mean"] = grouped[metric].mean()
    for name in metrics.values():
        output[f"{prefix}_{name}_recent_minus_historical_trend"] = (
            output[f"{prefix}_{name}_12m_mean"]
            - output[f"{prefix}_{name}_historical_mean"]
        )
    return pd.DataFrame(output).rename_axis("SK_ID_CURR").reset_index()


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
    active = bureau.loc[bureau["CREDIT_ACTIVE"].eq("Active")].copy()
    active_ratio = active.groupby("SK_ID_CURR", sort=False).agg(
        _debt=("AMT_CREDIT_SUM_DEBT", "sum"),
        _limit=("AMT_CREDIT_SUM_LIMIT", "sum"),
    )
    active_ratio["bureau_active_debt_ratio"] = (
        active_ratio["_debt"] / active_ratio["_limit"].replace(0, np.nan)
    )
    active_ratio = active_ratio[["bureau_active_debt_ratio"]]
    active_for_windows = active.assign(
        _active_debt=active["AMT_CREDIT_SUM_DEBT"],
        _active_limit=active["AMT_CREDIT_SUM_LIMIT"],
    )
    window_features = {}
    for window, mask in {
        "6m": active_for_windows["DAYS_CREDIT"].ge(-180),
        "12m": active_for_windows["DAYS_CREDIT"].ge(-365),
        "historical": active_for_windows["DAYS_CREDIT"].lt(-365),
    }.items():
        grouped = active_for_windows.loc[mask].groupby("SK_ID_CURR", sort=False)
        sums = grouped[["_active_debt", "_active_limit"]].sum(min_count=1)
        window_features[f"bureau_active_debt_ratio_{window}"] = (
            sums["_active_debt"] / sums["_active_limit"].replace(0, np.nan)
        )
    window_features["bureau_active_debt_ratio_recent_minus_historical_trend"] = (
        window_features["bureau_active_debt_ratio_12m"]
        - window_features["bureau_active_debt_ratio_historical"]
    )
    recency = pd.DataFrame(window_features)
    return (balance.join(active_ratio).join(recency).reset_index())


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
    working["underpayment_ratio"] = (1 - working["payment_ratio"]).clip(lower=0)
    all_time = working.groupby("SK_ID_CURR").agg(
        installment_payment_ratio_mean=("payment_ratio", "mean"),
        installment_dpd_mean=("dpd", "mean"),
        installment_late_count=("dpd", lambda x: (x > 0).sum()),
        installment_underpayment_ratio_mean=("underpayment_ratio", "mean"),
    )
    recency = _windowed_means(
        working, "DAYS_INSTALMENT",
        {"dpd": "late_days", "underpayment_ratio": "underpayment_ratio"},
        "installment",
    ).set_index("SK_ID_CURR")
    return all_time.join(recency).reset_index()


def _aggregate_pos_cash(pos: pd.DataFrame) -> pd.DataFrame:
    if "SK_ID_CURR" not in pos:
        return pd.DataFrame(index=[] )
    all_time = pos.groupby("SK_ID_CURR").agg(
        pos_completed_count=("NAME_CONTRACT_STATUS", lambda x: (x == "Completed").sum()),
        pos_dpd_mean=("SK_DPD", "mean"),
        pos_dpd_def_mean=("SK_DPD_DEF", "mean"),
    )
    recency = _windowed_means(
        pos, "MONTHS_BALANCE", {"SK_DPD": "dpd", "SK_DPD_DEF": "dpd_def"},
        "pos", month_offsets=True,
    ).set_index("SK_ID_CURR")
    return all_time.join(recency).reset_index()


def _aggregate_credit_card(card: pd.DataFrame) -> pd.DataFrame:
    if "SK_ID_CURR" not in card:
        return pd.DataFrame(index=[] )
    card = card.copy()
    card["utilization"] = (
        card["AMT_BALANCE"] / card["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    )
    all_time = card.groupby("SK_ID_CURR").agg(
        card_utilization_mean=("utilization", "mean"),
        card_drawings_mean=("AMT_DRAWINGS_CURRENT", "mean"),
        card_dpd_mean=("SK_DPD", "mean"),
    )
    recency = _windowed_means(
        card, "MONTHS_BALANCE", {"utilization": "utilization"},
        "card", month_offsets=True,
    ).set_index("SK_ID_CURR")
    return all_time.join(recency).reset_index()


def load_application(raw_dir: str | Path = "data/raw",
                     sample_frac: float = 1.0,
                     application_file: str = "application_train.csv") -> pd.DataFrame:
    """Load one application table and its applicant-level relational features."""
    if not 0 < sample_frac <= 1:
        raise ValueError("sample_frac must be in (0, 1]")
    raw_dir = Path(raw_dir)
    application_path = raw_dir / application_file
    is_training = application_file == "application_train.csv"
    if application_path.exists():
        frame = pd.read_csv(application_path)
        if sample_frac < 1.0 and is_training:
            frame = frame.groupby("TARGET", group_keys=False).sample(
                frac=sample_frac,
                random_state=42,
            ).reset_index(drop=True)
        elif sample_frac < 1.0 and not is_training:
            raise ValueError("Sampling is supported only for application_train.csv")
    elif sample_frac < 1.0 and is_training and not any(raw_dir.glob("*.csv")):
        frame = generate_synthetic_application(
            n_rows=max(400, int(4000 * sample_frac)),
        )
    else:
        raise FileNotFoundError(f"Real application data is required when raw CSVs are present: {application_path}")

    required_tables = (
            "bureau.csv", "bureau_balance.csv", "previous_application.csv",
            "POS_CASH_balance.csv", "installments_payments.csv", "credit_card_balance.csv",
    )
    missing_tables = [name for name in required_tables if not (raw_dir / name).is_file()]
    if application_path.exists():
        if missing_tables:
            raise FileNotFoundError(f"Missing relational inputs: {missing_tables}")
    if sample_frac >= 1.0 and application_path.exists():
        expected_rows = 307_511 if is_training else 48_744
        if len(frame) != expected_rows:
            raise ValueError(f"Expected {expected_rows:,} rows in {application_file}; found {len(frame):,}")

    if "DAYS_EMPLOYED" in frame:
        frame["is_unemployed_pensioner"] = frame["DAYS_EMPLOYED"].eq(365243).astype(np.int32)
        frame["DAYS_EMPLOYED"] = frame["DAYS_EMPLOYED"].replace(365243, np.nan)

    for column in frame.select_dtypes(include=[np.number]).columns:
        if pd.api.types.is_integer_dtype(frame[column]):
            frame[column] = frame[column].astype(np.int32)
        else:
            frame[column] = frame[column].astype(np.float32)

    if application_path.exists():
        applicant_ids = set(frame["SK_ID_CURR"].to_numpy(dtype=np.int64))
        progress = tqdm(total=6, desc="Relational tables", unit="table")
        bureau_path = raw_dir / "bureau.csv"
        bureau_map = None
        if bureau_path.exists():
            progress.set_postfix_str("bureau")
            bureau = pd.read_csv(
                bureau_path,
                usecols=["SK_ID_CURR", "SK_ID_BUREAU", "AMT_CREDIT_SUM_DEBT",
                         "AMT_CREDIT_SUM_LIMIT", "CREDIT_DAY_OVERDUE", "CREDIT_ACTIVE", "DAYS_CREDIT"],
            )
            bureau = bureau.loc[bureau["SK_ID_CURR"].isin(applicant_ids)]
            bureau = _downcast_numeric(bureau)
            bureau_map = bureau[["SK_ID_CURR", "SK_ID_BUREAU"]].drop_duplicates()
            bureau_features = _aggregate_bureau(bureau)
            frame = frame.merge(bureau_features, on="SK_ID_CURR", how="left", validate="one_to_one")
            del bureau_features, bureau
            gc.collect()
            progress.update(1)

        bureau_balance_path = raw_dir / "bureau_balance.csv"
        if bureau_balance_path.exists() and bureau_map is not None:
            progress.set_postfix_str("bureau_balance")
            bureau_balance = pd.read_csv(
                bureau_balance_path,
                usecols=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
            )
            bureau_balance = bureau_balance.loc[bureau_balance["SK_ID_BUREAU"].isin(
                bureau_map["SK_ID_BUREAU"]
            )]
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
            progress.update(1)

        previous_path = raw_dir / "previous_application.csv"
        previous_map = None
        if previous_path.exists():
            progress.set_postfix_str("previous_application")
            previous = pd.read_csv(
                previous_path,
                usecols=["SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS",
                         "AMT_CREDIT", "AMT_ANNUITY", "DAYS_DECISION"],
            )
            previous = previous.loc[previous["SK_ID_CURR"].isin(applicant_ids)]
            previous = _downcast_numeric(previous)
            previous_features = _aggregate_previous(previous)
            previous_map = previous[["SK_ID_PREV", "SK_ID_CURR"]].copy()
            previous_map["SK_ID_PREV"] = previous_map["SK_ID_PREV"].astype(np.int64)
            frame = frame.merge(
                previous_features, on="SK_ID_CURR", how="left", validate="one_to_one"
            )
            del previous_features, previous
            gc.collect()
            progress.update(1)

        pos_path = raw_dir / "POS_CASH_balance.csv"
        if pos_path.exists():
            progress.set_postfix_str("POS_CASH_balance")
            pos = pd.read_csv(
                pos_path,
                usecols=["SK_ID_CURR", "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF", "MONTHS_BALANCE"],
            )
            pos = pos.loc[pos["SK_ID_CURR"].isin(applicant_ids)]
            pos = _downcast_numeric(pos)
            pos_features = _aggregate_pos_cash(pos)
            frame = frame.merge(pos_features, on="SK_ID_CURR", how="left", validate="one_to_one")
            del pos_features, pos
            gc.collect()
            progress.update(1)

        installments_path = raw_dir / "installments_payments.csv"
        if installments_path.exists() and previous_map is not None:
            progress.set_postfix_str("installments_payments")
            installments = pd.read_csv(
                installments_path,
                usecols=["SK_ID_PREV", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
                         "AMT_INSTALMENT", "AMT_PAYMENT"],
            )
            installments = installments.loc[installments["SK_ID_PREV"].isin(
                previous_map["SK_ID_PREV"]
            )]
            installments = _downcast_numeric(installments)
            installments["SK_ID_PREV"] = installments["SK_ID_PREV"].astype(np.int64)
            installments = installments.merge(
                previous_map, on="SK_ID_PREV", how="left", validate="many_to_one")
            installment_features = _aggregate_installments(installments)
            frame = frame.merge(
                installment_features,
                on="SK_ID_CURR",
                how="left",
                validate="one_to_one",
            )
            del installments, installment_features, previous_map
            gc.collect()
            progress.update(1)

        card_path = raw_dir / "credit_card_balance.csv"
        if card_path.exists():
            progress.set_postfix_str("credit_card_balance")
            card = pd.read_csv(
                card_path,
                usecols=["SK_ID_CURR", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
                         "AMT_DRAWINGS_CURRENT", "SK_DPD", "MONTHS_BALANCE"],
            )
            card = card.loc[card["SK_ID_CURR"].isin(applicant_ids)]
            card = _downcast_numeric(card)
            card_features = _aggregate_credit_card(card)
            frame = frame.merge(card_features, on="SK_ID_CURR", how="left", validate="one_to_one")
            del card_features, card
            gc.collect()
            progress.update(1)
        progress.close()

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


def load_application_test(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Load the official Kaggle test applications with the training feature schema."""
    frame = load_application(raw_dir=raw_dir, application_file="application_test.csv")
    if "TARGET" in frame.columns:
        raise ValueError("application_test.csv must not contain TARGET")
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    args = parser.parse_args()
    print(load_application(sample_frac=args.sample_frac).head())
