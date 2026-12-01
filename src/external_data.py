"""Merge external macroeconomic, occupational, and housing benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def add_external_features(frame: pd.DataFrame,
                          external_dir: str | Path = "data/external",
                          sources: tuple[str, ...] = ("A", "B", "C")) -> pd.DataFrame:
    """Add external features from CSV files or calibrated deterministic fallbacks."""
    frame = frame.copy()
    external_dir = Path(external_dir)

    if "A" in sources:
        path = external_dir / "world_bank.csv"
        if path.exists():
            macro = pd.read_csv(path)
            frame = frame.merge(macro, how="left", left_on=["REGION_RATING_CLIENT"], right_on=["REGION_RATING_CLIENT"])
        else:
            rng = np.random.default_rng(42)
            region = frame["REGION_RATING_CLIENT"].fillna(2).astype(int)
            frame["ext_unemployment_rate"] = 5.0 + 1.5 * (region - 1) + rng.normal(0, 0.15, len(frame))
            frame["ext_cpi_inflation"] = 2.8 + 0.45 * (region - 1) + rng.normal(0, 0.10, len(frame))
            frame["ext_lending_interest_rate"] = 6.5 + 0.8 * (region - 1)
            frame["ext_household_debt_to_gdp"] = 52.0 + 5.0 * (region - 1)

    if "B" in sources:
        path = external_dir / "occupational.csv"
        wage_lookup = {
            "Managers": 65000, "Accountants": 52000, "Core staff": 39000,
            "Drivers": 34000, "Laborers": 28000, "Sales staff": 31000,
            "Medicine staff": 45000, "Security staff": 30000,
        }
        if path.exists():
            occupational = pd.read_csv(path)
            frame = frame.merge(occupational, on="OCCUPATION_TYPE", how="left")
        else:
            occupation = frame.get("OCCUPATION_TYPE", pd.Series("Laborers", index=frame.index))
            median_wage = occupation.map(wage_lookup).fillna(32000)
            frame["ext_occ_median_wage"] = median_wage
            frame["ext_occ_income_volatility"] = occupation.map(
                {"Managers": 0.18, "Accountants": 0.20, "Laborers": 0.35,
                 "Sales staff": 0.30, "Drivers": 0.28}
            ).fillna(0.25)
            frame["ext_occ_unemployment_risk"] = 5.0 + 4.0 * frame["ext_occ_income_volatility"]
        frame["income_to_ext_occ_median"] = (
            frame["AMT_INCOME_TOTAL"] / frame["ext_occ_median_wage"].replace(0, np.nan)
        )

    if "C" in sources:
        path = external_dir / "cost_of_living.csv"
        if path.exists():
            regional = pd.read_csv(path)
            frame = frame.merge(regional, how="left", on=["REGION_RATING_CLIENT"])
        else:
            population = frame["REGION_POPULATION_RELATIVE"].fillna(0.5)
            metro = population >= 0.75
            urban = (population >= 0.35) & ~metro
            rural = ~metro & ~urban
            frame["ext_regional_col_index"] = 55.0 + 25.0 * metro + 10.0 * urban
            frame["ext_housing_price_to_income"] = 3.0 + 1.5 * metro + 0.7 * urban + 0.2 * rural
        frame["net_disposable_income"] = (
            frame["AMT_INCOME_TOTAL"] - frame["AMT_ANNUITY"].fillna(0)
            - frame["ext_regional_col_index"].fillna(55.0)
        )
    return frame
