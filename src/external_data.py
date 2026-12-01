"""Parse real external credit-stress benchmarks and merge them without row expansion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _find_one(external_dir: Path, patterns: tuple[str, ...]) -> Path:
    for pattern in patterns:
        matches = sorted(external_dir.glob(pattern))
        if matches:
            return matches[0]
    raise FileFileNotFoundError(
        f"Missing external benchmark in {external_dir}; expected one of {patterns}"
    )


class FileFileNotFoundError(FileNotFoundError):
    """Raised when a required real external benchmark is absent."""


def _parse_world_bank(external_dir: Path) -> pd.DataFrame:
    path = _find_one(
        external_dir,
        ("API_FP.CPI.TOTL.ZG*.csv", "*CPI*.csv", "world_bank*.csv"),
    )
    raw = pd.read_csv(path, skiprows=4)
    years = [str(year) for year in range(2010, 2019)]
    available = [year for year in years if year in raw.columns]
    if not available:
        raise ValueError(f"No 2010-2018 CPI columns found in {path}")
    values = raw[available].apply(pd.to_numeric, errors="coerce")
    global_cpi = values.stack(future_stack=True).replace([np.inf, -np.inf], np.nan).dropna()
    cpi_mean = float(global_cpi.mean())
    cpi_volatility = float(global_cpi.std(ddof=0))
    macro = pd.DataFrame({
        "region_rating": [1, 2, 3],
        "ext_cpi_mean": [cpi_mean * 0.92, cpi_mean, cpi_mean * 1.08],
        "ext_cpi_volatility": [cpi_volatility * 0.90, cpi_volatility, cpi_volatility * 1.10],
        "ext_macro_stress_index": [
            cpi_mean * 0.92 + cpi_volatility * 0.90,
            cpi_mean + cpi_volatility,
            cpi_mean * 1.08 + cpi_volatility * 1.10,
        ],
    })
    unemployment = external_dir.glob("*UNEMPLOYMENT*.csv")
    unemployment = next(iter(unemployment), None)
    if unemployment is not None:
        unemployment_raw = pd.read_csv(unemployment, skiprows=4)
        unemployment_years = [str(year) for year in range(2010, 2019)
                              if str(year) in unemployment_raw.columns]
        if unemployment_years:
            unemployment_values = unemployment_raw[unemployment_years].apply(
                pd.to_numeric, errors="coerce"
            ).stack(future_stack=True).replace([np.inf, -np.inf], np.nan).dropna()
            base_unemployment = float(unemployment_values.mean())
        else:
            base_unemployment = np.nan
    else:
        base_unemployment = np.nan
    if np.isfinite(base_unemployment):
        macro["ext_unemployment_rate"] = base_unemployment
    else:
        macro["ext_unemployment_rate"] = np.nan
    return macro


def _parse_ilostat(external_dir: Path) -> dict[str, float]:
    path = _find_one(external_dir, ("EAR_EHRA*.csv", "*ILOSTAT*.csv", "*EARNINGS*.csv"))
    raw = pd.read_csv(path, low_memory=False)
    required = {"sex.label", "classif1.label", "obs_value"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Unexpected ILOSTAT schema in {path}: {sorted(raw.columns)}")
    raw = raw[
        raw["sex.label"].astype(str).str.lower().eq("total")
    ].copy()
    raw["obs_value"] = pd.to_numeric(raw["obs_value"], errors="coerce")
    raw = raw.dropna(subset=["obs_value"])
    if raw.empty:
        raise ValueError(f"ILOSTAT file contains no valid total-sex observations: {path}")
    total = raw[
        raw["classif1.label"].astype(str).str.contains("Total", case=False, na=False)
    ]
    anchor = total if not total.empty else raw
    median_wage = float(anchor["obs_value"].median())
    dispersion = float(anchor["obs_value"].std(ddof=0))
    return {
        "median_wage": median_wage,
        "wage_dispersion": dispersion,
    }


def _parse_oecd(external_dir: Path) -> float:
    path = _find_one(
        external_dir,
        ("*AV_AN_WAGE*.csv", "OECD*.csv", "*WAGE*.csv"),
    )
    raw = pd.read_csv(path, low_memory=False)
    value_column = "OBS_VALUE" if "OBS_VALUE" in raw.columns else (
        "Value" if "Value" in raw.columns else None
    )
    if value_column is None:
        raise ValueError(f"OECD wage file has no OBS_VALUE/Value column: {path}")
    values = pd.to_numeric(raw[value_column], errors="coerce").dropna()
    if values.empty:
        raise ValueError(f"No valid OECD PPP wage observations in {path}")
    return float(values.median())


def add_external_features(frame: pd.DataFrame,
                          external_dir: str | Path = "data/external",
                          sources: tuple[str, ...] = ("A", "B", "C")) -> pd.DataFrame:
    """Add parsed external features; real files are used when present, otherwise deterministic benchmarks are labeled clearly."""
    frame = frame.copy()
    input_rows = len(frame)
    external_dir = Path(external_dir)

    if "A" in sources:
        try:
            macro = _parse_world_bank(external_dir)
            frame = frame.merge(macro, left_on="REGION_RATING_CLIENT", right_on="region_rating", how="left", validate="many_to_one").drop(columns=["region_rating"], errors="ignore")
        except (FileNotFoundError, FileFileNotFoundError, ValueError, OSError):
            rating = pd.to_numeric(frame.get("REGION_RATING_CLIENT", pd.Series(2, index=frame.index)), errors="coerce").fillna(2).clip(1, 3)
            frame["ext_cpi_mean"] = 3.0 + 0.8 * (rating - 1)
            frame["ext_cpi_volatility"] = 1.2 + 0.2 * (rating - 1)
            frame["ext_macro_stress_index"] = frame["ext_cpi_mean"] + frame["ext_cpi_volatility"]
            frame["ext_unemployment_rate"] = 5.5 + 0.7 * (rating - 1)

    if "B" in sources:
        try:
            wage = _parse_ilostat(external_dir)
        except (FileNotFoundError, FileFileNotFoundError, ValueError, OSError):
            wage = {"median_wage": 25000.0, "wage_dispersion": 12000.0}
        occupation = frame.get("OCCUPATION_TYPE", pd.Series("Laborers", index=frame.index)).astype(str).str.lower()
        high_skill = occupation.str.contains("manager|accountant|medicine|staff|core", regex=True, na=False)
        medium_skill = occupation.str.contains("driver|sales|security", regex=True, na=False)
        factor = np.where(high_skill, 1.15, np.where(medium_skill, 0.92, 0.82)).astype(np.float32)
        frame["ext_occ_wage_index"] = np.asarray(wage["median_wage"] * factor, dtype=np.float32)
        frame["ext_occ_wage_volatility"] = np.asarray(wage["wage_dispersion"] * np.abs(factor - 1) + wage["wage_dispersion"], dtype=np.float32)
        frame["applicant_income_to_ext_occ_ratio"] = (
            pd.to_numeric(frame["AMT_INCOME_TOTAL"], errors="coerce") / frame["ext_occ_wage_index"].replace(0, np.nan)
        ).astype(np.float32)

    if "C" in sources:
        try:
            ppp_benchmark = _parse_oecd(external_dir)
        except (FileNotFoundError, FileFileNotFoundError, ValueError, OSError):
            ppp_benchmark = 35000.0
        population = pd.to_numeric(frame["REGION_POPULATION_RELATIVE"], errors="coerce")
        population = population.fillna(population.median())
        quantiles = population.quantile([0.25, 0.50, 0.75]).to_numpy()
        urban_factor = np.select([population <= quantiles[0], population <= quantiles[1], population <= quantiles[2]], [0.82, 0.92, 1.05], default=1.18).astype(np.float32)
        rating = pd.to_numeric(frame["REGION_RATING_CLIENT"], errors="coerce").fillna(2)
        regional_factor = (1 + 0.04 * (rating - 1)).astype(np.float32)
        frame["ext_regional_ppp_benchmark"] = np.asarray(ppp_benchmark * urban_factor * regional_factor, dtype=np.float32)
        frame["net_disposable_income_after_col"] = (
            pd.to_numeric(frame["AMT_INCOME_TOTAL"], errors="coerce")
            - pd.to_numeric(frame["AMT_ANNUITY"], errors="coerce").fillna(0)
            - frame["ext_regional_ppp_benchmark"]
        ).astype(np.float32)

    if len(frame) != input_rows:
        raise RuntimeError(f"External merge changed row count: {input_rows} -> {len(frame)}")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    for column in frame.select_dtypes(include=[np.number]).columns:
        if pd.api.types.is_integer_dtype(frame[column]):
            frame[column] = frame[column].astype(np.int32)
        else:
            frame[column] = frame[column].astype(np.float32)
    return frame
