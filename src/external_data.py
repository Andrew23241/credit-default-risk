"""Parse real external credit-stress benchmarks and merge them without row expansion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

def _parse_world_bank(external_dir: Path) -> dict[str, float]:
    path = external_dir / "world_bank_macro_cpi.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Required World Bank CPI file missing: {path}")
    raw = pd.read_csv(path, skiprows=4)
    years = [str(year) for year in range(2010, 2019)]
    available = [year for year in years if year in raw.columns]
    if not available:
        raise ValueError(f"No 2010-2018 CPI columns found in {path}")
    values = raw[available].apply(pd.to_numeric, errors="coerce")
    global_cpi = values.stack(future_stack=True).replace([np.inf, -np.inf], np.nan).dropna()
    cpi_mean = float(global_cpi.mean())
    cpi_volatility = float(global_cpi.std(ddof=0))
    return {
        "ext_cpi_mean": cpi_mean,
        "ext_cpi_volatility": cpi_volatility,
        "ext_macro_stress_index": cpi_mean + cpi_volatility,
    }


def _parse_ilostat(external_dir: Path) -> dict[str, float]:
    path = external_dir / "ilostat_occupational_wages.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Required ILOSTAT wage file missing: {path}")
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
    classifications = raw["classif1.label"].astype(str).str.lower()
    total = raw[classifications.str.contains("occupation (skill level): total", regex=False)]
    result = {}
    for skill, pattern in (
        ("high", "skill levels 3 and 4"),
        ("medium", "skill level 2"),
        ("low", "skill level 1"),
    ):
        values = raw[classifications.str.contains(pattern, regex=False)]["obs_value"]
        if values.empty:
            values = total["obs_value"] if not total.empty else raw["obs_value"]
        result[f"{skill}_median_wage"] = float(values.median())
        result[f"{skill}_wage_dispersion"] = float(values.std(ddof=0))
    anchor = total["obs_value"] if not total.empty else raw["obs_value"]
    result["median_wage"] = float(anchor.median())
    result["wage_dispersion"] = float(anchor.std(ddof=0))
    return result


def _parse_oecd(external_dir: Path) -> float:
    path = external_dir / "oecd_regional_annual_wages.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Required OECD wage file missing: {path}")
    raw = pd.read_csv(path, low_memory=False)
    value_column = next((name for name in ("OBS_VALUE", "Observation value", "Value") if name in raw.columns), None)
    if value_column is None:
        raise ValueError(f"OECD wage file has no OBS_VALUE/Value column: {path}")
    values = pd.to_numeric(raw[value_column], errors="coerce").dropna()
    if values.empty:
        raise ValueError(f"No valid OECD PPP wage observations in {path}")
    return float(values.median())


def add_external_features(frame: pd.DataFrame,
                          external_dir: str | Path = "data/external",
                          sources: tuple[str, ...] = ("A", "B", "C")) -> pd.DataFrame:
    """Add parsed external features using only the three exact-named real source files."""
    frame = frame.copy()
    input_rows = len(frame)
    input_columns = set(frame.columns)
    external_dir = Path(external_dir)
    if "ext_source_mean" not in frame and {
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"
    }.issubset(frame.columns):
        frame["ext_source_mean"] = frame[
            ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
        ].mean(axis=1)
    has_applicant_key = "SK_ID_CURR" in frame
    if has_applicant_key and frame["SK_ID_CURR"].duplicated().any():
        raise ValueError("Input application frame contains duplicate SK_ID_CURR values")

    required = {
        "A": external_dir / "world_bank_macro_cpi.csv",
        "B": external_dir / "ilostat_occupational_wages.csv",
        "C": external_dir / "oecd_regional_annual_wages.csv",
    }
    for source in sources:
        if source not in required:
            raise ValueError(f"Unknown external source: {source}")
        if not required[source].is_file():
            raise FileNotFoundError(f"Required external source missing: {required[source]}")

    if "A" in sources:
        macro = _parse_world_bank(external_dir)
        for column, value in macro.items():
            frame[column] = np.float32(value)

    if "B" in sources:
        wage = _parse_ilostat(external_dir)
        occupation = frame.get("OCCUPATION_TYPE", pd.Series("Laborers", index=frame.index)).astype(str).str.lower()
        high_skill = occupation.str.contains("manager|accountant|medicine|core staff|high skill", regex=True, na=False)
        medium_skill = occupation.str.contains("driver|sales|security|skilled", regex=True, na=False)
        skill_wage = np.where(high_skill, wage["high_median_wage"],
                      np.where(medium_skill, wage["medium_median_wage"], wage["low_median_wage"]))
        skill_dispersion = np.where(high_skill, wage["high_wage_dispersion"],
                        np.where(medium_skill, wage["medium_wage_dispersion"], wage["low_wage_dispersion"]))
        frame["ext_occ_wage_index"] = np.asarray(skill_wage, dtype=np.float32)
        frame["ext_occ_wage_volatility"] = np.asarray(skill_dispersion, dtype=np.float32)
        frame["applicant_income_to_ext_occ_ratio"] = (
            pd.to_numeric(frame["AMT_INCOME_TOTAL"], errors="coerce") / frame["ext_occ_wage_index"].replace(0, np.nan)
        ).astype(np.float32)

    if "C" in sources:
        ppp_benchmark = _parse_oecd(external_dir)
        frame["ext_oecd_annual_wage_benchmark"] = np.float32(ppp_benchmark)
        frame["net_disposable_income_after_col"] = (
            pd.to_numeric(frame["AMT_INCOME_TOTAL"], errors="coerce")
            - pd.to_numeric(frame["AMT_ANNUITY"], errors="coerce").fillna(0)
            - frame["ext_oecd_annual_wage_benchmark"]
        ).astype(np.float32)
    if "ext_source_mean" in frame and "ext_occ_wage_index" in frame:
        frame["ext_source_mean_x_occ_wage_ratio"] = (
            frame["ext_source_mean"] * frame["applicant_income_to_ext_occ_ratio"]
        ).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    if "net_disposable_income_after_col" in frame and "AMT_ANNUITY" in frame:
        frame["annuity_to_net_disposable_income"] = (
            frame["AMT_ANNUITY"] / frame["net_disposable_income_after_col"].replace(0, np.nan)
        ).replace([np.inf, -np.inf], np.nan).astype(np.float32)

    if len(frame) != input_rows:
        raise RuntimeError(f"External merge changed row count: {input_rows} -> {len(frame)}")
    if has_applicant_key and frame["SK_ID_CURR"].duplicated().any():
        raise RuntimeError("External merge duplicated application rows")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    # Only columns created here from the external sources are checked. Internal columns that
    # merely share the ``ext_`` prefix (e.g. data_loader's ext_source_* summaries) are left
    # untouched, and NaN is preserved so fold-local imputation and missing masks see it
    # (previously every ``ext_*`` column was zero-filled; audit P0-02-F).
    external_columns = [
        column for column in frame.columns
        if column not in input_columns and column != "ext_source_mean"
    ]
    for column in external_columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
        if np.isinf(values).any():
            raise RuntimeError(f"External feature {column} contains infinite values")
    if input_rows == 307_511:
        assert len(frame) == 307_511
    for column in frame.select_dtypes(include=[np.number]).columns:
        if pd.api.types.is_integer_dtype(frame[column]):
            frame[column] = frame[column].astype(np.int32)
        else:
            frame[column] = frame[column].astype(np.float32)
    return frame
