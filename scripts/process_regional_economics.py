"""Track A step A6: tidy OECD regional (TL2/TL3) and national income-distribution data for
Czechia and build SCENARIO / PROXY parameters.

Inputs (written by scripts/download_external_data.py):
    data/external/oecd_cze/raw/oecd_REG_ECO_DF_INC_B6N_CZ.csv   regional household disposable income
    data/external/oecd_cze/raw/oecd_WISE_IDD_CZE.csv            national income distribution (IDD)
Not available (recorded as failed in data/external/oecd_cze/metadata/manifest.json):
    regional housing cost (HOUSE_COST: no Czech regions) and regional S80/S20 / poverty
    (NoRecordsFound for every country). National IDD inequality is used instead.

Outputs (NEW folder data/external/oecd_cze/processed/):
    oecd_regional_cze_tidy.csv   country, region, region_name, tl_level, year, indicator, unit, prices, value
    oecd_idd_cze_tidy.csv        national IDD series (all measures, ages, methodologies)
    regional_income_tl3_2014_2018.csv  per TL3 region: disposable income per person relative to CZE
    regional_scenario_parameters.csv   quantiles across the 14 TL3 regions + the REGION_RATING_CLIENT
                                       SCENARIO assignment (primary and sensitivity)
    inequality_scenario_2014_2018.csv  national Gini / S80-S20 / poverty, 2014-2018

There is NO join between Home Credit applicants and OECD regions: Home Credit has no
geographic code (REGION_POPULATION_RELATIVE is anonymised; REGION_RATING_CLIENT is an
internal 1-3 rating). The rating-to-quantile assignment below is an explicit, labelled
SCENARIO ASSUMPTION ("better-rated regions behave like richer Czech regions"), not data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.external.download_utils import assert_not_preexisting  # noqa: E402

RAW = ROOT / "data" / "external" / "oecd_cze" / "raw"
OUT = ROOT / "data" / "external" / "oecd_cze" / "processed"
YEARS = list(range(2014, 2019))
# SCENARIO assumption. REGION_RATING_CLIENT 1 has the lowest train default rate (0.0482) and
# 3 the highest (0.1110) (reports/external_data_audit.md section 1.2), so 1 is read as the
# "best" rating. Primary: 1->P75, 2->P50, 3->P25. Sensitivity: 1->P90, 2->P50, 3->P10.
RATING_QUANTILE = {"primary": {1: 0.75, 2: 0.50, 3: 0.25},
                   "sensitivity": {1: 0.90, 2: 0.50, 3: 0.10}}


def _write(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    assert_not_preexisting(p)
    df.to_csv(p, index=False)
    print(f"wrote {p.relative_to(ROOT).as_posix()} ({len(df)} rows)")


def _split(df: pd.DataFrame) -> pd.DataFrame:
    """'CODE: Label' columns (SDMX labels=both) -> code and label columns."""
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        if ": " in c and df[c].dtype == object:
            key = c.split(":")[0].lower()
            parts = df[c].str.split(": ", n=1, expand=True)
            out[key] = parts[0]
            out[f"{key}_label"] = parts[1] if parts.shape[1] > 1 else np.nan
        else:
            out[c.split(":")[0].lower()] = df[c]
    return out


def regional() -> pd.DataFrame:
    d = _split(pd.read_csv(RAW / "oecd_REG_ECO_DF_INC_B6N_CZ.csv", dtype=str))
    t = pd.DataFrame({
        "country": d["country"], "region": d["ref_area"], "region_name": d["ref_area_label"],
        "tl_level": d["territorial_level"], "year": d["time_period"].astype(int),
        "indicator": d["measure"], "indicator_label": d["measure_label"],
        "unit": d["unit_measure"], "unit_label": d["unit_measure_label"],
        "prices": d["prices"], "prices_label": d["prices_label"],
        "value": pd.to_numeric(d["obs_value"], errors="coerce"),
        "obs_status": d["obs_status"], "source_flow": d["dataflow"]})
    return t.sort_values(["indicator", "unit", "prices", "tl_level", "region", "year"]).reset_index(drop=True)


def idd() -> pd.DataFrame:
    d = _split(pd.read_csv(RAW / "oecd_WISE_IDD_CZE.csv", dtype=str))
    keep = ["ref_area", "measure", "measure_label", "statistical_operation", "unit_measure",
            "unit_measure_label", "age", "methodology", "definition", "poverty_line",
            "time_period", "obs_value", "obs_status", "dataflow"]
    t = d[keep].rename(columns={"ref_area": "country", "time_period": "year", "obs_value": "value",
                                "unit_measure": "unit", "unit_measure_label": "unit_label",
                                "dataflow": "source_flow"})
    t["year"] = t["year"].astype(int)
    t["value"] = pd.to_numeric(t["value"], errors="coerce")
    return t.sort_values(["measure", "age", "methodology", "year"]).reset_index(drop=True)


def tl3_relative(t: pd.DataFrame) -> pd.DataFrame:
    s = t[(t["indicator"] == "B6N") & (t["unit"] == "XDC_PS") & (t["prices"] == "V")
          & t["year"].isin(YEARS)]
    nat = s[s["tl_level"] == "CTRY"].set_index("year")["value"]
    tl3 = s[s["tl_level"] == "TL3"].copy()
    tl3["rel_to_cze"] = tl3["value"] / tl3["year"].map(nat)
    g = tl3.groupby(["region", "region_name"]).agg(
        n_years=("year", "nunique"), disp_income_per_person_czk_mean=("value", "mean"),
        rel_to_cze_mean_2014_2018=("rel_to_cze", "mean")).reset_index()
    g["unit"] = "CZK per person, current prices (OECD B6N XDC_PS, V)"
    return g.sort_values("rel_to_cze_mean_2014_2018", ascending=False).reset_index(drop=True)


def scenario_params(g: pd.DataFrame) -> pd.DataFrame:
    v = g["rel_to_cze_mean_2014_2018"].to_numpy(float)
    rows = []
    for variant, mp in RATING_QUANTILE.items():
        for rating, q in mp.items():
            rows.append({"variant": variant, "REGION_RATING_CLIENT": rating, "quantile": q,
                         "tl3_disp_income_rel_to_cze": float(np.quantile(v, q)),
                         "n_tl3_regions": len(v), "window": "2014-2018",
                         "label": "SCENARIO ASSUMPTION - not a geographic join"})
    return pd.DataFrame(rows)


def inequality(t: pd.DataFrame) -> pd.DataFrame:
    sel = [("INC_DISP_GINI", "_Z"), ("QR_INC_DISP", "_Z"), ("D9_1_INC_DISP", "_Z"),
           ("PR_INC_DISP", "PL_50"), ("PR_INC_DISP", "PL_60")]
    rows = []
    for m, pl in sel:
        s = t[(t["measure"] == m) & (t["age"] == "_T") & (t["methodology"] == "METH2012")
              & (t["poverty_line"] == pl) & t["year"].isin(YEARS)].dropna(subset=["value"])
        if s.empty:
            rows.append({"measure": m, "poverty_line": pl, "n_years": 0})
            continue
        rows.append({"measure": m, "measure_label": s["measure_label"].iloc[0], "poverty_line": pl,
                     "unit": s["unit_label"].iloc[0], "n_years": s["year"].nunique(),
                     "years": ",".join(map(str, sorted(s["year"].unique()))),
                     "mean": s["value"].mean(), "min": s["value"].min(), "max": s["value"].max(),
                     "scope": "national (CZE), age total, income definition since 2012",
                     "label": "SCENARIO national constant; no per-applicant join"})
    return pd.DataFrame(rows)


def main() -> int:
    t = regional()
    _write(t, "oecd_regional_cze_tidy.csv")
    i = idd()
    _write(i, "oecd_idd_cze_tidy.csv")
    g = tl3_relative(t)
    _write(g, "regional_income_tl3_2014_2018.csv")
    sp = scenario_params(g)
    _write(sp, "regional_scenario_parameters.csv")
    iq = inequality(i)
    _write(iq, "inequality_scenario_2014_2018.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(g.round(4).to_string(index=False))
        print(sp.round(4).to_string(index=False))
        print(iq.drop(columns=["label", "scope"], errors="ignore").round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
