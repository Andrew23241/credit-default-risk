"""Track A step A5: tidy the Czech macro series already downloaded in step A3 and build
SCENARIO parameters for 2014-2018.

Inputs (pre-existing, read-only; verified against
data/external/integrity/preexisting_files_sha256.json by the tests):
    data/external/macro_cze/raw/fred_*.csv, ecb_MIR_*.csv, czso_010022_cpi.csv,
    worldbank_CZE_*.json

Outputs (NEW folder data/external/macro_cze_processed/processed/):
    macro_cze_monthly_tidy.csv   series_id, provider, date (YYYY-MM), value, unit, description
    macro_cze_annual_tidy.csv    World Bank annual series
    macro_cze_scenario_2014_2018.csv  per-series distribution over 2014-01..2018-12
                                       (n, mean, std, min, p10, median, p90, max)

There is NO per-applicant join: Home Credit has no calendar application date and the
user decision forbids deriving one from DAYS_* columns. The scenario table is a set of
labelled national constants (baseline = mean, benign = min, stress = max of the window)
for stress-test arithmetic and reporting only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.external.download_utils import assert_not_preexisting  # noqa: E402
from scripts.external.macro_sources import FRED_SERIES, MIR_SERIES  # noqa: E402

RAW = ROOT / "data" / "external" / "macro_cze" / "raw"
OUT = ROOT / "data" / "external" / "macro_cze_processed" / "processed"
WINDOW = ("2014-01", "2018-12")

# Units: FRED units follow the series definitions in macro_sources.FRED_SERIES
# (index level / % growth / % per annum); ECB MIR UNIT column = PCPA (% per annum);
# CZSO 010022 indices use the period named in casz_kod as base = 100.
FRED_UNITS = {
    # Base years of the two index series were not recorded at download time (the A3
    # manifest with FRED page metadata is not on disk), so none is asserted here.
    "CZECPIALLMINMEI": "index level (base year not recorded)",
    "CPALTT01CZM657N": "% change on previous period",
    "CPALTT01CZM659N": "% change on same period previous year",
    "CP0000CZM086NEST": "index level (base year not recorded)",
    "IR3TIB01CZM156N": "% per annum",
    "IRSTCI01CZM156N": "% per annum",
}
CZSO_CASZ = {"B": ("czso_cpi_total_mom_index", "index, previous month = 100"),
             "C": ("czso_cpi_total_yoy_index", "index, same month previous year = 100"),
             "K": ("czso_cpi_total_12m_avg_index", "index, 12-month average vs previous 12 months = 100")}


def _write(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    assert_not_preexisting(p)
    df.to_csv(p, index=False)
    print(f"wrote {p.relative_to(ROOT).as_posix()} ({len(df)} rows)")


def monthly() -> pd.DataFrame:
    frames = []
    for sid, desc in FRED_SERIES.items():
        d = pd.read_csv(RAW / f"fred_{sid}.csv")
        d = d.rename(columns={"observation_date": "date", sid: "value"})
        d["date"] = d["date"].str[:7]
        d["value"] = pd.to_numeric(d["value"], errors="coerce")
        frames.append(d.assign(series_id=f"fred_{sid}", provider="FRED", description=desc,
                               unit=FRED_UNITS[sid], raw_file=f"fred_{sid}.csv"))
    for key, desc in MIR_SERIES.items():
        f = f"ecb_MIR_{key.replace('.', '_')}.csv"
        d = pd.read_csv(RAW / f, dtype=str)
        d = d[["TIME_PERIOD", "OBS_VALUE", "UNIT"]].rename(columns={"TIME_PERIOD": "date", "OBS_VALUE": "value"})
        d["value"] = pd.to_numeric(d["value"], errors="coerce")
        u = d.pop("UNIT")
        d["unit"] = u.map({"PCPA": "% per annum"}).fillna(u)
        frames.append(d.assign(series_id=f"ecb_mir_{key}", provider="ECB MIR", description=desc, raw_file=f))
    c = pd.read_csv(RAW / "czso_010022_cpi.csv", dtype=str)
    c = c[c["ucel_kod"].isna() & c["casz_kod"].isin(CZSO_CASZ)].copy()  # all-items index only
    c["date"] = c["obdobido"].str[:7]  # month the observation refers to (end of period)
    c["value"] = pd.to_numeric(c["hodnota"], errors="coerce")
    for k, (sid, unit) in CZSO_CASZ.items():
        d = c[c["casz_kod"] == k][["date", "value"]]
        frames.append(d.assign(series_id=sid, provider="CZSO 010022", unit=unit,
                               description=f"CZSO consumer price index, all items, comparison basis {k}",
                               raw_file="czso_010022_cpi.csv"))
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["value"]).sort_values(["series_id", "date"])
    dup = out.duplicated(["series_id", "date"]).sum()
    if dup:
        raise ValueError(f"{dup} duplicate (series, month) rows")
    return out[["series_id", "provider", "date", "value", "unit", "description", "raw_file"]].reset_index(drop=True)


def annual() -> pd.DataFrame:
    frames = []
    for ind in ("FP.CPI.TOTL.ZG", "FR.INR.LEND"):
        f = f"worldbank_CZE_{ind}.json"
        recs = json.loads((RAW / f).read_text(encoding="utf-8-sig"))[1]
        d = pd.DataFrame([{"year": int(r["date"]), "value": r["value"], "description": r["indicator"]["value"]}
                          for r in recs])
        frames.append(d.assign(series_id=f"worldbank_{ind}", provider="World Bank WDI",
                               unit="% (annual)", raw_file=f))
    out = pd.concat(frames, ignore_index=True).dropna(subset=["value"])
    return out.sort_values(["series_id", "year"]).reset_index(drop=True)


def scenario(m: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    w = m[(m["date"] >= WINDOW[0]) & (m["date"] <= WINDOW[1])]
    rows = []
    for sid, g in w.groupby("series_id"):
        v = g["value"].to_numpy(float)
        rows.append({"series_id": sid, "frequency": "monthly", "unit": g["unit"].iloc[0],
                     "window": f"{WINDOW[0]}..{WINDOW[1]}", "n_obs": len(v),
                     "first_period": g["date"].min(), "last_period": g["date"].max(),
                     "mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else np.nan, "min": v.min(),
                     "p10": np.percentile(v, 10), "median": np.median(v),
                     "p90": np.percentile(v, 90), "max": v.max()})
    wa = a[(a["year"] >= 2014) & (a["year"] <= 2018)]
    for sid, g in wa.groupby("series_id"):
        v = g["value"].to_numpy(float)
        rows.append({"series_id": sid, "frequency": "annual", "unit": g["unit"].iloc[0],
                     "window": "2014..2018", "n_obs": len(v), "first_period": str(g["year"].min()),
                     "last_period": str(g["year"].max()), "mean": v.mean(),
                     "std": v.std(ddof=1) if len(v) > 1 else np.nan, "min": v.min(),
                     "p10": np.percentile(v, 10), "median": np.median(v),
                     "p90": np.percentile(v, 90), "max": v.max()})
    s = pd.DataFrame(rows)
    s["scenario_use"] = ("SCENARIO national constant (baseline=mean, benign=min, stress=max); "
                         "no per-applicant date join")
    return s


def main() -> int:
    m = monthly()
    _write(m, "macro_cze_monthly_tidy.csv")
    a = annual()
    _write(a, "macro_cze_annual_tidy.csv")
    s = scenario(m, a)
    _write(s, "macro_cze_scenario_2014_2018.csv")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(s.drop(columns=["scenario_use", "unit"]).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
