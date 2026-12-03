"""Step A0: initial data audit for the external-data rebuild (Track A).

Read-only. Profiles
  * every legacy file directly in data/external/ (columns, row counts, key facets),
  * the Home Credit columns that any external join could use
    (OCCUPATION_TYPE, REGION_POPULATION_RELATIVE, REGION_RATING_CLIENT[_W_CITY],
    DAYS_ID_PUBLISH, DAYS_LAST_PHONE_CHANGE, bureau DAYS_CREDIT,
    NAME_EDUCATION_TYPE / NAME_INCOME_TYPE x OCCUPATION_TYPE),
  * the legacy external-feature validity flags in results/external_validity.csv.

Nothing under data/raw/ or data/external/ is written. Output is Markdown on
stdout (used for section 1 of reports/external_data_audit.md) and, with
--json PATH, a machine-readable summary.

Usage:
    .venv/Scripts/python.exe scripts/external/inspect_home_credit_columns.py \
        [--root .] [--json path/to/summary.json] > section1.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP_COLS = [
    "SK_ID_CURR", "OCCUPATION_TYPE", "REGION_POPULATION_RELATIVE",
    "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY", "DAYS_ID_PUBLISH",
    "DAYS_LAST_PHONE_CHANGE", "DAYS_EMPLOYED", "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
]
MISSING = "(missing)"


def md_table(df: pd.DataFrame, index: bool = True, floatfmt: str = "{:.4f}") -> str:
    df = df.copy()
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v).replace("|", r"\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def profile_legacy_external(ext_dir: Path, out: list[str], summary: dict) -> None:
    out.append("### 1.1 Legacy files in `data/external/` (read-only; must stay byte-identical)\n")
    rows = []
    for path in sorted(p for p in ext_dir.iterdir() if p.is_file()):
        skip = 4 if path.name.startswith("world_bank") else 0
        try:
            df = pd.read_csv(path, skiprows=skip, low_memory=False)
            shape = df.shape
            cols = list(df.columns)
        except Exception as exc:  # pragma: no cover - diagnostic only
            shape, cols = ("?", "?"), [f"read error: {exc}"]
        rows.append({"file": path.name, "bytes": path.stat().st_size, "rows": shape[0],
                     "cols": shape[1], "columns": ", ".join(map(str, cols))[:300]})
    tab = pd.DataFrame(rows)
    out.append(md_table(tab, index=False))
    summary["legacy_files"] = rows

    facts = {}
    ilo = pd.read_csv(ext_dir / "ilostat_occupational_wages.csv", low_memory=False)
    facts["ilostat"] = {
        "rows": len(ilo),
        "countries": sorted(ilo["ref_area.label"].dropna().unique().tolist()),
        "indicator": ilo["indicator.label"].dropna().unique().tolist(),
        "classif1": ilo["classif1.label"].dropna().unique().tolist(),
        "n_time_values": int(ilo["time"].nunique()),
        "time_min": str(ilo["time"].min()), "time_max": str(ilo["time"].max()),
        "n_currency_notes": int(ilo["note_indicator.label"].str.extract(r"Currency: ([^|]+)")[0]
                                .str.strip().nunique()),
        "contains_czechia": bool(ilo["ref_area.label"].str.contains("Czech", na=False).any()),
    }
    oecd = pd.read_csv(ext_dir / "oecd_regional_annual_wages.csv", low_memory=False)
    facts["oecd"] = {
        "rows": len(oecd),
        "dataflow": oecd["STRUCTURE_ID"].dropna().unique().tolist(),
        "n_ref_area": int(oecd["REF_AREA"].nunique()),
        "ref_area_examples": sorted(oecd["REF_AREA"].dropna().unique().tolist())[:42],
        "n_unit_measure": int(oecd["UNIT_MEASURE"].nunique()),
        "years": [int(oecd["TIME_PERIOD"].min()), int(oecd["TIME_PERIOD"].max())],
        "aggregate_codes": sorted(c for c in oecd["REF_AREA"].dropna().unique() if c in {"OECD", "EU27", "EA20", "EU"}),
        # OECD TL2/TL3 region codes contain digits (e.g. CZ01); national ISO3 codes do not.
        "has_subnational_regions": bool(oecd["REF_AREA"].astype(str).str.contains(r"\d").any()),
    }
    wb = pd.read_csv(ext_dir / "world_bank_macro_cpi.csv", skiprows=4)
    year_cols = [c for c in wb.columns if str(c).isdigit()]
    cze = wb[wb["Country Code"] == "CZE"]
    facts["world_bank"] = {
        "rows": len(wb), "indicator": wb["Indicator Code"].dropna().unique().tolist(),
        "years": [year_cols[0], year_cols[-1]], "frequency": "annual",
        "cze_2014_2018": {y: (None if cze.empty or pd.isna(cze[y].iloc[0]) else round(float(cze[y].iloc[0]), 6))
                          for y in ["2014", "2015", "2016", "2017", "2018"]},
    }
    summary["legacy_facts"] = facts
    out.append("")
    out.append("Key facts (computed):\n")
    i = facts["ilostat"]
    out.append(f"- **ILOSTAT** (`ilostat_occupational_wages.csv`): {i['rows']} rows; indicator "
               f"'{i['indicator'][0]}'; {len(i['countries'])} countries ({'; '.join(i['countries'])}); "
               f"classification = {len(i['classif1'])} *skill-level* groups (no ISCO-08 codes); "
               f"{i['n_currency_notes']} distinct currencies in notes; time {i['time_min']}..{i['time_max']} "
               f"({i['n_time_values']} distinct periods). Czech Republic present: {i['contains_czechia']}.")
    o = facts["oecd"]
    out.append(f"- **OECD** (`oecd_regional_annual_wages.csv`): {o['rows']} rows; dataflow {o['dataflow']}; "
               f"{o['n_ref_area']} REF_AREA codes (aggregates: {o['aggregate_codes']}), sub-national (TL2/TL3) codes present: {o['has_subnational_regions']}; "
               f"{o['n_unit_measure']} units of measure; years {o['years'][0]}-{o['years'][1]}. "
               "It is the *national* average-annual-wage dataset, not a regional dataset despite the file name.")
    w = facts["world_bank"]
    out.append(f"- **World Bank** (`world_bank_macro_cpi.csv`): {w['rows']} country/aggregate rows; indicator "
               f"{w['indicator']}; annual, {w['years'][0]}-{w['years'][1]}. CZE annual inflation % 2014-2018: "
               f"{w['cze_2014_2018']}. Two companion metadata CSVs (country, indicator) are also present.")
    out.append("")


def profile_legacy_validity(path: Path, out: list[str], summary: dict) -> None:
    """Re-tabulate the Phase-1 legacy-feature validity audit (results/external_validity.csv)."""
    out.append("### 1.3 Legacy external features: constant / low-cardinality / duplicated / poorly matched\n")
    if not path.is_file():
        out.append(f"`{path}` not found; legacy validity not summarised.\n")
        return
    v = pd.read_csv(path, comment="#")
    keep = ["feature", "source_group", "n_unique", "coverage_pct", "zero_filled_rows", "flag",
            "auroc_max", "base_feature", "base_auroc_max", "delta_auroc_max_vs_base", "spearman_with_base"]
    v = v[[c for c in keep if c in v.columns]]
    summary["legacy_validity"] = v.to_dict(orient="records")
    out.append("Source: `results/external_validity.csv` (written by `scripts/audit_external_validity.py`, "
               "full data). Rows with source_group `collateral` are internal EXT_SOURCE features "
               "zero-filled by the legacy `ext_` rule.\n")
    out.append(md_table(v, index=False))
    out.append("")


def cat_profile(train: pd.DataFrame, test: pd.DataFrame, col: str) -> pd.DataFrame:
    tr = train[col].fillna(MISSING) if train[col].dtype == object else train[col]
    te = test[col].fillna(MISSING) if test[col].dtype == object else test[col]
    g = train.assign(_k=tr).groupby("_k", dropna=False)["TARGET"]
    res = pd.DataFrame({
        "train_n": g.size(),
        "train_pct": 100 * g.size() / len(train),
        "default_rate": g.mean(),
        "test_n": te.value_counts(dropna=False),
    })
    res["test_n"] = res["test_n"].fillna(0).astype(int)
    res["train_n"] = res["train_n"].fillna(0).astype(int)  # level seen only in test
    res["test_pct"] = 100 * res["test_n"] / len(test)
    res.index.name = col
    return res.sort_values("train_n", ascending=False)


def num_profile(s: pd.Series) -> dict:
    s_num = pd.to_numeric(s, errors="coerce")
    return {
        "n": int(len(s)), "missing": int(s_num.isna().sum()),
        "missing_pct": round(100 * float(s_num.isna().mean()), 4),
        "n_unique": int(s_num.nunique()), "min": float(s_num.min()), "max": float(s_num.max()),
        "median": float(s_num.median()),
        "n_zero": int((s_num == 0).sum()), "n_positive": int((s_num > 0).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--json", default=None, help="optional path for a JSON summary")
    args = ap.parse_args()
    root = Path(args.root)
    raw = root / "data" / "raw"
    out: list[str] = []
    summary: dict = {}

    profile_legacy_external(root / "data" / "external", out, summary)

    train = pd.read_csv(raw / "application_train.csv", usecols=APP_COLS + ["TARGET"])
    test = pd.read_csv(raw / "application_test.csv", usecols=APP_COLS)
    summary["n_train"], summary["n_test"] = len(train), len(test)
    summary["train_default_rate"] = float(train["TARGET"].mean())
    out.append(f"### 1.2 Home Credit columns relevant to external joins\n")
    out.append(f"application_train: {len(train)} rows, default rate {train['TARGET'].mean():.4f}; "
               f"application_test: {len(test)} rows. Read with `usecols` only.\n")

    # OCCUPATION_TYPE
    occ = cat_profile(train, test, "OCCUPATION_TYPE")
    n_cat = int(train["OCCUPATION_TYPE"].nunique())
    summary["occupation"] = {
        "n_categories_train": n_cat,
        "n_categories_test": int(test["OCCUPATION_TYPE"].nunique()),
        "missing_pct_train": round(100 * float(train["OCCUPATION_TYPE"].isna().mean()), 4),
        "missing_pct_test": round(100 * float(test["OCCUPATION_TYPE"].isna().mean()), 4),
        "table": occ.reset_index().to_dict(orient="records"),
    }
    out.append(f"#### OCCUPATION_TYPE ({n_cat} categories + missing)\n")
    out.append(f"Missing: train {summary['occupation']['missing_pct_train']:.2f}%, "
               f"test {summary['occupation']['missing_pct_test']:.2f}%.\n")
    out.append(md_table(occ.rename(columns={"train_pct": "train_%", "test_pct": "test_%"})))
    out.append("")

    # Missing occupation by income type / education
    for col in ["NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE"]:
        g = train.groupby(col)
        t = pd.DataFrame({
            "train_n": g.size(),
            "occ_missing_n": g["OCCUPATION_TYPE"].apply(lambda s: int(s.isna().sum())),
        })
        t["occ_missing_%"] = 100 * t["occ_missing_n"] / t["train_n"]
        t["share_of_all_missing_%"] = 100 * t["occ_missing_n"] / train["OCCUPATION_TYPE"].isna().sum()
        na = train["OCCUPATION_TYPE"].isna()
        t["default_rate_occ_missing"] = train[na].groupby(col)["TARGET"].mean()
        t["default_rate_occ_present"] = train[~na].groupby(col)["TARGET"].mean()
        t = t.sort_values("train_n", ascending=False)
        summary[f"occ_missing_by_{col}"] = t.reset_index().to_dict(orient="records")
        out.append(f"#### Missing OCCUPATION_TYPE by {col} (train)\n")
        out.append(md_table(t))
        out.append("")
    pens = train["NAME_INCOME_TYPE"].eq("Pensioner")
    sent = train["DAYS_EMPLOYED"].eq(365243)
    occ_na = train["OCCUPATION_TYPE"].isna()
    summary["pensioner_facts"] = {
        "pensioners": int(pens.sum()),
        "pensioners_occ_missing": int((pens & occ_na).sum()),
        "days_employed_365243": int(sent.sum()),
        "days_employed_365243_and_occ_missing": int((sent & occ_na).sum()),
        "occ_missing_total": int(occ_na.sum()),
        "occ_missing_not_pensioner": int((occ_na & ~pens).sum()),
    }
    p = summary["pensioner_facts"]
    out.append(f"Pensioners: {p['pensioners']} (occupation missing for {p['pensioners_occ_missing']}). "
               f"DAYS_EMPLOYED == 365243 sentinel: {p['days_employed_365243']} rows "
               f"(occupation missing for {p['days_employed_365243_and_occ_missing']}). "
               f"Of {p['occ_missing_total']} missing occupations, {p['occ_missing_not_pensioner']} are NOT pensioners.\n")

    # Education x occupation crosstab (counts)
    ct = pd.crosstab(train["OCCUPATION_TYPE"].fillna(MISSING), train["NAME_EDUCATION_TYPE"])
    ct = ct.loc[occ.index]
    out.append("#### OCCUPATION_TYPE x NAME_EDUCATION_TYPE (train counts)\n")
    out.append(md_table(ct))
    out.append("")
    ct2 = pd.crosstab(train["OCCUPATION_TYPE"].fillna(MISSING), train["NAME_INCOME_TYPE"]).loc[occ.index]
    out.append("#### OCCUPATION_TYPE x NAME_INCOME_TYPE (train counts)\n")
    out.append(md_table(ct2))
    out.append("")

    # REGION_POPULATION_RELATIVE
    rp = {}
    for name, df in (("train", train), ("test", test)):
        rp[name] = num_profile(df["REGION_POPULATION_RELATIVE"])
    tr_vals = set(train["REGION_POPULATION_RELATIVE"].dropna().unique())
    te_vals = set(test["REGION_POPULATION_RELATIVE"].dropna().unique())
    rp["n_values_in_test_not_train"] = len(te_vals - tr_vals)
    rp["n_values_shared"] = len(te_vals & tr_vals)
    top = train["REGION_POPULATION_RELATIVE"].value_counts().head(15)
    gtop = train.groupby("REGION_POPULATION_RELATIVE")["TARGET"].mean()
    top_tab = pd.DataFrame({"train_n": top, "train_%": 100 * top / len(train),
                            "default_rate": gtop.reindex(top.index),
                            "test_n": test["REGION_POPULATION_RELATIVE"].value_counts().reindex(top.index).fillna(0).astype(int)})
    top_tab.index = [f"{v:.6f}" for v in top_tab.index]
    top_tab.index.name = "REGION_POPULATION_RELATIVE"
    rp["top15_share_pct"] = float(100 * top.sum() / len(train))
    summary["region_population_relative"] = rp
    out.append("#### REGION_POPULATION_RELATIVE\n")
    out.append(md_table(pd.DataFrame({k: rp[k] for k in ("train", "test")}).T, floatfmt="{:.6f}"))
    out.append(f"\nDistinct values: train {rp['train']['n_unique']}, test {rp['test']['n_unique']}; "
               f"shared {rp['n_values_shared']}, test-only {rp['n_values_in_test_not_train']}. "
               f"Top 15 values cover {rp['top15_share_pct']:.2f}% of train. The column is an anonymised, normalised "
               "population figure of the client's region; it identifies *a* region bucket but carries no "
               "country/NUTS/TL code, so it cannot be joined to OECD region IDs.\n")
    out.append(md_table(top_tab, floatfmt="{:.4f}"))
    out.append("")

    # REGION_RATING_CLIENT*
    summary["region_rating"] = {}
    for col in ["REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY"]:
        t = cat_profile(train, test, col).sort_index()
        summary["region_rating"][col] = t.reset_index().to_dict(orient="records")
        out.append(f"#### {col}\n")
        out.append(md_table(t.rename(columns={"train_pct": "train_%", "test_pct": "test_%"})))
        out.append("")
    agree = float((train["REGION_RATING_CLIENT"] == train["REGION_RATING_CLIENT_W_CITY"]).mean())
    summary["region_rating"]["agreement_pct"] = round(100 * agree, 4)
    xt = pd.crosstab(train["REGION_RATING_CLIENT"], train["REGION_RATING_CLIENT_W_CITY"])
    out.append(f"Agreement REGION_RATING_CLIENT == _W_CITY: {100 * agree:.2f}% of train rows.\n")
    out.append(md_table(xt))
    out.append("")

    # DAYS_* columns
    bureau = pd.read_csv(raw / "bureau.csv", usecols=["SK_ID_CURR", "DAYS_CREDIT"])
    days = {}
    for name, s in (("train.DAYS_ID_PUBLISH", train["DAYS_ID_PUBLISH"]),
                    ("test.DAYS_ID_PUBLISH", test["DAYS_ID_PUBLISH"]),
                    ("train.DAYS_LAST_PHONE_CHANGE", train["DAYS_LAST_PHONE_CHANGE"]),
                    ("test.DAYS_LAST_PHONE_CHANGE", test["DAYS_LAST_PHONE_CHANGE"]),
                    ("bureau.DAYS_CREDIT", bureau["DAYS_CREDIT"])):
        days[name] = num_profile(s)
    days["bureau_rows"] = int(len(bureau))
    days["bureau_n_applicants"] = int(bureau["SK_ID_CURR"].nunique())
    days["train_with_bureau_pct"] = round(100 * float(train["SK_ID_CURR"].isin(bureau["SK_ID_CURR"]).mean()), 4)
    days["test_with_bureau_pct"] = round(100 * float(test["SK_ID_CURR"].isin(bureau["SK_ID_CURR"]).mean()), 4)
    summary["days"] = days
    dtab = pd.DataFrame({k: v for k, v in days.items() if isinstance(v, dict)}).T
    out.append("#### Relative-time columns (days before application; no absolute date exists)\n")
    out.append(md_table(dtab, floatfmt="{:.2f}"))
    out.append(f"\nbureau.csv: {days['bureau_rows']} rows for {days['bureau_n_applicants']} applicants; "
               f"train applicants with any bureau record {days['train_with_bureau_pct']:.2f}%, "
               f"test {days['test_with_bureau_pct']:.2f}%. `n_zero` counts rows where the event happened on the "
               "application day (possible placeholder/sentinel); no column has positive values.\n")

    profile_legacy_validity(root / "results" / "external_validity.csv", out, summary)

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
