"""Track A step A4: process occupational wages (ILOSTAT Czechia, BLS OEWS 2023) and map
them to the 18 Home Credit OCCUPATION_TYPE values.

Inputs (written by scripts/download_external_data.py; never modified here):
    data/external/ilostat_cze/raw/ilostat_EAR_EMTA_SEX_OCU_CUR_NB_A_CZE.csv   mean monthly earnings
    data/external/ilostat_cze/raw/ilostat_EAR_EMTM_SEX_OCU_CUR_NB_A_CZE.csv   median monthly earnings
    data/external/ilostat_cze/raw/ilostat_EMP_TEMP_SEX_OC2_NB_A_CZE.csv        employment, ISCO 2-digit
    data/external/ilostat_cze/raw/ilostat_dic_*.csv                            code labels
    data/external/bls_oews/raw/oesm23nat.zip                                    BLS OEWS May 2023 (optional)
    data/external/occupation_mapping/mappings/home_credit_to_{isco08,soc}.csv  (read-only)

Outputs (NEW folders only):
    data/external/ilostat_cze/processed/ilostat_cze_observations.csv  all original observations, codes + labels
    data/external/ilostat_cze/processed/isco08_1digit_earnings_cze.csv
    data/external/ilostat_cze/processed/isco08_2digit_cze.csv
    data/external/bls_oews/processed/bls_oews_2023_selected.csv        (if the BLS file is present)
    data/external/occupation_wages/processed/home_credit_occupation_wages.csv
    data/external/occupation_wages/processed/mapping_applied.csv

Facts established from the downloaded data (see reports/external_data_audit.md section 2):
* ILOSTAT has no 2-digit EARNINGS for Czechia: only ISCO-08 major groups (1-digit), source
  EU-SILC (BB:301) processed by ILO; local-currency values are in EUR (note T30:387).
  The 2-digit table therefore carries 2-digit EMPLOYMENT (EMP_TEMP_SEX_OC2_NB_A, LFS) and the
  earnings of the 1-digit parent, flagged ``wage_resolution = isco08_1digit_parent``.
* Missing OCCUPATION_TYPE is NOT mapped and NOT imputed.

Scenario window: 2014-2018 (the plan's window for Czech external data; Home Credit carries no
calendar date, so this is a reference period, not a per-applicant join).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.external.download_utils import assert_not_preexisting  # noqa: E402

EXT = ROOT / "data" / "external"
ILO_RAW = EXT / "ilostat_cze" / "raw"
ILO_OUT = EXT / "ilostat_cze" / "processed"
BLS_ZIP = EXT / "bls_oews" / "raw" / "oesm23nat.zip"
BLS_OUT = EXT / "bls_oews" / "processed"
OCC_OUT = EXT / "occupation_wages" / "processed"
MAP_DIR = EXT / "occupation_mapping" / "mappings"
YEARS = list(range(2014, 2019))
CONF_RANK = {"low": 1, "medium": 2, "high": 3}


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert_not_preexisting(path)
    df.to_csv(path, index=False)
    print(f"wrote {path.relative_to(ROOT).as_posix()} ({len(df)} rows)")


def _dic(var: str) -> dict:
    d = pd.read_csv(ILO_RAW / f"ilostat_dic_{var}.csv", dtype=str, encoding="utf-8-sig")
    return dict(zip(d[var], d[f"{var}.label"]))


def load_ilostat() -> pd.DataFrame:
    frames = []
    for f in ["ilostat_EAR_EMTA_SEX_OCU_CUR_NB_A_CZE.csv", "ilostat_EAR_EMTM_SEX_OCU_CUR_NB_A_CZE.csv",
              "ilostat_EMP_TEMP_SEX_OC2_NB_A_CZE.csv"]:
        d = pd.read_csv(ILO_RAW / f, dtype={"time": int}, encoding="utf-8-sig")
        d["file"] = f
        frames.append(d)
    obs = pd.concat(frames, ignore_index=True)
    labels = {v: _dic(v) for v in ("classif1", "note_indicator", "note_source", "obs_status", "source")}
    obs["classif1_label"] = obs["classif1"].map(labels["classif1"])
    src = pd.read_csv(ILO_RAW / "ilostat_dic_source.csv", dtype=str, encoding="utf-8-sig")
    src = src[src["ref_area"] == "CZE"].set_index("source")["source.label"]
    obs["source_label"] = obs["source"].map(src)
    obs["obs_status_label"] = obs["obs_status"].map(labels["obs_status"])

    def _notes(s, dic):
        if pd.isna(s):
            return np.nan
        return " | ".join(dic.get(k, k) for k in str(s).split("_") if k)

    obs["note_indicator_label"] = obs["note_indicator"].map(lambda s: _notes(s, labels["note_indicator"]))
    obs["note_source_label"] = obs["note_source"].map(lambda s: _notes(s, labels["note_source"]))
    return obs


def isco1_table(obs: pd.DataFrame) -> pd.DataFrame:
    e = obs[obs["indicator"].isin(["EAR_EMTA_SEX_OCU_CUR_NB", "EAR_EMTM_SEX_OCU_CUR_NB"])
            & obs["classif1"].str.match(r"OCU_ISCO08_(\d|TOTAL)$")].copy()
    e["stat"] = e["indicator"].map({"EAR_EMTA_SEX_OCU_CUR_NB": "mean", "EAR_EMTM_SEX_OCU_CUR_NB": "median"})
    e["cur"] = e["classif2"].str.replace("CUR_TYPE_", "", regex=False).str.lower()
    e["isco08_1digit"] = e["classif1"].str.replace("OCU_ISCO08_", "", regex=False)
    w = e.pivot_table(index=["isco08_1digit", "classif1_label", "sex", "time"],
                      columns=["stat", "cur"], values="obs_value", aggfunc="first")
    w.columns = [f"{s}_monthly_{c}" for s, c in w.columns]
    w = w.reset_index().rename(columns={"time": "year"})
    w = w.rename(columns={c: c.replace("_lcu", "_eur") for c in w.columns})
    flags = e.groupby(["isco08_1digit", "sex", "time"])["obs_status"].apply(
        lambda s: ",".join(sorted(set(s.dropna())))).rename("obs_status_flags").reset_index()
    w = w.merge(flags.rename(columns={"time": "year"}), on=["isco08_1digit", "sex", "year"], how="left")
    w["currency_note"] = "lcu column is EUR per ILOSTAT note T30:387 'Currency: CZE - Euro (EUR)'"
    w["source"] = "ILOSTAT EAR_EMTA/EAR_EMTM_SEX_OCU_CUR_NB_A, source BB:301 EU-SILC (ILO microdata processing)"
    return w.sort_values(["sex", "year", "isco08_1digit"]).reset_index(drop=True)


def isco2_table(obs: pd.DataFrame, t1: pd.DataFrame) -> pd.DataFrame:
    m = obs[(obs["indicator"] == "EMP_TEMP_SEX_OC2_NB") & (obs["sex"] == "SEX_T")
            & obs["classif1"].str.match(r"OC2_ISCO08_(\d\d|TOTAL)$")].copy()
    m["isco08_2digit"] = m["classif1"].str.replace("OC2_ISCO08_", "", regex=False)
    tot = m[m["isco08_2digit"] == "TOTAL"].set_index(["source", "time"])["obs_value"]
    m = m[m["isco08_2digit"] != "TOTAL"].copy()
    m["employment_thousands"] = m["obs_value"]
    m["employment_share"] = m["obs_value"] / tot.reindex(list(zip(m["source"], m["time"]))).to_numpy()
    m["isco08_1digit_parent"] = m["isco08_2digit"].str[0]
    m = m.rename(columns={"time": "year", "classif1_label": "label"})
    par = t1[t1["sex"] == "SEX_T"][["isco08_1digit", "year", "mean_monthly_eur", "median_monthly_eur"]]
    par = par.rename(columns={"isco08_1digit": "isco08_1digit_parent",
                              "mean_monthly_eur": "parent_mean_monthly_eur",
                              "median_monthly_eur": "parent_median_monthly_eur"})
    m = m.merge(par, on=["isco08_1digit_parent", "year"], how="left")
    m["wage_resolution"] = "isco08_1digit_parent (ILOSTAT publishes no 2-digit earnings for CZE)"
    cols = ["isco08_2digit", "label", "year", "source", "source_label", "employment_thousands",
            "employment_share", "obs_status", "isco08_1digit_parent", "parent_mean_monthly_eur",
            "parent_median_monthly_eur", "wage_resolution"]
    return m[cols].sort_values(["year", "isco08_2digit"]).reset_index(drop=True)


def _load_map(name: str) -> pd.DataFrame:
    d = pd.read_csv(MAP_DIR / name, dtype={"code": str})
    return d[d["code"] != "MISSING"].copy()


def map_isco(t1: pd.DataFrame, t2: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mp = _load_map("home_credit_to_isco08.csv")
    mp["isco08_1digit_parent"] = mp["code"].str[0]
    tt = t1[(t1["sex"] == "SEX_T") & t1["year"].isin(YEARS)].set_index(["isco08_1digit", "year"])
    rel = (tt["mean_monthly_eur"] / tt.xs("TOTAL", level=0)["mean_monthly_eur"].reindex(
        tt.index.get_level_values(1)).to_numpy()).rename("rel")
    # 2-digit employment share (LFS); a 1-digit mapping code takes the sum of its 2-digit children.
    emp = t2[t2["year"].isin(YEARS)].copy()
    applied = []
    for _, r in mp.iterrows():
        rec = r.to_dict()
        for y in YEARS:
            rec[f"rel_wage_{y}"] = rel.get((r["isco08_1digit_parent"], y), np.nan)
        if r["code_level"] == "isco08_2digit":
            e = emp[emp["isco08_2digit"] == r["code"]]
        else:
            e = emp[emp["isco08_1digit_parent"] == r["code"]]
        share_by_year = e.groupby("year")["employment_share"].sum(min_count=1)
        rec["employment_share_mean_2014_2018"] = share_by_year.reindex(YEARS).mean()
        applied.append(rec)
    ap = pd.DataFrame(applied)

    rows = []
    for occ, g in ap.groupby("home_credit_occupation"):
        w = g["weight"].to_numpy(float)
        assert abs(w.sum() - 1) < 1e-9, (occ, w.sum())
        relw = {y: float(np.dot(w, g[f"rel_wage_{y}"])) for y in YEARS}
        rows.append({
            "home_credit_occupation": occ,
            "isco08_codes": "+".join(f"{c}({wt:g})" for c, wt in zip(g["code"], g["weight"])),
            "isco08_confidence_min": min(g["confidence"], key=CONF_RANK.get),
            "isco_wage_rel_mean_2014_2018": float(np.mean(list(relw.values()))),
            "isco_wage_rel_2014": relw[2014], "isco_wage_rel_2018": relw[2018],
            "isco_wage_rel_logchange_2014_2018": float(np.log(relw[2018]) - np.log(relw[2014])),
            "isco_employment_share_mean_2014_2018": float(np.dot(w, g["employment_share_mean_2014_2018"])),
        })
    return pd.DataFrame(rows), ap


def load_bls() -> pd.DataFrame | None:
    if not BLS_ZIP.exists():
        print(f"BLS file not present at {BLS_ZIP.relative_to(ROOT).as_posix()}; BLS columns skipped "
              "(see data/external/bls_oews/metadata/manifest.json for manual instructions)")
        return None
    from scripts.external.xlsx_min import read_xlsx_from_zip
    member, d = read_xlsx_from_zip(BLS_ZIP)
    d = d[(d["AREA"] == "99") & (d["I_GROUP"] == "cross-industry")].copy()
    for c in ("TOT_EMP", "A_MEAN", "A_MEDIAN", "H_MEAN", "H_MEDIAN"):
        d[c] = pd.to_numeric(d[c], errors="coerce")  # '*' / '#' markers become NaN
    d["xlsx_member"] = member
    return d[["OCC_CODE", "OCC_TITLE", "O_GROUP", "TOT_EMP", "A_MEAN", "A_MEDIAN", "H_MEAN",
              "H_MEDIAN", "xlsx_member"]]


def map_soc(bls: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mp = _load_map("home_credit_to_soc.csv")
    allocc = bls.loc[bls["OCC_CODE"] == "00-0000", "A_MEAN"].iloc[0]
    ap = mp.merge(bls[["OCC_CODE", "OCC_TITLE", "A_MEAN", "A_MEDIAN", "TOT_EMP"]],
                  left_on="code", right_on="OCC_CODE", how="left")
    missing = ap[ap["A_MEAN"].isna()]["code"].tolist()
    if missing:
        raise ValueError(f"SOC codes without BLS A_MEAN: {missing}")
    ap["us_wage_rel"] = ap["A_MEAN"] / allocc
    rows = []
    for occ, g in ap.groupby("home_credit_occupation"):
        w = g["weight"].to_numpy(float)
        assert abs(w.sum() - 1) < 1e-9
        rows.append({"home_credit_occupation": occ,
                     "soc_codes": "+".join(f"{c}({wt:g})" for c, wt in zip(g["code"], g["weight"])),
                     "soc_confidence_min": min(g["confidence"], key=CONF_RANK.get),
                     "us_wage_rel_2023": float(np.dot(w, g["us_wage_rel"]))})
    return pd.DataFrame(rows), ap


def main() -> int:
    obs = load_ilostat()
    _write(obs, ILO_OUT / "ilostat_cze_observations.csv")
    t1 = isco1_table(obs)
    _write(t1, ILO_OUT / "isco08_1digit_earnings_cze.csv")
    t2 = isco2_table(obs, t1)
    _write(t2, ILO_OUT / "isco08_2digit_cze.csv")
    occ, ap_isco = map_isco(t1, t2)
    ap_isco["system"] = "isco08"
    applied = [ap_isco]
    bls = load_bls()
    if bls is not None:
        _write(bls[bls["OCC_CODE"].isin(set(_load_map("home_credit_to_soc.csv")["code"]) | {"00-0000"})],
               BLS_OUT / "bls_oews_2023_selected.csv")
        soc, ap_soc = map_soc(bls)
        ap_soc["system"] = "soc2018"
        applied.append(ap_soc)
        occ = occ.merge(soc, on="home_credit_occupation", how="outer")
    occ["missing_occupation_policy"] = "not applicable"
    occ = pd.concat([occ, pd.DataFrame([{
        "home_credit_occupation": "(missing)",
        "missing_occupation_policy": ("not mapped, not imputed: wage columns stay NaN; split into "
                                      "pensioner_no_occupation / unreported in build_external_features.py")}])],
        ignore_index=True)
    if len(occ) != 19:
        raise ValueError(f"expected 18 occupations + missing, got {len(occ)}")
    _write(occ, OCC_OUT / "home_credit_occupation_wages.csv")
    _write(pd.concat(applied, ignore_index=True), OCC_OUT / "mapping_applied.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(occ.drop(columns=["missing_occupation_policy"]).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
