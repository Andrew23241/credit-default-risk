"""Track A step A7: build the rebuilt external features (prefix ext2_) keyed on SK_ID_CURR,
plus a descriptive validation table.

Reads (read-only):
    data/raw/application_{train,test}.csv  (usecols only)
    data/external/occupation_wages/processed/home_credit_occupation_wages.csv
    data/external/oecd_cze/processed/regional_scenario_parameters.csv
    data/external/oecd_cze/processed/inequality_scenario_2014_2018.csv
    data/external/macro_cze_processed/processed/macro_cze_scenario_2014_2018.csv
Writes (NEW folder data/external/features/ and the report CSV):
    data/external/features/external_features_{train,test}.parquet   SK_ID_CURR + ext2_* (raw row order)
    data/external/features/scenario_parameters.csv                   national scenario constants
    reports/external_feature_validation.csv

Design rules (user decisions, see reports/external_data_audit.md):
* Occupation is the only genuine join key. Occupation features are lookups on
  OCCUPATION_TYPE (at most 18 distinct non-missing values); missing occupation stays NaN
  (never imputed) and is described separately by ext2_occ_missing_kind.
* No calendar dates are derived from DAYS_* columns; macro data enter only as national
  SCENARIO constants (kept out of the feature parquet because a constant column carries no
  per-applicant information) and regional data only via a labelled SCENARIO assumption on
  REGION_RATING_CLIENT.
* No train statistic is used to build any feature, so train and test features are computed
  identically and fold-independently. TARGET is read only for the descriptive columns of the
  validation table.
* No artificial cardinality: no noise, no jitter, no per-row synthetic variation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.external.download_utils import assert_not_preexisting  # noqa: E402

RAW = ROOT / "data" / "raw"
EXT = ROOT / "data" / "external"
FEAT = EXT / "features"
REPORT = ROOT / "reports" / "external_feature_validation.csv"
APP_COLS = ["SK_ID_CURR", "OCCUPATION_TYPE", "NAME_INCOME_TYPE", "AMT_INCOME_TOTAL",
            "REGION_RATING_CLIENT"]

# Feature catalogue: name -> (type, source, deterministic_function_of, leakage assessment, note)
CATALOGUE = {
    "ext2_occ_wage_rel_cze": (
        "genuine", "ILOSTAT EAR_EMTA_SEX_OCU_CUR_NB_A (CZE, EU-SILC) via home_credit_to_isco08.csv",
        "OCCUPATION_TYPE",
        "none: external lookup on OCCUPATION_TYPE, no TARGET or train statistic used",
        "occupation mean monthly earnings / all-occupation mean, Czechia, mean of 2014-2018; ISCO-08 "
        "1-digit resolution (no 2-digit earnings published), mapping weights applied"),
    "ext2_occ_wage_rel_logchange_cze": (
        "genuine", "ILOSTAT EAR_EMTA_SEX_OCU_CUR_NB_A (CZE)", "OCCUPATION_TYPE",
        "none: external lookup on OCCUPATION_TYPE",
        "log(relative wage 2018) - log(relative wage 2014); currency-free"),
    "ext2_occ_emp_share_cze": (
        "genuine", "ILOSTAT EMP_TEMP_SEX_OC2_NB_A (CZE, LFS), ISCO-08 2-digit", "OCCUPATION_TYPE",
        "none: external lookup on OCCUPATION_TYPE",
        "share of Czech employment in the mapped ISCO-08 2-digit groups, mean 2014-2018"),
    "ext2_occ_wage_rel_us": (
        "genuine", "BLS OEWS May 2023 national via home_credit_to_soc.csv", "OCCUPATION_TYPE",
        "none: external lookup on OCCUPATION_TYPE",
        "US occupation mean annual wage / all-occupation mean; a foreign benchmark (different labour market)"),
    "ext2_occ_missing_kind": (
        "derived", "internal OCCUPATION_TYPE + NAME_INCOME_TYPE", "OCCUPATION_TYPE, NAME_INCOME_TYPE",
        "none: uses only applicant fields available at application time",
        "0 = occupation reported, 1 = missing and NAME_INCOME_TYPE == Pensioner "
        "(pensioner_no_occupation), 2 = missing otherwise (unreported); replaces wage imputation"),
    "ext2_log_income_minus_log_occ_wage_rel_cze": (
        "derived", "AMT_INCOME_TOTAL with ext2_occ_wage_rel_cze", "AMT_INCOME_TOTAL, OCCUPATION_TYPE",
        "none: row-level arithmetic, no TARGET or train statistic",
        "log(AMT_INCOME_TOTAL) - log(ext2_occ_wage_rel_cze): income deflated by the occupation's "
        "relative pay; NaN when occupation is missing"),
    "ext2_scn_region_disp_income_rel": (
        "scenario", "OECD DSD_REG_ECO@DF_INC B6N TL3 (CZ), quantiles across 14 TL3 regions",
        "REGION_RATING_CLIENT",
        "none for leakage; but NOT a geographic join - a SCENARIO assumption mapping rating 1/2/3 to "
        "TL3 quantile P75/P50/P25",
        "information-equivalent to REGION_RATING_CLIENT (3 levels, monotone); value = TL3 disposable "
        "income per person relative to Czechia"),
}


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert_not_preexisting(path)
    df.to_csv(path, index=False)
    print(f"wrote {path.relative_to(ROOT).as_posix()} ({len(df)} rows)")


def load_lookups() -> tuple[pd.DataFrame, dict[int, float], pd.DataFrame]:
    occ = pd.read_csv(EXT / "occupation_wages" / "processed" / "home_credit_occupation_wages.csv")
    occ = occ[occ["home_credit_occupation"] != "(missing)"].set_index("home_credit_occupation")
    sp = pd.read_csv(EXT / "oecd_cze" / "processed" / "regional_scenario_parameters.csv")
    rating = sp[sp["variant"] == "primary"].set_index("REGION_RATING_CLIENT")["tl3_disp_income_rel_to_cze"].to_dict()
    macro = pd.read_csv(EXT / "macro_cze_processed" / "processed" / "macro_cze_scenario_2014_2018.csv")
    ineq = pd.read_csv(EXT / "oecd_cze" / "processed" / "inequality_scenario_2014_2018.csv")
    rows = []
    for sid, name in [("fred_CPALTT01CZM659N", "cpi_yoy_pct"),
                      ("ecb_mir_M.CZ.B.A2B.A.C.A.2250.CZK.N", "consumer_loan_aprc_pct"),
                      ("fred_IR3TIB01CZM156N", "pribor_3m_pct")]:
        r = macro[macro["series_id"] == sid].iloc[0]
        for stat, label in [("mean", "baseline"), ("min", "benign"), ("max", "stress")]:
            rows.append({"parameter": f"ext2_scn_{name}_{label}", "value": r[stat], "unit": r["unit"],
                         "source": f"{sid} ({r['window']}, {stat}, n={r['n_obs']})"})
    for m, pl, name in [("INC_DISP_GINI", "_Z", "gini_disp_income"), ("QR_INC_DISP", "_Z", "s80s20"),
                        ("PR_INC_DISP", "PL_50", "poverty_rate_pl50_pct")]:
        r = ineq[(ineq["measure"] == m) & (ineq["poverty_line"] == pl)].iloc[0]
        rows.append({"parameter": f"ext2_scn_{name}_baseline", "value": r["mean"], "unit": r["unit"],
                     "source": f"OECD IDD {m} {pl} CZE, mean {r['years']}"})
    params = pd.DataFrame(rows)
    params["label"] = "SCENARIO national constant (Czechia 2014-2018); not a per-applicant feature"
    return occ, rating, params


def build(app: pd.DataFrame, occ: pd.DataFrame, rating: dict[int, float]) -> pd.DataFrame:
    o = app["OCCUPATION_TYPE"]
    unknown = set(o.dropna().unique()) - set(occ.index)
    if unknown:
        raise ValueError(f"occupations without mapping: {unknown}")
    f = pd.DataFrame({"SK_ID_CURR": app["SK_ID_CURR"].to_numpy()})
    f["ext2_occ_wage_rel_cze"] = o.map(occ["isco_wage_rel_mean_2014_2018"]).to_numpy(float)
    f["ext2_occ_wage_rel_logchange_cze"] = o.map(occ["isco_wage_rel_logchange_2014_2018"]).to_numpy(float)
    f["ext2_occ_emp_share_cze"] = o.map(occ["isco_employment_share_mean_2014_2018"]).to_numpy(float)
    if "us_wage_rel_2023" in occ.columns and occ["us_wage_rel_2023"].notna().any():
        f["ext2_occ_wage_rel_us"] = o.map(occ["us_wage_rel_2023"]).to_numpy(float)
    kind = np.where(o.notna(), 0, np.where(app["NAME_INCOME_TYPE"] == "Pensioner", 1, 2))
    f["ext2_occ_missing_kind"] = kind.astype("int8")
    f["ext2_log_income_minus_log_occ_wage_rel_cze"] = (
        np.log(app["AMT_INCOME_TOTAL"].to_numpy(float)) - np.log(f["ext2_occ_wage_rel_cze"].to_numpy()))
    f["ext2_scn_region_disp_income_rel"] = app["REGION_RATING_CLIENT"].map(rating).to_numpy(float)
    return f


def _auroc(x: pd.Series, y: pd.Series) -> float:
    m = x.notna()
    if m.sum() == 0 or x[m].nunique() < 2 or y[m].nunique() < 2:
        return np.nan
    a = roc_auc_score(y[m], x[m])
    return max(a, 1 - a)


def validate(tr: pd.DataFrame, te: pd.DataFrame, target: pd.Series, params: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in [c for c in tr.columns if c.startswith("ext2_")]:
        x, xt = tr[c].astype(float), te[c].astype(float)
        typ, src, det, leak, note = CATALOGUE[c]
        rows.append({
            "feature": c, "type": typ, "in_feature_file": True, "source": src,
            "n_unique_train": int(x.nunique()), "n_unique_test": int(xt.nunique()),
            "missing_pct_train": round(100 * x.isna().mean(), 4),
            "missing_pct_test": round(100 * xt.isna().mean(), 4),
            "coverage_pct_train": round(100 * x.notna().mean(), 4),
            "coverage_pct_test": round(100 * xt.notna().mean(), 4),
            "min": x.min(), "median": x.median(), "max": x.max(),
            "pearson_corr_target_train": x.corr(target),
            "spearman_corr_target_train": x.corr(target, method="spearman"),
            "auroc_max_train_nonnull": _auroc(x, target),
            "deterministic_function_of": det, "leakage_assessment": leak, "note": note})
    for _, p in params.iterrows():
        rows.append({
            "feature": p["parameter"], "type": "scenario", "in_feature_file": False,
            "source": p["source"], "n_unique_train": 1, "n_unique_test": 1,
            "missing_pct_train": 0.0, "missing_pct_test": 0.0, "coverage_pct_train": 100.0,
            "coverage_pct_test": 100.0, "min": p["value"], "median": p["value"], "max": p["value"],
            "pearson_corr_target_train": np.nan, "spearman_corr_target_train": np.nan,
            "auroc_max_train_nonnull": np.nan, "deterministic_function_of": "constant",
            "leakage_assessment": "none: national constant, no applicant data",
            "note": "SCENARIO constant (" + p["unit"] + "); written to data/external/features/"
                    "scenario_parameters.csv only, because a constant column carries no per-applicant "
                    "information; corr/AUROC undefined"})
    return pd.DataFrame(rows)


def main() -> int:
    occ, rating, params = load_lookups()
    tr_app = pd.read_csv(RAW / "application_train.csv", usecols=APP_COLS + ["TARGET"])
    te_app = pd.read_csv(RAW / "application_test.csv", usecols=APP_COLS)
    tr = build(tr_app, occ, rating)
    te = build(te_app, occ, rating)
    for a, f in ((tr_app, tr), (te_app, te)):
        assert len(a) == len(f) and (a["SK_ID_CURR"].to_numpy() == f["SK_ID_CURR"].to_numpy()).all()
    FEAT.mkdir(parents=True, exist_ok=True)
    for name, f in (("train", tr), ("test", te)):
        p = FEAT / f"external_features_{name}.parquet"
        assert_not_preexisting(p)
        f.to_parquet(p, index=False)
        print(f"wrote {p.relative_to(ROOT).as_posix()} {f.shape}")
    _write_csv(params, FEAT / "scenario_parameters.csv")
    val = validate(tr, te, tr_app["TARGET"], params)
    _write_csv(val, REPORT)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(val[["feature", "type", "n_unique_train", "missing_pct_train", "min", "median", "max",
                   "pearson_corr_target_train", "auroc_max_train_nonnull"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
