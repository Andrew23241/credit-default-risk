"""R2.5: validity table of the rebuilt external features, merged with the legacy audit (one table).

Pre-registration: configs/external_r2.yaml, r25_validity. The rebuilt rows use the helpers of the legacy
audit (scripts/audit_external_validity.py: AUROC_max, 5-fold OOF target rate for a categorical base, Spearman,
functional dependency, MI on the same 100,000-row stratified subsample), so both halves are computed the same
way. Label use: TARGET only for the univariate statistics (MI, AUROC), as in the legacy audit; nothing is fitted.

Output: tables/external_validity_merged.csv (legacy rows copied from results/external_validity.csv, except their test
coverage, which is computed here: post-run addition, review finding SC8, 2026-12-27). Logs: results/revision_r2_validity.log
(2026-12-24 run, kept unchanged) and results/revision_r2_validity_rerun_20261227.log (the 2026-12-27 re-run; it also
prints the SC8 record).
Usage: .venv/Scripts/python.exe scripts/revision/r2_validity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_external_validity import (MI_SUBSAMPLE, SEED, _auc, _functional_dependency,  # noqa: E402
                                     _oof_target_rate, _spearman)
from src.external_data import add_external_features  # noqa: E402

RAW = ROOT / "data" / "raw"
FEAT = ROOT / "data" / "external" / "features"
OCC_WAGES = ROOT / "data" / "external" / "occupation_wages" / "processed" / "home_credit_occupation_wages.csv"
LEGACY = ROOT / "results" / "external_validity.csv"
OUT = ROOT / "tables" / "external_validity_merged.csv"

LEGACY_EXTERNAL = ["ext_cpi_mean", "ext_cpi_volatility", "ext_macro_stress_index", "ext_occ_wage_index",
                   "ext_occ_wage_volatility", "applicant_income_to_ext_occ_ratio", "ext_oecd_annual_wage_benchmark",
                   "net_disposable_income_after_col", "ext_source_mean_x_occ_wage_ratio",
                   "annuity_to_net_disposable_income"]
LEGACY_INPUTS = ["SK_ID_CURR", "OCCUPATION_TYPE", "AMT_INCOME_TOTAL", "AMT_ANNUITY",
                 "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]      # every column the 10 legacy features read
REBUILT = {   # feature: (source group, base column, base kind)
    "ext2_occ_wage_rel_cze": ("B rebuilt (ILOSTAT CZE)", "OCCUPATION_TYPE", "categorical"),
    "ext2_occ_wage_rel_logchange_cze": ("B rebuilt (ILOSTAT CZE)", "OCCUPATION_TYPE", "categorical"),
    "ext2_occ_emp_share_cze": ("B rebuilt (ILOSTAT CZE)", "OCCUPATION_TYPE", "categorical"),
    "ext2_occ_wage_rel_us": ("B rebuilt (BLS OEWS)", "OCCUPATION_TYPE", "categorical"),
    "ext2_log_income_minus_log_occ_wage_rel_cze": ("B rebuilt x internal", "AMT_INCOME_TOTAL", "numeric"),
    "ext2_scn_region_disp_income_rel": ("C rebuilt (OECD regional)", "REGION_RATING_CLIENT", "numeric"),
    "ext2_occ_missing_kind": ("internal (not external)", "OCCUPATION_TYPE", "categorical"),
}


def legacy_coverage(name):
    """Coverage % of the 10 legacy columns on one application table (post-run addition, SC8): the legacy builder
    src.external_data.add_external_features (sources A, B, C) on the raw columns it reads. It keeps NaN (no NaN->0
    fill since P0-02-F), so the non-null share equals the legacy audit's definition, 100 * (non-null rows - NaN->0
    fills) / n. No label is read; nothing is fitted."""
    e = add_external_features(pd.read_csv(RAW / name, usecols=LEGACY_INPUTS), sources=("A", "B", "C"))
    return {c: round(100 * float(e[c].notna().mean()), 4) for c in LEGACY_EXTERNAL}


def main():
    app = pd.read_csv(RAW / "application_train.csv",
                      usecols=["SK_ID_CURR", "TARGET", "OCCUPATION_TYPE", "AMT_INCOME_TOTAL",
                               "REGION_RATING_CLIENT", "NAME_INCOME_TYPE"])
    tr = app[["SK_ID_CURR"]].merge(pd.read_parquet(FEAT / "external_features_train.parquet"), on="SK_ID_CURR",
                                   how="left", validate="one_to_one")
    te = pd.read_parquet(FEAT / "external_features_test.parquet")
    y = app["TARGET"].to_numpy()
    mi_idx, _ = train_test_split(np.arange(len(y)), train_size=MI_SUBSAMPLE, stratify=y, random_state=SEED)
    mi_idx = np.sort(mi_idx)

    def mi(x):                                     # scripts/audit_external_validity.py, main(): mi()
        v = pd.to_numeric(x, errors="coerce").astype(np.float64).to_numpy()[mi_idx]
        if np.nanstd(v) == 0 or np.unique(v[np.isfinite(v)]).size < 2:
            return 0.0
        v = np.where(np.isfinite(v), v, np.nanmedian(v))
        if np.unique(v).size <= 20:
            codes = pd.Series(v).astype("category").cat.codes.to_numpy().reshape(-1, 1)
            return float(mutual_info_classif(codes, y[mi_idx], discrete_features=True, random_state=SEED)[0])
        return float(mutual_info_classif(v.reshape(-1, 1), y[mi_idx], discrete_features=False,
                                         n_neighbors=3, random_state=SEED)[0])

    occ = app["OCCUPATION_TYPE"]
    occ_code = occ.astype("category").cat.codes.astype(float)     # alphabetical, target-free; NaN -> -1
    occ_rate = _oof_target_rate(y, occ.fillna("__MISSING__"))
    conf = pd.read_csv(OCC_WAGES).set_index("home_credit_occupation")["isco08_confidence_min"]
    conf_row = occ.map(conf)
    rows = []
    for f, (grp, base, kind) in REBUILT.items():
        v = pd.to_numeric(tr[f], errors="coerce").astype(np.float64)
        raw, amax = _auc(y, v.to_numpy())
        if kind == "categorical":
            b_raw, b_max = _auc(y, occ_rate)
            rho = _spearman(v, occ_code)
            fd = _functional_dependency(v.fillna(-999.0), occ.fillna("__MISSING__"))
        else:
            bv = pd.to_numeric(app[base], errors="coerce").astype(np.float64)
            b_raw, b_max = _auc(y, bv.to_numpy())
            rho = _spearman(v, bv)
            fd = _functional_dependency(v.fillna(-999.0), app[base].astype(str))
        m = v.notna()
        c = conf_row[m].value_counts(normalize=True) if "occ_wage" in f or "occ_emp" in f else None
        rows.append({
            "feature": f, "part": "rebuilt", "source_group": grp,
            "n_unique": int(v.nunique()), "coverage_pct_train": round(100 * m.mean(), 4),
            "coverage_pct_test": round(100 * pd.to_numeric(te[f], errors="coerce").notna().mean(), 4),
            "mi_target": mi(v), "auroc_raw": raw, "auroc_max": amax, "base_feature": base,
            "base_auroc_max": b_max, "spearman_with_base": rho, "function_of_base": fd,
            "delta_auroc_max_vs_base": amax - b_max,
            "isco_join_confidence": (None if c is None else
                                     "; ".join(f"{k} {100 * v_:.1f}%" for k, v_ in c.items())),
        })
    leg = pd.read_csv(LEGACY, comment="#")
    leg = leg[leg["feature"].isin(LEGACY_EXTERNAL)]          # the 10 external-derived columns of the audit
    cov_tr, cov_te = legacy_coverage("application_train.csv"), legacy_coverage("application_test.csv")
    bad = {f: (cov_tr[f], float(v)) for f, v in zip(leg["feature"], leg["coverage_pct"]) if abs(cov_tr[f] - float(v)) > 1e-9}
    if bad:                                                  # same computation as the audit, checked on train
        raise RuntimeError(f"legacy train coverage not reproduced (computed, audit): {bad}")
    leg_rows = pd.DataFrame({
        "feature": leg["feature"], "part": "legacy", "source_group": leg["source_group"],
        "n_unique": leg["n_unique"], "coverage_pct_train": leg["coverage_pct"],
        "coverage_pct_test": leg["feature"].map(cov_te),
        "mi_target": leg["mi_target"], "auroc_raw": leg["auroc_raw"], "auroc_max": leg["auroc_max"],
        "base_feature": leg["base_feature"], "base_auroc_max": leg["base_auroc_max"],
        "spearman_with_base": leg["spearman_with_base"],
        "function_of_base": leg["functional_dependency_on_base"],
        "delta_auroc_max_vs_base": leg["delta_auroc_max_vs_base"], "isco_join_confidence": None,
        "flag": leg["flag"]})
    out = pd.concat([leg_rows, pd.DataFrame(rows)], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 40):
        print(out[["feature", "part", "n_unique", "coverage_pct_train", "mi_target", "auroc_max",
                   "base_feature", "base_auroc_max", "spearman_with_base", "function_of_base",
                   "isco_join_confidence"]].round(4).to_string(index=False))
    # record of the SC8 computation (post-run addition, round-2 review D1 / RPT-8, 2026-12-27); the log of that run
    # is results/revision_r2_validity_rerun_20261227.log (the 2026-12-24 log results/revision_r2_validity.log is
    # kept unchanged)
    import hashlib
    feats = list(leg["feature"])
    diffs = [abs(cov_tr[f] - float(v)) for f, v in zip(feats, leg["coverage_pct"])]
    print(f"\n[SC8] legacy coverage % recomputed with src.external_data.add_external_features (sources A, B, C) on the "
          f"raw columns {', '.join(LEGACY_INPUTS)} of application_train.csv and application_test.csv; no label is "
          f"read and nothing is fitted")
    print(pd.DataFrame({"feature": feats, "coverage_pct_train_audit": leg["coverage_pct"].to_numpy(dtype=float),
                        "coverage_pct_train_recomputed": [cov_tr[f] for f in feats],
                        "coverage_pct_test": [cov_te[f] for f in feats]}).to_string(index=False))
    print(f"[SC8] train coverage reproduced for {sum(d <= 1e-9 for d in diffs)} of {len(feats)} legacy columns "
          f"(max |diff| {max(diffs):.3g}; the script stops if any differs by more than 1e-9)")
    print(f"[SC8] scripts/revision/r2_validity.py SHA-256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
