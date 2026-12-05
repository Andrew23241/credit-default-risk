"""Track A guards for the rebuilt external features (fast; data-dependent tests skip if absent).

1. No calendar dates derived from DAYS_* columns anywhere in the new external code.
2. Feature files preserve row count and SK_ID_CURR order of data/raw/application_{train,test}.csv.
3. Files that existed in data/external/ before the rebuild are byte-identical (sha256 manifest).
4. ext2_ columns are not constant unless documented; the validation table matches the files.
5. Feature construction uses no train statistic (row-wise / fold-independent) and never
   imputes a missing occupation.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXT = ROOT / "data" / "external"
FEAT = EXT / "features"
INTEGRITY = EXT / "integrity" / "preexisting_files_sha256.json"
VALIDATION = ROOT / "reports" / "external_feature_validation.csv"
NEW_CODE = [
    ROOT / "scripts" / "download_external_data.py",
    ROOT / "scripts" / "process_occupational_wages.py",
    ROOT / "scripts" / "process_regional_economics.py",
    ROOT / "scripts" / "process_macroeconomic_data.py",
    ROOT / "scripts" / "build_external_features.py",
    *sorted((ROOT / "scripts" / "external").glob("*.py")),
]
# ext2_ columns allowed to be constant (must be justified in reports/external_data_audit.md).
DOCUMENTED_CONSTANTS: set[str] = set()

DATE_FUNCS = r"(to_datetime|to_timedelta|Timedelta|timedelta|DateOffset|datetime64|date_range|relativedelta)"
FORBIDDEN = [
    re.compile(DATE_FUNCS + r"[^\n]*DAYS_"),
    re.compile(r"DAYS_[A-Z_]*[^\n]*" + DATE_FUNCS),
]


# ---------------------------------------------------------------- 1. no DAYS-derived dates
@pytest.mark.parametrize("path", NEW_CODE, ids=lambda p: p.name)
def test_no_days_derived_calendar_dates(path):
    text = path.read_text(encoding="utf-8")
    hits = [m.group(0) for pat in FORBIDDEN for m in pat.finditer(text)]
    assert not hits, f"{path.name}: date construction applied to DAYS_ columns: {hits}"


def test_feature_builder_reads_no_days_columns():
    from scripts.build_external_features import APP_COLS
    assert not [c for c in APP_COLS if c.startswith("DAYS_")]


def test_forbidden_pattern_detector_works():
    bad = "app['date'] = pd.Timestamp('2018-01-01') + pd.to_timedelta(app['DAYS_ID_PUBLISH'], unit='D')"
    assert any(p.search(bad) for p in FORBIDDEN)


def test_honest_user_agent():
    from scripts.external import download_utils, macro_sources
    for ua in (download_utils.USER_AGENT, macro_sources.USER_AGENT):
        assert not ua.lower().startswith("mozilla") and "@" not in ua


# ---------------------------------------------------------------- 3. pre-existing files intact
def _preexisting():
    if not INTEGRITY.exists():
        pytest.skip("integrity manifest not recorded")
    return json.loads(INTEGRITY.read_text(encoding="utf-8"))["files"]


def test_preexisting_external_files_unchanged():
    files = _preexisting()
    assert files, "integrity manifest is empty"
    changed = []
    for rel, meta in files.items():
        p = ROOT / rel
        if not p.exists():
            changed.append(f"{rel}: deleted")
            continue
        if hashlib.sha256(p.read_bytes()).hexdigest() != meta["sha256"]:
            changed.append(f"{rel}: sha256 changed")
    assert not changed, changed


def test_writer_refuses_preexisting_path():
    from scripts.external.download_utils import assert_not_preexisting
    files = _preexisting()
    with pytest.raises(PermissionError):
        assert_not_preexisting(ROOT / next(iter(files)))


# ---------------------------------------------------------------- 5. construction properties
def _lookups():
    occ_path = EXT / "occupation_wages" / "processed" / "home_credit_occupation_wages.csv"
    if not occ_path.exists():
        pytest.skip("processed occupation table not built")
    from scripts.build_external_features import load_lookups
    return load_lookups()


def _toy(occ_index):
    occs = list(occ_index[:3])
    return pd.DataFrame({
        "SK_ID_CURR": [10, 11, 12, 13, 14],
        "OCCUPATION_TYPE": [occs[0], None, occs[1], None, occs[2]],
        "NAME_INCOME_TYPE": ["Working", "Pensioner", "Working", "Working", "State servant"],
        "AMT_INCOME_TOTAL": [100000.0, 80000.0, 150000.0, 120000.0, 90000.0],
        "REGION_RATING_CLIENT": [1, 2, 3, 2, 1],
    })


def test_missing_occupation_not_imputed_and_split():
    from scripts.build_external_features import build
    occ, rating, _ = _lookups()
    f = build(_toy(occ.index), occ, rating)
    occ_cols = [c for c in f.columns if c.startswith("ext2_occ_") and c != "ext2_occ_missing_kind"]
    assert f.loc[[1, 3], occ_cols].isna().all().all()
    assert f.loc[[0, 2, 4], occ_cols].notna().all().all()
    assert f["ext2_occ_missing_kind"].tolist() == [0, 1, 0, 2, 0]
    assert f["ext2_log_income_minus_log_occ_wage_rel_cze"].isna().tolist() == [False, True, False, True, False]


def test_features_are_row_wise_fold_independent():
    from scripts.build_external_features import build
    occ, rating, _ = _lookups()
    app = _toy(occ.index)
    full = build(app, occ, rating)
    part = build(app.iloc[[4, 0, 2]].reset_index(drop=True), occ, rating)
    pd.testing.assert_frame_equal(full.iloc[[4, 0, 2]].reset_index(drop=True), part)


def test_unknown_occupation_raises():
    from scripts.build_external_features import build
    occ, rating, _ = _lookups()
    app = _toy(occ.index)
    app.loc[0, "OCCUPATION_TYPE"] = "Astronauts"
    with pytest.raises(ValueError):
        build(app, occ, rating)


def test_mapping_weights_sum_to_one():
    for name in ("home_credit_to_isco08.csv", "home_credit_to_soc.csv"):
        m = pd.read_csv(EXT / "occupation_mapping" / "mappings" / name, dtype={"code": str})
        m = m[m["code"] != "MISSING"]
        assert m["home_credit_occupation"].nunique() == 18
        s = m.groupby("home_credit_occupation")["weight"].sum()
        assert np.allclose(s, 1.0), s[~np.isclose(s, 1.0)]
        assert set(m["confidence"]) <= {"high", "medium", "low"}


# ---------------------------------------------------------------- 2 + 4. feature files
def _features(split):
    p = FEAT / f"external_features_{split}.parquet"
    raw = ROOT / "data" / "raw" / f"application_{split}.csv"
    if not p.exists() or not raw.exists():
        pytest.skip(f"{p.name} or raw {split} file not present")
    return pd.read_parquet(p), raw


@pytest.mark.parametrize("split", ["train", "test"])
def test_row_count_and_id_order_preserved(split):
    f, raw = _features(split)
    ids = pd.read_csv(raw, usecols=["SK_ID_CURR"])["SK_ID_CURR"].to_numpy()
    assert len(f) == len(ids)
    assert (f["SK_ID_CURR"].to_numpy() == ids).all()
    assert f["SK_ID_CURR"].is_unique


@pytest.mark.parametrize("split", ["train", "test"])
def test_ext2_columns_well_formed(split):
    f, _ = _features(split)
    cols = [c for c in f.columns if c != "SK_ID_CURR"]
    assert cols and all(c.startswith("ext2_") for c in cols)
    assert not [c for c in cols if np.issubdtype(f[c].dtype, np.datetime64)]
    constant = [c for c in cols if f[c].nunique(dropna=True) <= 1 and c not in DOCUMENTED_CONSTANTS]
    assert not constant, f"undocumented constant ext2_ columns: {constant}"
    # occupation lookups cannot have more distinct values than the 18 occupations
    for c in cols:
        if c.startswith("ext2_occ_"):
            assert f[c].nunique() <= 18


def test_validation_table_matches_feature_file():
    f, _ = _features("train")
    if not VALIDATION.exists():
        pytest.skip("validation table not written")
    v = pd.read_csv(VALIDATION)
    in_file = set(v.loc[v["in_feature_file"], "feature"])
    assert in_file == {c for c in f.columns if c.startswith("ext2_")}
    assert set(v["type"]) <= {"genuine", "derived", "simulated", "scenario"}
    assert (v.loc[~v["in_feature_file"], "type"] == "scenario").all()
    assert v["leakage_assessment"].notna().all()
