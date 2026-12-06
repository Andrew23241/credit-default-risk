import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.findings import m3_missing_patterns as m3  # noqa: E402


def _frame(n, seed, with_target=True, full_rate=0.5):
    rng = np.random.default_rng(seed)
    housing = rng.choice(["House / apartment", "With parents", "Rented apartment"], n,
                         p=[0.7, 0.2, 0.1])
    contract = rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1])
    # full-block-missing much more likely for revolving loans
    p_full = np.where(contract == "Revolving loans", 0.9, full_rate)
    full = rng.random(n) < p_full
    df = pd.DataFrame({"SK_ID_CURR": np.arange(n) + 100000 * (1 + seed),
                       "NAME_HOUSING_TYPE": housing, "NAME_CONTRACT_TYPE": contract,
                       "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner"], n),
                       "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n),
                       "EXT_SOURCE_1": rng.random(n), "AMT_INCOME_TOTAL": rng.random(n)})
    for c in ("APARTMENTS_AVG", "APARTMENTS_MODE", "APARTMENTS_MEDI", "HOUSETYPE_MODE"):
        v = rng.random(n).astype(object) if c != "HOUSETYPE_MODE" else np.array(["block"] * n, object)
        v[full] = np.nan
        df[c] = v
    # one partial pattern: only _MODE missing on some non-full rows
    part = (~full) & (rng.random(n) < 0.1)
    df.loc[part, "APARTMENTS_MODE"] = np.nan
    df.loc[rng.random(n) < 0.3, "EXT_SOURCE_1"] = np.nan
    if with_target:
        df["TARGET"] = (rng.random(n) < np.where(full, 0.15, 0.05)).astype(int)
    return df, full


def test_building_columns_and_groups():
    cols = ["A_AVG", "B_MODE", "C_MEDI", "EXT_SOURCE_1", "AMT_REQ_CREDIT_BUREAU_DAY",
            "OBS_30_CNT_SOCIAL_CIRCLE", "X"]
    assert m3.building_columns(cols) == ["A_AVG", "B_MODE", "C_MEDI"]
    g = m3.column_groups(cols)
    assert g["building_block"] == ["A_AVG", "B_MODE", "C_MEDI"]
    assert g["other"] == ["X"] and g["SOCIAL_CIRCLE_*"] == ["OBS_30_CNT_SOCIAL_CIRCLE"]


def test_pattern_table_counts_and_rates():
    keys = np.array(["11", "11", "00", "01"], object)
    y = np.array([1, 0, 0, 1])
    t = m3.pattern_table(keys, y, np.array(["11", "10"], object))
    row = t.set_index("pattern")
    assert row.loc["11", "train_n"] == 2 and row.loc["11", "default_rate"] == 0.5
    assert row.loc["10", "train_n"] == 0 and row.loc["10", "test_share"] == 0.5
    assert t["train_share"].sum() == pytest.approx(1) and t["test_share"].sum() == pytest.approx(1)
    assert row.loc["11", "n_missing"] == 2


def test_shift_tvd_zero_for_identical_and_one_for_disjoint():
    k = np.array(["a", "b"] * 100, object)
    t = m3.pattern_table(k, np.zeros(200, int), k)
    assert m3.shift_tests(t)["tvd"] == pytest.approx(0)
    t2 = m3.pattern_table(np.array(["a"] * 100, object), np.zeros(100, int),
                          np.array(["b"] * 100, object))
    assert m3.shift_tests(t2)["tvd"] == pytest.approx(1)


def test_analyse_recovers_planted_structure(tmp_path):
    train, full = _frame(6000, 0)
    test, _ = _frame(2000, 1, with_target=False)
    folds = pd.DataFrame({"SK_ID_CURR": train["SK_ID_CURR"], "fold": np.arange(6000) % 5 + 1})
    s, tables = m3.analyse(train, test, folds)
    bb = s["building_block"]
    assert s["n_building_columns"] == 4
    assert bb["status"]["full"]["train_n"] == int(full.sum())
    assert bb["n_distinct_patterns_train"] == 3  # none, full, only-MODE
    fm = bb["full_missing_vs_rest_default"]
    assert fm["flag"]["default_rate"] > fm["not_flag"]["default_rate"] and fm["p_value"] < 1e-6
    ct = s["full_missing_by_category"]["NAME_CONTRACT_TYPE"]
    assert ct["p_value"] < 1e-6 and ct["levels"]["Revolving loans"]["full_missing_share"] > 0.8
    assert s["full_missing_by_category"]["NAME_HOUSING_TYPE"]["cramers_v"] < 0.1
    assert len(tables["full_missing_by_fold"]) == 5
    assert s["building_block"]["shift_patterns"]["tvd"] < 0.1
    assert s["full_missing_odds_ratio"]["mantel_haenszel_housing_x_contract"] > 1.5


def test_main_writes_outputs(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    train, _ = _frame(1500, 2)
    test, _ = _frame(500, 3, with_target=False)
    train.to_csv(raw / "application_train.csv", index=False)
    test.to_csv(raw / "application_test.csv", index=False)
    monkeypatch.setattr(m3, "FOLDS_CSV", tmp_path / "missing.csv")
    out = tmp_path / "out"
    m3.main(["--raw-dir", str(raw), "--out", str(out)])
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["n_train"] == 1500 and (out / "building_patterns.csv").exists()
    with pytest.raises(SystemExit):
        m3.main(["--raw-dir", str(raw), "--out", str(out)])
