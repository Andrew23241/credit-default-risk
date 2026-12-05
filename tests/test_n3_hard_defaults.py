import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "n3", Path(__file__).resolve().parents[1] / "scripts" / "findings" / "n3_hard_defaults.py")
n3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n3)


def _app(n=400, seed=0):
    rng = np.random.default_rng(seed)
    ext2 = rng.uniform(0, 1, n)
    ext1 = np.where(rng.uniform(size=n) < 0.5, np.nan, rng.uniform(0, 1, n))
    return pd.DataFrame({
        "SK_ID_CURR": np.arange(100000, 100000 + n),
        "TARGET": (rng.uniform(size=n) < 0.3).astype(int),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n),
        "DAYS_BIRTH": -rng.integers(20 * 365, 65 * 365, n),
        "AMT_INCOME_TOTAL": rng.uniform(5e4, 3e5, n),
        "AMT_CREDIT": rng.uniform(1e5, 1e6, n),
        "DAYS_EMPLOYED": np.where(rng.uniform(size=n) < 0.2, 365243, -rng.integers(0, 10000, n)),
        "EXT_SOURCE_1": ext1, "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": np.nan,
        "OCCUPATION_TYPE": rng.choice(["Laborers", "Managers", None], n),
        "NAME_EDUCATION_TYPE": rng.choice(["Higher education", "Secondary"], n),
    })


def test_profile_features():
    app = _app(5)
    app["DAYS_EMPLOYED"] = app["DAYS_EMPLOYED"].astype(float)
    app.loc[0, "DAYS_EMPLOYED"] = 365243
    app.loc[1, "DAYS_EMPLOYED"] = -730.5
    app.loc[0, "DAYS_BIRTH"] = -365.25 * 40
    bureau = np.array([app.SK_ID_CURR[1]] * 3 + [app.SK_ID_CURR[2]])
    prof = n3.build_profile(app, bureau, None)
    assert np.isnan(prof.loc[0, "employment_years"]) and prof.loc[0, "employment_placeholder"] == 1
    assert prof.loc[1, "employment_years"] == 2.0
    assert prof.loc[0, "age_years"] == 40.0
    assert list(prof["bureau_count"]) == [0, 3, 1, 0, 0]
    assert list(prof["has_bureau"]) == [0, 1, 1, 0, 0]
    assert prof["has_previous"].isna().all()
    assert set(prof["ext_source_missing_count"]) <= {1.0, 2.0}
    assert (prof["OCCUPATION_TYPE"] != "None").all()


def test_cohorts_and_smd():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 1, 0, 1])
    p = np.arange(10) / 10.0
    lab, lo, hi = n3.assign_cohorts(y, p, 0.2)
    # safest 2 rows: 0 (default -> hidden), 1 (lookalike); riskiest 2: 8, 9 (9 default -> caught)
    assert list(lab[:2]) == ["hidden", "lookalike"] and lab[9] == "caught" and lab[8] == ""
    assert n3.smd([1, 2, 3], [1, 2, 3]) == 0.0
    a, b = np.array([2.0, 4.0]), np.array([0.0, 2.0])
    assert np.isclose(n3.smd(a, b), 2 / np.sqrt(2))


def test_analyse_detects_planted_signal():
    app = _app(3000, seed=1)
    prof = n3.build_profile(app, None, None)
    frame = prof.merge(app[["SK_ID_CURR", "TARGET"]], on="SK_ID_CURR")
    rng = np.random.default_rng(2)
    # score: risky if young; hidden defaulters therefore are older than caught ones
    frame["score"] = -frame["age_years"] + rng.normal(0, 1, len(frame))
    table, info = n3.analyse(frame, "score", 0.2, n_boot=100, min_level_n=5)
    assert info["n_hidden"] > 10 and info["n_caught"] > 10
    row = table[(table.contrast == "hidden_vs_caught") & (table.variable == "age_years")].iloc[0]
    assert row["smd"] > 1.0 and row["ci_excludes_0"]
    assert row["smd_ci_low"] <= row["smd"] <= row["smd_ci_high"]
    assert {"hidden_vs_caught", "hidden_vs_lookalike"} == set(table.contrast)
    assert table.variable.str.startswith("OCCUPATION_TYPE=").any()


def test_stratified_ids_nested():
    app = _app(1000, seed=3)[["SK_ID_CURR", "TARGET"]]
    small, big = n3.stratified_ids(app, 0.05), n3.stratified_ids(app, 0.2)
    assert small <= big and len(big) > len(small)


def test_parse_spec():
    assert n3.parse_oof_spec("C:/a/b.csv:lightgbm") == ("C:/a/b.csv", "lightgbm")
    assert n3.parse_oof_spec("C:/a/b.csv") == ("C:/a/b.csv", "PREDICTION")
    assert n3.parse_oof_spec("res/b.csv") == ("res/b.csv", "PREDICTION")


def test_default_oofs_are_r1_full_data(tmp_path):
    for spec in n3.DEFAULT_OOFS:
        path, col = n3.parse_oof_spec(spec)
        assert col == "PREDICTION" and path.startswith("results/runs/20261205T113854Z")
    f = tmp_path / "run" / "oof" / "m.csv"
    f.parent.mkdir(parents=True)
    pd.DataFrame({"SK_ID_CURR": [1, 2], "TARGET": [1.0, 0.0], "PREDICTION": [.3, .1],
                  "fold": [1, 2]}).to_csv(f, index=False)
    df, label = n3.load_score(str(f))
    assert label == "run:m:PREDICTION" and list(df.columns) == ["SK_ID_CURR", "TARGET", "score", "fold"]


def test_zero_cell_level_not_significant():
    # level absent in cohort a: degenerate bootstrap must not be reported as significant
    n_a, n_b = 30, 2000
    y = np.r_[np.ones(n_a), np.zeros(n_b)].astype(int)
    occ = np.r_[["Laborers"] * n_a, np.where(np.arange(n_b) % 20 == 0, "Medicine staff", "Laborers")]
    prof = pd.DataFrame({"age_years": np.r_[np.full(n_a, 50.0), np.full(n_b, 40.0)] + np.arange(n_a + n_b) % 3,
                         "NAME_CONTRACT_TYPE": "Cash loans", "OCCUPATION_TYPE": occ,
                         "NAME_EDUCATION_TYPE": "Higher education"})
    cohorts = np.where(y == 1, "hidden", "lookalike").astype(object)
    t = n3.compare(prof, cohorts, "hidden", "lookalike", n_boot=100, min_level_n=1, min_cell=5)
    row = t[t.variable == "OCCUPATION_TYPE=Medicine staff"].iloc[0]
    assert row["k_hidden"] == 0 and not row["ci_reliable"] and not row["ci_excludes_0"]
    assert t[t.variable == "age_years"].iloc[0]["ci_reliable"]
