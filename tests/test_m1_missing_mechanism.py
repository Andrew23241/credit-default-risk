import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "m1", Path(__file__).resolve().parents[1] / "scripts" / "findings" / "m1_missing_mechanism.py")
m1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m1)


def _frames(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    cat = rng.choice(["a", "b", "c"], n)
    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(n) + 10**9,  # not in folds.csv -> random folds
        "OBS_NUM": x,
        "OBS_CAT": cat,
        "MCAR_COL": rng.normal(size=n),
        "MAR_COL": rng.normal(size=n),
        "BLOCK_A": rng.normal(size=n),
        "BLOCK_B": rng.normal(size=n),
        "INFO_COL": rng.normal(size=n),
        "ALMOST_FULL": rng.normal(size=n),
    })
    df.loc[rng.uniform(size=n) < 0.3, "MCAR_COL"] = np.nan           # MCAR
    df.loc[x > 0.5, "MAR_COL"] = np.nan                               # MAR on OBS_NUM
    blk = rng.uniform(size=n) < 0.4
    df.loc[blk, ["BLOCK_A", "BLOCK_B"]] = np.nan                      # co-missing block
    info = rng.uniform(size=n) < 0.2
    df.loc[info, "INFO_COL"] = np.nan
    df.loc[:2, "ALMOST_FULL"] = np.nan                                # 0.1% < min_rate
    p = np.where(info, 0.5, 0.05)
    df["TARGET"] = (rng.uniform(size=n) < p).astype(int)
    test = df.drop(columns="TARGET").iloc[:1000].copy()
    test["MCAR_COL"] = np.nan                                         # 100% missing in test
    return df, test


def test_analyse_recovers_mechanisms(tmp_path):
    tr, te = _frames()
    table, blocks, meta = m1.analyse(tr, te, sample_rows=2000, n_trees=30, n_jobs=1,
                                     log=lambda *_: None)
    t = table.set_index("column")
    assert set(t.index) == {"MCAR_COL", "MAR_COL", "BLOCK_A", "BLOCK_B", "INFO_COL"}
    assert "TARGET" not in meta["observed_predictors"]
    assert set(meta["observed_predictors"]) == {"OBS_NUM", "OBS_CAT"}
    assert meta["fold_source"].startswith("random")
    assert t.loc["MCAR_COL", "mechanism"] == "MCAR-like"
    assert t.loc["MAR_COL", "mechanism"] == "MAR"
    assert t.loc["MAR_COL", "top1_predictor"] == "OBS_NUM"
    # (a) train vs test
    assert t.loc["MCAR_COL", "missing_rate_test"] == 1.0
    assert abs(t.loc["MCAR_COL", "missing_rate_train"] - 0.3) < 0.05
    # (c) informative missingness
    assert t.loc["INFO_COL", "informative"]
    assert t.loc["INFO_COL", "dr_diff_ci_low"] > 0.3
    assert t.loc["INFO_COL", "dr_missing_ci_low"] < t.loc["INFO_COL", "default_rate_missing"]
    # (d) co-missing block
    assert t.loc["BLOCK_A", "block"] == t.loc["BLOCK_B", "block"]
    assert t.loc["BLOCK_A", "block_size"] == 2
    assert t.loc["MCAR_COL", "block"] != t.loc["MAR_COL", "block"]
    big = blocks.loc[blocks["size"] == 2].iloc[0]
    assert big["min_jaccard"] == 1.0
    # identical masks fitted once
    assert meta["n_unique_masks_fitted"] == 4
    fig = tmp_path / "fig.png"
    m1.make_figure(table, fig)
    assert fig.stat().st_size > 0


def test_wilson_and_contrast():
    p, lo, hi = m1.wilson(10, 100)
    assert lo < p < hi and abs(p - 0.1) < 1e-12
    d = m1.default_rate_contrast(np.array([1, 1, 0, 0] * 50, bool), np.array([1, 0, 0, 0] * 50))
    assert abs(d["dr_diff"] - 0.5) < 1e-12
    assert d["dr_diff_ci_low"] < 0.5 < d["dr_diff_ci_high"]
