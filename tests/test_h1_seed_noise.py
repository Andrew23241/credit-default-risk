import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.findings.h1_seed_noise import compare_to_threshold, seed_stats, teammate_gaps  # noqa: E402


def test_compare_to_threshold_uses_abs_and_drops_nan():
    assert compare_to_threshold([0.001, -0.002, 0.01, float("nan")], 0.005) == (2, 3)


def test_seed_stats_sd():
    df = pd.DataFrame({"model": ["a"] * 3, "auroc": [0.7, 0.71, 0.72]})
    s = seed_stats(df).iloc[0]
    assert s["n_seeds"] == 3 and abs(s["sd"] - 0.01) < 1e-12


def test_teammate_gaps_excludes_best():
    df = pd.DataFrame({"experiment": list("abc"), "roc_auc_fold_mean": [0.70, 0.79, 0.78]})
    g = teammate_gaps(df)
    assert list(g["experiment"]) == ["c", "a"]
    assert abs(g["gap_to_best"].iloc[0] - 0.01) < 1e-12


def test_md_table():
    from scripts.findings.h1_seed_noise import md_table
    out = md_table(pd.DataFrame({"a": [0.5], "b": ["x"]}))
    assert out.splitlines()[2] == "| 0.5 | x |"
