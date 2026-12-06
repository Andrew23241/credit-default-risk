import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.findings import d2_fair_thresholds as d2  # noqa: E402


def _data(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], n, p=[0.6, 0.4])
    y = (rng.random(n) < np.where(g == "B", 0.15, 0.07)).astype(int)
    s = 1 / (1 + np.exp(-(rng.normal(size=n) + 1.5 * y + 0.5 * (g == "B") - 2.5)))
    fold = rng.integers(1, 6, n)
    return s, y, g, fold


def test_equal_approval_equalises_rates():
    s, y, g, fold = _data()
    a, _ = d2.crossfit_policy("equal_approval", s, y, g, fold, 0.8, 50)
    r = d2.group_rates(a, y, g)
    assert abs(r["A"]["approval_rate"] - r["B"]["approval_rate"]) < 0.03
    a1, _ = d2.crossfit_policy("single", s, y, g, fold, 0.8, 50)
    r1 = d2.group_rates(a1, y, g)
    assert abs(r1["A"]["approval_rate"] - r1["B"]["approval_rate"]) > 0.05


def test_equal_opportunity_equalises_good_approval_and_hits_target():
    s, y, g, fold = _data(seed=1)
    a, thr = d2.crossfit_policy("equal_opportunity", s, y, g, fold, 0.8, 50)
    r = d2.group_rates(a, y, g)
    assert abs(r["A"]["good_approval_rate"] - r["B"]["good_approval_rate"]) < 0.03
    assert abs(a.mean() - 0.8) < 0.02
    assert all("__q__" in v for v in thr.values())


def test_thresholds_crossfitted_and_small_groups_fall_back():
    s = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.7, 0.5])
    g = np.array(["A", "A", "A", "B", "B", "B", "C"])
    thr = d2.thresholds_equal_approval(s, g, 0.5, min_group=2)
    assert thr["A"] == pytest.approx(0.2) and thr["B"] == pytest.approx(0.8)
    assert "C" not in thr
    t = d2._vector_thresholds(g, thr)
    assert t[-1] == pytest.approx(thr["__all__"])
    # fold-1 thresholds never see fold-1 scores
    s2, y2, g2, f2 = _data(seed=2)
    _, chosen = d2.crossfit_policy("equal_approval", s2, y2, g2, f2, 0.8, 50)
    m = (f2 != 1) & (g2 == "A")
    assert chosen[1]["A"] == pytest.approx(np.quantile(s2[m], 0.8))


def test_policy_metrics_profit_and_gaps_hand_example():
    a = np.array([True, True, False, True])
    y = np.array([0, 1, 0, 0])
    g = np.array(["A", "A", "B", "B"])
    credit = np.array([100.0, 100.0, 100.0, 200.0])
    m = d2.policy_metrics(a, y, g, credit, [(0.1, 0.5)], ["A", "B"])
    assert m["profit_m0.1_lgd0.5"] == pytest.approx(10 - 50 + 20)
    assert m["gap_approval_rate"] == pytest.approx(0.5)
    assert m["default_rate_among_approved"] == pytest.approx(1 / 3)


def test_end_to_end(tmp_path):
    s, y, g, fold = _data(n=3000, seed=3)
    ids = np.arange(200000, 200000 + len(s))
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "fold": fold, "u1_bag3": s}).to_csv(
        tmp_path / "oof.csv", index=False)
    rng = np.random.default_rng(0)
    pd.DataFrame({"SK_ID_CURR": ids, "CODE_GENDER": np.where(g == "A", "F", "M"),
                  "DAYS_BIRTH": -rng.integers(20 * 365, 70 * 365, len(s)),
                  "AMT_CREDIT": rng.uniform(1e5, 1e6, len(s))}).to_csv(tmp_path / "raw.csv",
                                                                       index=False)
    out, summ = d2.main(["--oof", str(tmp_path / "oof.csv"), "--raw", str(tmp_path / "raw.csv"),
                         "--out", str(tmp_path / "out"), "--n-boot", "5", "--min-group", "50",
                         "--skip-fold-check"])
    pol = pd.read_csv(Path(out) / "d2_policies.csv")
    assert set(pol["policy"]) == set(d2.POLICIES)
    assert len(pol) == 6
    assert "not a legal" in summ["disclaimer"]
    diffs = pd.read_csv(Path(out) / "d2_diffs_vs_single.csv")
    assert (diffs["ci_low"] <= diffs["ci_high"]).all()
