import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.findings import d3_calibration_shift as d3  # noqa: E402
from src.metrics import expected_calibration_error  # noqa: E402


def test_ece_uniform_matches_src_metrics_unweighted():
    rng = np.random.default_rng(0)
    p = rng.random(5000)
    y = (rng.random(5000) < p ** 2).astype(int)
    assert d3.ece_uniform(y, p) == pytest.approx(expected_calibration_error(y, p))


def test_weights_equal_to_duplication():
    rng = np.random.default_rng(1)
    p = rng.random(400)
    y = (rng.random(400) < p).astype(int)
    w = rng.integers(1, 4, 400)
    dup = np.repeat(np.arange(400), w)
    for f in (d3.ece_uniform,):
        assert f(y, p, w.astype(float)) == pytest.approx(f(y[dup], p[dup]))
    m_w = d3.calib_metrics(y, p, w.astype(float), slope=False)
    m_d = d3.calib_metrics(y[dup], p[dup], slope=False)
    for k in ("mean_pd", "default_rate", "brier", "ece_uniform10"):
        assert m_w[k] == pytest.approx(m_d[k])


def test_perfectly_calibrated_large_sample():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.01, 0.4, 200000)
    y = (rng.random(len(p)) < p).astype(int)
    m = d3.calib_metrics(y, p)
    assert abs(m["pd_minus_dr"]) < 0.003
    assert m["ece_uniform10"] < 0.005
    assert m["calib_slope"] == pytest.approx(1.0, abs=0.05)


def test_end_to_end_with_synthetic_flags(tmp_path):
    rng = np.random.default_rng(3)
    n, nt = 4000, 1000
    tr_ids, te_ids = np.arange(1, n + 1), np.arange(n + 1, n + nt + 1)
    cols = ["has_bureau", "has_previous_application", "has_installments", "has_pos_cash",
            "has_credit_card", "has_bureau_balance"]
    flags = pd.DataFrame({"SK_ID_CURR": np.concatenate([tr_ids, te_ids]),
                          "split": ["train"] * n + ["test"] * nt})
    for c in cols:
        flags[c] = rng.random(n + nt) < 0.5
    flags.loc[flags["split"] == "test", "has_bureau_balance"] = rng.random(nt) < 0.9
    flags = flags.set_index("SK_ID_CURR")
    fp = tmp_path / "flags.parquet"
    flags.to_parquet(fp)
    p = rng.uniform(0.01, 0.3, n)
    y = (rng.random(n) < p).astype(int)
    pd.DataFrame({"SK_ID_CURR": tr_ids, "TARGET": y, "fold": rng.integers(1, 6, n),
                  "u1_bag3": p}).to_csv(tmp_path / "oof.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": te_ids, "u1_bag3": rng.uniform(0.01, 0.3, nt)}).to_csv(
        tmp_path / "test.csv", index=False)
    out, summ = d3.main(["--oof", str(tmp_path / "oof.csv"), "--test-pred",
                         str(tmp_path / "test.csv"), "--flags", str(fp), "--out",
                         str(tmp_path / "out"), "--n-boot", "5", "--skip-fold-check"])
    ov = pd.read_csv(Path(out) / "d3_overall.csv").set_index("weighting")
    assert set(ov.index) == {"unweighted", "joint_6tables", "bureau_balance_only"}
    tc = summ["test_check"]
    # coverage-only expectation equals the joint-reweighted train mean PD
    assert tc["expected_test_mean_pd_if_only_coverage_shift"] == pytest.approx(
        tc["train_mean_pd_reweighted_joint"], rel=1e-3)
    assert (Path(out) / "d3_cells.csv").exists()
