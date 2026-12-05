import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "h7", Path(__file__).resolve().parents[1] / "scripts" / "findings" / "h7_fairness.py")
h7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h7)


def test_age_band_years_only():
    assert list(h7.age_band([-365.25 * 20, -365.25 * 30, -365.25 * 70])) == ["<25", "25-34", "65+"]


def test_threshold_and_rates():
    y = np.array([0, 0, 0, 1, 0, 1, 0, 1, 0, 1])
    p = np.arange(10) / 10.0
    t = h7.global_threshold(p, 0.8)
    table = h7.group_table(y, p, {"g": np.array(["a"] * 10)}, t, n_boot=20)
    row = table.iloc[0]
    assert row["approval_rate"] == 0.8
    # approved = first 8 rows -> defaults at 3,5,7 -> 3/8
    assert row["default_rate_approved"] == 3 / 8
    assert row["tpr_reject_defaulters"] == 0.25  # only row 9 rejected among 4 defaulters
    assert row["fpr_reject_nondefaulters"] == 1 / 6
    assert row["auroc_ci_low"] <= row["auroc"] <= row["auroc_ci_high"]
