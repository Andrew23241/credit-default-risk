import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "u7", Path(__file__).resolve().parents[1] / "scripts/findings/u7_small_data_curve.py")
u7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u7)


def test_stratified_subsample_keeps_rate_and_size():
    y = np.r_[np.zeros(920, int), np.ones(80, int)]
    rows = u7.stratified_subsample(y, 100, np.random.default_rng(0))
    assert len(rows) == 100 and len(np.unique(rows)) == 100
    assert y[rows].sum() == 8
