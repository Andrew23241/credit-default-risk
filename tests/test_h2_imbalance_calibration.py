import numpy as np

from scripts.findings.h2_imbalance_calibration import ece, resample


def test_ece_perfect_and_off():
    y = np.array([0, 1] * 50); p = np.full(100, 0.5)
    assert ece(y, p) == 0.0
    assert abs(ece(np.zeros(10), np.full(10, 0.3)) - 0.3) < 1e-12


def test_resample_ratios():
    rng = np.random.default_rng(0)
    y = np.array([1] * 10 + [0] * 90); X = np.arange(100, dtype=float).reshape(-1, 1)
    _, yr, _ = resample("rus", X, y, rng); assert yr.sum() == 10 and len(yr) == 20
    _, yo, _ = resample("ros", X, y, rng); assert yo.sum() == 90 and len(yo) == 180
    Xn, yn, _ = resample("none", X, y, rng); assert len(yn) == 100
