import numpy as np
from scripts.findings.u8_profit_curve import RATES, crossfit_profit, curve, profit_vector


def test_curve_and_profit():
    y = np.array([0, 1, 0, 1]); c = np.array([100., 100, 100, 100])
    g = profit_vector(y, c, 0.1, 0.5)
    assert list(g) == [10, -50, 10, -50]
    s = np.array([0.1, 0.9, 0.2, 0.8])
    cv = curve(s, g, np.array([0.5, 1.0]))
    assert cv[0] == 20 and cv[1] == -80


def test_crossfit_uses_other_folds():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400); s = y * 0.5 + rng.random(400) * 0.5
    g = profit_vector(y, np.ones(400), 0.1, 0.5)
    total, chosen = crossfit_profit(s, g, np.repeat([1, 2, 3, 4], 100))
    assert set(chosen) == {1, 2, 3, 4} and total > 0
