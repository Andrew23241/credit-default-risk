"""Matched case-control machinery of scripts/push/edfd.py."""
import numpy as np

from scripts.push.edfd import bh, match, paired_test


def test_match_within_strata_caliper_and_no_reuse():
    rng = np.random.default_rng(0)
    n = 5000
    z = rng.normal(size=n)
    y = (rng.random(n) < 0.1).astype(int)
    strata = rng.integers(0, 3, n)
    cases = np.flatnonzero(y == 1)
    ci, ki = match(z, y, strata, cases, n_ctrl=2, caliper=0.05)
    assert len(ci) > 0.9 * len(cases)
    assert ki.shape == (len(ci), 2)
    assert (y[ki] == 0).all() and (strata[ki] == strata[ci][:, None]).all()
    assert np.abs(z[ki] - z[ci][:, None]).max() <= 0.05
    assert len(np.unique(ki)) == ki.size  # without replacement


def test_paired_test_null_and_signal():
    rng = np.random.default_rng(1)
    m, K = 3000, 2
    dz = rng.normal(scale=0.01, size=m)
    null = rng.normal(size=m * (K + 1))
    e0, p0, _ = paired_test(null, m, K, dz)
    sig = np.r_[rng.normal(0.15, 1, m), rng.normal(0, 1, m * K)]
    e1, p1, _ = paired_test(sig, m, K, dz)
    assert p0 > 0.001 and p1 < 1e-4 and e1 > 0.08


def test_bh_monotone_and_bounded():
    p = np.array([0.001, 0.01, 0.02, 0.5, np.nan, 0.9])
    q = bh(p)
    assert np.isnan(q[4]) and (q[np.isfinite(q)] <= 1).all()
    assert q[0] <= q[1] <= q[2] <= q[3] <= q[5]
    np.testing.assert_allclose(q[0], 0.001 * 5 / 1)
