"""Fold safety of the `fe` block (scripts/push/build_fe.py): peer medians come from fit rows only."""
import numpy as np
import pandas as pd

from scripts.push.build_fe import fe_block
from scripts.push.probe_residual import derive


def _app(n, seed):
    r = np.random.default_rng(seed)
    occ = r.choice(["A", "B", "C"], n)
    return pd.DataFrame({
        "OCCUPATION_TYPE": np.where(r.random(n) < 0.1, None, occ),
        "ORGANIZATION_TYPE": r.choice(["X", "Y"], n),
        "REGION_POPULATION_RELATIVE": r.choice([0.01, 0.02, 0.035792], n),
        "REGION_RATING_CLIENT_W_CITY": r.choice([1, 2, 3], n),
        "AMT_INCOME_TOTAL": r.choice([112500.0, 135000.0, 99000.5, 157500.0], n),
        "AMT_CREDIT": r.uniform(1e5, 1e6, n).round(1),
        "AMT_ANNUITY": r.uniform(5e3, 5e4, n).round(1),
        "AMT_GOODS_PRICE": np.where(r.random(n) < 0.05, np.nan, r.choice([225000.0, 450000.0], n)),
        "EXT_SOURCE_2": np.where(r.random(n) < 0.2, np.nan, r.random(n)),
        "EXT_SOURCE_3": r.random(n),
        "DAYS_BIRTH": -r.integers(7000, 25000, n),
        "CODE_GENDER": r.choice(["F", "M"], n),
    }, index=pd.RangeIndex(n, name="SK_ID_CURR"))


def test_fe_block_fit_rows_only_and_shapes():
    fit, val, te = _app(400, 0), _app(100, 1), _app(80, 2)
    out = fe_block([derive(fit), derive(val), derive(te)])
    assert [x.shape for x, _ in out] == [(400, 54), (100, 54), (80, 54)]
    assert out[0][1] == out[1][1] == out[2][1] and len(set(out[0][1])) == 54
    # changing valid / test rows must not change any fit-row feature or the medians applied to others
    val2 = val.copy()
    val2["AMT_INCOME_TOTAL"] *= 10
    te2 = te.copy()
    te2["EXT_SOURCE_3"] = 0.0
    out2 = fe_block([derive(fit), derive(val2), derive(te2)])
    np.testing.assert_array_equal(out[0][0], out2[0][0])
    # valid-row peer deviation shifts by exactly log(10) for the income variable (medians unchanged)
    j = out[0][1].index("fe_peer_OCC_l_inc")
    np.testing.assert_allclose(out2[1][0][:, j] - out[1][0][:, j], np.log(10), rtol=1e-5)


def test_fe_block_peer_median_and_roundness():
    fit = _app(300, 3)
    k, v, r = derive(fit)
    out = fe_block([(k, v, r), (k, v, r), (k, v, r)])
    names = out[0][1]
    j = names.index("fe_peer_OCC_EXT_SOURCE_3")
    med = v.EXT_SOURCE_3.groupby(k.OCC.to_numpy()).median()
    expect = v.EXT_SOURCE_3.to_numpy() - med.reindex(k.OCC.to_numpy()).to_numpy()
    np.testing.assert_allclose(out[0][0][:, j], expect, rtol=1e-5)
    jm = names.index("fe_r_inc_m22500")
    inc = fit.AMT_INCOME_TOTAL.to_numpy()
    np.testing.assert_array_equal(out[0][0][:, jm], ((np.round(inc) % 22500 == 0)).astype(np.float32))
    jc = names.index("fe_r_inc_cents")
    np.testing.assert_array_equal(out[0][0][:, jc], (inc == 99000.5).astype(np.float32))
    # missing variable stays missing
    je = names.index("fe_peer_ORG_EXT_SOURCE_2")
    assert np.isnan(out[0][0][fit.EXT_SOURCE_2.isna().to_numpy(), je]).all()
