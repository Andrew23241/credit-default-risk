"""Tests for src/loan_level3.py (block 'll3') on small synthetic tables."""
import numpy as np
import pandas as pd
import pytest

from src import loan_level2 as l2
from src import loan_level3 as l3

KEY, BUR = l3.KEY, l3.BUR


def test_balance_sequence_shapes():
    # contract 1: months -5..0 statuses 0,1,2,0,C,C ; contract 2: X,X,0 ; contract 3: one row '5'
    rows = [(1, m, s) for m, s in zip(range(-5, 1), ["0", "1", "2", "0", "C", "C"])]
    rows += [(2, -2, "X"), (2, -1, "X"), (2, 0, "0"), (3, -7, "5")]
    bb = pd.DataFrame(rows, columns=[BUR, "MONTHS_BALANCE", "STATUS"]).sample(frac=1, random_state=1)
    f = l3.balance_sequence_features(bb)
    r1, r2, r3 = f.loc[1], f.loc[2], f.loc[3]
    assert r1["b_months"] == 6 and r1["b_gaps"] == 0
    assert r1["b_dpd_share"] == pytest.approx(2 / 6) and r1["b_c_share"] == pytest.approx(2 / 6)
    assert r1["b_worst"] == 2 and r1["b_dpd_streak"] == 2 and r1["b_dpd_trail"] == 0
    assert r1["b_dpd_onsets"] == 1 and r1["b_since_dpd"] == 3 and r1["b_status_last"] == 6
    assert r1["b_closed_months"] == 1 and r1["b_worst_first6"] == 2
    assert r2["b_x_share"] == pytest.approx(2 / 3) and r2["b_x_trail"] == 0
    assert r2["b_status_last_known"] == 0 and np.isnan(r2["b_since_dpd"])
    assert r3["b_worst"] == 5 and r3["b_dpd_trail"] == 1 and r3["b_since_dpd"] == 0


def test_context_features():
    b = pd.DataFrame({KEY: [7, 7, 7, 8], BUR: [11, 12, 13, 21],
                      "DAYS_CREDIT": [-1000.0, -950.0, -100.0, -50.0],
                      "DAYS_ENDDATE_FACT": [-900.0, np.nan, np.nan, np.nan],
                      "DAYS_CREDIT_ENDDATE": [-900.0, 500.0, 200.0, 10.0],
                      "AMT_CREDIT_SUM_DEBT": [0.0, 300.0, 100.0, 50.0]})
    x = l3.context_features(b)
    assert x.loc[11, "x_n_contracts"] == 3 and x.loc[21, "x_n_contracts"] == 1
    assert x.loc[12, "x_prev_gap"] == 50 and np.isnan(x.loc[11, "x_prev_gap"])
    assert x.loc[12, "x_open_90"] == 1 and x.loc[13, "x_open_90"] == 0
    assert x.loc[21, "x_open_365"] == 0  # other applicant never counted
    # at -950 contract 11 (ends -900) is open; at -100 only 12 (ends +500) is open
    assert x.loc[12, "x_open_at_start"] == 1 and x.loc[13, "x_open_at_start"] == 1
    assert x.loc[12, "x_debt_share"] == pytest.approx(0.75)


def test_fold_features_never_reads_heldout_labels():
    rng = np.random.default_rng(0)
    n = 600
    ids = np.repeat(np.arange(n), 3)
    table = pd.DataFrame({KEY: ids, "order_time": rng.normal(size=len(ids)).astype(np.float32),
                          "f1": rng.normal(size=len(ids)).astype(np.float32)})
    fit, valid, test = np.arange(0, 400), np.arange(400, 500), np.arange(500, 600)
    y = pd.Series(rng.integers(0, 2, 400), index=fit)
    a = l2.fold_features(table, "bur", y, fit, valid, test, seed=1, n_jobs=1, rounds=5)
    F_fit, F_va, F_te, names, diag = a
    assert names[0].startswith("ll3_bur_") and F_fit.shape == (400, 6)
    assert F_va.shape == (100, 6) and F_te.shape == (100, 6)
    with pytest.raises(ValueError):  # a fit contract without an outer-train label must fail
        l2.fold_features(table, "bur", y.iloc[:300], fit, valid, test, n_jobs=1, rounds=5)
