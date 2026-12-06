import numpy as np
import pandas as pd

from scripts.findings.o9_psi_drift import (analyse, band, categorical_psi, numeric_psi,
                                           psi_from_counts)


def test_psi_zero_for_identical_and_known_value():
    assert psi_from_counts(np.array([50, 50]), np.array([50, 50])) == 0.0
    # (0.7-0.5)ln(0.7/0.5)+(0.3-0.5)ln(0.3/0.5), eps negligible
    expect = 0.2 * np.log(1.4) - 0.2 * np.log(0.6)
    assert np.isclose(psi_from_counts(np.array([50, 50]), np.array([70, 30]), eps=0), expect)


def test_empty_bin_is_finite_with_smoothing():
    assert np.isfinite(psi_from_counts(np.array([100, 0]), np.array([50, 50])))


def test_bands():
    assert band(0.05) == "stable" and band(0.2) == "moderate" and band(0.3) == "major"


def test_numeric_psi_detects_shift_and_missing():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert numeric_psi(a, pd.Series(rng.normal(0, 1, 5000)))[0] < 0.02
    assert numeric_psi(a, pd.Series(rng.normal(1, 1, 5000)))[0] > 0.25
    # same distribution but 30% missing in test only -> MISSING bin creates drift
    b = pd.Series(rng.normal(0, 1, 5000)); b[:1500] = np.nan
    psi, nb = numeric_psi(a, b)
    assert nb == 11 and psi > 0.25


def test_numeric_psi_handles_constant_and_binary():
    a = pd.Series([1.0] * 100); b = pd.Series([1.0] * 100)
    assert numeric_psi(a, b)[0] == 0.0
    assert numeric_psi(pd.Series([0, 1] * 50), pd.Series([0] * 90 + [1] * 10))[0] > 0.25


def test_categorical_psi_unseen_category():
    psi, k = categorical_psi(pd.Series(["a"] * 50 + ["b"] * 50),
                             pd.Series(["a"] * 50 + ["c"] * 50))
    assert k == 3 and psi > 1


def test_analyse_end_to_end():
    rng = np.random.default_rng(1)
    n = 2000
    tr = pd.DataFrame({"SK_ID_CURR": range(n), "TARGET": rng.integers(0, 2, n),
                       "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n),
                       "X": rng.normal(0, 1, n), "Z": rng.normal(0, 1, n)})
    te = pd.DataFrame({"SK_ID_CURR": range(n, 2 * n),
                       "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n),
                       "X": rng.normal(2, 1, n), "Z": rng.normal(0, 1, n)})
    oof = pd.DataFrame({"SK_ID_CURR": tr["SK_ID_CURR"], "u1_bag3": rng.uniform(0, 1, n)})
    tp = pd.DataFrame({"SK_ID_CURR": te["SK_ID_CURR"], "u1_bag3": rng.uniform(0, 1, n)})
    flags = pd.DataFrame({"split": ["train"] * n + ["test"] * n,
                          "has_bureau_balance": [True] * (n // 4) + [False] * (3 * n // 4)
                          + [True] * n},
                         index=pd.Index(range(2 * n), name="SK_ID_CURR"))
    feats, score, bins, flag_tab = analyse(tr, te, oof, tp, flags)
    f = feats.set_index("feature")
    assert "TARGET" not in f.index and "SK_ID_CURR" not in f.index
    assert f.loc["X", "band"] == "major" and f.loc["Z", "band"] == "stable"
    assert f.loc["NAME_CONTRACT_TYPE", "index"] == "CSI"
    assert set(score["segment"]) == {"all", "Cash loans", "Revolving loans"}
    assert (score["psi"] < 0.1).all()
    assert flag_tab.iloc[0]["flag"] == "has_bureau_balance" and flag_tab.iloc[0]["psi"] > 0.25
    assert np.isclose(bins.groupby("segment")["train_share"].sum(), 1).all()


def test_bins_are_right_closed_matching_labels():
    from scripts.findings.o9_psi_drift import numeric_bins
    tr = pd.Series([0] * 70 + [1] * 15 + [2] * 15, dtype=float)
    labels, a, _ = numeric_bins(tr, tr)
    assert labels[0].endswith(",0]") and a[0] == 70
