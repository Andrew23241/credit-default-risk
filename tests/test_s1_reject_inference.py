import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from scripts.findings.s1_reject_inference import (augment, build_pseudo_rows,
                                                  recompute_loan_terms, run_variants,
                                                  select_refusals)

NAMES = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
         "AMT_CREDIT__log1p", "is_missing_AMT_ANNUITY", "annuity_to_income", "credit_to_income",
         "CREDIT_ANNUITY_RATIO", "implicit_interest_growth_12m", "implicit_interest_rate_12m",
         "downpayment_gap", "AMT_CREDIT__group_mean", "AMT_CREDIT__group_diff",
         "neighbors_target_mean_500", "previous_refused_count", "EXT_SOURCE_2"]


def _matrix(n, rng):
    X = rng.normal(size=(n, len(NAMES))).astype(np.float32)
    X[:, 0] = 100.0
    X[:, NAMES.index("previous_refused_count")] = rng.integers(0, 3, n)
    return X


def test_recompute_loan_terms():
    rng = np.random.default_rng(0)
    base = _matrix(2, rng)
    rows, written = recompute_loan_terms(base, NAMES, np.array([50.0, 80.0]),
                                         np.array([10.0, np.nan]), np.array([60.0, 80.0]))
    c = {n: rows[:, i] for i, n in enumerate(NAMES)}
    np.testing.assert_allclose(c["AMT_CREDIT"], [50, 80])
    np.testing.assert_allclose(c["AMT_CREDIT__log1p"], np.log1p([50, 80]), rtol=1e-6)
    np.testing.assert_allclose(c["is_missing_AMT_ANNUITY"], [0, 1])
    np.testing.assert_allclose(c["annuity_to_income"][0], 0.1, rtol=1e-6)
    np.testing.assert_allclose(c["credit_to_income"], [0.5, 0.8], rtol=1e-6)
    assert c["CREDIT_ANNUITY_RATIO"][0] == pytest.approx(5.0) and np.isnan(c["CREDIT_ANNUITY_RATIO"][1])
    assert c["implicit_interest_growth_12m"][0] == pytest.approx(120 / 50)
    np.testing.assert_allclose(c["downpayment_gap"], [10, 0])
    np.testing.assert_allclose(c["AMT_CREDIT__group_diff"], c["AMT_CREDIT"] - c["AMT_CREDIT__group_mean"])
    # untouched columns stay equal to the owner's row
    for n in ("neighbors_target_mean_500", "EXT_SOURCE_2", "AMT_INCOME_TOTAL"):
        np.testing.assert_array_equal(c[n], base[:, NAMES.index(n)])
    assert "neighbors_target_mean_500" not in written


def test_select_and_build_only_train_owners():
    prev = pd.DataFrame({
        "SK_ID_PREV": range(8), "SK_ID_CURR": [1, 1, 1, 1, 2, 3, 9, 2],
        "NAME_CONTRACT_STATUS": ["Refused"] * 4 + ["Approved", "Refused", "Refused", "Refused"],
        "NAME_CONTRACT_TYPE": ["Cash loans"] * 8,
        "AMT_CREDIT": [10, 20, 30, 40, 50, 60, 70, 0], "AMT_ANNUITY": [1.0] * 8,
        "AMT_GOODS_PRICE": [10.0] * 8, "DAYS_DECISION": [-10, -5, -30, -1, -2, -3, -4, -6]})
    train_ids = np.array([1, 2, 3])
    r = select_refusals(prev, train_ids, max_per_applicant=3)
    assert set(r["SK_ID_CURR"]) == {1, 3}          # 9 is not a train applicant; 2 has AMT_CREDIT=0
    assert list(r.loc[r.SK_ID_CURR == 1, "DAYS_DECISION"]) == [-1, -5, -10]  # most recent 3
    X = _matrix(3, np.random.default_rng(1))
    Xp, owner, rep = build_pseudo_rows(X, NAMES, train_ids, r)
    assert Xp.shape == (4, len(NAMES)) and list(owner) == [0, 0, 0, 2]
    assert "neighbors_target_mean_500" in rep["columns_stale_loan_dependent"]
    bad = r.copy(); bad.loc[0, "SK_ID_CURR"] = 9
    with pytest.raises(ValueError):
        build_pseudo_rows(X, NAMES, train_ids, bad)


def test_augment_weights():
    Xtr, ytr = np.zeros((5, 2)), np.array([0, 1, 0, 0, 1])
    Xp, p = np.ones((2, 2)), np.array([0.2, 0.7])
    X, y, w, ps = augment(Xtr, ytr, Xp, p, "fuzzy", lam=0.5)
    assert len(y) == 9 and ps.sum() == 4 and w[~ps].tolist() == [1] * 5
    assert w[ps].sum() == pytest.approx(1.0)       # lam per pseudo row
    assert (w * y)[ps].sum() == pytest.approx(0.5 * 0.9)
    X, y, w, ps = augment(Xtr, ytr, Xp, p, "parcel", lam=0.5, k=2.0)
    assert (w * y)[ps].sum() == pytest.approx(0.5 * (0.4 + 1.0))  # clipped at 1; zero-weight row dropped
    X, y, w, ps = augment(Xtr, ytr, Xp, p, "hard_bad", lam=0.3)
    assert y[ps].tolist() == [1, 1] and w[ps].tolist() == [0.3, 0.3]


class _LR(LogisticRegression):
    def fit(self, X, y, sample_weight=None):
        return super().fit(np.nan_to_num(X), y, sample_weight=sample_weight)

    def predict_proba(self, X):
        return super().predict_proba(np.nan_to_num(X))


def test_run_variants_scores_real_validation_rows_only():
    rng = np.random.default_rng(2)
    X = _matrix(600, rng)
    y = (X[:, NAMES.index("EXT_SOURCE_2")] + rng.normal(size=600) > 0.8).astype(np.int32)
    Xtr, ytr, Xva, yva = X[:450], y[:450], X[450:], y[450:]
    owner = rng.integers(0, 450, 120)
    Xp, _ = recompute_loan_terms(Xtr[owner], NAMES, rng.uniform(1, 9, 120),
                                 rng.uniform(1, 2, 120), rng.uniform(1, 9, 120))
    has_ref = Xva[:, NAMES.index("previous_refused_count")] > 0
    f = lambda: _LR(max_iter=500)  # noqa: E731
    rows, preds, info = run_variants(Xtr, ytr, Xva, yva, NAMES, Xp, owner, has_ref,
                                     model_factory=f, pd_factory=f)
    by = {r["variant"]: r for r in rows}
    assert set(by) == {"baseline", "no_refusal_hist", "ri_fuzzy", "ri_parcel", "ri_hard_bad"}
    assert all(len(p) == len(yva) for p in preds.values())
    assert by["baseline"]["delta_vs_baseline"] == 0 and by["baseline"]["n_pseudo_rows"] == 0
    assert by["ri_fuzzy"]["n_pseudo_rows"] == 240 and by["ri_hard_bad"]["n_pseudo_rows"] == 120
    assert by["no_refusal_hist"]["n_features"] == len(NAMES) - 1
    assert 0.5 < by["baseline"]["auroc"] <= 1 and 0 < info["pseudo_pd_mean"] < 1


def test_crossfit_return_real_scores_every_train_row():
    from scripts.findings.s1_reject_inference import crossfit_pseudo_pd
    rng = np.random.default_rng(3)
    X = _matrix(300, rng)
    y = (X[:, NAMES.index("EXT_SOURCE_2")] + rng.normal(size=300) > 0.8).astype(np.int32)
    owner = rng.integers(0, 300, 50)
    f = lambda: _LR(max_iter=500)  # noqa: E731
    p, real = crossfit_pseudo_pd(X, y, X[owner], owner, model_factory=f, return_real=True)
    assert p.shape == (50,) and real.shape == (300,) and not np.isnan(real).any()
    # a pseudo row identical to its owner's row gets the owner's cross-fitted PD
    np.testing.assert_allclose(p, real[owner], rtol=1e-6)


def test_platt_calibration_restores_base_rate():
    from scripts.findings.s1_reject_inference import platt_calibrate
    rng = np.random.default_rng(4)
    true_p = rng.uniform(0.02, 0.3, 5000)
    y = (rng.uniform(size=5000) < true_p).astype(int)
    shrunk = true_p / 4                                # under-predicting scorer
    cal, info = platt_calibrate(shrunk, y, shrunk[:100])
    full, _ = platt_calibrate(shrunk, y, shrunk)
    assert abs(full.mean() - y.mean()) < 0.01 and info["platt_slope"] > 0
    assert np.all(np.diff(cal[np.argsort(shrunk[:100])]) >= -1e-12)   # monotone
