import numpy as np
import pytest

from scripts.findings.m2_imputation import (LGBM_ARMS, LR_ARMS, arm_metrics, delong_pairs,
                                            impute, run_fold, usable_columns)


def _synthetic(n=1500, p=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logit = -2 + 1.5 * X[:, 0] - 1.0 * X[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X[rng.random(n) < 0.3, 0] = np.nan                  # MAR-ish gap in a signal column
    X[(y == 1) & (rng.random(n) < 0.5), 2] = np.nan     # informative missingness
    X[:, 4] = np.nan                                    # all-NaN -> dropped
    X[:, 5] = 1.0                                       # constant -> dropped
    return X, y


def test_usable_columns():
    X, _ = _synthetic(200)
    assert usable_columns(X).tolist() == [True, True, True, True, False, False]


@pytest.mark.parametrize("kind", ["native", "zero", "median", "median_ind", "mice"])
def test_impute_fits_on_train_only(kind):
    X, _ = _synthetic(400)
    X = X[:, :4]
    tr, va = X[:300], X[300:].copy()
    va[:, 0] = 1e6  # validation values must not influence the fitted imputer
    a, b, info = impute(kind, tr, va, mice_max_rows=100, mice_nearest=2, mice_max_iter=2)
    a2, _, _ = impute(kind, tr, X[300:], mice_max_rows=100, mice_nearest=2, mice_max_iter=2)
    np.testing.assert_allclose(a, a2)
    if kind == "native":
        assert np.isnan(a).any()
    else:
        assert not np.isnan(a).any() and not np.isnan(b).any()
    if kind == "median_ind":
        assert a.shape[1] == 4 + int(np.isnan(tr).any(0).sum())
        med = np.nanmedian(tr[:, 1])
        assert np.all(a[np.isnan(tr[:, 1]), 1] == np.float32(med))
    if kind == "mice":
        assert info["mice_fit_rows"] == 100
        assert a[:, 0].max() <= np.nanmax(tr[:, 0]) + 1e-5


def test_run_fold_end_to_end():
    X, y = _synthetic()
    tr, va = np.arange(1100), np.arange(1100, 1500)
    preds, info = run_fold(X[tr], X[va], y[tr], n_jobs=1,
                           lgbm_overrides={"n_estimators": 30},
                           mice_kw={"mice_max_rows": 500, "mice_nearest": 3,
                                    "mice_max_iter": 2})
    assert set(preds) == set(LGBM_ARMS + LR_ARMS)
    assert info["n_features_in"] == 4 and info["n_features_dropped"] == 2
    assert info["lr_median_ind"]["n_features_out"] > info["lr_median"]["n_features_out"]
    m = arm_metrics(y[va], preds).set_index("arm")
    assert (m["auroc"] > 0.6).all()
    assert m["brier"].between(0, 0.25).all() and m["pr_auc"].between(0, 1).all()
    pairs = delong_pairs(y[va], preds)
    assert {"lgbm_median" in set(pairs["vs"]), "lgbm_native" in set(pairs["vs"]),
            "lr_median" in set(pairs["vs"])} == {True}
    assert len(pairs) == 3 + 2 + 3 + 1


def test_lr_rejects_native():
    X, y = _synthetic(300)
    with pytest.raises(ValueError):
        run_fold(X[:200], X[200:], y[:200], arms=("lr_native",))
