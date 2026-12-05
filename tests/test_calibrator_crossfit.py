"""Cross-fitted prototype calibrators and the OC-SVM boundary (audit P0-03-13, P0-03-18)."""

import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src.prototype_model import (
    BalancedPrototypeClassifier,
    FacilityLocationMedoidClassifier,
)
from src.reproduce_papers import _ocsvm_adaptive_boundary


def _noise(seed, n=2000, d=8):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.integers(0, 2, n)


def _confidence(p):
    return float(np.abs(p - 0.5).mean())


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


MODELS = {
    "balanced": lambda cv: BalancedPrototypeClassifier(
        K=30, center_update="kmedians", calibration_cv=cv),
    "outlier": lambda cv: BalancedPrototypeClassifier(
        submodel="outlier_cluster", K=20, calibration_cv=cv),
    "facility": lambda cv: FacilityLocationMedoidClassifier(
        opening_cost=0.0005, max_candidates=128, calibration_cv=cv),
}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_cross_fitted_calibrator_is_not_overconfident_on_noise(name):
    X, y = _noise(0)
    X_hold, y_hold = _noise(1)
    model = MODELS[name](3).fit(X, y)
    assert model.calibration_mode_ == "cross_fitted"
    p_train = model.predict_proba(X)[:, 1]
    p_hold = model.predict_proba(X_hold)[:, 1]

    # Labels are pure noise: honest calibration stays near 0.5 on training and held-out rows.
    assert _confidence(p_train) < 0.01
    assert abs(_confidence(p_train) - _confidence(p_hold)) < 0.005
    assert abs(_brier(p_train, y) - _brier(p_hold, y_hold)) < 0.002
    assert _brier(p_train, y) > 0.249


@pytest.mark.parametrize("name", ["outlier", "facility"])
def test_in_sample_calibrator_was_overconfident_on_noise(name):
    """Sensitivity check: the old in-sample calibrator (calibration_cv=0) is visibly optimistic."""
    X, y = _noise(0)
    honest = MODELS[name](3).fit(X, y)
    in_sample = MODELS[name](0).fit(X, y)
    assert in_sample.calibration_mode_ == "in_sample"
    assert (_confidence(in_sample.predict_proba(X)[:, 1])
            > 3 * _confidence(honest.predict_proba(X)[:, 1]))


@pytest.mark.parametrize("name", sorted(MODELS))
def test_predict_proba_is_finite_two_column_probability(name):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(600, 6))
    y = (X[:, 0] + 0.5 * rng.normal(size=600) > 0.8).astype(int)
    X[rng.random(X.shape) < 0.1] = np.nan
    model = MODELS[name](3).fit(X[:400], y[:400])
    proba = model.predict_proba(X[400:])
    assert proba.shape == (200, 2)
    assert np.isfinite(proba).all()
    assert (proba >= 0).all() and (proba <= 1).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    if name != "outlier":  # the normal-manifold score carries little signal here
        assert roc_auc_score(y[400:], proba[:, 1]) > 0.65


@pytest.mark.parametrize("name", sorted(MODELS))
def test_fallback_to_in_sample_when_a_class_is_tiny(name):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 4))
    y = np.zeros(60, dtype=int)
    y[:2] = 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = MODELS[name](3).fit(X, y)
    assert model.calibration_mode_ == "in_sample_fallback"
    assert any("in-sample" in str(item.message) for item in caught)
    proba = model.predict_proba(X)
    assert proba.shape == (60, 2) and np.isfinite(proba).all()


def test_inner_refits_do_not_recurse_and_row_cap_is_respected(monkeypatch):
    X, y = _noise(4, n=900)
    calls = []
    original = BalancedPrototypeClassifier._fit_prototype_stage

    def spy(self, X_fit, y_fit):
        calls.append((self.calibration_cv, len(y_fit)))
        return original(self, X_fit, y_fit)

    monkeypatch.setattr(BalancedPrototypeClassifier, "_fit_prototype_stage", spy)
    model = BalancedPrototypeClassifier(K=5, calibration_cv=3, calibration_max_rows=200)
    model.fit(X, y)
    assert model.calibration_mode_ == "cross_fitted"
    assert calls[0] == (3, 900)  # final prototypes use every training row
    assert len(calls) == 4 and all(cv == 0 and n <= 202 for cv, n in calls[1:])
    assert clone(model).get_params()["calibration_cv"] == 3


def test_ocsvm_boundary_uses_rows_unseen_by_the_detector():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(900, 5)).astype(np.float32)
    y = (rng.random(900) < 0.15).astype(int)
    X[y == 1] += 1.5
    X_valid = rng.normal(size=(200, 5)).astype(np.float32)
    probability = _ocsvm_adaptive_boundary(X, y, X_valid, seed=42, fold=1, max_normal=300)
    assert probability.shape == (200,)
    assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
    # Class re-weighting restores the training prior instead of the class-1-heavy held-out mix.
    assert abs(probability.mean() - y.mean()) < 0.1

    fallback = _ocsvm_adaptive_boundary(X, y, X_valid, seed=42, fold=1, max_normal=5000)
    assert np.isfinite(fallback).all()
