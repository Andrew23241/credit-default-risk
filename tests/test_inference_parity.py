"""Kaggle inference-path parity and submission validation (audit P0-03-16, R3.2-5, A10).

Uses a 2 % stratified sample through the real loader. The inference path
(predict_kaggle._features -> FoldPipeline) must reproduce the training-loop path
(run_experiments.numeric_features -> run_experiments.evaluate) on fold 1.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.data_loader import load_application
from src.external_data import add_external_features
from src.folds import get_folds
from src.predict_kaggle import (
    EXPECTED_TEST_ROWS, FoldFeatures, FoldPipeline, _audit_distribution, _features, crossfit_stacker,
    oof_ecdf, validate_submission,
)
from src.prototype_model import DualManifoldPrototypeClassifier
from src.run_experiments import evaluate, numeric_features
from src.traditional_models import lightgbm


def _small_lgbm():
    return lightgbm(42).set_params(n_estimators=20, n_jobs=2)


@pytest.fixture(scope="module")
def sample():
    frame = add_external_features(load_application(sample_frac=0.02))
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    return frame, y, get_folds(frame, y)


@pytest.fixture(scope="module", params=[False, True], ids=["dense", "missing_aware"])
def fitted(request, sample):
    frame, y, folds = sample
    train, valid = folds[0]
    X = _features(frame)
    pipeline = FoldPipeline(_small_lgbm(), missing_aware=request.param)
    pipeline.fit(X.iloc[train], y[train])
    return pipeline, X, request.param


def test_joblib_roundtrip_is_exact(sample, fitted, tmp_path):
    _, _, folds = sample
    pipeline, X, _ = fitted
    valid = folds[0][1]
    before = pipeline.predict_proba(X.iloc[valid])[:, 1]
    pipeline.features_.strip_training_cache()
    stripped = pipeline.predict_proba(X.iloc[valid])[:, 1]
    path = tmp_path / "lightgbm_fold1.joblib"
    joblib.dump(pipeline, path, compress=3)
    after = joblib.load(path).predict_proba(X.iloc[valid])[:, 1]
    np.testing.assert_array_equal(before, stripped)
    np.testing.assert_array_equal(before, after)


def test_inference_auroc_matches_training_loop(sample, fitted):
    frame, y, folds = sample
    pipeline, X, missing_aware = fitted
    valid = folds[0][1]
    inference = pipeline.predict_proba(X.iloc[valid])[:, 1].astype(np.float32)
    X_loop, y_loop = numeric_features(frame)
    oof, fold_metrics, _, _ = evaluate(
        X_loop, y_loop, [folds[0]], lambda w: _small_lgbm(), missing_aware=missing_aware,
        threshold_rule=None, model_label="parity",
    )
    loop_auc = roc_auc_score(y[valid], oof[valid])
    inference_auc = roc_auc_score(y[valid], inference)
    assert abs(inference_auc - loop_auc) <= 1e-6
    assert abs(fold_metrics[0]["AUROC"] - inference_auc) <= 1e-6


def _small_dual(weights=None):
    return DualManifoldPrototypeClassifier(K=2, random_state=42, feature_weights=weights)


def test_feature_weight_route_matches_training_loop(sample):
    """Prototype path: FoldPipeline sets feature_weights via set_params, the training loop
    passes them through factory(weights); both must give identical validation scores."""
    frame, y, folds = sample
    train, valid = folds[0]
    X = _features(frame)
    pipeline = FoldPipeline(_small_dual(), missing_aware=True, pass_feature_weights=True)
    pipeline.fit(X.iloc[train], y[train])
    inference = pipeline.predict_proba(X.iloc[valid])[:, 1].astype(np.float32)
    X_loop, y_loop = numeric_features(frame)
    oof, _, _, _ = evaluate(
        X_loop, y_loop, [folds[0]], _small_dual, missing_aware=True,
        threshold_rule=None, model_label="parity_dual",
    )
    # The Dual-Manifold model is not bit-deterministic run-to-run (multithreaded float32
    # distance sums): fitting the SAME pipeline twice on 2% data moved 216/1212 scores by up
    # to 2.2e-6 (measured 2026-12-05), and isotonic ties turn that into ~1e-4 AUROC jitter.
    # A wrong weight route (weights dropped or mis-scaled) shifts scores by orders of magnitude
    # more, so this test checks agreement at the noise level. Strict 1e-6 AUROC parity is
    # asserted on the deterministic LightGBM path (test_inference_auroc_matches_training_loop).
    np.testing.assert_allclose(inference, oof[valid], rtol=0, atol=1e-4)
    assert abs(roc_auc_score(y[valid], inference) - roc_auc_score(y[valid], oof[valid])) <= 1e-3


def test_cli_entry_point_pickles_package_qualified_classes(tmp_path):
    """``python -m src.predict_kaggle`` runs the file as ``__main__``; pipelines it persists
    must still load from a plain import (classes resolve to ``src.predict_kaggle``)."""
    out = tmp_path / "cli_pipeline.joblib"
    script = textwrap.dedent(f"""
        import runpy, sys
        import joblib
        import src.predict_kaggle as package_module

        def fake_run(**kwargs):
            # Same constructors run() uses, looked up in the module that run() lives in.
            pipeline = package_module.make_fold_pipeline("lightgbm", smoke=True)
            pipeline.features_ = package_module.FoldFeatures()
            joblib.dump(pipeline, {str(out)!r})

        package_module.run = fake_run
        # An invalid --models makes the real run() fail before writing anything, so the
        # test fails fast if the entry point bypasses the package-qualified module.
        sys.argv = ["predict_kaggle", "--smoke", "--models", "not_a_model"]
        runpy.run_module("src.predict_kaggle", run_name="__main__", alter_sys=True)
    """)
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c", script], cwd=root,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    loaded = joblib.load(out)
    assert type(loaded) is FoldPipeline
    assert type(loaded.features_) is FoldFeatures
    assert type(loaded).__module__ == "src.predict_kaggle"


@pytest.fixture()
def good_submission():
    ids = np.arange(100001, 100001 + EXPECTED_TEST_ROWS)
    rng = np.random.default_rng(0)
    return pd.DataFrame({"SK_ID_CURR": ids, "TARGET": rng.random(EXPECTED_TEST_ROWS)}), ids


def test_validate_submission_accepts_valid(good_submission):
    submission, ids = good_submission
    validate_submission(submission, ids)


@pytest.mark.parametrize("defect", ["length", "shuffled", "nan", "above_one", "constant"])
def test_validate_submission_rejects(good_submission, defect):
    submission, ids = good_submission
    bad = submission.copy()
    if defect == "length":
        bad = bad.iloc[:-1]
    elif defect == "shuffled":
        bad["SK_ID_CURR"] = np.random.default_rng(1).permutation(bad["SK_ID_CURR"].to_numpy())
    elif defect == "nan":
        bad.loc[10, "TARGET"] = np.nan
    elif defect == "above_one":
        bad.loc[10, "TARGET"] = 1.5
    else:
        bad["TARGET"] = 0.08
    with pytest.raises(ValueError):
        validate_submission(bad, ids)


def test_oof_ecdf_never_ranks_within_scored_rows():
    rng = np.random.default_rng(0)
    oof = rng.random(1000)
    scores = rng.random(200)
    full = oof_ecdf(oof, scores)
    np.testing.assert_array_equal(full[:50], oof_ecdf(oof, scores[:50]))
    np.testing.assert_allclose(oof_ecdf(oof, np.sort(oof)), np.arange(1, 1001) / 1000)


def test_crossfit_stacker_fold_predictions_ignore_own_labels():
    rng = np.random.default_rng(0)
    n = 1500
    y = (rng.random(n) < 0.2).astype(int)
    oof = np.column_stack([
        np.clip(0.2 + 0.3 * y + rng.normal(0, 0.2, n), 0.01, 0.99),
        np.clip(0.2 + 0.1 * y + rng.normal(0, 0.2, n), 0.01, 0.99),
    ])
    fold = np.arange(n) % 5
    folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(5)]
    stacked, _ = crossfit_stacker(oof, y, folds)
    flipped = y.copy()
    held_out = folds[0][1]
    flipped[held_out] = 1 - flipped[held_out]
    stacked_flipped, _ = crossfit_stacker(oof, flipped, folds)
    np.testing.assert_array_equal(stacked[held_out], stacked_flipped[held_out])


def test_distribution_audit_is_diagnostic_only():
    reference = np.zeros((50, 2))
    reference[:, 0] = np.arange(50)
    shifted = reference + 1e6
    report = _audit_distribution(reference, shifted, ["a", "b"])
    assert report["max_mean_shift_in_reference_std"] > 3
