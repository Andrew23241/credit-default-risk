"""Fit fold-local models and create validated Kaggle test submissions."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold
from tqdm.auto import tqdm

from .data_loader import load_application, load_application_test
from .external_data import add_external_features
from .preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor
from .prototype_model import DualManifoldPrototypeClassifier
from .traditional_models import HybridPrototypeGBDTClassifier, lightgbm


EXPECTED_TEST_ROWS = 48_744


def _features(frame):
    X = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore").copy()
    numeric = X.select_dtypes(include=[np.number]).columns
    X[numeric] = X[numeric].replace([np.inf, -np.inf], np.nan)
    for column in numeric:
        X[column] = X[column].astype(
            np.int32 if pd.api.types.is_integer_dtype(X[column]) else np.float32
        )
    return X


def validate_submission(submission: pd.DataFrame, expected_ids) -> None:
    expected_ids = np.asarray(expected_ids)
    if len(expected_ids) != EXPECTED_TEST_ROWS:
        raise ValueError(f"Expected {EXPECTED_TEST_ROWS:,} test IDs; found {len(expected_ids):,}")
    if submission.shape != (EXPECTED_TEST_ROWS, 2):
        raise ValueError(f"Submission must have shape {(EXPECTED_TEST_ROWS, 2)}; got {submission.shape}")
    if list(submission.columns) != ["SK_ID_CURR", "TARGET"]:
        raise ValueError(f"Unexpected submission columns: {list(submission.columns)}")
    if not np.array_equal(submission["SK_ID_CURR"].to_numpy(), expected_ids):
        raise ValueError("Submission IDs do not exactly match application_test.csv order")
    probabilities = pd.to_numeric(submission["TARGET"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(probabilities).all():
        raise ValueError("Submission TARGET contains NaN or infinite values")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Submission probabilities must be in [0, 1]")


def _model_specs(random_state, smoke):
    baseline = lightgbm(random_state)
    if smoke:
        baseline.set_params(n_estimators=24, n_jobs=2)
    return (
        ("sub_lightgbm_baseline.csv", "LightGBM baseline", "lightgbm", baseline),
        ("sub_dual_manifold_prototype.csv", "Dual-Manifold prototype", "dual", None),
        ("sub_calibrated_hybrid_ensemble.csv", "Calibrated hybrid ensemble", "hybrid", None),
    )


def run(sample_frac: float = 1.0, config_path: str = "config.yaml",
        smoke: bool = False, train_frame: pd.DataFrame | None = None):
    config = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    random_state = int(config.get("random_state", 42))
    n_splits = int(config.get("n_splits", 5))
    if n_splits != 5:
        raise ValueError("Kaggle inference requires exactly five Stratified CV folds")

    if train_frame is None:
        train_frame = add_external_features(load_application(sample_frac=sample_frac))
    test_frame = add_external_features(load_application_test())
    if len(test_frame) != EXPECTED_TEST_ROWS:
        raise ValueError(f"Expected {EXPECTED_TEST_ROWS:,} Kaggle test rows; found {len(test_frame):,}")
    test_ids = test_frame["SK_ID_CURR"].to_numpy(copy=True)
    X_train = _features(train_frame)
    X_test = _features(test_frame)
    y = train_frame["TARGET"].to_numpy(dtype=np.int32)
    if not X_train.columns.equals(X_test.columns):
        missing_test = X_train.columns.difference(X_test.columns).tolist()
        extra_test = X_test.columns.difference(X_train.columns).tolist()
        raise ValueError(f"Train/test feature schema mismatch; missing={missing_test}, extra={extra_test}")

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    folds = list(splitter.split(X_train, y))
    output_dir = Path("results/submissions")
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename, model_name, kind, base_model in tqdm(
        _model_specs(random_state, smoke), desc="Kaggle model configurations", unit="model",
    ):
        averaged = np.zeros(len(test_frame), dtype=np.float32)
        fold_progress = tqdm(
            enumerate(folds, start=1), total=5,
            desc=f"{model_name} folds", unit="fold", leave=False,
        )
        for fold_number, (train, _) in fold_progress:
            encoder = FoldCategoricalEncoder(random_state=random_state + fold_number).fit(
                X_train.iloc[train], y[train]
            )
            train_encoded = encoder.transform_training(X_train.iloc[train])
            test_encoded = encoder.transform(X_test)
            preprocessor = LeakFreePreprocessor(
                scaling=str(config.get("preprocessing", {}).get("scaling", "robust")),
                feature_selection=str(config.get("preprocessing", {}).get(
                    "feature_selection", "importance_weighted"
                )),
                top_k=int(config.get("weighting", {}).get("top_k", 40)),
                winsor_limits=tuple(config.get("preprocessing", {}).get(
                    "winsor_limits", (0.01, 0.99)
                )),
            ).fit(train_encoded, y[train])
            X_fold, train_mask = preprocessor.transform_with_mask(train_encoded)
            X_test_fold, test_mask = preprocessor.transform_with_mask(test_encoded)
            X_fold = X_fold.astype(np.float32, copy=False)
            X_test_fold = X_test_fold.astype(np.float32, copy=False)

            if kind in {"dual", "hybrid"}:
                X_fold = X_fold.copy()
                X_test_fold = X_test_fold.copy()
                X_fold[train_mask == 0] = np.nan
                X_test_fold[test_mask == 0] = np.nan

            if kind == "lightgbm":
                model = lightgbm(random_state + fold_number)
                if smoke:
                    model.set_params(n_estimators=24, n_jobs=2)
            elif kind == "dual":
                model = DualManifoldPrototypeClassifier(
                    K=3 if smoke else 10,
                    feature_weights=preprocessor.weights_.astype(np.float32),
                    random_state=random_state + fold_number,
                )
            else:
                model = HybridPrototypeGBDTClassifier(
                    K=3 if smoke else 8,
                    random_state=random_state + fold_number,
                    n_splits=2,
                    feature_weights=preprocessor.weights_.astype(np.float32),
                    fast_mode=smoke,
                )

            start_time = time.perf_counter()
            model.fit(X_fold, y[train])
            fold_probability = model.predict_proba(X_test_fold)[:, 1].astype(np.float32)
            if not np.isfinite(fold_probability).all():
                raise ValueError(f"{model_name} fold {fold_number} produced non-finite probabilities")
            averaged += fold_probability / np.float32(5)
            fold_progress.set_postfix(
                fold=fold_number, model=model_name,
                elapsed=f"{time.perf_counter() - start_time:.1f}s",
            )

        submission = pd.DataFrame({"SK_ID_CURR": test_ids, "TARGET": averaged})
        validate_submission(submission, test_ids)
        output_path = output_dir / filename
        submission.to_csv(output_path, index=False)
        validate_submission(pd.read_csv(output_path), test_ids)
        tqdm.write(f"Validated {output_path}")

    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(sample_frac=args.sample_frac, config_path=args.config, smoke=args.smoke)