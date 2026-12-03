"""Fit fold-local models and create validated Kaggle test submissions."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import RidgeClassifier
from tqdm.auto import tqdm

from .data_loader import load_application, load_application_test
from .external_data import add_external_features
from .folds import check_split_config, ensure_folds_sha256, get_folds
from .metrics import calculate_metrics
from .preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor
from .results_log import RunContext, metrics_to_master
from .prototype_model import DualManifoldPrototypeClassifier
from .traditional_models import HybridPrototypeGBDTClassifier, catboost, lightgbm, xgboost


EXPECTED_TEST_ROWS = 48_744


def _features(frame):
    X = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore").copy()
    numeric = X.select_dtypes(include=[np.number]).columns
    X[numeric] = X[numeric].replace([np.inf, -np.inf], np.nan)
    for column in numeric:
        X[column] = X[column].astype(np.float32)
    categorical = X.columns.difference(numeric)
    for column in categorical:
        X[column] = X[column].astype("string")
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


def _rank_percentile(values):
    values = np.asarray(values, dtype=np.float64)
    return (rankdata(values, method="average") / (len(values) + 1)).astype(np.float32)


def _audit_distribution(reference, candidate, labels, reference_mask=None,
                        candidate_mask=None, context="features", enforce=True):
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.ndim != 2 or candidate.ndim != 2 or reference.shape[1] != candidate.shape[1]:
        raise ValueError(f"{context} feature dimensions differ: {reference.shape} vs {candidate.shape}")
    ref_mean = np.nanmean(reference, axis=0)
    test_mean = np.nanmean(candidate, axis=0)
    ref_std = np.nanstd(reference, axis=0)
    test_std = np.nanstd(candidate, axis=0)
    variable = ref_std > np.float32(1e-5)
    mean_shift = np.zeros_like(ref_std)
    mean_shift[variable] = np.abs(test_mean[variable] - ref_mean[variable]) / ref_std[variable]
    std_ratio = np.ones_like(ref_std)
    std_ratio[variable] = np.maximum(
        test_std[variable] / ref_std[variable],
        ref_std[variable] / np.maximum(test_std[variable], np.float32(1e-6)),
    )
    constant_shift = np.abs(test_mean[~variable] - ref_mean[~variable])
    max_constant_rate_shift = float(np.max(constant_shift)) if len(constant_shift) else 0.0
    missing_shift = 0.0
    missing_shift_z = 0.0
    if reference_mask is not None and candidate_mask is not None:
        ref_missing = 1 - np.asarray(reference_mask, dtype=np.float64).mean(axis=0)
        test_missing = 1 - np.asarray(candidate_mask, dtype=np.float64).mean(axis=0)
        missing_difference = np.abs(test_missing - ref_missing)
        missing_shift = float(np.max(missing_difference))
        missing_std = np.sqrt(np.maximum(ref_missing * (1 - ref_missing), 1e-6))
        missing_shift_z = float(np.max(missing_difference / missing_std))
        if enforce and missing_shift_z > 3.0:
            index = int(np.argmax(missing_difference / missing_std))
            label = labels[index] if index < len(labels) else str(index)
            raise ValueError(
                f"{context} missingness shift exceeds 3 feature standard deviations: "
                f"{label}={missing_shift_z:.2f}"
            )
    if enforce and np.nanmax(mean_shift) > 3.0:
        index = int(np.nanargmax(mean_shift))
        label = labels[index] if index < len(labels) else str(index)
        raise ValueError(
            f"{context} mean shift exceeds 3 training standard deviations: "
            f"{label}={mean_shift[index]:.2f}"
        )
    if enforce and np.nanmax(std_ratio) > 3.0:
        index = int(np.nanargmax(std_ratio))
        label = labels[index] if index < len(labels) else str(index)
        raise ValueError(f"{context} variance shift exceeds 3x: {label}={std_ratio[index]:.2f}")
    return {
        "context": context,
        "feature_count": int(reference.shape[1]),
        "max_mean_shift_in_reference_std": float(np.nanmax(mean_shift)),
        "max_std_ratio": float(np.nanmax(std_ratio)),
        "near_constant_feature_shift_count": int(np.sum(constant_shift > 0)),
        "max_near_constant_feature_rate_difference": max_constant_rate_shift,
        "max_missing_rate_difference": missing_shift,
        "max_missing_rate_shift_z": missing_shift_z,
    }


def _make_model(kind, random_state, smoke):
    if kind == "lightgbm":
        model = lightgbm(random_state)
        if smoke:
            model.set_params(n_estimators=24, n_jobs=2)
    elif kind == "xgboost":
        model = xgboost(random_state)
        if smoke:
            model.set_params(n_estimators=24, n_jobs=2)
    elif kind == "catboost":
        model = catboost(random_state)
        if smoke:
            model.set_params(iterations=24, thread_count=2)
    elif kind == "dual":
        model = DualManifoldPrototypeClassifier(K=3 if smoke else 10, random_state=random_state)
    else:
        model = HybridPrototypeGBDTClassifier(
            K=3 if smoke else 8, random_state=random_state, n_splits=2,
            fast_mode=smoke,
        )
    return model


def run(sample_frac: float = 1.0, config_path: str = "config.yaml",
        smoke: bool = False, train_frame: pd.DataFrame | None = None,
        run_ctx: RunContext | None = None):
    """Fit fold-local models and write submissions.

    Outputs go to ``<run_dir>/submissions`` and ``<run_dir>/kaggle_*.csv``; they are
    published to results/submissions and results/ only for official full runs.
    """
    config = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    random_state = int(config.get("random_state", 42))
    check_split_config(int(config.get("n_splits", 5)), random_state)
    ctx = run_ctx or RunContext(
        "predict_kaggle", sample_frac=sample_frac, smoke=smoke,
        args={"sample_frac": sample_frac, "config": config_path, "smoke": smoke},
        seed=random_state, folds_sha256=ensure_folds_sha256())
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
    X_test = X_test.reindex(columns=X_train.columns)
    numeric_columns = X_train.select_dtypes(include=[np.number]).columns
    categorical_columns = X_train.columns.difference(numeric_columns)
    if not X_train[numeric_columns].dtypes.equals(X_test[numeric_columns].dtypes):
        raise TypeError("Train/test numeric feature dtypes differ")
    if any(dtype != np.dtype("float32") for dtype in X_train[numeric_columns].dtypes):
        raise TypeError("All numeric model features must be float32")
    if not X_train[categorical_columns].dtypes.equals(X_test[categorical_columns].dtypes):
        raise TypeError("Train/test categorical feature dtypes differ")

    folds = get_folds(train_frame, y)
    output_dir = ctx.run_dir / "submissions"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_kinds = ("lightgbm", "xgboost", "catboost", "dual", "hybrid")
    oof_predictions = {
        kind: np.zeros(len(y), dtype=np.float32) for kind in model_kinds
    }
    test_predictions = {
        kind: np.zeros(len(test_frame), dtype=np.float32) for kind in model_kinds
    }
    fold_metric_rows = []
    distribution_rows = []
    preprocessing_config = config.get("preprocessing", {})

    for fold_number, (train, valid) in enumerate(tqdm(
        folds, desc="Kaggle outer folds", unit="fold",
    ), start=1):
        encoder = FoldCategoricalEncoder(random_state=random_state).fit(
            X_train.iloc[train], y[train]
        )
        train_encoded = encoder.transform_training(X_train.iloc[train])
        validation_encoded = encoder.transform(X_train.iloc[valid])
        test_encoded = encoder.transform(X_test)
        distribution_rows.append(_audit_distribution(
            validation_encoded, test_encoded, encoder.feature_names_out_,
            ~np.isnan(validation_encoded), ~np.isnan(test_encoded),
            context=f"fold_{fold_number}_all_engineered_features",
            enforce=False,
        ))
        preprocessor = LeakFreePreprocessor(
            scaling=str(preprocessing_config.get("scaling", "robust")),
            feature_selection=str(preprocessing_config.get(
                "feature_selection", "importance_weighted"
            )),
            top_k=int(config.get("weighting", {}).get("top_k", 40)),
            winsor_limits=tuple(preprocessing_config.get("winsor_limits", (0.01, 0.99))),
            feature_names=encoder.feature_names_out_,
        ).fit(train_encoded, y[train])
        X_fold, train_mask = preprocessor.transform_with_mask(train_encoded)
        X_validation, validation_mask = preprocessor.transform_with_mask(validation_encoded)
        X_test_fold, test_mask = preprocessor.transform_with_mask(test_encoded)
        X_fold = X_fold.astype(np.float32, copy=False)
        X_validation = X_validation.astype(np.float32, copy=False)
        X_test_fold = X_test_fold.astype(np.float32, copy=False)
        selected_names = np.asarray(encoder.feature_names_out_)[preprocessor.selected_features_].tolist()
        distribution_rows.append(_audit_distribution(
            X_validation, X_test_fold, selected_names,
            validation_mask, test_mask, context=f"fold_{fold_number}_engineered_features",
            enforce=sample_frac >= 1.0 and not smoke,
        ))

        for kind in tqdm(
            model_kinds, desc=f"Fold {fold_number} models", unit="model", leave=False,
        ):
            use_mask = kind in {"dual", "hybrid"}
            X_fit = X_fold.copy() if use_mask else X_fold
            X_valid_model = X_validation.copy() if use_mask else X_validation
            X_test_model = X_test_fold.copy() if use_mask else X_test_fold
            if use_mask:
                X_fit[train_mask == 0] = np.nan
                X_valid_model[validation_mask == 0] = np.nan
                X_test_model[test_mask == 0] = np.nan

            model = _make_model(kind, random_state, smoke)
            if kind in {"dual", "hybrid"}:
                model.set_params(feature_weights=preprocessor.weights_.astype(np.float32))
            start_time = time.perf_counter()
            model.fit(X_fit, y[train])
            validation_probability = model.predict_proba(X_valid_model)[:, 1].astype(np.float32)
            test_probability = model.predict_proba(X_test_model)[:, 1].astype(np.float32)
            if not np.isfinite(validation_probability).all() or not np.isfinite(test_probability).all():
                raise ValueError(f"{kind} fold {fold_number} produced non-finite probabilities")
            oof_predictions[kind][valid] = validation_probability
            test_predictions[kind] += test_probability / np.float32(5)
            metrics = calculate_metrics(y[valid], validation_probability)
            fold_metric_rows.append({"model": kind, "fold": fold_number, **metrics})
            ctx.log([ctx.master_row(
                exp_id=f"kaggle_{kind}", model=f"kaggle_{kind}", feature_set="kaggle_pipeline",
                external_sources="A,B,C", ablation_tag="kaggle", fold=fold_number,
                train_time_s=time.perf_counter() - start_time, n_rows=len(valid),
                **metrics_to_master(metrics))])

            if kind in {"dual", "hybrid"}:
                validation_meta = model.transform_meta_features(X_valid_model)
                test_meta = model.transform_meta_features(X_test_model)
                meta_names = [f"meta_{index}" for index in range(validation_meta.shape[1])]
                distribution_rows.append(_audit_distribution(
                    validation_meta, test_meta, meta_names,
                    context=f"fold_{fold_number}_{kind}_meta_features",
                    enforce=sample_frac >= 1.0 and not smoke,
                ))
            tqdm.write(
                f"fold={fold_number} model={kind} AUROC={metrics['AUROC']:.4f} "
                f"Brier={metrics['Brier']:.4f} elapsed={time.perf_counter()-start_time:.1f}s"
            )

    if not all(np.isfinite(values).all() for values in test_predictions.values()):
        raise ValueError("At least one model produced non-finite averaged test probabilities")
    prediction_std = {kind: float(values.std()) for kind, values in test_predictions.items()}
    if any(values.std() <= 1e-6 for values in test_predictions.values()):
        collapsed = [kind for kind, values in test_predictions.items() if values.std() <= 1e-6]
        raise ValueError(f"Base test predictions collapsed: {collapsed}")

    rank_features_train = np.column_stack([
        _rank_percentile(oof_predictions[kind]) for kind in model_kinds
    ])
    rank_features_test = np.column_stack([
        _rank_percentile(test_predictions[kind]) for kind in model_kinds
    ])
    ridge = CalibratedClassifierCV(
        estimator=RidgeClassifier(alpha=10.0, class_weight="balanced"),
        method="sigmoid", cv=3,
    ).fit(rank_features_train, y)
    ridge_probability = ridge.predict_proba(rank_features_test)[:, 1].astype(np.float32)
    baseline_probability = test_predictions["lightgbm"]
    chosen_weight = None
    hybrid_probability = None
    correlation = float("nan")
    for baseline_weight in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99):
        candidate = (
            baseline_weight * baseline_probability
            + (1 - baseline_weight) * ridge_probability
        ).astype(np.float32)
        candidate_correlation = float(np.corrcoef(baseline_probability, candidate)[0, 1])
        if candidate_correlation > 0.85 and candidate.std() > 0.03:
            chosen_weight = baseline_weight
            hybrid_probability = candidate
            correlation = candidate_correlation
            break
    if hybrid_probability is None:
        raise ValueError(
            f"Rank/Ridge hybrid failed sanity checks: corr={correlation}, "
            f"std={prediction_std['hybrid']:.4f}"
        )
    if float(hybrid_probability.std()) <= 0.03:
        raise ValueError(
            f"Final hybrid test predictions collapsed: std={hybrid_probability.std():.4f}"
        )
    hybrid_rank_correlation = float(spearmanr(
        baseline_probability, hybrid_probability
    ).statistic)
    if not np.isfinite(hybrid_rank_correlation) or hybrid_rank_correlation <= 0.85:
        raise ValueError(
            "Final hybrid rank correlation with LightGBM must exceed 0.85; "
            f"got {hybrid_rank_correlation:.4f}"
        )

    submissions = {
        "sub_lightgbm_baseline.csv": baseline_probability,
        "sub_dual_manifold_prototype.csv": _rank_percentile(test_predictions["dual"]),
        "sub_calibrated_hybrid_ensemble.csv": hybrid_probability,
        "sub_grandmaster_hybrid_ensemble.csv": hybrid_probability,
    }
    for filename, probability in tqdm(
        submissions.items(), desc="Submission validation", unit="file",
    ):
        submission = pd.DataFrame({"SK_ID_CURR": test_ids, "TARGET": probability})
        validate_submission(submission, test_ids)
        output_path = output_dir / filename
        submission.to_csv(output_path, index=False)
        validate_submission(pd.read_csv(output_path), test_ids)
        ctx.publish(Path("submissions") / filename)
        tqdm.write(f"Validated {output_path}")

    ridge_oof = ridge.predict_proba(rank_features_train)[:, 1].astype(np.float32)
    hybrid_oof = (
        chosen_weight * oof_predictions["lightgbm"]
        + (1 - chosen_weight) * ridge_oof
    ).astype(np.float32)
    hybrid_oof_metrics = calculate_metrics(y, hybrid_oof)
    pd.DataFrame(distribution_rows).to_csv(
        ctx.path("kaggle_distribution_diagnostics.csv"), index=False
    )
    pd.DataFrame(fold_metric_rows).to_csv(
        ctx.path("kaggle_fold_metrics.csv"), index=False
    )
    pd.DataFrame([{
        "crossfit_hybrid_raw_test_std": prediction_std["hybrid"],
        "final_hybrid_test_std": float(hybrid_probability.std()),
        "ridge_test_std": float(ridge_probability.std()),
        "lgbm_test_std": float(baseline_probability.std()),
        "hybrid_lgbm_pearson_correlation": correlation,
        "hybrid_lgbm_spearman_correlation": hybrid_rank_correlation,
        "lgbm_blend_weight": chosen_weight,
        "ridge_alpha": 10.0,
        "rank_features": ",".join(model_kinds),
        "hybrid_oof_auroc": hybrid_oof_metrics["AUROC"],
        "hybrid_oof_pr_auc": hybrid_oof_metrics["PR-AUC"],
        "hybrid_oof_brier": hybrid_oof_metrics["Brier"],
    }]).to_csv(ctx.path("kaggle_submission_diagnostics.csv"), index=False)
    for name in ("kaggle_distribution_diagnostics.csv", "kaggle_fold_metrics.csv",
                 "kaggle_submission_diagnostics.csv"):
        ctx.publish(name)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(sample_frac=args.sample_frac, config_path=args.config, smoke=args.smoke)