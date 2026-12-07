"""Fit fold-local pipelines and create validated Kaggle test submissions.

Audit P0-03-16, R3.2-5 and A10:

* One :class:`FoldPipeline` (FoldCategoricalEncoder -> LeakFreePreprocessor -> model) is
  fitted on the outer-train rows of each fixed fold and scores the outer-validation rows and
  the Kaggle test rows through the same ``predict_proba`` code path. Every fitted pipeline is
  persisted with joblib under ``<run_dir>/pipelines``.
* The stacked submission is a cross-fitted L2 logistic stacker (``make_calibrated_stacker``)
  on per-model OOF logits: for outer fold k it is fitted on the OOF rows of the other four
  folds and predicts fold k (honest stacked OOF); the test stacker is fitted on all OOF rows
  and applied to the fold-averaged test predictions.
* No statistic of the test predictions influences any choice. Test scores are put on a
  common scale only through the ECDF of the matching OOF scores (never ranked within test).
* ``validate_submission`` only asserts; the Spearman check against LightGBM and the
  validation-vs-test distribution audit are logged diagnostics that never change behaviour.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from tqdm.auto import tqdm

from .data_loader import load_application, load_application_test
from .external_data import add_external_features
from .folds import check_split_config, ensure_folds_sha256, get_folds
from .metrics import calculate_metrics
from .preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor
from .results_log import RunContext, metrics_to_master
from .prototype_model import DualManifoldPrototypeClassifier, make_calibrated_stacker
from .traditional_models import HybridPrototypeGBDTClassifier, catboost, lightgbm, xgboost


EXPECTED_TEST_ROWS = 48_744
MIN_SUBMISSION_STD = 0.03          # degenerate-output guard only; it raises, never chooses
SPEARMAN_WARNING_LEVEL = 0.7       # soft check against the LightGBM submission
MODEL_KINDS = ("lightgbm", "xgboost", "catboost", "dual", "hybrid")
PROTOTYPE_KINDS = frozenset({"dual", "hybrid"})   # missing-aware inputs, heavy to persist
SUBMISSION_FILES = {
    "lightgbm": "sub_lightgbm.csv",
    "xgboost": "sub_xgboost.csv",
    "catboost": "sub_catboost.csv",
    "dual": "sub_dual_manifold_prototype.csv",
    "hybrid": "sub_hybrid_prototype_gbdt.csv",
    "stacked": "sub_stacked_l2_logit.csv",
}
LOGIT_EPS = 1e-6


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


# ----- fold pipeline ---------------------------------------------------------------------

class FoldFeatures:
    """FoldCategoricalEncoder -> LeakFreePreprocessor, both fitted on outer-train rows only.

    ``transform_training`` rebuilds the OOF-encoded outer-train matrix (inner-fold target
    encodings); ``transform`` encodes any other rows (outer validation or Kaggle test) with
    the outer-train maps. Both return ``(X, observed_mask)`` from the fitted preprocessor.
    The defaults equal those of ``run_experiments.evaluate`` (training-loop parity).
    """

    def __init__(self, random_state=42, scaling="robust",
                 feature_selection="importance_weighted", top_k=40,
                 winsor_limits=(0.01, 0.99), dedupe_missing_flags=False):
        self.random_state = random_state
        self.dedupe_missing_flags = bool(dedupe_missing_flags)
        self.scaling = scaling
        self.feature_selection = feature_selection
        self.top_k = top_k
        self.winsor_limits = tuple(winsor_limits)

    def fit(self, X_train_frame, y):
        """Fit the encoder and the preprocessor on the outer-train rows ``X_train_frame``."""
        start = time.perf_counter()
        self.encoder_ = FoldCategoricalEncoder(
            random_state=self.random_state,
            dedupe_missing_flags=getattr(self, "dedupe_missing_flags", False),
        ).fit(X_train_frame, y)
        self.encoder_seconds_ = time.perf_counter() - start
        start = time.perf_counter()
        self.preprocessor_ = LeakFreePreprocessor(
            scaling=self.scaling, feature_selection=self.feature_selection,
            top_k=self.top_k, winsor_limits=self.winsor_limits,
            feature_names=self.encoder_.feature_names_out_,
        ).fit(self.encoder_.transform_training(X_train_frame), y)
        self.preprocessing_seconds_ = time.perf_counter() - start
        return self

    @property
    def weights_(self):
        return self.preprocessor_.weights_.astype(np.float32)

    @property
    def selected_feature_names_(self):
        names = np.asarray(self.encoder_.feature_names_out_)
        return names[self.preprocessor_.selected_features_].tolist()

    def encode(self, X_frame):
        """Encoder output for non-training rows (outer validation or test)."""
        return self.encoder_.transform(X_frame)

    def preprocess(self, encoded):
        X, mask = self.preprocessor_.transform_with_mask(encoded)
        return X.astype(np.float32, copy=False), mask

    def transform_training(self, X_train_frame):
        return self.preprocess(self.encoder_.transform_training(X_train_frame))

    def transform(self, X_frame):
        return self.preprocess(self.encode(X_frame))

    def strip_training_cache(self):
        """Drop per-training-row caches that only ``transform_training`` needs.

        ``transform`` (validation/test) does not use them; dropping them keeps the persisted
        pipelines small. ``transform_training`` raises afterwards.
        """
        for owner, names in (
            (self.encoder_, ("training_target_encodings_", "training_group_features_",
                             "training_advanced_features_")),
            (getattr(self.encoder_, "advanced_feature_engineer_", None),
             ("training_neighbor_", "training_ext_features_")),
        ):
            for name in names:
                if owner is not None and hasattr(owner, name):
                    delattr(owner, name)
        return self


class FoldPipeline:
    """FoldFeatures -> (observed-mask NaNs for missing-aware models) -> model.

    Everything is fitted on the outer-train rows passed to ``fit``. ``predict_proba`` is the
    single scoring path used for outer-validation rows and for Kaggle test rows.
    """

    def __init__(self, model, missing_aware=False, pass_feature_weights=False,
                 feature_params=None):
        self.model = model
        self.missing_aware = missing_aware
        self.pass_feature_weights = pass_feature_weights
        self.feature_params = dict(feature_params or {})

    def fit(self, X_train_frame, y, features=None):
        """Fit on outer-train rows; ``features`` may be a FoldFeatures already fitted on them."""
        if features is None:
            features = FoldFeatures(**self.feature_params).fit(X_train_frame, y)
        X, mask = features.transform_training(X_train_frame)
        return self.fit_matrix(features, X, mask, y)

    def fit_matrix(self, features, X, mask, y):
        """Fit the model on the preprocessed outer-train matrix produced by ``features``."""
        self.features_ = features
        if self.pass_feature_weights:
            self.model.set_params(feature_weights=features.weights_)
        start = time.perf_counter()
        self.model.fit(self._model_input(X, mask), np.asarray(y))
        self.fit_seconds_ = time.perf_counter() - start
        return self

    def _model_input(self, X, mask):
        X = np.asarray(X, dtype=np.float32).copy()
        if self.missing_aware:
            X[np.asarray(mask) == 0] = np.nan
        return X

    def predict_proba(self, X_frame):
        """Score raw feature rows (outer validation or test) end to end."""
        return self.predict_proba_matrix(*self.features_.transform(X_frame))

    def predict_proba_matrix(self, X, mask):
        """Score rows already passed through ``self.features_.transform``."""
        return np.asarray(self.model.predict_proba(self._model_input(X, mask)))

    def transform_meta_features(self, X, mask):
        return self.model.transform_meta_features(self._model_input(X, mask))


def make_fold_pipeline(kind, random_state=42, smoke=False, feature_params=None):
    """Unfitted FoldPipeline for one model kind (smoke lowers estimators and K)."""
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
    elif kind == "hybrid":
        model = HybridPrototypeGBDTClassifier(
            K=3 if smoke else 8, random_state=random_state, n_splits=2,
            fast_mode=smoke,
        )
    else:
        raise ValueError(f"Unknown model kind {kind!r}; choose from {MODEL_KINDS}")
    prototype = kind in PROTOTYPE_KINDS
    return FoldPipeline(model, missing_aware=prototype, pass_feature_weights=prototype,
                        feature_params=feature_params)


# ----- stacking and common scales ---------------------------------------------------------

def logit(probability):
    p = np.clip(np.asarray(probability, dtype=np.float64), LOGIT_EPS, 1 - LOGIT_EPS)
    return np.log(p / (1 - p))


def oof_ecdf(oof_scores, scores):
    """Map ``scores`` to the fraction of OOF scores <= each value.

    Uses ``np.searchsorted`` on the sorted OOF vector, so each mapped value depends only on
    the OOF reference and its own score, never on the other rows being scored.
    """
    reference = np.sort(np.asarray(oof_scores, dtype=np.float64))
    mapped = np.searchsorted(reference, np.asarray(scores, dtype=np.float64), side="right")
    return (mapped / len(reference)).astype(np.float64)


def crossfit_stacker(oof_matrix, y, folds, random_state=42, max_iter=1000):
    """Honest stacked OOF from per-model OOF probabilities (columns = models).

    For outer fold k, ``make_calibrated_stacker`` is fitted on the logit OOF rows of the
    other four folds and predicts fold k. A final stacker fitted on all OOF rows is returned
    for the test set. Returns ``(stacked_oof, final_stacker)``.
    """
    Z = logit(oof_matrix)
    y = np.asarray(y)
    stacked = np.full(len(y), np.nan, dtype=np.float64)
    for train, valid in folds:
        stacker = make_calibrated_stacker(max_iter=max_iter, random_state=random_state)
        stacker.fit(Z[train], y[train])
        stacked[valid] = stacker.predict_proba(Z[valid])[:, 1]
    if not np.isfinite(stacked).all():
        raise ValueError("Cross-fitted stacker left rows without an OOF prediction")
    final = make_calibrated_stacker(max_iter=max_iter, random_state=random_state).fit(Z, y)
    return stacked, final


def stacker_coefficients(stacker, names):
    """Mean standardised LR coefficient per input model over the calibration splits."""
    coefficients = []
    for calibrated in getattr(stacker, "calibrated_classifiers_", []):
        estimator = getattr(calibrated, "estimator", None)
        if estimator is not None and hasattr(estimator[-1], "coef_"):
            coefficients.append(np.ravel(estimator[-1].coef_))
    if not coefficients:
        return {}
    mean = np.mean(coefficients, axis=0)
    return {f"stacker_coef_{name}": float(value) for name, value in zip(names, mean)}


# ----- validation and diagnostics ---------------------------------------------------------

def validate_submission(submission: pd.DataFrame, expected_ids) -> None:
    """Hard asserts only: shape, columns, ID order, finite, [0, 1], non-degenerate spread."""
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
    if not probabilities.std() > MIN_SUBMISSION_STD:
        raise ValueError(
            f"Submission TARGET std {probabilities.std():.4f} <= {MIN_SUBMISSION_STD} "
            "(degenerate output)"
        )


def _audit_distribution(reference, candidate, labels, reference_mask=None,
                        candidate_mask=None, context="features"):
    """Validation-vs-test shift summary. Logged diagnostics only: never raises on a shift
    and never feeds a decision (audit R3.2-5)."""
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
    missing_shift = 0.0
    missing_shift_z = 0.0
    if reference_mask is not None and candidate_mask is not None:
        ref_missing = 1 - np.asarray(reference_mask, dtype=np.float64).mean(axis=0)
        test_missing = 1 - np.asarray(candidate_mask, dtype=np.float64).mean(axis=0)
        missing_difference = np.abs(test_missing - ref_missing)
        missing_shift = float(np.max(missing_difference))
        missing_shift_z = float(np.max(
            missing_difference / np.sqrt(np.maximum(ref_missing * (1 - ref_missing), 1e-6))
        ))
    worst = int(np.nanargmax(mean_shift)) if len(mean_shift) else -1
    return {
        "context": context,
        "feature_count": int(reference.shape[1]),
        "max_mean_shift_in_reference_std": float(np.nanmax(mean_shift)),
        "max_mean_shift_feature": labels[worst] if 0 <= worst < len(labels) else "",
        "max_std_ratio": float(np.nanmax(std_ratio)),
        "near_constant_feature_shift_count": int(np.sum(constant_shift > 0)),
        "max_near_constant_feature_rate_difference": (
            float(np.max(constant_shift)) if len(constant_shift) else 0.0),
        "max_missing_rate_difference": missing_shift,
        "max_missing_rate_shift_z": missing_shift_z,
    }


def _spearman_warnings(submissions, ctx):
    """Soft check: Spearman of each submission against LightGBM; warn below 0.7 only."""
    rows = []
    reference = submissions.get("lightgbm")
    warnings = []
    for name, probability in submissions.items():
        rho = (float(spearmanr(reference, probability).statistic)
               if reference is not None else float("nan"))
        rows.append({"submission": SUBMISSION_FILES[name], "spearman_vs_lightgbm": rho})
        if reference is not None and not rho >= SPEARMAN_WARNING_LEVEL:
            warnings.append(
                f"WARNING: {SUBMISSION_FILES[name]} Spearman vs LightGBM = {rho:.4f} "
                f"< {SPEARMAN_WARNING_LEVEL} (diagnostic only; nothing was changed)"
            )
    if reference is None:
        warnings.append("WARNING: LightGBM not in --models; Spearman soft check skipped")
    for message in warnings:
        print(message)
    with ctx.path("kaggle_warnings.log").open("a", encoding="utf-8") as handle:
        for message in warnings:
            handle.write(message + "\n")
    return rows


# ----- main ------------------------------------------------------------------------------

def _load_frames(train_frame, sample_frac):
    if train_frame is None:
        train_frame = add_external_features(load_application(sample_frac=sample_frac))
    test_frame = add_external_features(load_application_test())
    if len(test_frame) != EXPECTED_TEST_ROWS:
        raise ValueError(f"Expected {EXPECTED_TEST_ROWS:,} Kaggle test rows; found {len(test_frame):,}")
    raw_ids = pd.read_csv("data/raw/application_test.csv", usecols=["SK_ID_CURR"])["SK_ID_CURR"]
    if not np.array_equal(test_frame["SK_ID_CURR"].to_numpy(), raw_ids.to_numpy()):
        raise ValueError("load_application_test changed the application_test.csv row order")
    return train_frame, test_frame


def _aligned_features(train_frame, test_frame):
    X_train = _features(train_frame)
    X_test = _features(test_frame)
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
    return X_train, X_test


def _parse_models(models):
    if models is None:
        return MODEL_KINDS
    kinds = tuple(dict.fromkeys(
        part.strip().lower() for part in str(models).split(",") if part.strip()
    )) if isinstance(models, str) else tuple(models)
    unknown = [kind for kind in kinds if kind not in MODEL_KINDS]
    if unknown or not kinds:
        raise ValueError(f"--models must be a comma list from {MODEL_KINDS}; got {models!r}")
    return kinds


def run(sample_frac: float = 1.0, config_path: str = "config.yaml",
        smoke: bool = False, train_frame: pd.DataFrame | None = None,
        run_ctx: RunContext | None = None, models=None,
        persist_prototypes: bool = True, meta_diagnostics: bool = False):
    """Fit fold-local pipelines, cross-fit the stacker and write validated submissions.

    Outputs go to ``<run_dir>/submissions``, ``<run_dir>/pipelines`` and
    ``<run_dir>/kaggle_*.csv``; they are published to results/ only for official full runs.
    """
    config = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    random_state = int(config.get("random_state", 42))
    n_splits = int(config.get("n_splits", 5))
    check_split_config(n_splits, random_state)
    model_kinds = _parse_models(models)
    ctx = run_ctx or RunContext(
        "predict_kaggle", sample_frac=sample_frac, smoke=smoke,
        args={"sample_frac": sample_frac, "config": config_path, "smoke": smoke,
              "models": ",".join(model_kinds), "persist_prototypes": persist_prototypes,
              "meta_diagnostics": meta_diagnostics},
        seed=random_state, folds_sha256=ensure_folds_sha256())
    if not persist_prototypes and ctx.official:
        raise ValueError("Skipping prototype pipeline persistence is allowed only in smoke/sampled runs")
    print(f"Kaggle run directory: {ctx.run_dir} (official={ctx.official})")

    train_frame, test_frame = _load_frames(train_frame, sample_frac)
    test_ids = test_frame["SK_ID_CURR"].to_numpy(copy=True)
    X_train, X_test = _aligned_features(train_frame, test_frame)
    y = train_frame["TARGET"].to_numpy(dtype=np.int32)
    folds = get_folds(train_frame, y)
    preprocessing_config = config.get("preprocessing", {})
    feature_params = dict(
        random_state=random_state,
        scaling=str(preprocessing_config.get("scaling", "robust")),
        feature_selection=str(preprocessing_config.get("feature_selection", "importance_weighted")),
        top_k=int(config.get("weighting", {}).get("top_k", 40)),
        winsor_limits=tuple(preprocessing_config.get("winsor_limits", (0.01, 0.99))),
    )

    oof = {kind: np.full(len(y), np.nan, dtype=np.float32) for kind in model_kinds}
    test_by_fold = {kind: np.zeros((len(folds), len(test_ids)), dtype=np.float32)
                    for kind in model_kinds}
    fold_column = np.zeros(len(y), dtype=np.int32)
    fold_metric_rows, distribution_rows, timing_rows = [], [], []
    pipeline_dir = ctx.path("pipelines")
    pipeline_dir.mkdir(parents=True, exist_ok=True)

    for fold_number, (train, valid) in enumerate(tqdm(
        folds, desc="Kaggle outer folds", unit="fold",
    ), start=1):
        fold_column[valid] = fold_number
        features = FoldFeatures(**feature_params).fit(X_train.iloc[train], y[train])
        start = time.perf_counter()
        X_fit, fit_mask = features.transform_training(X_train.iloc[train])
        features.strip_training_cache()
        validation_encoded = features.encode(X_train.iloc[valid])
        X_valid, valid_mask = features.preprocess(validation_encoded)
        transform_valid_seconds = time.perf_counter() - start
        start = time.perf_counter()
        test_encoded = features.encode(X_test)
        X_test_fold, test_mask = features.preprocess(test_encoded)
        transform_test_seconds = time.perf_counter() - start
        distribution_rows.append(_audit_distribution(
            validation_encoded, test_encoded, features.encoder_.feature_names_out_,
            ~np.isnan(validation_encoded), ~np.isnan(test_encoded),
            context=f"fold_{fold_number}_all_engineered_features",
        ))
        distribution_rows.append(_audit_distribution(
            X_valid, X_test_fold, features.selected_feature_names_, valid_mask, test_mask,
            context=f"fold_{fold_number}_selected_preprocessed_features",
        ))
        del validation_encoded, test_encoded

        for kind in tqdm(model_kinds, desc=f"Fold {fold_number} models", unit="model", leave=False):
            pipeline = make_fold_pipeline(kind, random_state, smoke, feature_params)
            pipeline.fit_matrix(features, X_fit, fit_mask, y[train])
            start = time.perf_counter()
            validation_probability = pipeline.predict_proba_matrix(X_valid, valid_mask)[:, 1]
            valid_seconds = time.perf_counter() - start
            start = time.perf_counter()
            test_probability = pipeline.predict_proba_matrix(X_test_fold, test_mask)[:, 1]
            test_seconds = time.perf_counter() - start
            if fold_number == 1 and kind == model_kinds[0]:
                # End-to-end check that the cached matrices equal the raw-frame path.
                direct = pipeline.predict_proba(X_train.iloc[valid])[:, 1]
                if not np.array_equal(direct, validation_probability):
                    raise AssertionError("FoldPipeline raw-frame and cached-matrix scores differ")
            if not (np.isfinite(validation_probability).all() and np.isfinite(test_probability).all()):
                raise ValueError(f"{kind} fold {fold_number} produced non-finite probabilities")
            oof[kind][valid] = validation_probability
            test_by_fold[kind][fold_number - 1] = test_probability
            persisted = kind not in PROTOTYPE_KINDS or persist_prototypes
            if persisted:
                joblib.dump(pipeline, pipeline_dir / f"{kind}_fold{fold_number}.joblib", compress=3)
            if meta_diagnostics and kind in PROTOTYPE_KINDS:
                validation_meta = pipeline.transform_meta_features(X_valid, valid_mask)
                test_meta = pipeline.transform_meta_features(X_test_fold, test_mask)
                distribution_rows.append(_audit_distribution(
                    validation_meta, test_meta,
                    [f"meta_{index}" for index in range(validation_meta.shape[1])],
                    context=f"fold_{fold_number}_{kind}_meta_features",
                ))
            metrics = calculate_metrics(y[valid], validation_probability)
            fold_metric_rows.append({"model": kind, "fold": fold_number, **metrics})
            timing_rows.append({
                "fold": fold_number, "model": kind,
                "encoder_fit_s": features.encoder_seconds_,
                "preprocessor_fit_s": features.preprocessing_seconds_,
                "transform_train_valid_s": transform_valid_seconds,
                "transform_test_s": transform_test_seconds,
                "model_fit_s": pipeline.fit_seconds_,
                "valid_inference_s": valid_seconds, "test_inference_s": test_seconds,
                "pipeline_persisted": persisted,
            })
            ctx.log([ctx.master_row(
                exp_id=f"kaggle_{kind}", model=f"kaggle_{kind}", feature_set="kaggle_pipeline",
                external_sources="A,B,C", ablation_tag="kaggle", fold=fold_number,
                train_time_s=pipeline.fit_seconds_, n_rows=len(valid),
                **metrics_to_master(metrics))])
            tqdm.write(
                f"fold={fold_number} model={kind} AUROC={metrics['AUROC']:.4f} "
                f"Brier={metrics['Brier']:.4f} fit={pipeline.fit_seconds_:.1f}s "
                f"test_inference={test_seconds:.1f}s"
            )
            del pipeline

    test_predictions = {kind: values.mean(axis=0) for kind, values in test_by_fold.items()}
    for kind in model_kinds:
        if not np.isfinite(oof[kind]).all():
            raise ValueError(f"{kind} OOF predictions are incomplete")

    # Cross-fitted stacker on OOF logits; nothing below looks at test-prediction statistics.
    summary = {"models": ",".join(model_kinds), "stacker": "make_calibrated_stacker(L2 LR, "
               "isotonic cv=3) on logit OOF; cross-fitted over folds.csv"}
    submissions = {kind: test_predictions[kind] for kind in model_kinds}
    stacked_oof = None
    if len(model_kinds) >= 2:
        oof_matrix = np.column_stack([oof[kind] for kind in model_kinds])
        test_matrix = np.column_stack([test_predictions[kind] for kind in model_kinds])
        stacked_oof, final_stacker = crossfit_stacker(oof_matrix, y, folds, random_state)
        submissions["stacked"] = final_stacker.predict_proba(logit(test_matrix))[:, 1]
        summary.update(stacker_coefficients(final_stacker, model_kinds))
        stacked_fold_metrics = []
        for fold_number, (_, valid) in enumerate(folds, start=1):
            metrics = calculate_metrics(y[valid], stacked_oof[valid])
            stacked_fold_metrics.append(metrics)
            fold_metric_rows.append({"model": "stacked", "fold": fold_number, **metrics})
        ctx.log([ctx.master_row(
            exp_id="kaggle_stacked_l2", model="kaggle_stacked_l2", feature_set="kaggle_pipeline",
            external_sources="A,B,C", ablation_tag="kaggle", fold=fold_number,
            n_rows=len(valid), **metrics_to_master(metrics))
            for fold_number, ((_, valid), metrics) in enumerate(
                zip(folds, stacked_fold_metrics), start=1)])

    oof_columns = {"SK_ID_CURR": train_frame["SK_ID_CURR"].to_numpy(), "TARGET": y,
                   "fold": fold_column, **{kind: oof[kind] for kind in model_kinds}}
    test_columns = {"SK_ID_CURR": test_ids}
    for kind in model_kinds:
        pooled = calculate_metrics(y, oof[kind])
        summary[f"oof_auroc_{kind}"] = pooled["AUROC"]
        ctx.log([ctx.master_row(
            exp_id=f"kaggle_{kind}", model=f"kaggle_{kind}", feature_set="kaggle_pipeline",
            external_sources="A,B,C", ablation_tag="kaggle", fold="all", n_rows=len(y),
            train_time_s=float(sum(row["model_fit_s"] for row in timing_rows if row["model"] == kind)),
            **metrics_to_master(pooled))])
        test_columns[kind] = test_predictions[kind]
        test_columns[f"{kind}__oof_ecdf"] = oof_ecdf(oof[kind], test_predictions[kind])
        summary[f"test_mean_oof_quantile_{kind}"] = float(test_columns[f"{kind}__oof_ecdf"].mean())
    if stacked_oof is not None:
        pooled = calculate_metrics(y, stacked_oof)
        summary.update({"oof_auroc_stacked": pooled["AUROC"], "oof_pr_auc_stacked": pooled["PR-AUC"],
                        "oof_brier_stacked": pooled["Brier"]})
        ctx.log([ctx.master_row(
            exp_id="kaggle_stacked_l2", model="kaggle_stacked_l2", feature_set="kaggle_pipeline",
            external_sources="A,B,C", ablation_tag="kaggle", fold="all", n_rows=len(y),
            **metrics_to_master(pooled))])
        oof_columns["stacked"] = stacked_oof
        test_columns["stacked"] = submissions["stacked"]
        test_columns["stacked__oof_ecdf"] = oof_ecdf(stacked_oof, submissions["stacked"])
    # Persist raw predictions before validation so a failed assert loses no work.
    pd.DataFrame(oof_columns).to_csv(ctx.path("kaggle_oof_predictions.csv"), index=False)
    pd.DataFrame(test_columns).to_csv(ctx.path("kaggle_test_predictions.csv"), index=False)
    np.savez_compressed(ctx.path("kaggle_test_predictions_by_fold.npz"), **test_by_fold)
    pd.DataFrame(distribution_rows).to_csv(ctx.path("kaggle_distribution_diagnostics.csv"), index=False)
    pd.DataFrame(fold_metric_rows).to_csv(ctx.path("kaggle_fold_metrics.csv"), index=False)
    pd.DataFrame(timing_rows).to_csv(ctx.path("kaggle_fold_timings.csv"), index=False)

    output_dir = ctx.path("submissions")
    output_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    for name, probability in tqdm(submissions.items(), desc="Submission validation", unit="file"):
        filename = SUBMISSION_FILES[name]
        submission = pd.DataFrame({"SK_ID_CURR": test_ids,
                                   "TARGET": np.asarray(probability, dtype=np.float64)})
        summary[f"test_std_{name}"] = float(submission["TARGET"].std(ddof=0))
        try:
            validate_submission(submission, test_ids)
            submission.to_csv(output_dir / filename, index=False)
            validate_submission(pd.read_csv(output_dir / filename), test_ids)
        except ValueError as error:
            failures.append(f"{filename}: {error}")
            (output_dir / filename).unlink(missing_ok=True)
            continue
        ctx.publish(Path("submissions") / filename)
        tqdm.write(f"Validated {output_dir / filename}")
    spearman_rows = _spearman_warnings(submissions, ctx)
    for row in spearman_rows:
        summary[f"spearman_vs_lightgbm_{row['submission']}"] = row["spearman_vs_lightgbm"]
    pd.DataFrame([summary]).to_csv(ctx.path("kaggle_submission_diagnostics.csv"), index=False)
    for name in ("kaggle_distribution_diagnostics.csv", "kaggle_fold_metrics.csv",
                 "kaggle_submission_diagnostics.csv", "kaggle_fold_timings.csv"):
        ctx.publish(name)
    if failures:
        raise ValueError("Submission validation failed (predictions were saved in the run "
                         "dir; nothing was re-chosen): " + "; ".join(failures))
    return output_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--models", default=",".join(MODEL_KINDS),
                        help=f"comma list from {','.join(MODEL_KINDS)} (default: all)")
    parser.add_argument("--no-persist-prototypes", action="store_true",
                        help="smoke/sampled runs only: do not joblib-dump dual/hybrid pipelines")
    parser.add_argument("--meta-diagnostics", action="store_true",
                        help="also log validation-vs-test shift of prototype meta-features")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return run(sample_frac=args.sample_frac, config_path=args.config, smoke=args.smoke,
               models=args.models, persist_prototypes=not args.no_persist_prototypes,
               meta_diagnostics=args.meta_diagnostics)


if __name__ == "__main__":
    # ``python -m src.predict_kaggle`` executes this file as ``__main__``; pickles written
    # from here would reference ``__main__.FoldPipeline`` and fail to load elsewhere. Dispatch
    # to the package-qualified module so persisted pipelines resolve to
    # ``src.predict_kaggle.FoldPipeline`` / ``FoldFeatures``.
    from src import predict_kaggle as _package_module

    _package_module.main()
