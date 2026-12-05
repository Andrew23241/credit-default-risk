"""Config-driven E0-E9 ablation ladder plus G0-G3 class-geometry add-ons, on the fixed folds.

Protocol
--------
* Outer split: the five fixed folds of ``data/processed/folds.csv`` (``src.folds.get_folds``).
  The outer split is never rebuilt here.
* Per outer fold, every fitted step (FoldCategoricalEncoder, LeakFreePreprocessor, the derived
  feature generators and the GBDTs) is fitted on the outer-TRAIN rows only. Validation and test
  rows are only transformed.
* Cross-fitting of derived features (audit P0-03-15). Prototype distances (E4-E6), the
  IsolationForest score (E7, G2/G3) and the LDA score (G1/G3) are supervised or memorise
  training rows (medoids are training rows, so their own distance is 0). Training rows
  therefore get features from generators fitted on the OTHER parts of an inner
  ``StratifiedKFold(n_inner, shuffle=True, random_state=seed + fold)`` of the outer-train rows;
  validation and test rows get features from one generator fitted on all outer-train rows
  (``crossfit_feature``). The inner split is not the outer split.
* Prototype features are alignment-free summaries (sorted nearest distances per class, the
  class margin, local default rate of the nearest medoid). Medoid identity differs between the
  inner fits and the full fit, so a raw "distance to medoid j" column would not mean the same
  thing for training rows and validation rows.
* E9 stacker (audit P0-03-14): cross-fitted on the fixed folds. For held-out fold f the
  stacker is fitted on the E8 per-base-model OOF predictions of the other folds only; for test
  it is fitted on all OOF rows and applied to fold-averaged test predictions
  (``crossfit_stacker``).

Ladder (cumulative; all stages use internal + external sources A,B,C)
  E0 application + external columns; encoder output -> LightGBM (native NaN handling, no
     winsorising / scaling / weighting).
  E1 + relational aggregates (bureau/previous/POS/installments/card, non-temporal) and the
     implicit-interest features.
  E2 + temporal slices (all columns).
  E3 + mixed preprocessing: LeakFreePreprocessor (winsor 1/99, observed-value robust scaling,
     EXT_SOURCE_k kept on raw scale via ``feature_names``, median-style imputation) plus the
     missingness-indicator columns of ``transform_with_mask`` (columns constant on outer-train
     are dropped). For a tree model, winsorising and scaling are monotone per-feature maps and
     importance weighting is a positive per-column rescale, so they are (near-)invariant: the
     E3 - E2 difference mostly measures imputation plus explicit missingness indicators. The
     importance weights matter for the distance-based generators (E4-E6), which receive them
     as ``feature_weights``.
  E4 + fixed-K balanced prototype (k-medians centres per class) distance summaries.
  E5 + adaptive FL-Median per-class medoid distance summaries.
  E6 + hierarchical (class-agnostic) FL-Median levels (``ablation.hierarchy_lambdas`` minus
     the E5 lambda).
  E7 + one-class normal-manifold score (IsolationForest fitted on y=0 rows).
  E8 E7 feature matrix (all prototype features kept), LightGBM + XGBoost + CatBoost mean.
  E9 L2 stacking of the three E8 base models (logit inputs, calibrated LR, cross-fitted).
Class-geometry add-ons (same folds, same LightGBM settings as E3; delta vs E3 = contribution)
  G0 = E3 (reference row, not recomputed); G1 E3 + shrinkage-LDA score;
  G2 E3 + IsolationForest-on-y=0 anomaly score; G3 E3 + both.
All derived generators are fitted on the E3 scaled block (not on the mask columns).

Usage: python -m src.ablation_experiments [--sample-frac 0.05] [--smoke]
       [--stages E0,E3,G1] [--max-folds N]   (N < 5 = debug only; the run is non-official)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import StratifiedKFold

from .data_loader import load_application, load_application_test
from .external_data import add_external_features
from .folds import ensure_folds_sha256, get_folds
from .metrics import calculate_metrics, delong_test
from .preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor
from .prototype_model import (BalancedPrototypeClassifier, FLMedianKMedoids,
                              make_calibrated_stacker)
from .results_log import RunContext, metrics_to_master
from .traditional_models import catboost, lightgbm, xgboost

EXTERNAL_SOURCES = "A,B,C"
LADDER = [f"E{i}" for i in range(10)]
GEOMETRY = ["G0", "G1", "G2", "G3"]
STAGE_ORDER = LADDER + GEOMETRY
RELATIONAL_PREFIXES = ("bureau_", "previous_", "pos_", "installment_", "card_")
TEMPORAL_TERMS = ("_60d", "_90d", "_180d", "_365d", "recent_minus", "last_")

# Stages that train models on a fold matrix. E9 (stacker) and G0 (= E3) are derived after the
# fold loop. "blocks" are cross-fitted derived feature blocks appended to the E3 matrix.
STAGE_SPEC = {
    "E0": {"columns": "app", "preprocessed": False, "blocks": ()},
    "E1": {"columns": "relational", "preprocessed": False, "blocks": ()},
    "E2": {"columns": "full", "preprocessed": False, "blocks": ()},
    "E3": {"columns": "full", "preprocessed": True, "blocks": ()},
    "E4": {"columns": "full", "preprocessed": True, "blocks": ("proto_fixed",)},
    "E5": {"columns": "full", "preprocessed": True, "blocks": ("proto_fixed", "proto_fl")},
    "E6": {"columns": "full", "preprocessed": True,
           "blocks": ("proto_fixed", "proto_fl", "proto_hier")},
    "E7": {"columns": "full", "preprocessed": True,
           "blocks": ("proto_fixed", "proto_fl", "proto_hier", "iforest")},
    "E8": {"columns": "full", "preprocessed": True,
           "blocks": ("proto_fixed", "proto_fl", "proto_hier", "iforest"), "ensemble": True},
    "G1": {"columns": "full", "preprocessed": True, "blocks": ("lda",)},
    "G2": {"columns": "full", "preprocessed": True, "blocks": ("iforest",)},
    "G3": {"columns": "full", "preprocessed": True, "blocks": ("lda", "iforest")},
}
DESCRIPTION = {
    "E0": "App + external, LightGBM", "E1": "+Relational", "E2": "+Temporal",
    "E3": "+Mixed preprocessing (+missing indicators)", "E4": "+Fixed-K prototypes",
    "E5": "+Adaptive FL-Median", "E6": "+Hierarchical FL-Median",
    "E7": "+One-class normal manifold (IsolationForest y=0)",
    "E8": "+Hybrid GBDT (LGBM+XGB+Cat)", "E9": "+L2 stacking (cross-fitted)",
    "G0": "E3 reference (not recomputed)", "G1": "E3 + shrinkage-LDA score",
    "G2": "E3 + IsolationForest(y=0) score", "G3": "E3 + LDA + IsolationForest",
}
# Comparison partner for the delta / DeLong columns.
COMPARE_TO = {"E1": "E0", "E2": "E1", "E3": "E2", "E4": "E3", "E5": "E4", "E6": "E5",
              "E7": "E6", "E8": "E7", "E9": "E8", "G1": "E3", "G2": "E3", "G3": "E3"}

DEFAULTS = {
    "n_inner": 3, "n_jobs": 4,
    "full_estimators": 300, "smoke_estimators": 24,
    "fixed_k": 12, "smoke_fixed_k": 4,
    "fl_lambda": 0.30, "fl_max_medoids": 12, "smoke_fl_max_medoids": 4,
    "hierarchy_lambdas": [0.08, 0.18, 0.30],
    "hier_max_medoids": 10, "smoke_hier_max_medoids": 4,
    "prototype_fit_rows": 20000, "smoke_prototype_fit_rows": 2000,
    "fl_fit_rows": 4000, "smoke_fl_fit_rows": 800,
    "top_m": 5, "rate_prior_strength": 20.0,
    "iforest_estimators": 100, "smoke_iforest_estimators": 30,
    "iforest_max_fit_rows": 30000, "smoke_iforest_max_fit_rows": 3000,
    "stacker_max_iter": 1000,
}


def resolve_settings(config: dict, smoke: bool) -> dict:
    """Ablation settings from ``config['ablation']`` over DEFAULTS; ``smoke_<key>`` wins in smoke."""
    merged = {**DEFAULTS, **(config.get("ablation") or {})}

    def pick(key):
        return merged[f"smoke_{key}"] if smoke and f"smoke_{key}" in merged else merged[key]

    preprocessing = config.get("preprocessing") or {}
    settings = {
        "n_inner": int(merged["n_inner"]), "n_jobs": int(merged["n_jobs"]),
        "n_estimators": int(merged["smoke_estimators"] if smoke else merged["full_estimators"]),
        "fixed_k": int(pick("fixed_k")), "fl_lambda": float(merged["fl_lambda"]),
        "fl_max_medoids": int(pick("fl_max_medoids")),
        "hier_max_medoids": int(pick("hier_max_medoids")),
        "prototype_fit_rows": int(pick("prototype_fit_rows")),
        "fl_fit_rows": int(pick("fl_fit_rows")), "top_m": int(merged["top_m"]),
        "rate_prior_strength": float(merged["rate_prior_strength"]),
        "iforest_estimators": int(pick("iforest_estimators")),
        "iforest_max_fit_rows": int(pick("iforest_max_fit_rows")),
        "stacker_max_iter": int(merged["stacker_max_iter"]),
        "scaling": str(preprocessing.get("scaling", "robust")),
        "winsor_limits": tuple(preprocessing.get("winsor_limits", (0.01, 0.99))),
        "top_k": int((config.get("weighting") or {}).get("top_k", 40)),
    }
    settings["hier_lambdas"] = [float(value) for value in merged["hierarchy_lambdas"]
                                if not math.isclose(float(value), settings["fl_lambda"])]
    return settings


# --------------------------------------------------------------------------------------------
# Cross-fitting helpers
# --------------------------------------------------------------------------------------------
@dataclass
class CrossFitResult:
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray | None
    full_generator: object
    inner_generators: list = field(default_factory=list)


def crossfit_feature(generator_factory, X_train, y_train, X_valid, X_test=None,
                     n_inner: int = 3, seed: int = 42) -> CrossFitResult:
    """Cross-fitted derived features for one outer fold.

    Training rows: ``StratifiedKFold(n_inner, shuffle=True, random_state=seed)`` inside the
    outer-train rows; a fresh generator is fitted on each inner-train part and transforms only
    its inner-held-out rows, so no training row's feature comes from a generator that saw it.
    Validation / test rows: one generator fitted on all outer-train rows.
    ``generator_factory()`` must return an object with ``fit(X, y) -> self`` and
    ``transform(X) -> (n, d)`` (d fixed).
    """
    y_train = np.asarray(y_train)
    splitter = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    train_features = None
    inner = []
    for inner_train, inner_held in splitter.split(np.zeros(len(y_train)), y_train):
        generator = generator_factory().fit(X_train[inner_train], y_train[inner_train])
        block = np.asarray(generator.transform(X_train[inner_held]), dtype=np.float32)
        block = block.reshape(len(inner_held), -1)
        if train_features is None:
            train_features = np.full((len(y_train), block.shape[1]), np.nan, dtype=np.float32)
        if block.shape[1] != train_features.shape[1]:
            raise ValueError("Derived feature width changed between inner fits")
        train_features[inner_held] = block
        inner.append(generator)
    full = generator_factory().fit(X_train, y_train)
    valid = np.asarray(full.transform(X_valid), dtype=np.float32).reshape(len(X_valid), -1)
    test = None
    if X_test is not None:
        test = np.asarray(full.transform(X_test), dtype=np.float32).reshape(len(X_test), -1)
    if valid.shape[1] != train_features.shape[1]:
        raise ValueError("Derived feature width differs between inner and full fits")
    return CrossFitResult(train_features, valid, test, full, inner)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def crossfit_stacker(base_oof, y, fold_ids, base_test=None, seed: int = 42,
                     max_iter: int = 1000):
    """Cross-fitted L2 stacker on base-model OOF probabilities (logit inputs).

    For each fold f in ``fold_ids`` the stacker (``make_calibrated_stacker``) is fitted on the
    OOF rows of the other folds only and predicts fold f. The test stacker is fitted on all OOF
    rows and applied to ``base_test`` (fold-averaged test predictions). Returns
    ``(oof, test, seconds)``.
    """
    meta = _logit(np.asarray(base_oof).reshape(len(y), -1))
    y = np.asarray(y)
    fold_ids = np.asarray(fold_ids)
    oof = np.full(len(y), np.nan, dtype=np.float64)
    seconds = {"fit": 0.0, "predict_valid": 0.0, "predict_test": 0.0}
    for fold in np.unique(fold_ids):
        held = fold_ids == fold
        start = time.perf_counter()
        stacker = make_calibrated_stacker(max_iter=max_iter, random_state=seed + int(fold))
        stacker.fit(meta[~held], y[~held])
        seconds["fit"] += time.perf_counter() - start
        start = time.perf_counter()
        oof[held] = stacker.predict_proba(meta[held])[:, 1]
        seconds["predict_valid"] += time.perf_counter() - start
    test = None
    if base_test is not None:
        start = time.perf_counter()
        stacker = make_calibrated_stacker(max_iter=max_iter, random_state=seed)
        stacker.fit(meta, y)
        seconds["fit_full"] = time.perf_counter() - start
        start = time.perf_counter()
        test = stacker.predict_proba(_logit(np.asarray(base_test).reshape(-1, meta.shape[1])))[:, 1]
        seconds["predict_test"] = time.perf_counter() - start
    return oof, test, seconds


# --------------------------------------------------------------------------------------------
# Derived feature generators (fit on the rows they are given; see crossfit_feature)
# --------------------------------------------------------------------------------------------
def _cap_per_class(y, cap, rng):
    """Row indices with at most ``cap`` rows of each class (random, without replacement)."""
    keep = []
    for label in np.unique(y):
        rows = np.flatnonzero(y == label)
        keep.append(rows if len(rows) <= cap else rng.choice(rows, cap, replace=False))
    return np.sort(np.concatenate(keep))


def _sorted_nearest(D, m):
    """The m smallest values per row, ascending; padded with the row max when D has < m columns."""
    D = np.sort(np.asarray(D, dtype=np.float32), axis=1)[:, :m]
    if D.shape[1] < m:
        D = np.hstack((D, np.repeat(D[:, -1:], m - D.shape[1], axis=1)))
    return D


def _class_distance_summary(D, column_labels, m):
    """Per class: m nearest prototype distances; plus margin d0-d1 and ratio d0/(d0+d1)."""
    near0 = _sorted_nearest(D[:, column_labels == 0], m)
    near1 = _sorted_nearest(D[:, column_labels == 1], m)
    margin = near0[:, :1] - near1[:, :1]
    ratio = near0[:, :1] / (near0[:, :1] + near1[:, :1] + np.float32(1e-6))
    return np.hstack((near0, near1, margin, ratio)).astype(np.float32)


class FixedKPrototypeFeatures:
    """E4: fixed-K k-medians centres per class (BalancedPrototypeClassifier), fitted on at most
    ``fit_rows`` rows per class of the rows passed to ``fit``."""

    def __init__(self, K, top_m, feature_weights=None, fit_rows=20000, random_state=42):
        self.K, self.top_m, self.feature_weights = K, top_m, feature_weights
        self.fit_rows, self.random_state = fit_rows, random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rows = _cap_per_class(y, self.fit_rows, np.random.default_rng(self.random_state))
        model = BalancedPrototypeClassifier(
            K=self.K, center_update="kmedians", training_mode="supervised",
            metric="overlap_l2", feature_weights=self.feature_weights,
            random_state=self.random_state)
        if "calibration_cv" in model.get_params():
            # Only the centres are used here; skip the (unused) inner calibrator refits.
            model.set_params(calibration_cv=0)
        self.model_ = model.fit(X[rows], y[rows])
        labels = np.asarray(self.model_.class_labels_)
        self.counts_ = {0: int(np.sum(labels == 0)), 1: int(np.sum(labels == 1))}
        self.m_ = max(1, min(self.top_m, self.K))
        return self

    def transform(self, X):
        D = self.model_.transform_distances(X)
        return _class_distance_summary(D, np.asarray(self.model_.class_labels_), self.m_)


class FLMedianClassFeatures:
    """E5: adaptive FL-Median medoids per class (class-normalised weights 1/n_y, opening cost
    ``lambda_value``), fitted on at most ``fit_rows`` rows per class of the rows passed to fit."""

    def __init__(self, lambda_value, max_medoids, top_m, feature_weights=None,
                 fit_rows=4000, random_state=42):
        self.lambda_value, self.max_medoids, self.top_m = lambda_value, max_medoids, top_m
        self.feature_weights, self.fit_rows, self.random_state = feature_weights, fit_rows, random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        self.models_ = {}
        for label in (0, 1):
            rows = np.flatnonzero(y == label)
            if len(rows) > self.fit_rows:
                rows = np.sort(rng.choice(rows, self.fit_rows, replace=False))
            self.models_[label] = FLMedianKMedoids(
                lambda_value=self.lambda_value, max_medoids=self.max_medoids,
                metric="overlap_l2", feature_weights=self.feature_weights,
                random_state=self.random_state + label,
            ).fit(X[rows], sample_weight=np.full(len(rows), 1.0 / max(len(rows), 1)))
        self.counts_ = {label: int(model.n_medoids_) for label, model in self.models_.items()}
        self.m_ = max(1, self.top_m)
        return self

    def transform(self, X):
        D = np.hstack([self.models_[label].transform(X) for label in (0, 1)])
        labels = np.repeat([0, 1], [self.counts_[0], self.counts_[1]])
        return _class_distance_summary(D, labels, self.m_)


class HierarchicalFLFeatures:
    """E6: class-agnostic FL-Median levels (one per lambda). Per level: nearest medoid
    distance, mean of the 3 nearest, and the smoothed default rate of the nearest medoid's
    cluster (rates computed on the rows passed to ``fit``; medoids from ``fit_rows`` of them)."""

    def __init__(self, lambdas, max_medoids, feature_weights=None, fit_rows=4000,
                 prior_strength=20.0, random_state=42):
        self.lambdas, self.max_medoids, self.feature_weights = lambdas, max_medoids, feature_weights
        self.fit_rows, self.prior_strength, self.random_state = fit_rows, prior_strength, random_state

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64)
        prior = float(y.mean())
        self.levels_ = []
        for level, lambda_value in enumerate(self.lambdas):
            rng = np.random.default_rng(self.random_state + level)
            rows = np.arange(len(y))
            if len(rows) > self.fit_rows:
                rows = np.sort(rng.choice(rows, self.fit_rows, replace=False))
            model = FLMedianKMedoids(
                lambda_value=lambda_value, max_medoids=self.max_medoids, metric="overlap_l2",
                feature_weights=self.feature_weights, random_state=self.random_state + level,
            ).fit(X[rows], sample_weight=np.full(len(rows), 1.0 / max(len(rows), 1)))
            assigned = model.predict(X)
            sums = np.bincount(assigned, weights=y, minlength=model.n_medoids_)
            counts = np.bincount(assigned, minlength=model.n_medoids_)
            rates = (sums + self.prior_strength * prior) / (counts + self.prior_strength)
            self.levels_.append((model, rates.astype(np.float32)))
        self.counts_ = [int(model.n_medoids_) for model, _ in self.levels_]
        return self

    def transform(self, X):
        blocks = []
        for model, rates in self.levels_:
            D = model.transform(X)
            nearest = _sorted_nearest(D, 3)
            blocks.extend((nearest[:, :1], nearest.mean(axis=1, keepdims=True),
                           rates[np.argmin(D, axis=1)][:, None]))
        return np.hstack(blocks).astype(np.float32)


class IsolationForestFeature:
    """E7/G2: anomaly score -score_samples of an IsolationForest fitted on y=0 rows only
    (at most ``max_fit_rows`` of them) of the rows passed to ``fit``."""

    def __init__(self, n_estimators=100, max_fit_rows=30000, random_state=42, n_jobs=4):
        self.n_estimators, self.max_fit_rows = n_estimators, max_fit_rows
        self.random_state, self.n_jobs = random_state, n_jobs

    def fit(self, X, y):
        normal = np.flatnonzero(np.asarray(y) == 0)
        if len(normal) > self.max_fit_rows:
            rng = np.random.default_rng(self.random_state)
            normal = np.sort(rng.choice(normal, self.max_fit_rows, replace=False))
        fit_rows = np.asarray(X[normal], dtype=np.float32)
        if not np.isfinite(fit_rows).all():
            raise ValueError("IsolationForest input must be finite (use the imputed E3 block)")
        self.model_ = IsolationForest(n_estimators=self.n_estimators, max_samples="auto",
                                      random_state=self.random_state, n_jobs=self.n_jobs)
        self.model_.fit(fit_rows)
        return self

    def transform(self, X):
        return (-self.model_.score_samples(np.asarray(X, dtype=np.float32))).reshape(-1, 1)


class LDAFeature:
    """G1: shrinkage LDA (solver='lsqr', shrinkage='auto') decision score (> 0 leans y=1).
    Shrinkage keeps the collinear implicit-interest columns from dominating the axis."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        if not np.isfinite(X).all():
            raise ValueError("LDA input must be finite (use the imputed E3 block)")
        self.model_ = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X, y)
        return self

    def transform(self, X):
        return self.model_.decision_function(np.asarray(X, dtype=np.float64)).reshape(-1, 1)


# --------------------------------------------------------------------------------------------
# Per-fold matrices (computed once per fold and column set, shared by all stages)
# --------------------------------------------------------------------------------------------
def column_sets(columns) -> dict[str, list[str]]:
    """app (E0): no relational aggregates, no implicit interest; relational (E1): everything
    except relational temporal slices; full (E2+): all columns."""
    columns = list(columns)
    app = [c for c in columns if not c.startswith(RELATIONAL_PREFIXES)
           and not c.startswith("implicit_interest")]
    relational = [c for c in columns if not (c.startswith(RELATIONAL_PREFIXES)
                                             and any(term in c for term in TEMPORAL_TERMS))]
    return {"app": app, "relational": relational, "full": columns}


def _finite_or_nan(X):
    X = np.asarray(X, dtype=np.float32)
    return np.where(np.isinf(X), np.float32(np.nan), X)


class FoldCache:
    """Matrices for one outer fold. Encoder / preprocessor / derived blocks are fitted on the
    outer-train rows of this fold only, computed lazily once and reused by every stage."""

    def __init__(self, fold_number, X_all, X_test, y, train_idx, valid_idx, settings,
                 seed=42, sets=None):
        self.fold_number, self.X_all, self.X_test, self.y = fold_number, X_all, X_test, y
        self.train_idx, self.valid_idx, self.settings = train_idx, valid_idx, settings
        self.seed = int(seed)
        self.sets = sets or column_sets(X_all.columns)
        self._encoded, self._blocks, self._prepared = {}, {}, None
        self.timings = {"encode_seconds": {}, "preprocess_seconds": None, "block_seconds": {}}

    @property
    def y_train(self):
        return self.y[self.train_idx]

    def encoded(self, column_set):
        """FoldCategoricalEncoder fitted on outer-train rows (OOF target encodings for them)."""
        if column_set not in self._encoded:
            start = time.perf_counter()
            columns = self.sets[column_set]
            frame = self.X_all[columns]
            encoder = FoldCategoricalEncoder(n_splits=5, random_state=self.seed).fit(
                frame.iloc[self.train_idx], self.y_train)
            test = None
            if self.X_test is not None:
                test = encoder.transform(self.X_test.reindex(columns=columns))
            self._encoded[column_set] = {
                "train": encoder.transform_training(frame.iloc[self.train_idx]),
                "valid": encoder.transform(frame.iloc[self.valid_idx]),
                "test": test, "names": list(encoder.feature_names_out_),
            }
            self.timings["encode_seconds"][column_set] = time.perf_counter() - start
        return self._encoded[column_set]

    def prepared(self):
        """E3 matrices: LeakFreePreprocessor fitted on outer-train encoded rows, plus the
        missingness indicators that are not constant on outer-train."""
        if self._prepared is None:
            enc = self.encoded("full")
            start = time.perf_counter()
            pre = LeakFreePreprocessor(
                scaling=self.settings["scaling"], feature_selection="importance_weighted",
                top_k=self.settings["top_k"], winsor_limits=self.settings["winsor_limits"],
                feature_names=enc["names"],
            ).fit(enc["train"], self.y_train)
            out = {}
            for part in ("train", "valid", "test"):
                if enc[part] is None:
                    out[part] = None
                    continue
                scaled, mask = pre.transform_with_mask(enc[part])
                out[part] = (scaled.astype(np.float32), mask.astype(np.float32))
            train_mask = out["train"][1]
            keep = train_mask.min(axis=0) != train_mask.max(axis=0)
            prepared = {"weights": np.asarray(pre.weights_, dtype=np.float32),
                        "n_mask_columns": int(keep.sum())}
            for part, value in out.items():
                if value is None:
                    prepared[part] = None
                    continue
                scaled, mask = value
                if not np.isfinite(scaled).all():
                    raise ValueError("LeakFreePreprocessor output must be finite after imputation")
                prepared[part] = {
                    "dense": scaled,
                    "gbdt": np.hstack((scaled, mask[:, keep])).astype(np.float32),
                    "missing_aware": np.where(mask > 0, scaled, np.float32(np.nan)),
                }
            self._prepared = prepared
            self.timings["preprocess_seconds"] = time.perf_counter() - start
        return self._prepared

    def _generator_factory(self, name):
        s, weights = self.settings, self.prepared()["weights"]
        rs = self.seed + self.fold_number
        factories = {
            "proto_fixed": ("missing_aware", lambda: FixedKPrototypeFeatures(
                s["fixed_k"], s["top_m"], weights, s["prototype_fit_rows"], rs)),
            "proto_fl": ("missing_aware", lambda: FLMedianClassFeatures(
                s["fl_lambda"], s["fl_max_medoids"], s["top_m"], weights, s["fl_fit_rows"], rs)),
            "proto_hier": ("missing_aware", lambda: HierarchicalFLFeatures(
                s["hier_lambdas"], s["hier_max_medoids"], weights, s["fl_fit_rows"],
                s["rate_prior_strength"], rs)),
            "iforest": ("dense", lambda: IsolationForestFeature(
                s["iforest_estimators"], s["iforest_max_fit_rows"], rs, s["n_jobs"])),
            "lda": ("dense", LDAFeature),
        }
        return factories[name]

    def block(self, name):
        """Cross-fitted derived block (train rows inner-OOF; valid/test from full outer-train fit)."""
        if name not in self._blocks:
            prepared = self.prepared()
            view, factory = self._generator_factory(name)
            start = time.perf_counter()
            result = crossfit_feature(
                factory, prepared["train"][view], self.y_train, prepared["valid"][view],
                None if prepared["test"] is None else prepared["test"][view],
                n_inner=self.settings["n_inner"], seed=self.seed + self.fold_number)
            self._blocks[name] = {"train": result.train, "valid": result.valid,
                                  "test": result.test,
                                  "counts": getattr(result.full_generator, "counts_", None)}
            self.timings["block_seconds"][name] = time.perf_counter() - start
        return self._blocks[name]

    def stage_matrices(self, stage):
        """(train, valid, test, info) for a model-fitting stage of STAGE_SPEC."""
        spec = STAGE_SPEC[stage]
        if not spec["preprocessed"]:
            enc = self.encoded(spec["columns"])
            parts = [_finite_or_nan(enc[p]) if enc[p] is not None else None
                     for p in ("train", "valid", "test")]
            info = {"feature_seconds": self.timings["encode_seconds"][spec["columns"]]}
            return (*parts, info)
        prepared = self.prepared()
        blocks = [self.block(name) for name in spec["blocks"]]
        parts = []
        for part in ("train", "valid", "test"):
            if prepared[part] is None:
                parts.append(None)
                continue
            parts.append(np.hstack([prepared[part]["gbdt"]] + [b[part] for b in blocks])
                         .astype(np.float32))
        info = {"feature_seconds": self.timings["encode_seconds"]["full"]
                + self.timings["preprocess_seconds"]
                + sum(self.timings["block_seconds"][name] for name in spec["blocks"]),
                "n_mask_columns": prepared["n_mask_columns"]}
        c0 = c1 = 0
        hier = []
        for name in spec["blocks"]:
            counts = self._blocks[name]["counts"]
            if isinstance(counts, dict):
                c0, c1 = c0 + counts[0], c1 + counts[1]
            elif isinstance(counts, list):
                hier = counts
        info.update({"n_prototypes_c0": c0, "n_prototypes_c1": c1, "n_prototypes_hier": hier})
        return (*parts, info)


# --------------------------------------------------------------------------------------------
# Models and the run loop
# --------------------------------------------------------------------------------------------
def _base_models(stage, seed, settings):
    n_est, n_jobs = settings["n_estimators"], settings["n_jobs"]
    lgbm = lightgbm(seed)
    lgbm.set_params(n_estimators=n_est, n_jobs=n_jobs)
    if not STAGE_SPEC[stage].get("ensemble"):
        return [("lgbm", lgbm)]
    xgb = xgboost(seed)
    xgb.set_params(n_estimators=n_est, n_jobs=n_jobs)
    cat = catboost(seed)
    cat.set_params(iterations=n_est, thread_count=n_jobs)
    return [("lgbm", lgbm), ("xgb", xgb), ("cat", cat)]


def _fit_predict(models, Xt, yt, Xv, Xtest):
    """Fit each model on (Xt, yt); time fit, validation predict and test predict separately."""
    out = {"valid": {}, "test": {}, "fit": 0.0, "infer_valid": 0.0, "infer_test": 0.0}
    for name, model in models:
        start = time.perf_counter()
        model.fit(Xt, yt)
        out["fit"] += time.perf_counter() - start
        start = time.perf_counter()
        out["valid"][name] = model.predict_proba(Xv)[:, 1].astype(np.float64)
        out["infer_valid"] += time.perf_counter() - start
        if Xtest is not None:
            start = time.perf_counter()
            out["test"][name] = model.predict_proba(Xtest)[:, 1].astype(np.float64)
            out["infer_test"] += time.perf_counter() - start
    return out


def _rss_mb():
    return float(psutil.Process().memory_info().rss / 2 ** 20)


def _process_peak_mb():
    """Process peak working set (Windows peak_wset) or current RSS where unavailable."""
    info = psutil.Process().memory_info()
    return float(max(getattr(info, "peak_wset", 0) or 0, info.rss) / 2 ** 20)


class StageRecord:
    """OOF / test predictions and per-fold diagnostics of one stage."""

    def __init__(self, n_rows):
        self.oof = np.full(n_rows, np.nan)
        self.base_oof = {}
        self.test_sum = None
        self.base_test_sum = {}
        self.n_test_folds = 0
        self.folds = []

    def add(self, valid_idx, prediction, fold_info):
        names = list(prediction["valid"])
        self.oof[valid_idx] = np.mean([prediction["valid"][n] for n in names], axis=0)
        for name in names:
            self.base_oof.setdefault(name, np.full(len(self.oof), np.nan))[valid_idx] = \
                prediction["valid"][name]
        if prediction["test"]:
            test = np.mean([prediction["test"][n] for n in names], axis=0)
            self.test_sum = test if self.test_sum is None else self.test_sum + test
            for name in names:
                previous = self.base_test_sum.get(name)
                self.base_test_sum[name] = prediction["test"][name] + (0 if previous is None else previous)
            self.n_test_folds += 1
        self.folds.append(fold_info)

    @property
    def test_prob(self):
        return None if self.test_sum is None else self.test_sum / self.n_test_folds


def _expand_stages(requested):
    """Requested stages plus their prerequisites (E9 needs E8; every G stage needs E3, its
    delta/DeLong reference), in STAGE_ORDER."""
    requested = [s.strip().upper() for s in requested if s.strip()]
    unknown = sorted(set(requested) - set(STAGE_ORDER))
    if unknown:
        raise ValueError(f"Unknown ablation stages: {unknown}")
    needed = set(requested)
    if "E9" in needed:
        needed.add("E8")
    if needed & set(GEOMETRY):
        needed.add("E3")
    return [s for s in STAGE_ORDER if s in needed], [s for s in STAGE_ORDER if s in requested]


def _fold_ids(n_rows, splits):
    fold_ids = np.zeros(n_rows, dtype=np.int64)
    for number, (_, valid) in enumerate(splits, start=1):
        fold_ids[valid] = number
    return fold_ids


def _summary_row(stage, record, y, evaluated, fold_metrics):
    overall = calculate_metrics(y[evaluated], record.oof[evaluated])
    folds = record.folds

    def mean(key):
        values = [f[key] for f in folds if f.get(key) is not None]
        return float(np.mean(values)) if values else None

    hier = [f.get("n_prototypes_hier") or [] for f in folds]
    hier_mean = (np.mean(hier, axis=0).round(2).tolist() if hier and all(len(h) for h in hier)
                 and len({len(h) for h in hier}) == 1 else [])
    auroc_std = (float(np.std([m["AUROC"] for m in fold_metrics], ddof=1))
                 if len(fold_metrics) > 1 else None)
    return overall, {
        "stage": stage, "description": DESCRIPTION[stage],
        **{key: overall[key] for key in ("AUROC", "Gini", "PR-AUC", "Brier", "KS", "ECE")},
        "AUROC_fold_std": auroc_std, "n_folds": len(folds),
        "n_features": mean("n_features"), "n_mask_columns": mean("n_mask_columns"),
        "n_prototypes_c0": mean("n_prototypes_c0"), "n_prototypes_c1": mean("n_prototypes_c1"),
        "n_prototypes_hier": json.dumps(hier_mean),
        "fit_seconds": mean("fit_seconds"), "feature_seconds": mean("feature_seconds"),
        "inference_valid_seconds": mean("inference_valid_seconds"),
        "inference_test_seconds": mean("inference_test_seconds"),
        "inference_valid_ms_per_1k": mean("inference_valid_ms_per_1k"),
        "rss_mb_max": max((f["rss_mb"] for f in folds), default=None),
    }


def run(sample_frac=1.0, config_path="config.yaml", smoke=False, train_frame=None,
        test_frame=None, run_ctx=None, stages=None, max_folds=None):
    config = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    seed = int(config.get("random_state", 42))
    settings = resolve_settings(config, smoke)
    requested = stages or (config.get("ablation") or {}).get("stages", STAGE_ORDER)
    if isinstance(requested, str):
        requested = requested.split(",")
    compute, reported = _expand_stages(requested)
    max_folds = 5 if max_folds is None else int(max_folds)
    if not 1 <= max_folds <= 5:
        raise ValueError(f"--max-folds must be in 1..5, got {max_folds}")
    partial = max_folds < 5
    ctx = run_ctx or RunContext(
        "ablation_e0_e9", sample_frac=sample_frac, smoke=smoke or partial,
        args={"sample_frac": sample_frac, "config": config_path, "smoke": smoke,
              "stages": compute, "max_folds": max_folds, "settings": settings},
        seed=seed, folds_sha256=ensure_folds_sha256())
    print(f"Run directory: {ctx.run_dir} (official={ctx.official})", flush=True)
    if partial:
        print(f"WARNING: --max-folds {max_folds} < 5 -> debug run, NON-OFFICIAL "
              "(metrics cover only the evaluated folds; written under results/smoke/)", flush=True)
    print(f"Stages: {compute}; settings: {settings}", flush=True)

    load_start = time.perf_counter()
    if train_frame is None:
        train_frame = add_external_features(load_application(sample_frac=sample_frac))
    if test_frame is None:
        test_frame = add_external_features(load_application_test())
    load_seconds = time.perf_counter() - load_start
    y = train_frame["TARGET"].to_numpy(dtype=np.int32)
    splits = get_folds(train_frame, y)[:max_folds]
    X_all = train_frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore")
    X_test = test_frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore")
    sets = column_sets(X_all.columns)
    fold_ids = _fold_ids(len(y), splits)
    evaluated = fold_ids > 0

    model_stages = [s for s in compute if s in STAGE_SPEC]
    records = {stage: StageRecord(len(y)) for stage in model_stages}
    fold_timings = []
    for fold_number, (train, valid) in enumerate(splits, start=1):
        fold_start = time.perf_counter()
        cache = FoldCache(fold_number, X_all, X_test, y, train, valid, settings, seed, sets)
        for stage in model_stages:
            stage_start = time.perf_counter()
            Xt, Xv, Xtest, info = cache.stage_matrices(stage)
            models = _base_models(stage, seed + fold_number, settings)
            prediction = _fit_predict(models, Xt, y[train], Xv, Xtest)
            fold_info = {
                "fold": fold_number, "n_features": int(Xt.shape[1]),
                "fit_seconds": prediction["fit"],
                "inference_valid_seconds": prediction["infer_valid"],
                "inference_test_seconds": prediction["infer_test"],
                "inference_valid_ms_per_1k": 1000 * prediction["infer_valid"] / len(valid) * 1000,
                "rss_mb": _rss_mb(), **info,
            }
            records[stage].add(valid, prediction, fold_info)
            auroc = calculate_metrics(y[valid], records[stage].oof[valid])["AUROC"]
            print(f"[fold {fold_number}] {stage}: AUROC {auroc:.4f}, n_features "
                  f"{Xt.shape[1]}, fit {prediction['fit']:.1f}s, stage total "
                  f"{time.perf_counter() - stage_start:.1f}s", flush=True)
            del Xt, Xv, Xtest
        fold_timings.append({"fold": fold_number, **cache.timings,
                             "fold_seconds": time.perf_counter() - fold_start})
        del cache
        gc.collect()

    stacker_seconds = None
    if "E9" in compute:
        if len(splits) < 2:
            print("E9 skipped: the cross-fitted stacker needs at least two evaluated folds.")
            compute.remove("E9")
        else:
            e8 = records["E8"]
            names = list(e8.base_oof)
            base_oof = np.column_stack([e8.base_oof[n][evaluated] for n in names])
            base_test = None
            if e8.n_test_folds:
                base_test = np.column_stack([e8.base_test_sum[n] / e8.n_test_folds for n in names])
            stack_oof, stack_test, stacker_seconds = crossfit_stacker(
                base_oof, y[evaluated], fold_ids[evaluated], base_test, seed=seed,
                max_iter=settings["stacker_max_iter"])
            e9 = StageRecord(len(y))
            e9.oof[evaluated] = stack_oof
            e9.test_sum, e9.n_test_folds = stack_test, 1 if stack_test is not None else 0
            for number, (_, valid) in enumerate(splits, start=1):
                e9.folds.append({"fold": number, "n_features": len(names),
                                 "fit_seconds": stacker_seconds["fit"] / len(splits),
                                 "inference_valid_seconds": stacker_seconds["predict_valid"] / len(splits),
                                 "inference_test_seconds": stacker_seconds["predict_test"],
                                 "inference_valid_ms_per_1k": 1000 * stacker_seconds["predict_valid"]
                                 / max(int(evaluated.sum()), 1) * 1000,
                                 "rss_mb": _rss_mb(), "feature_seconds": 0.0})
            records["E9"] = e9

    rows, oof_frames = [], {}
    output_dir = ctx.run_dir / "submissions"
    for stage in [s for s in reported if s in records or s == "G0"]:
        source = "E3" if stage == "G0" else stage
        record = records[source]
        fold_metrics = [calculate_metrics(y[valid], record.oof[valid]) for _, valid in splits]
        overall, row = _summary_row(stage, record, y, evaluated, fold_metrics)
        partner = COMPARE_TO.get(stage)
        if partner in records and stage != "G0":
            test = delong_test(y[evaluated], record.oof[evaluated], records[partner].oof[evaluated])
            row.update({"compare_to": partner, "delta_AUROC": test["delta"],
                        "delta_ci_low": test["ci_low"], "delta_ci_high": test["ci_high"],
                        "delong_p": test["p"]})
        rows.append(row)
        if stage == "G0":
            continue
        oof_frames[stage] = pd.DataFrame({
            "SK_ID_CURR": train_frame["SK_ID_CURR"].to_numpy()[evaluated],
            "fold": fold_ids[evaluated], "oof": record.oof[evaluated]})
        oof_frames[stage].to_csv(ctx.oof_path(f"ablation_{stage}"), index=False)
        if stage == "E8":
            pd.DataFrame({"SK_ID_CURR": train_frame["SK_ID_CURR"].to_numpy()[evaluated],
                          "fold": fold_ids[evaluated],
                          **{f"oof_{n}": v[evaluated] for n, v in record.base_oof.items()}}
                         ).to_csv(ctx.oof_path("ablation_E8_base_models"), index=False)
        model_name = {"E8": "lgbm+xgb+cat", "E9": "stack_lr_isotonic"}.get(stage, "lightgbm")
        n_prototypes = int(round((row["n_prototypes_c0"] or 0) + (row["n_prototypes_c1"] or 0)
                                 + sum(json.loads(row["n_prototypes_hier"]))))
        common = {"exp_id": f"ablation_{stage.lower()}", "model": model_name,
                  "feature_set": stage, "external_sources": EXTERNAL_SOURCES,
                  "ablation_tag": stage}
        master = [ctx.master_row(**common, fold=fold_info["fold"], n_rows=len(valid_idx),
                                 n_features=fold_info["n_features"], n_prototypes=n_prototypes,
                                 train_time_s=fold_info["fit_seconds"],
                                 **metrics_to_master(metrics))
                  for fold_info, metrics, (_, valid_idx)
                  in zip(record.folds, fold_metrics, splits)]
        master.append(ctx.master_row(
            **common, fold="all", n_rows=int(evaluated.sum()), n_features=row["n_features"],
            n_prototypes=n_prototypes,
            train_time_s=float(sum(f["fit_seconds"] for f in record.folds)),
            **metrics_to_master(overall)))
        ctx.log(master)
        if stage == "E9" and record.test_prob is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"SK_ID_CURR": test_frame["SK_ID_CURR"].to_numpy(),
                          "TARGET": record.test_prob.astype(np.float32)}).to_csv(
                output_dir / "sub_fl_medoid_hybrid_e9.csv", index=False)
            ctx.publish("submissions/sub_fl_medoid_hybrid_e9.csv")

    table = pd.DataFrame(rows)
    table.to_csv(ctx.path("ablation_e0_e9.csv"), index=False)
    table.to_json(ctx.path("ablation_e0_e9.json"), orient="records", indent=2)
    timings = {"load_seconds": load_seconds, "folds": fold_timings,
               "stacker_seconds": stacker_seconds, "process_peak_mb": _process_peak_mb(),
               "n_train_rows": int(len(y)), "n_test_rows": int(len(test_frame)),
               "max_folds": max_folds, "official": ctx.official, "settings": settings}
    ctx.path("ablation_timings.json").write_text(json.dumps(timings, indent=2, default=str),
                                                 encoding="utf-8")
    ctx.publish("ablation_e0_e9.csv")
    ctx.publish("ablation_e0_e9.json")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(table[[c for c in ("stage", "AUROC", "PR-AUC", "n_features", "n_prototypes_c0",
                                 "n_prototypes_c1", "n_prototypes_hier", "fit_seconds",
                                 "feature_seconds", "inference_valid_seconds",
                                 "inference_test_seconds", "delta_AUROC", "delong_p")
                     if c in table]].to_string(index=False))
    print(f"Outputs: {ctx.run_dir} (official={ctx.official}); process peak "
          f"{timings['process_peak_mb']:.0f} MB", flush=True)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stages", default=None,
                        help="comma list overriding config ablation.stages, e.g. E0,E3,G1")
    parser.add_argument("--max-folds", type=int, default=None,
                        help="debug only: evaluate the first N fixed folds (N < 5 = non-official)")
    args = parser.parse_args()
    stages = args.stages.split(",") if args.stages else None
    run(args.sample_frac, args.config, args.smoke, stages=stages, max_folds=args.max_folds)


if __name__ == "__main__":
    main()
