"""Pairwise distances for mixed numeric/categorical data with missing values."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _values_and_types(values, feature_types=None):
    if isinstance(values, pd.DataFrame):
        inferred = ["numeric" if pd.api.types.is_numeric_dtype(dtype) else "nominal"
                    for dtype in values.dtypes]
        array = values.to_numpy(dtype=object)
    else:
        array = np.asarray(values)
        inferred = ["numeric"] * array.shape[1]
    types = inferred if feature_types is None else list(feature_types)
    if len(types) != array.shape[1] or any(kind not in {"numeric", "nominal"} for kind in types):
        raise ValueError("feature_types must specify numeric or nominal for every feature")
    return array, types


def _pairwise_mixed(X, C, feature_types=None, ranges=None, feature_weights=None,
                    min_overlap_ratio=0.0, missing_penalty=0.0, epsilon=1e-8):
    x, types = _values_and_types(X, feature_types)
    c, c_types = _values_and_types(C, types)
    if x.shape[1] != c.shape[1] or types != c_types:
        raise ValueError("X and C must have the same feature schema")
    if not 0 <= min_overlap_ratio <= 1:
        raise ValueError("min_overlap_ratio must be in [0, 1]")
    weights = np.ones(x.shape[1], dtype=np.float64) if feature_weights is None else np.asarray(feature_weights, dtype=np.float64)
    if weights.shape != (x.shape[1],) or np.any(weights < 0):
        raise ValueError("feature_weights must be non-negative with one value per feature")
    numerator = np.zeros((len(x), len(c)), dtype=np.float64)
    denominator = np.zeros_like(numerator)
    overlap_count = np.zeros_like(numerator)
    if ranges is None:
        ranges = []
        for index, kind in enumerate(types):
            if kind == "numeric":
                combined = np.r_[pd.to_numeric(pd.Series(x[:, index]), errors="coerce").to_numpy(),
                                 pd.to_numeric(pd.Series(c[:, index]), errors="coerce").to_numpy()]
                finite = combined[np.isfinite(combined)]
                ranges.append(float(np.ptp(finite)) if finite.size else 1.0)
            else:
                ranges.append(1.0)
    if len(ranges) != x.shape[1]:
        raise ValueError("ranges must have one value per feature")
    for index, kind in enumerate(types):
        if kind == "numeric":
            xv = pd.to_numeric(pd.Series(x[:, index]), errors="coerce").to_numpy(dtype=np.float64)
            cv = pd.to_numeric(pd.Series(c[:, index]), errors="coerce").to_numpy(dtype=np.float64)
            observed_x = np.isfinite(xv)
            observed_c = np.isfinite(cv)
            scale = max(float(ranges[index]), epsilon)
            delta = np.minimum(np.abs(xv[:, None] - cv[None, :]) / scale, 1.0)
        else:
            observed_x = pd.notna(x[:, index])
            observed_c = pd.notna(c[:, index])
            delta = (x[:, None, index] != c[None, :, index]).astype(np.float64)
        joint = observed_x[:, None] & observed_c[None, :]
        numerator += joint * weights[index] * np.nan_to_num(delta, nan=0.0)
        denominator += joint * weights[index]
        overlap_count += joint
    overlap = overlap_count / max(x.shape[1], 1)
    distance = numerator / np.maximum(denominator, epsilon)
    distance += missing_penalty * (1.0 - overlap)
    if min_overlap_ratio:
        distance += missing_penalty * np.maximum(
            min_overlap_ratio - overlap, 0.0
        ) / min_overlap_ratio
    return distance


def gower_distance(X, C, feature_types=None, ranges=None, feature_weights=None,
                   min_overlap_ratio=0.0, missing_penalty=0.0):
    """Return Gower-style pairwise distances, averaged over jointly observed features."""
    return _pairwise_mixed(
        X, C, feature_types, ranges, feature_weights,
        min_overlap_ratio=min_overlap_ratio, missing_penalty=missing_penalty,
    ).astype(np.float32)


def weighted_overlap_distance(X, C, feature_types=None, ranges=None,
                              feature_weights=None, gamma=1.0,
                              min_overlap_ratio=0.1, epsilon=1e-8):
    """Return weighted overlap distance plus a symmetric missingness penalty."""
    return _pairwise_mixed(
        X, C, feature_types, ranges, feature_weights,
        min_overlap_ratio=min_overlap_ratio, missing_penalty=gamma,
        epsilon=epsilon,
    ).astype(np.float32)