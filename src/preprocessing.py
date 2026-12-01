"""Leak-free missing-aware preprocessing transformer."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif


class LeakFreePreprocessor(BaseEstimator, TransformerMixin):
    """Fit clipping, scaling, selection weights, and imputation on training folds."""

    def __init__(self, scaling: str = "robust", feature_selection: str = "importance_weighted",
                 top_k: int = 40):
        self.scaling = scaling
        self.feature_selection = feature_selection
        self.top_k = top_k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        X = np.where(np.isinf(X), np.nan, X)
        self.n_features_in_ = X.shape[1]
        self.lower_ = np.nanpercentile(X, 1.0, axis=0)
        self.upper_ = np.nanpercentile(X, 99.0, axis=0)
        clipped = np.clip(X, self.lower_, self.upper_)

        if self.scaling == "robust":
            self.scaler_ = RobustScaler()
            self.scaler_.fit(clipped)
        elif self.scaling == "quantile":
            self.scaler_ = QuantileTransformer(
                n_quantiles=min(1000, max(10, clipped.shape[0] // 5)),
                output_distribution="normal",
                random_state=42,
            )
            self.scaler_.fit(np.nan_to_num(clipped, nan=0.0))
        else:
            self.scaler_ = None

        if y is not None:
            y = np.asarray(y)
            finite = np.all(np.isfinite(clipped), axis=1)
            if finite.sum() >= 20 and len(np.unique(y[finite])) >= 2:
                try:
                    mi_limit = min(50000, finite.sum())
                    mi_indices = np.flatnonzero(finite)
                    if mi_limit < len(mi_indices):
                        rng = np.random.default_rng(42)
                        mi_indices = rng.choice(mi_indices, size=mi_limit, replace=False)
                    mi = mutual_info_classif(
                        np.nan_to_num(clipped[mi_indices], nan=0.0),
                        y[mi_indices],
                        random_state=42,
                    )
                    self.weights_ = np.maximum(mi, 1e-6)
                except Exception:
                    self.weights_ = np.ones(self.n_features_in_)
            else:
                self.weights_ = np.ones(self.n_features_in_)
        else:
            self.weights_ = np.ones(self.n_features_in_)

        if self.feature_selection == "top_k":
            indices = np.argsort(self.weights_)[-min(self.top_k, self.n_features_in_):]
            self.weights_ = np.zeros(self.n_features_in_)
            self.weights_[indices] = 1.0
        elif self.feature_selection == "all_equal":
            self.weights_ = np.ones(self.n_features_in_)
        else:
            total = self.weights_.sum()
            self.weights_ = self.weights_ / max(total / self.n_features_in_, 1e-12)

        self.imputer_ = SimpleImputer(strategy="median")
        scaled = self._scale(clipped)
        self.imputer_.fit(np.nan_to_num(scaled, nan=0.0))
        return self

    def _scale(self, X):
        if self.scaler_ is None:
            return X
        return self.scaler_.transform(np.nan_to_num(X, nan=0.0))

    def transform(self, X, return_mask=False):
        X = np.asarray(X, dtype=float)
        X = np.where(np.isinf(X), np.nan, X)
        X = np.clip(X, self.lower_, self.upper_)
        mask = (~np.isnan(X)).astype(float)
        scaled = self._scale(X)
        scaled = np.where(np.isnan(scaled), 0.0, scaled)
        if return_mask:
            return scaled, mask
        return scaled

    def transform_with_mask(self, X):
        """Return scaled imputed working values and the observed-feature mask."""
        X = np.asarray(X, dtype=float)
        X = np.clip(X, self.lower_, self.upper_)
        return self.transform(X), (~np.isnan(X)).astype(float)
