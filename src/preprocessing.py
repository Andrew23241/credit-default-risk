"""Leak-free missing-aware preprocessing transformer."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif


class LeakFreePreprocessor(BaseEstimator, TransformerMixin):
    """Fit clipping, scaling, selection, and imputation strictly on training folds."""

    def __init__(self, scaling: str = "robust", feature_selection: str = "importance_weighted",
                 top_k: int = 40, winsor_limits: tuple[float, float] = (0.01, 99.0)):
        self.scaling = scaling
        self.feature_selection = feature_selection
        self.top_k = top_k
        self.winsor_limits = winsor_limits

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        X = np.where(np.isinf(X), np.nan, X)
        self.n_features_in_ = X.shape[1]
        self.all_missing_features_ = np.all(np.isnan(X), axis=0)
        percentile_input = X.copy()
        percentile_input[:, self.all_missing_features_] = 0.0
        low_q, high_q = self.winsor_limits
        self.lower_ = np.nanpercentile(percentile_input, low_q * 100 if low_q <= 1 else low_q, axis=0).astype(np.float32)
        self.upper_ = np.nanpercentile(percentile_input, high_q * 100 if high_q <= 1 else high_q, axis=0).astype(np.float32)
        self.lower_[~np.isfinite(self.lower_)] = np.float32(0)
        self.upper_[~np.isfinite(self.upper_)] = np.float32(0)
        clipped = np.clip(X, self.lower_, self.upper_).astype(np.float32)
        self.raw_imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(clipped)
        imputed = self.raw_imputer_.transform(clipped).astype(np.float32)

        if self.scaling == "robust":
            self.scaler_ = RobustScaler().fit(imputed)
        elif self.scaling == "quantile":
            self.scaler_ = QuantileTransformer(
                n_quantiles=min(1000, max(10, clipped.shape[0] // 5)),
                output_distribution="normal", random_state=42,
            ).fit(imputed)
        else:
            self.scaler_ = None

        finite = np.all(np.isfinite(imputed), axis=1)
        if y is not None and finite.sum() >= 20 and len(np.unique(y[finite])) >= 2:
            try:
                mi_indices = np.flatnonzero(finite)
                if len(mi_indices) > 50000:
                    mi_indices = np.random.default_rng(42).choice(mi_indices, 50000, replace=False)
                mi = mutual_info_classif(
                    imputed[mi_indices],
                    np.asarray(y)[mi_indices], random_state=42,
                )
                mi = np.maximum(mi.astype(np.float32), np.float32(1e-6))
                gain = np.ones(self.n_features_in_, dtype=np.float32)
                try:
                    from lightgbm import LGBMClassifier

                    ranker = LGBMClassifier(
                        n_estimators=40, learning_rate=0.08, num_leaves=15,
                        class_weight="balanced", importance_type="gain",
                        random_state=42, verbosity=-1, n_jobs=4,
                    )
                    ranker.fit(imputed[mi_indices], np.asarray(y)[mi_indices])
                    gain = np.asarray(ranker.feature_importances_, dtype=np.float32)
                except ImportError:
                    pass
                mi /= max(float(mi.mean()), 1e-12)
                gain /= max(float(gain.mean()), 1e-12)
                self.feature_scores_ = np.maximum(0.5 * mi + 0.5 * gain, np.float32(1e-6))
            except Exception:
                self.feature_scores_ = np.ones(self.n_features_in_, dtype=np.float32)
        else:
            self.feature_scores_ = np.ones(self.n_features_in_, dtype=np.float32)

        if self.feature_selection in ("top_k", "importance_weighted"):
            if self.feature_selection == "top_k":
                k = min(int(self.top_k), self.n_features_in_)
                self.selected_features_ = np.argsort(self.feature_scores_)[-k:]
                self.weights_ = self.feature_scores_[self.selected_features_].astype(np.float32)
            else:
                self.selected_features_ = np.arange(self.n_features_in_, dtype=int)
                total = self.feature_scores_.sum()
                self.weights_ = (self.feature_scores_ / max(total / self.n_features_in_, 1e-12)).astype(np.float32)
        elif self.feature_selection == "all_equal":
            self.selected_features_ = np.arange(self.n_features_in_, dtype=int)
            self.weights_ = np.ones(self.n_features_in_, dtype=np.float32)
        else:
            self.selected_features_ = np.arange(self.n_features_in_, dtype=int)
            self.weights_ = np.ones(self.n_features_in_, dtype=np.float32)

        return self

    def _scale(self, X):
        X = self.raw_imputer_.transform(X).astype(np.float32)
        if self.scaler_ is None:
            return X
        return np.asarray(self.scaler_.transform(X), dtype=np.float32)

    def transform(self, X, return_mask=False):
        X = np.asarray(X, dtype=np.float32)
        X = np.where(np.isinf(X), np.nan, X)
        observed = (~np.isnan(X)).astype(np.float32)
        X = np.clip(X, self.lower_, self.upper_).astype(np.float32)
        scaled = self._scale(X)
        if len(self.selected_features_) != X.shape[1]:
            scaled = scaled[:, self.selected_features_]
            observed = observed[:, self.selected_features_]
        if return_mask:
            return scaled, observed
        return scaled

    def transform_with_mask(self, X):
        return self.transform(X, return_mask=True)
