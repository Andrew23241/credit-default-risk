"""Leak-free missing-aware preprocessing transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold


class FoldCategoricalEncoder:
    """Encode selected categoricals without exposing training rows to their labels."""

    def __init__(self, categorical_features=None, cohort_columns=None,
                 n_splits: int = 5, smoothing: float = 20.0,
                 random_state: int = 42):
        self.categorical_features = categorical_features or (
            "ORGANIZATION_TYPE", "OCCUPATION_TYPE",
        )
        self.cohort_columns = cohort_columns or (
            "CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE",
        )
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state

    @staticmethod
    def _values(frame, columns):
        return (frame.loc[:, columns].fillna("__MISSING__").astype(str)
                .agg("|".join, axis=1))

    def _category_series(self, frame):
        categories = {}
        for column in self.categorical_features:
            if column in frame:
                categories[column] = frame[column].fillna("__MISSING__").astype(str)
        if all(column in frame for column in self.cohort_columns):
            name = "_gender_education_income_cohort"
            categories[name] = self._values(frame, list(self.cohort_columns))
        return categories

    def _encode(self, frame, target_maps=None, prior=None, frequencies=None):
        numeric = frame.select_dtypes(include=[np.number]).replace(
            [np.inf, -np.inf], np.nan
        )
        blocks = [numeric.to_numpy(dtype=np.float32, copy=True)]
        names = list(numeric.columns)
        categories = self._category_series(frame)
        for column, values in categories.items():
            key = values.to_numpy(dtype=object)
            target_map = (target_maps or {}).get(column, {})
            frequency_map = (frequencies or {}).get(column, {})
            target_values = np.fromiter(
                (target_map.get(value, prior) for value in key),
                dtype=np.float32, count=len(key),
            )
            frequency_values = np.fromiter(
                (frequency_map.get(value, 0.0) for value in key),
                dtype=np.float32, count=len(key),
            )
            blocks.extend((target_values[:, None], frequency_values[:, None]))
            names.extend((f"{column}__target_mean", f"{column}__frequency"))
        result = np.column_stack(blocks).astype(np.float32, copy=False)
        return result, names

    def _target_map(self, values, y, prior):
        stats = pd.DataFrame({"category": values.to_numpy(), "target": y}).groupby(
            "category", sort=False
        )["target"].agg(["sum", "count"])
        smoothed = (stats["sum"] + self.smoothing * prior) / (
            stats["count"] + self.smoothing
        )
        return smoothed.to_dict()

    def fit_transform(self, frame, y):
        y = np.asarray(y, dtype=np.float32)
        categories = self._category_series(frame)
        self.prior_ = float(y.mean())
        self.category_maps_ = {}
        self.frequency_maps_ = {}
        for column, values in categories.items():
            self.frequency_maps_[column] = values.value_counts(normalize=True).to_dict()
            self.category_maps_[column] = self._target_map(values, y, self.prior_)

        encoded_targets = {}
        counts = np.bincount(y.astype(np.int32), minlength=2)
        n_splits = min(int(self.n_splits), int(counts.min()))
        if n_splits >= 2:
            splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=self.random_state
            )
            for column, values in categories.items():
                output = np.full(len(frame), self.prior_, dtype=np.float32)
                for train, held_out in splitter.split(np.zeros(len(y)), y):
                    fold_prior = float(y[train].mean())
                    mapping = self._target_map(values.iloc[train], y[train], fold_prior)
                    output[held_out] = values.iloc[held_out].map(mapping).fillna(
                        fold_prior
                    ).to_numpy(dtype=np.float32)
                encoded_targets[column] = output
        else:
            encoded_targets = {
                column: np.full(len(frame), self.prior_, dtype=np.float32)
                for column in categories
            }

        numeric = frame.select_dtypes(include=[np.number]).replace(
            [np.inf, -np.inf], np.nan
        )
        blocks = [numeric.to_numpy(dtype=np.float32, copy=True)]
        self.feature_names_out_ = list(numeric.columns)
        for column, values in categories.items():
            blocks.extend((
                encoded_targets[column][:, None],
                values.map(self.frequency_maps_[column]).to_numpy(
                    dtype=np.float32
                )[:, None],
            ))
            self.feature_names_out_.extend((
                f"{column}__target_mean", f"{column}__frequency",
            ))
        self.training_features_ = np.column_stack(blocks).astype(
            np.float32, copy=False
        )
        self.training_target_encodings_ = encoded_targets
        training_features = self.training_features_
        del self.training_features_
        return training_features

    def transform_training(self, frame):
        """Rebuild the OOF-encoded outer-training matrix without storing it on fit."""
        numeric = frame.select_dtypes(include=[np.number]).replace(
            [np.inf, -np.inf], np.nan
        )
        blocks = [numeric.to_numpy(dtype=np.float32, copy=True)]
        names = list(numeric.columns)
        categories = self._category_series(frame)
        for column, values in categories.items():
            target_values = self.training_target_encodings_[column]
            if len(target_values) != len(frame):
                raise ValueError("Training rows do not match the fitted OOF encodings")
            frequency_values = values.map(self.frequency_maps_[column]).to_numpy(
                dtype=np.float32
            )
            blocks.extend((target_values[:, None], frequency_values[:, None]))
            names.extend((f"{column}__target_mean", f"{column}__frequency"))
        if names != self.feature_names_out_:
            raise ValueError("Categorical encoder feature schema changed between fit and transform")
        return np.column_stack(blocks).astype(np.float32, copy=False)

    def fit(self, frame, y):
        self.fit_transform(frame, y)
        return self

    def transform(self, frame):
        encoded, names = self._encode(
            frame, self.category_maps_, self.prior_, self.frequency_maps_
        )
        if names != self.feature_names_out_:
            raise ValueError("Categorical encoder feature schema changed between fit and transform")
        return encoded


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
