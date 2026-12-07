"""Leak-free missing-aware preprocessing transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from tqdm.auto import tqdm


class FoldAdvancedFeatureEngineer:
    """Build OOF EXT_SOURCE imputations and nearest-neighbor target features."""

    def __init__(self, n_splits=3, neighbor_count=500, random_state=42,
                 regressor_estimators=32):
        self.n_splits = n_splits
        self.neighbor_count = neighbor_count
        self.random_state = random_state
        self.regressor_estimators = regressor_estimators

    @staticmethod
    def _neighbor_columns(frame):
        return [column for column in (
            "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "CREDIT_ANNUITY_RATIO",
        ) if column in frame]

    def _neighbor_matrix(self, frame):
        values = frame[self.neighbor_columns_].apply(pd.to_numeric, errors="coerce")
        return values.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)

    def _fit_neighbor_index(self, frame, y):
        values = self._neighbor_matrix(frame)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        imputed = imputer.fit_transform(values).astype(np.float32)
        scaler = RobustScaler().fit(imputed)
        scaled = scaler.transform(imputed).astype(np.float32)
        neighbors = NearestNeighbors(
            n_neighbors=min(self.neighbor_count, len(y)),
            algorithm="auto", n_jobs=2,
        ).fit(scaled)
        return imputer, scaler, neighbors, scaled

    def _query_neighbor_mean(self, query_frame, imputer, scaler, neighbors, y):
        query = imputer.transform(self._neighbor_matrix(query_frame)).astype(np.float32)
        query = scaler.transform(query).astype(np.float32)
        result = np.empty(len(query), dtype=np.float32)
        n_neighbors = neighbors.n_neighbors
        for start in tqdm(
            range(0, len(query), 4096),
            total=(len(query) + 4095) // 4096,
            desc="Neighbor target batches", unit="batch", leave=False,
            disable=len(query) <= 4096,
        ):
            stop = min(start + 4096, len(query))
            indices = neighbors.kneighbors(query[start:stop], return_distance=False)
            result[start:stop] = y[indices].mean(axis=1, dtype=np.float32)
        return result

    @staticmethod
    def _regression_predictors(frame, target):
        columns = frame.select_dtypes(include=[np.number]).columns.tolist()
        excluded = {
            target, "SK_ID_CURR", "TARGET", "ext_source_mean", "ext_source_std",
            "ext_source_min", "ext_source_max", "ext_source_nan_count",
        }
        columns = [column for column in columns if column not in excluded
                   and not column.startswith("ext_source_")]
        return columns

    def _fit_ext_regressor(self, frame, target, random_state):
        from lightgbm import LGBMRegressor

        predictors = self._regression_predictors(frame, target)
        values = frame[predictors].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
        target_values = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=np.float32)
        observed = np.isfinite(target_values)
        fallback = float(np.nanmedian(target_values)) if observed.any() else 0.0
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        features = imputer.fit_transform(values).astype(np.float32)
        if observed.sum() < 30:
            return predictors, imputer, None, fallback
        model = LGBMRegressor(
            n_estimators=self.regressor_estimators, learning_rate=0.05,
            num_leaves=15, max_depth=-1, verbosity=-1, n_jobs=2,
            random_state=random_state,
        ).fit(features[observed], target_values[observed])
        return predictors, imputer, model, fallback

    @staticmethod
    def _predict_ext(frame, target, fitted):
        predictors, imputer, model, fallback = fitted
        values = frame[predictors].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
        features = imputer.transform(values).astype(np.float32)
        if model is None:
            return np.full(len(frame), fallback, dtype=np.float32)
        return model.predict(features).astype(np.float32)

    def fit_transform(self, frame, y):
        y = np.asarray(y, dtype=np.int32)
        self.training_y_ = y.copy()
        self.neighbor_columns_ = self._neighbor_columns(frame)
        self.ext_targets_ = [column for column in (
            "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        ) if column in frame]
        counts = np.bincount(y, minlength=2)
        n_splits = min(self.n_splits, int(counts.min()))
        if n_splits < 2:
            self.training_neighbor_ = np.full(len(y), y.mean(), dtype=np.float32)
            split_indices = []
        else:
            split_indices = list(StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=self.random_state
            ).split(np.zeros(len(y)), y))
            self.training_neighbor_ = np.empty(len(y), dtype=np.float32)
            for train, held_out in tqdm(
                split_indices, desc="OOF neighbor target folds", unit="fold", leave=False,
            ):
                imputer, scaler, neighbors, _ = self._fit_neighbor_index(
                    frame.iloc[train], y[train]
                )
                self.training_neighbor_[held_out] = self._query_neighbor_mean(
                    frame.iloc[held_out], imputer, scaler, neighbors, y[train]
                )

        self.ext_models_ = {}
        self.training_ext_features_ = np.empty(
            (len(frame), 2 * len(self.ext_targets_)), dtype=np.float32
        )
        if split_indices and self.ext_targets_:
            for target_index, target in enumerate(tqdm(
                self.ext_targets_, desc="OOF EXT_SOURCE imputers", unit="feature", leave=False,
            )):
                target_values = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=np.float32)
                predictions = np.empty(len(frame), dtype=np.float32)
                for fold_number, (train, held_out) in enumerate(split_indices):
                    fitted = self._fit_ext_regressor(
                        frame.iloc[train], target, self.random_state + fold_number
                    )
                    predictions[held_out] = self._predict_ext(
                        frame.iloc[held_out], target, fitted
                    )
                imputed = np.where(np.isfinite(target_values), target_values, predictions)
                residual = np.where(np.isfinite(target_values), target_values - predictions, np.nan)
                self.training_ext_features_[:, 2 * target_index] = imputed
                self.training_ext_features_[:, 2 * target_index + 1] = residual
                self.ext_models_[target] = self._fit_ext_regressor(
                    frame, target, self.random_state + 100
                )
        else:
            for target_index, target in enumerate(self.ext_targets_):
                values = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=np.float32)
                fallback = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
                self.training_ext_features_[:, 2 * target_index] = np.where(
                    np.isfinite(values), values, fallback
                )
                self.training_ext_features_[:, 2 * target_index + 1] = np.nan
                self.ext_models_[target] = self._fit_ext_regressor(
                    frame, target, self.random_state + 100
                )

        self.neighbor_fit_ = self._fit_neighbor_index(frame, y) if self.neighbor_columns_ else None
        self.feature_names_out_ = ["neighbors_target_mean_500"] if self.neighbor_columns_ else []
        self.feature_names_out_ += [
            name for target in self.ext_targets_
            for name in (f"{target}_oof_imputed", f"{target}_oof_residual")
        ]
        return np.column_stack((
            self.training_neighbor_[:, None] if self.neighbor_columns_ else np.empty((len(y), 0)),
            self.training_ext_features_,
        )).astype(np.float32, copy=False)

    def transform(self, frame):
        if self.neighbor_fit_ is not None:
            imputer, scaler, neighbors, _ = self.neighbor_fit_
            neighbor = self._query_neighbor_mean(
                frame, imputer, scaler, neighbors,
                getattr(self, "training_y_", np.asarray([], dtype=np.float32)),
            )
        else:
            neighbor = np.empty((len(frame), 0), dtype=np.float32)
        ext_features = np.empty((len(frame), 2 * len(self.ext_targets_)), dtype=np.float32)
        for target_index, target in enumerate(self.ext_targets_):
            prediction = self._predict_ext(frame, target, self.ext_models_[target])
            actual = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=np.float32)
            ext_features[:, 2 * target_index] = np.where(np.isfinite(actual), actual, prediction)
            ext_features[:, 2 * target_index + 1] = np.where(
                np.isfinite(actual), actual - prediction, np.nan
            )
        return np.column_stack((neighbor, ext_features)).astype(np.float32, copy=False)


class FoldCategoricalEncoder:
    """Encode selected categoricals without exposing training rows to their labels."""

    def __init__(self, categorical_features=None, cohort_columns=None,
                 n_splits: int = 5, smoothing: float = 20.0,
                 random_state: int = 42, dedupe_missing_flags: bool = False):
        # dedupe_missing_flags (opt-in, default OFF so every reported result is unchanged):
        # data_loader.load_application already adds is_missing_<col> for a fixed list of raw
        # columns; _engineer_numeric then appends a second, identically named and (for
        # finite inputs) identical is_missing_<col>. When True, the second copy is skipped
        # for every column whose existing flag equals isna() on the fit rows.
        self.dedupe_missing_flags = dedupe_missing_flags
        self.categorical_features = categorical_features or (
            "ORGANIZATION_TYPE", "OCCUPATION_TYPE",
            "previous_most_recent_product_combination",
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

    @staticmethod
    def _group_key(frame):
        columns = ["OCCUPATION_TYPE", "ORGANIZATION_TYPE", "CODE_GENDER", "NAME_EDUCATION_TYPE"]
        if not all(column in frame for column in columns):
            return None
        return frame[columns].fillna("__MISSING__").astype(str).agg("|".join, axis=1)

    @staticmethod
    def _group_values(frame):
        columns = [
            column for column in (
                "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
                "AMT_CREDIT", "annuity_to_income",
            ) if column in frame
        ]
        return columns

    def _group_feature_matrix(self, frame, group_key, mappings, global_means):
        if group_key is None or not self.group_value_columns_:
            return np.empty((len(frame), 0), dtype=np.float32), []
        key = self._group_key(frame)
        blocks = []
        names = []
        for column in self.group_value_columns_:
            values = pd.to_numeric(frame[column], errors="coerce")
            group_mean = key.map(mappings[column]).fillna(global_means[column]).to_numpy(
                dtype=np.float32
            )
            blocks.extend((group_mean[:, None], (values.to_numpy(dtype=np.float32) - group_mean)[:, None]))
            names.extend((f"{column}__group_mean", f"{column}__group_diff"))
        return np.column_stack(blocks).astype(np.float32, copy=False), names

    def _encode(self, frame, target_maps=None, prior=None, frequencies=None):
        numeric = self._engineer_numeric(frame)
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

    def _engineer_numeric(self, frame):
        numeric = frame.select_dtypes(include=[np.number]).replace(
            [np.inf, -np.inf], np.nan
        ).copy()
        if not hasattr(self, "numeric_feature_names_"):
            self.numeric_feature_names_ = numeric.columns.tolist()
            ext_columns = [column for column in numeric if column.startswith("EXT_SOURCE_")
                           and column.rsplit("_", 1)[-1].isdigit()]
            self.ext_standardization_ = {}
            for column in ext_columns:
                values = numeric[column].to_numpy(dtype=np.float64)
                mean = float(np.nanmean(values)) if np.isfinite(values).any() else 0.0
                std = float(np.nanstd(values)) if np.isfinite(values).any() else 1.0
                self.ext_standardization_[column] = (mean, std if std > 1e-8 else 1.0)
            # Decided once on the fit rows so the schema is identical for every later call.
            # getattr: encoders pickled before this option existed load as OFF.
            self.deduped_missing_flags_ = []
            if getattr(self, "dedupe_missing_flags", False):
                existing = set(self.numeric_feature_names_)
                for column in self.numeric_feature_names_:
                    flag = f"is_missing_{column}"
                    if flag in existing and np.array_equal(
                        numeric[column].isna().to_numpy(),
                        numeric[flag].to_numpy(dtype=np.float64) == 1.0,
                    ):
                        self.deduped_missing_flags_.append(column)
        numeric = numeric.reindex(columns=self.numeric_feature_names_)
        skip_flags = set(getattr(self, "deduped_missing_flags_", ()))
        blocks = [numeric]
        for column in self.numeric_feature_names_:
            values = numeric[column]
            if column.startswith("AMT_"):
                finite = values.dropna()
                if finite.empty or finite.min() >= 0:
                    blocks.append(np.log1p(values.clip(lower=0)).rename(f"{column}__log1p"))
            if column.startswith("DAYS_"):
                blocks.extend((
                    (values / 365.25).rename(f"{column}__years"),
                    (values / 30.4375).rename(f"{column}__months"),
                ))
            if column in getattr(self, "ext_standardization_", {}):
                mean, std = self.ext_standardization_[column]
                blocks.append(((values - mean) / std).rename(f"{column}__standardized"))
            if column not in skip_flags:
                blocks.append(values.isna().astype(np.float32).rename(f"is_missing_{column}"))
        ordinal_maps = {
            "NAME_EDUCATION_TYPE": {
                "Lower secondary": 0, "Secondary / secondary special": 1,
                "Incomplete higher": 2, "Higher education": 3,
                "Academic degree": 4,
            },
            "NAME_YIELD_GROUP": {
                "low_action": 0, "low_normal": 1, "middle": 2, "high": 3,
            },
        }
        for column, mapping in ordinal_maps.items():
            if column in frame:
                values = frame[column]
                blocks.extend((
                    values.map(mapping).astype(np.float32).rename(f"{column}__ordinal"),
                    values.isna().astype(np.float32).rename(f"is_missing_{column}"),
                ))
        engineered = pd.concat(blocks, axis=1)
        if not hasattr(self, "engineered_numeric_names_"):
            self.engineered_numeric_names_ = engineered.columns.tolist()
        return engineered.reindex(columns=self.engineered_numeric_names_)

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
        self.advanced_feature_engineer_ = FoldAdvancedFeatureEngineer(
            n_splits=3, neighbor_count=500, random_state=self.random_state
        )
        self.training_advanced_features_ = self.advanced_feature_engineer_.fit_transform(
            frame, y.astype(np.int32)
        )
        categories = self._category_series(frame)
        self.prior_ = float(y.mean())
        self.category_maps_ = {}
        self.frequency_maps_ = {}
        for column, values in categories.items():
            self.frequency_maps_[column] = values.value_counts(normalize=True).to_dict()
            self.category_maps_[column] = self._target_map(values, y, self.prior_)

        group_key = self._group_key(frame)
        self.group_value_columns_ = self._group_values(frame) if group_key is not None else []
        self.group_maps_ = {}
        self.group_global_means_ = {}
        for column in self.group_value_columns_:
            values = pd.to_numeric(frame[column], errors="coerce")
            self.group_global_means_[column] = float(values.mean())
            self.group_maps_[column] = pd.DataFrame({
                "group": group_key, "value": values,
            }).groupby("group", sort=False)["value"].mean().to_dict()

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
            if self.group_value_columns_:
                group_features = np.empty(
                    (len(frame), 2 * len(self.group_value_columns_)), dtype=np.float32
                )
                for train, held_out in splitter.split(np.zeros(len(y)), y):
                    train_frame = frame.iloc[train]
                    held_frame = frame.iloc[held_out]
                    train_key = self._group_key(train_frame)
                    held_key = self._group_key(held_frame)
                    blocks = []
                    for column in self.group_value_columns_:
                        values = pd.to_numeric(train_frame[column], errors="coerce")
                        global_mean = float(values.mean())
                        mapping = pd.DataFrame({
                            "group": train_key, "value": values,
                        }).groupby("group", sort=False)["value"].mean().to_dict()
                        means = held_key.map(mapping).fillna(global_mean).to_numpy(
                            dtype=np.float32
                        )
                        actual = pd.to_numeric(held_frame[column], errors="coerce").to_numpy(
                            dtype=np.float32
                        )
                        blocks.extend((means, actual - means))
                    group_features[held_out] = np.column_stack(blocks)
                self.training_group_features_ = group_features
            else:
                self.training_group_features_ = np.empty((len(frame), 0), dtype=np.float32)
        else:
            encoded_targets = {
                column: np.full(len(frame), self.prior_, dtype=np.float32)
                for column in categories
            }
            self.training_group_features_ = np.empty((len(frame), 0), dtype=np.float32)

        numeric = self._engineer_numeric(frame)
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
        group_features, group_names = self._group_feature_matrix(
            frame, group_key, self.group_maps_, self.group_global_means_
        )
        self.training_group_features_ = (
            self.training_group_features_ if self.training_group_features_.shape[1]
            else group_features
        )
        blocks.append(self.training_group_features_)
        self.feature_names_out_.extend(group_names)
        blocks.append(self.training_advanced_features_)
        self.feature_names_out_.extend(self.advanced_feature_engineer_.feature_names_out_)
        self.training_features_ = np.column_stack(blocks).astype(
            np.float32, copy=False
        )
        self.training_target_encodings_ = encoded_targets
        training_features = self.training_features_
        del self.training_features_
        return training_features

    def transform_training(self, frame):
        """Rebuild the OOF-encoded outer-training matrix without storing it on fit."""
        numeric = self._engineer_numeric(frame)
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
        if self.training_group_features_.shape[1]:
            if len(self.training_group_features_) != len(frame):
                raise ValueError("Training rows do not match OOF group-statistic features")
            blocks.append(self.training_group_features_)
            names.extend(
                name for column in self.group_value_columns_
                for name in (f"{column}__group_mean", f"{column}__group_diff")
            )
        if len(self.training_advanced_features_) != len(frame):
            raise ValueError("Training rows do not match fitted advanced feature rows")
        blocks.append(self.training_advanced_features_)
        names.extend(self.advanced_feature_engineer_.feature_names_out_)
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
        group_key = self._group_key(frame)
        group_features, group_names = self._group_feature_matrix(
            frame, group_key, self.group_maps_, self.group_global_means_
        )
        if group_features.shape[1]:
            encoded = np.column_stack((encoded, group_features)).astype(np.float32)
            names.extend(group_names)
        advanced_features = self.advanced_feature_engineer_.transform(frame)
        encoded = np.column_stack((encoded, advanced_features)).astype(np.float32)
        names.extend(self.advanced_feature_engineer_.feature_names_out_)
        if names != self.feature_names_out_:
            raise ValueError("Categorical encoder feature schema changed between fit and transform")
        return encoded


class ObservedRobustScaler:
    """Median/IQR scaling computed on observed (non-NaN) values only.

    Zero-IQR columns fall back to the observed standard deviation, then to 1. ``transform``
    keeps NaN (the caller imputes after scaling). Audit P0-01.
    """

    def fit(self, X):
        import warnings

        X = np.asarray(X, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            center = np.nanmedian(X, axis=0)
            q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
            spread = np.nanstd(X, axis=0)
        iqr = q3 - q1
        scale = np.where(np.isfinite(iqr) & (iqr > 1e-12), iqr,
                         np.where(np.isfinite(spread) & (spread > 1e-12), spread, 1.0))
        self.center_ = np.where(np.isfinite(center), center, 0.0).astype(np.float32)
        self.scale_ = scale.astype(np.float32)
        return self

    def transform(self, X):
        return ((np.asarray(X, dtype=np.float32) - self.center_) / self.scale_).astype(np.float32)


class LeakFreePreprocessor(BaseEstimator, TransformerMixin):
    """Fit clipping, scaling, selection, and imputation strictly on training folds."""

    def __init__(self, scaling: str = "robust", feature_selection: str = "importance_weighted",
                 top_k: int = 40, winsor_limits: tuple[float, float] = (0.01, 0.99),
                 feature_names=None, scaled_clip: float = 10.0, weight_cap: float = 5.0):
        self.scaling = scaling
        self.feature_selection = feature_selection
        self.top_k = top_k
        self.winsor_limits = winsor_limits
        self.feature_names = feature_names
        self.scaled_clip = scaled_clip
        self.weight_cap = weight_cap

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        X = np.where(np.isinf(X), np.nan, X)
        self.n_features_in_ = X.shape[1]
        names = list(self.feature_names) if self.feature_names is not None else []
        self.preserve_scale_features_ = np.asarray([
            index for index, name in enumerate(names)
            if name.startswith("EXT_SOURCE_")
            and name.rsplit("_", 1)[-1].isdigit()
        ], dtype=int)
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
            # Robust statistics on OBSERVED values only (audit P0-01). Fitting RobustScaler on
            # the median-imputed matrix gave sparse columns IQR = 0 -> scale 1, so raw amounts
            # (~1e6) leaked into prototype distances. Fallback: observed std, then 1.
            self.scaler_ = ObservedRobustScaler().fit(clipped)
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
                self.weights_ = self._normalise_weights(self.feature_scores_[self.selected_features_])
            else:
                self.selected_features_ = np.arange(self.n_features_in_, dtype=int)
                self.weights_ = self._normalise_weights(self.feature_scores_)
        elif self.feature_selection == "all_equal":
            self.selected_features_ = np.arange(self.n_features_in_, dtype=int)
            self.weights_ = np.ones(self.n_features_in_, dtype=np.float32)
        else:
            self.selected_features_ = np.arange(self.n_features_in_, dtype=int)
            self.weights_ = np.ones(self.n_features_in_, dtype=np.float32)

        return self

    def _normalise_weights(self, scores):
        """Mean-1 importance weights, capped at ``weight_cap`` (then renormalised)."""
        weights = np.asarray(scores, dtype=np.float64)
        weights = weights / max(float(weights.mean()), 1e-12)
        if self.weight_cap is not None and np.isfinite(self.weight_cap):
            for _ in range(10):
                capped = np.minimum(weights, float(self.weight_cap))
                capped = capped / max(float(capped.mean()), 1e-12)
                if np.allclose(capped, weights):
                    break
                weights = capped
            weights = np.minimum(weights, float(self.weight_cap))
        return weights.astype(np.float32)

    def _scale(self, X):
        if isinstance(self.scaler_, ObservedRobustScaler):
            raw = np.asarray(X, dtype=np.float32)
            scaled = self.scaler_.transform(raw)
            if self.scaled_clip is not None:
                scaled = np.clip(scaled, -self.scaled_clip, self.scaled_clip)
            scaled = np.where(np.isnan(scaled), np.float32(0), scaled).astype(np.float32)
            preserve = self.preserve_scale_features_
            if len(preserve):
                kept = raw[:, preserve]
                scaled[:, preserve] = np.where(np.isnan(kept), self.scaler_.center_[preserve], kept)
            return scaled
        X = self.raw_imputer_.transform(X).astype(np.float32)
        if self.scaler_ is None:
            return X
        scaled = np.asarray(self.scaler_.transform(X), dtype=np.float32)
        scaled[:, self.preserve_scale_features_] = X[:, self.preserve_scale_features_]
        return scaled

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
