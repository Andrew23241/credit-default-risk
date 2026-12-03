"""Traditional and hybrid model factories."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from tqdm.auto import tqdm

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


def logistic(random_state=42):
    return LogisticRegression(
        max_iter=1500,
        class_weight="balanced",
        random_state=random_state,
    )


def lightgbm(random_state=42):
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=random_state,
        verbosity=-1,
        n_jobs=-1,
    )


def xgboost(random_state=42):
    return XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=random_state,
        n_jobs=-1,
    )


def catboost(random_state=42):
    return CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=random_state,
        verbose=False,
        allow_writing_files=False,
    )


class HybridPrototypeGBDTClassifier(ClassifierMixin, BaseEstimator):
    """Cross-fitted prototype/GBDT stack with an outer-fold-local isotonic map."""

    def __init__(self, K=8, random_state=42, n_splits=2,
                 feature_weights=None, fast_mode=False):
        self.K = K
        self.random_state = random_state
        self.n_splits = n_splits
        self.feature_weights = feature_weights
        self.fast_mode = fast_mode

    def _new_base_models(self, seed=42):
        from .prototype_model import DualManifoldPrototypeClassifier

        models = [
            DualManifoldPrototypeClassifier(K=self.K, feature_weights=self.feature_weights,
                                            random_state=seed),
            lightgbm(seed),
            xgboost(seed),
            catboost(seed),
        ]
        if self.fast_mode:
            for model in models[1:]:
                parameters = model.get_params(deep=False)
                if "n_estimators" in parameters:
                    model.set_params(n_estimators=24, n_jobs=2)
                elif "iterations" in parameters:
                    model.set_params(iterations=24, thread_count=2)
        return models

    @staticmethod
    def _probabilities(models, X):
        prototype_features = models[0].transform_meta_features(X)
        gbdt_probabilities = np.column_stack(
            [model.predict_proba(X)[:, 1] for model in models[1:]]
        ).astype(np.float32)
        return np.column_stack((prototype_features, gbdt_probabilities)).astype(np.float32)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        n_splits = min(int(self.n_splits), int(np.bincount(y, minlength=2).min()))
        if n_splits < 2:
            raise ValueError("Hybrid cross-fitting requires at least two rows per class")
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        oof = None
        self.fold_models_ = []
        for fold, (train, valid) in enumerate(tqdm(
            splitter.split(X, y), total=n_splits,
            desc="Hybrid stack cross-fit", unit="fold", leave=False,
        )):
            models = self._new_base_models(seed=self.random_state + fold)
            models[0].fit(X[train], y[train])
            from .prototype_model import prototype_stratified_subset

            keep = prototype_stratified_subset(
                X[train], y[train], retain=0.5, K=self.K,
                random_state=self.random_state + fold,
            )
            for model in tqdm(models[1:], desc="Hybrid base models", unit="model", leave=False):
                model.fit(X[train][keep], y[train][keep])
            fold_features = self._probabilities(models, X[valid])
            if oof is None:
                oof = np.zeros((len(y), fold_features.shape[1]), dtype=np.float32)
            oof[valid] = fold_features
            self.fold_models_.append(models)

        stack_cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                   random_state=self.random_state + 101)
        stack_oof = cross_val_predict(
            LogisticRegression(class_weight="balanced", max_iter=1500),
            oof, y, cv=stack_cv, method="predict_proba",
        )[:, 1]
        self.stack_ = LogisticRegression(class_weight="balanced", max_iter=1500)
        self.stack_.fit(oof, y)
        self.isotonic_ = IsotonicRegression(out_of_bounds="clip").fit(stack_oof, y)
        self.final_models_ = None
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        fold_predictions = []
        for models in tqdm(
            self.fold_models_, desc="Hybrid inference folds", unit="fold", leave=False,
        ):
            meta = self._probabilities(models, X)
            raw = self.stack_.predict_proba(meta)[:, 1]
            fold_predictions.append(self.isotonic_.predict(raw).astype(np.float32))
        positive = np.clip(np.mean(fold_predictions, axis=0), 0, 1)
        return np.column_stack((1 - positive, positive)).astype(np.float32)

    def transform_meta_features(self, X):
        """Average the same cross-fit meta-feature layout used to train the stack."""
        X = np.asarray(X, dtype=np.float32)
        fold_features = [self._probabilities(models, X) for models in self.fold_models_]
        return np.mean(fold_features, axis=0, dtype=np.float32)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int32)
