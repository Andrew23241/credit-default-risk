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

        from .prototype_model import make_calibrated_stacker

        # Drop constant meta-feature columns (e.g. empty prototype slots) before stacking.
        self.meta_keep_ = np.flatnonzero(np.nanstd(oof, axis=0) > 1e-8)
        self.stack_ = make_calibrated_stacker(max_iter=1500, random_state=self.random_state + 101)
        self.stack_.fit(oof[:, self.meta_keep_], y)
        self.isotonic_ = None  # calibration now lives inside stack_ (CalibratedClassifierCV)
        self.final_models_ = None
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        fold_predictions = []
        for models in tqdm(
            self.fold_models_, desc="Hybrid inference folds", unit="fold", leave=False,
        ):
            meta = self._probabilities(models, X)
            fold_predictions.append(
                self.stack_.predict_proba(meta[:, self.meta_keep_])[:, 1].astype(np.float32)
            )
        positive = np.clip(np.mean(fold_predictions, axis=0), 0, 1)
        return np.column_stack((1 - positive, positive)).astype(np.float32)

    def transform_meta_features(self, X):
        """Average the same cross-fit meta-feature layout used to train the stack."""
        X = np.asarray(X, dtype=np.float32)
        fold_features = [self._probabilities(models, X) for models in self.fold_models_]
        return np.mean(fold_features, axis=0, dtype=np.float32)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int32)


class TunedLightGBMClassifier(ClassifierMixin, BaseEstimator):
    """U1 tuned LightGBM (Checkpoint C, validated in scripts/pilots/u1_tuned_lgbm.py, cfgB).

    Fit protocol, using only the rows passed to :meth:`fit` (the OUTER-TRAIN rows):

    1. carve a stratified ``inner_holdout`` (10%) share with seed ``random_state + fold``;
    2. fit up to ``max_estimators`` trees on the remaining 90% with early stopping
       (``patience`` rounds) on the inner holdout, tracking AUC ONLY (``metric='auc'``
       plus ``first_metric_only=True``, so binary_logloss never drives the stop);
    3. refit on 100% of the rows with ``round(best_iteration / (1 - inner_holdout))`` trees.

    The outer validation fold is never seen. ``fit_info_`` records best_iteration,
    the refit tree count and the inner-holdout AUROC for the run log.
    """

    def __init__(self, learning_rate=0.02, num_leaves=16, colsample_bytree=0.2,
                 subsample=0.8, subsample_freq=1, min_child_samples=70, reg_lambda=5.0,
                 reg_alpha=0.0, max_depth=-1, max_estimators=5000, patience=200,
                 inner_holdout=0.10, fold=0, random_state=42, n_jobs=-1):
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.colsample_bytree = colsample_bytree
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.max_depth = max_depth
        self.max_estimators = max_estimators
        self.patience = patience
        self.inner_holdout = inner_holdout
        self.fold = fold
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _booster(self, n_estimators):
        # No class_weight (U1 protocol); metric='auc' is the only tracked eval metric.
        return LGBMClassifier(
            n_estimators=int(n_estimators), learning_rate=self.learning_rate,
            num_leaves=self.num_leaves, colsample_bytree=self.colsample_bytree,
            subsample=self.subsample, subsample_freq=self.subsample_freq,
            min_child_samples=self.min_child_samples, reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha, max_depth=self.max_depth,
            random_state=self.random_state, n_jobs=self.n_jobs, verbosity=-1, metric="auc",
        )

    def fit(self, X, y):
        import lightgbm as lgb
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        inner_fit, inner_hold = train_test_split(
            np.arange(len(y)), test_size=self.inner_holdout, stratify=y,
            random_state=int(self.random_state) + int(self.fold),
        )
        es_model = self._booster(self.max_estimators).fit(
            X[inner_fit], y[inner_fit], eval_set=[(X[inner_hold], y[inner_hold])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(int(self.patience), first_metric_only=True,
                                          verbose=False)],
        )
        tracked = sorted(es_model.evals_result_["valid_0"].keys())
        best = int(es_model.best_iteration_ or len(es_model.evals_result_["valid_0"]["auc"]))
        self.inner_auc_curve_ = np.asarray(es_model.evals_result_["valid_0"]["auc"])
        self.best_iteration_ = best
        self.refit_n_estimators_ = max(1, int(round(best / (1.0 - self.inner_holdout))))
        inner_auc = float(roc_auc_score(
            y[inner_hold], es_model.predict_proba(X[inner_hold], num_iteration=best)[:, 1]))
        self.model_ = self._booster(self.refit_n_estimators_).fit(X, y)
        self.classes_ = self.model_.classes_
        self.fit_info_ = {
            "best_iteration": best,
            "refit_n_estimators": self.refit_n_estimators_,
            "inner_auc": inner_auc,
            "inner_auc_curve_argmax": int(np.argmax(self.inner_auc_curve_)) + 1,
            "es_metrics_tracked": ",".join(tracked),
            "inner_split_seed": int(self.random_state) + int(self.fold),
            "inner_fit_rows": int(len(inner_fit)), "inner_holdout_rows": int(len(inner_hold)),
        }
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int32)


def tuned_lightgbm(random_state=42, fold=0, n_jobs=-1):
    """Factory for the U1 tuned LightGBM (cfgB)."""
    return TunedLightGBMClassifier(random_state=random_state, fold=fold, n_jobs=n_jobs)
