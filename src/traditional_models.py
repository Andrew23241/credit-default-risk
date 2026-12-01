"""Traditional and hybrid model factories."""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None


def logistic(random_state=42):
    return LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=random_state,
    )


def lightgbm(random_state=42):
    if LGBMClassifier is None:
        return logistic(random_state)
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
    if XGBClassifier is None:
        return logistic(random_state)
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
    if CatBoostClassifier is None:
        return logistic(random_state)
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
