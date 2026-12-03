"""Relational behavioral feature separation and fold-local prototype clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .prototype_model import FLMedianKMedoids


BEHAVIOR_PREFIXES = (
    "bureau_", "previous_", "pos_", "installment_", "card_",
)
BEHAVIOR_KEYWORDS = (
    "dpd", "late", "underpayment", "payment_ratio", "utilization",
    "debt", "overdue", "refused", "approved",
)


def static_and_behavioral_columns(frame):
    if isinstance(frame, pd.DataFrame):
        columns = frame.columns.tolist()
    else:
        raise TypeError("frame must be a pandas DataFrame")
    behavioral = [
        c for c in columns
        if c.startswith(BEHAVIOR_PREFIXES) or any(k in c.lower() for k in BEHAVIOR_KEYWORDS)
    ]
    behavioral = [c for c in behavioral if c not in {"TARGET", "SK_ID_CURR"}]
    static = [c for c in columns if c not in behavioral and c not in {"TARGET", "SK_ID_CURR"}]
    return static, behavioral


class BehavioralClusterer:
    """Fit FL-Median in a behavioral-only subspace inside one training fold."""

    def __init__(self, lambda_value=0.25, max_medoids=20, random_state=42,
                 smoke=False):
        self.lambda_value = lambda_value
        self.max_medoids = max_medoids
        self.random_state = random_state
        self.smoke = smoke

    def fit(self, frame, y=None):
        if isinstance(frame, pd.DataFrame):
            _, behavioral = static_and_behavioral_columns(frame)
            if not behavioral:
                self.feature_names_ = []
                self.X_behavioral_ = np.empty((len(frame), 0), dtype=np.float32)
            else:
                self.feature_names_ = behavioral
                self.X_behavioral_ = frame[behavioral].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
        else:
            raise TypeError("BehavioralClusterer.fit requires a DataFrame")
        if not self.feature_names_:
            self.model_ = None
            self.cluster_distances_ = np.empty((len(frame), 0), dtype=np.float32)
            self.abnormality_ = np.zeros(len(frame), dtype=np.float32)
            return self
        limit = min(len(frame), 3000 if self.smoke else 30000)
        if len(frame) > limit:
            rng = np.random.default_rng(self.random_state)
            keep = rng.choice(len(frame), size=limit, replace=False)
            fit_X = self.X_behavioral_[keep]
        else:
            fit_X = self.X_behavioral_
        self.model_ = FLMedianKMedoids(
            lambda_value=self.lambda_value,
            max_medoids=self.max_medoids,
            feature_weights=None,
            random_state=self.random_state,
        ).fit(fit_X)
        self.cluster_distances_ = self.model_.transform(self.X_behavioral_)
        if self.cluster_distances_.shape[1]:
            self.abnormality_ = np.nanmin(self.cluster_distances_, axis=1).astype(np.float32)
        else:
            self.abnormality_ = np.zeros(len(frame), dtype=np.float32)
        return self

    def transform(self, frame):
        if isinstance(frame, pd.DataFrame):
            X = frame.reindex(columns=self.feature_names_).replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
        else:
            X = np.asarray(frame, dtype=np.float32)
        if self.model_ is None:
            return np.empty((len(X), 0), dtype=np.float32), np.zeros(len(X), dtype=np.float32)
        distances = self.model_.transform(X)
        abnormality = np.nanmin(distances, axis=1).astype(np.float32)
        return distances, abnormality


def fit_behavioral_clusterer(frame, y=None, random_state=42, **kwargs):
    return BehavioralClusterer(random_state=random_state, **kwargs).fit(frame, y)
