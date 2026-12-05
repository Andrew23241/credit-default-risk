"""Missing-aware balanced prototype and normal-manifold classifiers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import warnings
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
from .distances import weighted_overlap_distance


def make_calibrated_stacker(max_iter=1000, random_state=42):
    """Standardised logistic stacker with internally consistent isotonic calibration.

    StandardScaler is fitted on the training meta-features only (inside each calibration
    split). CalibratedClassifierCV(method="isotonic", cv=3) fits the stacker and its isotonic
    map on disjoint parts of the training rows and averages the same fitted population at
    predict time, so fit-time and predict-time score distributions match (audit A4/A5).
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    base = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=max_iter),
    )
    return CalibratedClassifierCV(
        base, method="isotonic",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state),
    )


def _stratified_row_cap(rows, y, max_rows, rng):
    """Return at most ``max_rows`` of ``rows`` with per-class quotas (>= 1 row per class)."""
    if max_rows is None or len(rows) <= int(max_rows):
        return rows
    keep = []
    for label in np.unique(y[rows]):
        members = rows[y[rows] == label]
        quota = max(1, int(round(int(max_rows) * len(members) / len(rows))))
        keep.append(rng.choice(members, size=min(quota, len(members)), replace=False))
    return np.sort(np.concatenate(keep))


def _fit_out_of_sample_calibrator(model, X, y):
    """Fit the logistic calibrator of a prototype model on out-of-sample scores (P0-03-18).

    ``model`` must expose ``_fit_prototype_stage(X, y)`` (prototype/medoid fitting only),
    ``_calibration_features(X)`` (the 2-D matrix the calibrator consumes) and the params
    ``calibration_cv``, ``calibration_max_rows`` and ``random_state``.

    Cross-fitted mode: an inner StratifiedKFold(calibration_cv, shuffle, random_state) splits
    the rows passed to ``fit`` (outer-train only). For each inner split a fresh clone fits its
    prototype stage on the inner-train rows (optionally capped at ``calibration_max_rows``
    with per-class quotas) and scores the inner-held-out rows; the calibrator is fitted on
    the concatenated held-out scores. Clones run with ``calibration_cv=0`` and only call
    ``_fit_prototype_stage``, so there is no recursion. The prototypes used at predict time
    are the ones the caller fitted on all training rows.

    Fallback: if ``calibration_cv < 2`` (disabled; ``mode='in_sample'``) or a class has fewer
    than ``calibration_cv`` rows (``mode='in_sample_fallback'``), the calibrator is fitted on
    the in-sample scores of the already-fitted model.

    Returns (fitted LogisticRegression, calibration mode string).
    """
    cv = int(model.calibration_cv or 0)
    counts = np.bincount(np.asarray(y, dtype=int), minlength=2)
    if cv < 2 or counts.min() < cv:
        features = model._calibration_features(X)
        mode = "in_sample" if cv < 2 else "in_sample_fallback"
        if mode == "in_sample_fallback":
            warnings.warn(
                f"{type(model).__name__}: a class has fewer than calibration_cv={cv} rows "
                f"(counts {counts.tolist()}); calibrator fitted on in-sample scores.",
                RuntimeWarning,
            )
    else:
        rng = np.random.default_rng(model.random_state)
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=model.random_state)
        features = None
        for inner_train, held_out in splitter.split(np.zeros((len(y), 1)), y):
            fit_rows = _stratified_row_cap(inner_train, y, model.calibration_max_rows, rng)
            inner = clone(model).set_params(calibration_cv=0)
            inner._fit_prototype_stage(X[fit_rows], y[fit_rows])
            block = np.asarray(inner._calibration_features(X[held_out]), dtype=np.float64)
            if features is None:
                features = np.empty((len(y), block.shape[1]), dtype=np.float64)
            features[held_out] = block
        mode = "cross_fitted"
    calibrator = LogisticRegression(class_weight="balanced", max_iter=300)
    calibrator.fit(features, y)
    return calibrator, mode


class BalancedPrototypeClassifier(ClassifierMixin, BaseEstimator):
    """Class-balanced center or normal-manifold prototype classifier.

    The logistic calibrator is fitted on inner cross-fitted scores (``calibration_cv`` folds
    of the training rows; see ``_fit_out_of_sample_calibrator``). ``calibration_cv=0``
    restores the in-sample calibrator; ``calibration_max_rows`` optionally caps the rows
    used by each inner prototype refit (held-out scoring always uses every row).
    """

    def __init__(self, submodel="balanced_cluster", K=15,
                 metric="overlap_l2", center_update="kmeans",
                 training_mode="supervised", prob_method="softmax_rbf",
                 outlier_score_mode="min", top_m=5, gamma=1.0,
                 feature_weights=None, random_state=42,
                 calibration_cv=3, calibration_max_rows=None):
        self.submodel = submodel
        self.K = K
        self.metric = metric
        self.center_update = center_update
        self.training_mode = training_mode
        self.prob_method = prob_method
        self.outlier_score_mode = outlier_score_mode
        self.top_m = top_m
        self.gamma = gamma
        self.feature_weights = feature_weights
        self.random_state = random_state
        self.calibration_cv = calibration_cv
        self.calibration_max_rows = calibration_max_rows

    def _to_mask(self, X):
        X = np.asarray(X, dtype=np.float32)
        if np.isnan(X).any():
            mask = (~np.isnan(X)).astype(np.float32)
        else:
            mask = np.ones_like(X, dtype=np.float32)
        return np.nan_to_num(X, nan=0.0).astype(np.float32), mask

    def distances(self, X, C, M_C=None, batch_size=15000):
        X0, M_X = self._to_mask(X)
        C0, M_Cv = self._to_mask(C)
        X0 = np.asarray(X0, dtype=np.float32)
        M_X = np.asarray(M_X, dtype=np.float32)
        C0 = np.asarray(C0, dtype=np.float32)
        M_Cv = np.asarray(M_Cv, dtype=np.float32)
        if M_C is not None:
            M_Cv = np.asarray(M_C, dtype=np.float32)
        weights = np.ones(X0.shape[1], dtype=np.float32) if self.feature_weights is None else np.asarray(self.feature_weights, dtype=np.float32)
        if weights.shape[0] != X0.shape[1]:
            weights = np.resize(weights, X0.shape[1])
        output = np.empty((X0.shape[0], C0.shape[0]), dtype=np.float32)
        starts = tqdm(
            range(0, X0.shape[0], batch_size),
            total=(len(X0) + batch_size - 1) // batch_size,
            desc="Prototype distance batches", unit="batch", leave=False,
            disable=len(X0) <= batch_size,
        )
        for start in starts:
            stop = min(start + batch_size, X0.shape[0])
            xb, mb = X0[start:stop], M_X[start:stop]
            shared = mb @ M_Cv.T
            if self.metric == "overlap_l1":
                block = (np.abs(xb[:, None, :] - C0[None, :, :]) * weights).sum(axis=2)
                output[start:stop] = block / np.maximum(shared, 1)
            elif self.metric == "overlap_cosine":
                wx = xb * mb * weights
                wc = C0 * M_Cv * weights
                numerator = wx @ wc.T
                norm_x_sq = (wx * wx) @ M_Cv.T
                norm_c_sq = mb @ (wc * wc).T
                denominator = np.sqrt(np.maximum(norm_x_sq, 0)) * np.sqrt(np.maximum(norm_c_sq, 0))
                output[start:stop] = np.clip(1 - numerator / (denominator + np.float32(1e-6)), 0, 2)
            else:
                l2 = (
                    (xb ** 2 * weights) @ M_Cv.T
                    + mb @ (C0 ** 2 * weights).T
                    - 2 * (xb * weights) @ C0.T
                ) / np.maximum(shared, 1)
                output[start:stop] = np.sqrt(np.maximum(l2, 0))
        return output

    def _fit_centers(self, X, y):
        if self.center_update == "fl_median":
            # Only the medoids are used here, so the inner model skips cross-fitted calibration.
            facility = FacilityLocationMedoidClassifier(
                feature_weights=self.feature_weights,
                random_state=self.random_state, calibration_cv=0,
            ).fit(X, y)
            self.class_centers_ = facility.class_centers_
            self.center_masks_ = facility.center_masks_
            self.class_labels_ = facility.class_labels_
            self.center_variances_ = facility.center_variances_
            self.facility_location_ = facility
            return
        centers = []
        center_masks = []
        center_variances = []
        for label in (0, 1):
            rows = X[y == label]
            if len(rows) == 0:
                rows = X
            k = min(self.K, len(rows))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                column_medians = np.nanmedian(rows, axis=0)
            column_medians = np.where(np.isfinite(column_medians), column_medians, 0.0)
            fit_rows = np.where(np.isfinite(rows), rows, column_medians).astype(np.float32)
            kmeans = KMeans(
                n_clusters=k,
                n_init=3,
                random_state=self.random_state,
            )
            kmeans.fit(fit_rows)
            center = kmeans.cluster_centers_
            mask = np.zeros_like(center)
            variance = np.ones_like(center, dtype=np.float32)
            for cluster in range(k):
                members = rows[kmeans.labels_ == cluster]
                if self.center_update in {"kmedian", "kmedians"}:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        median = np.nanmedian(members, axis=0)
                    center[cluster] = np.where(np.isfinite(median), median, center[cluster])
                if self.center_update == "kmedoids":
                    filled_members = np.where(np.isfinite(members), members, column_medians)
                    nearest = np.square(filled_members - center[cluster]).sum(axis=1).argmin()
                    center[cluster] = members[nearest]
                mask[cluster] = np.any(np.isfinite(members), axis=0).astype(np.float32)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    variance[cluster] = np.nanvar(
                        members - center[cluster], axis=0
                    )
                variance[cluster] = np.maximum(
                    np.nan_to_num(variance[cluster], nan=1.0, posinf=1.0),
                    np.float32(1e-4),
                )
            centers.append(center)
            center_masks.append(mask)
            center_variances.append(variance)
        self.class_centers_ = np.vstack(centers)
        self.class_labels_ = np.repeat([0, 1], [centers[0].shape[0], centers[1].shape[0]])
        self.center_masks_ = np.vstack(center_masks)
        self.center_variances_ = np.vstack(center_variances).astype(np.float32)
        if self.training_mode == "em":
            self._em_fit(X, y)

    def _em_fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        for _ in range(8):
            D = self.distances(X, self.class_centers_, self.center_masks_)
            responsibility = np.exp(-D / max(D.std(), 1e-6))
            responsibility /= responsibility.sum(axis=1, keepdims=True)
            for label in (0, 1):
                indices = np.where(self.class_labels_ == label)[0]
                for index in indices:
                    weighted = responsibility[:, index:index + 1]
                    total = weighted[y == label].sum()
                    if total > 1e-9:
                        rows = X[y == label]
                        observed = (~np.isnan(rows)).astype(float)
                        weightsum = weighted[y == label]
                        updated = (np.nan_to_num(rows, nan=0.0).T @ weightsum[:, 0])
                        denom = observed.T @ weightsum[:, 0]
                        self.class_centers_[index] = updated / np.maximum(denom, 1e-9)
        distances = self.distances(X, self.class_centers_, self.center_masks_)
        for label in (0, 1):
            center_indices = np.flatnonzero(self.class_labels_ == label)
            row_indices = np.flatnonzero(y == label)
            assignments = distances[np.ix_(row_indices, center_indices)].argmin(axis=1)
            for local_index, center_index in enumerate(center_indices):
                members = X[row_indices[assignments == local_index]]
                if len(members):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        variance = np.nanvar(
                            members - self.class_centers_[center_index], axis=0
                        )
                    self.center_variances_[center_index] = np.maximum(
                        np.nan_to_num(variance, nan=1.0, posinf=1.0),
                        np.float32(1e-4),
                    )

    def fit(self, X, y):
        """Fit prototypes on all training rows, then the calibrator on cross-fitted scores."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self._fit_prototype_stage(X, y)
        self.calibrator_, self.calibration_mode_ = _fit_out_of_sample_calibrator(self, X, y)
        return self

    def _calibration_features(self, X):
        """Raw score matrix (n, 1) that the logistic calibrator maps to P(default)."""
        if self.submodel == "outlier_cluster":
            return self._outlier_scores(X).reshape(-1, 1)
        raw_support = self._support_scores(X)
        if self.prob_method == "inverse_dist_vote":
            raw_support = -raw_support
        return np.asarray(raw_support).reshape(-1, 1)

    def _fit_prototype_stage(self, X, y):
        """Fit centers/spreads on the given rows only (no calibrator)."""
        if self.submodel == "outlier_cluster":
            normal = X[y == 0]
            k = min(self.K, len(normal))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                column_medians = np.nanmedian(normal, axis=0)
            column_medians = np.where(np.isfinite(column_medians), column_medians, 0.0)
            normal_fit = np.where(np.isfinite(normal), normal, column_medians).astype(np.float32)
            km = KMeans(n_clusters=k, n_init=3, random_state=self.random_state)
            km.fit(normal_fit)
            self.class_centers_ = km.cluster_centers_
            self.center_masks_ = np.zeros_like(self.class_centers_, dtype=np.float32)
            self.center_variances_ = np.ones_like(self.class_centers_, dtype=np.float32)
            for cluster in range(k):
                members = normal[km.labels_ == cluster]
                self.center_masks_[cluster] = np.any(np.isfinite(members), axis=0).astype(np.float32)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    variance = np.nanvar(members - self.class_centers_[cluster], axis=0)
                self.center_variances_[cluster] = np.maximum(
                    np.nan_to_num(variance, nan=1.0, posinf=1.0), np.float32(1e-4)
                )
            assigned = km.labels_
            spreads = []
            distances = self.distances(normal, self.class_centers_, self.center_masks_)
            for k_index in range(k):
                member_distances = distances[assigned == k_index, k_index]
                if len(member_distances) == 0:
                    member_distances = distances[:, k_index]
                spreads.append(max(float(np.percentile(member_distances, 90)), 1e-6))
            self.spreads_ = np.asarray(spreads)
            return self

        self._fit_centers(X, y)
        return self

    def _support_scores(self, X):
        D = self.distances(X, self.class_centers_, self.center_masks_)
        labels = self.class_labels_
        weights = np.ones(D.shape[1], dtype=np.float32)
        if hasattr(self, "expert_centers_"):
            expert_distances = self.distances(X, self.expert_centers_, self.expert_masks_)
            D = np.concatenate((D, expert_distances), axis=1)
            labels = np.concatenate((labels, self.expert_labels_))
            expert_weights = self.expert_weights_
            if expert_weights is not None:
                weights = np.concatenate((weights, np.asarray(expert_weights, dtype=np.float32).reshape(-1)))
            else:
                weights = np.ones(D.shape[1], dtype=np.float32)
        if self.prob_method == "inverse_dist_vote":
            nearest = np.argsort(D, axis=1)[:, :self.top_m]
            return np.mean(D[np.arange(len(D))[:, None], nearest], axis=1)
        # Log-sum-exp stabilisation: subtracting each row's max logit leaves the ratio below
        # unchanged but prevents every similarity underflowing to 0 (audit P0-01).
        logits = -self.gamma * np.asarray(D, dtype=np.float64) ** 2
        similarities = np.exp(logits - logits.max(axis=1, keepdims=True))
        return np.sum(
            similarities * weights[None, :] * (labels[None, :] == 1),
            axis=1,
        ) / np.maximum(
            np.sum(similarities * weights[None, :], axis=1), 1e-12
        )

    def _outlier_scores(self, X):
        D = self.distances(X, self.class_centers_, self.center_masks_)
        standardized = D / self.spreads_
        if self.outlier_score_mode == "top_m":
            nearest = np.argsort(standardized, axis=1)[:, :min(self.top_m, standardized.shape[1])]
            return standardized[np.arange(len(D))[:, None], nearest].mean(axis=1)
        return standardized.min(axis=1)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if self.submodel == "outlier_cluster":
            score = self._outlier_scores(X)
            positive = self.calibrator_.predict_proba(score.reshape(-1, 1))[:, 1]
        else:
            score = self._support_scores(X)
            positive = self.calibrator_.predict_proba(score.reshape(-1, 1))[:, 1]
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def add_expert_prototypes(self, expert_df, labels=None, weights=None):
        """Inject practitioner-defined persona profiles as extra prototypes."""
        expert_df = np.asarray(expert_df, dtype=float)
        expert_mask = (~np.isnan(expert_df)).astype(float)
        if not hasattr(self, "class_centers_"):
            raise RuntimeError("Fit the classifier before adding expert prototypes")
        expert_labels = np.asarray(labels if labels is not None else np.zeros(len(expert_df)), dtype=np.int32)
        if expert_labels.shape[0] != len(expert_df) or not np.isin(expert_labels, [0, 1]).all():
            raise ValueError("Expert prototypes require one binary class label per row")
        self.expert_centers_ = expert_df
        self.expert_masks_ = expert_mask
        self.expert_labels_ = expert_labels
        self.expert_weights_ = None if weights is None else np.asarray(weights)
        return self

    def transform_distances(self, X):
        """Export distances to learned and injected prototypes as meta-features."""
        learned = self.distances(X, self.class_centers_, getattr(self, "center_masks_", None))
        output = learned
        if hasattr(self, "expert_centers_"):
            output = np.hstack((output, self.distances(
                X, self.expert_centers_, getattr(self, "expert_masks_", None)
            )))
        return output

    def transform_geometry_features(self, X, batch_size=512):
        """Summarize class attention, local margin, and variance-scaled proximity."""
        distances = self.distances(X, self.class_centers_, self.center_masks_)
        if hasattr(self, "class_labels_"):
            groups = [np.flatnonzero(self.class_labels_ == label) for label in (0, 1)]
        else:
            groups = [np.arange(len(self.class_centers_)), np.asarray([], dtype=int)]

        minimums = []
        attention = {0.5: [], 2.0: []}
        variance_minimums = []
        X0, X_mask = self._to_mask(X)
        feature_weights = (
            np.ones(X0.shape[1], dtype=np.float32)
            if self.feature_weights is None
            else np.asarray(self.feature_weights, dtype=np.float32)
        )
        for group in groups:
            if len(group) == 0:
                zeros = np.zeros(len(X0), dtype=np.float32)
                minimums.append(zeros)
                variance_minimums.append(zeros)
                for tau in attention:
                    attention[tau].append(zeros)
                continue
            group_distances = distances[:, group]
            minimums.append(group_distances.min(axis=1))
            for tau in attention:
                logits = -group_distances / np.float32(tau)
                logits -= logits.max(axis=1, keepdims=True)
                weights = np.exp(logits)
                weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
                attention[tau].append((weights * group_distances).sum(axis=1))

            centers = self.class_centers_[group]
            center_masks = self.center_masks_[group]
            variances = self.center_variances_[group]
            normalized = np.empty((len(X0), len(group)), dtype=np.float32)
            for start in tqdm(
                range(0, len(X0), batch_size),
                total=(len(X0) + batch_size - 1) // batch_size,
                desc="Variance-normalized batches", unit="batch", leave=False,
                disable=len(X0) <= batch_size,
            ):
                stop = min(start + batch_size, len(X0))
                masks = X_mask[start:stop, None, :] * center_masks[None, :, :]
                delta = X0[start:stop, None, :] - centers[None, :, :]
                scaled = delta * delta / (variances[None, :, :] + np.float32(1e-4))
                normalized[start:stop] = (
                    (scaled * masks * feature_weights).sum(axis=2)
                    / np.maximum(masks.sum(axis=2), 1.0)
                )
            variance_minimums.append(normalized.min(axis=1))

        negative_min, positive_min = minimums
        margin = (positive_min - negative_min) / (
            positive_min + negative_min + np.float32(1e-6)
        )
        if not hasattr(self, "class_labels_"):
            margin.fill(0)
        return np.column_stack((
            negative_min, positive_min,
            attention[0.5][0], attention[0.5][1],
            attention[2.0][0], attention[2.0][1],
            margin, variance_minimums[0], variance_minimums[1],
        )).astype(np.float32)

    def explain_instance(self, X, feature_names=None, top_k=5):
        """Return nearest prototypes and joint-observation feature contributions."""
        X = np.asarray(X, dtype=float).reshape(1, -1)
        learned_distance = self.distances(
            X, self.class_centers_, getattr(self, "center_masks_", None)
        )[0]
        labels = ["learned_default" if getattr(self, "class_labels_", np.zeros(len(learned_distance)))[i] == 1
                  else "learned_creditworthy"
                  for i in range(len(learned_distance))]
        centers = [self.class_centers_]
        masks = [getattr(self, "center_masks_", np.ones_like(self.class_centers_))]
        if hasattr(self, "expert_centers_"):
            expert_distance = self.distances(
                X, self.expert_centers_, getattr(self, "expert_masks_", None)
            )[0]
            learned_distance = np.concatenate([learned_distance, expert_distance])
            labels.extend(["expert_persona"] * len(expert_distance))
            centers.append(self.expert_centers_)
            masks.append(getattr(self, "expert_masks_", np.ones_like(self.expert_centers_)))

        all_centers = np.vstack(centers)
        all_masks = np.vstack(masks)
        nearest = np.argsort(learned_distance)[:2]
        explanations = []
        x0, m_x = self._to_mask(X)
        feature_weights = (np.ones(X.shape[1], dtype=np.float32)
                           if self.feature_weights is None
                           else np.asarray(self.feature_weights, dtype=np.float32))
        for index in nearest:
            center = all_centers[index]
            shared = m_x[0] * all_masks[index]
            if self.metric == "overlap_l1":
                contribution = shared * feature_weights * np.abs(x0[0] - center)
            else:
                contribution = shared * feature_weights * (x0[0] - center) ** 2
            if feature_names is None:
                names = [f"feature_{i}" for i in range(X.shape[1])]
            else:
                names = list(feature_names)
            top = np.argsort(contribution)[::-1][:top_k]
            explanations.append({
                "prototype": labels[index],
                "prototype_index": int(index),
                "distance": float(learned_distance[index]),
                "top_features": [
                    {"feature": names[i], "contribution": float(contribution[i])}
                    for i in top if shared[i] > 0
                ],
            })
        return explanations


class FacilityLocationMedoidClassifier(ClassifierMixin, BaseEstimator):
    """Adaptive class-conditional facility-location model with observed-row medoids.

    The logistic calibrator on the geometry features is fitted on inner cross-fitted
    features (``calibration_cv`` folds of the training rows; see
    ``_fit_out_of_sample_calibrator``). ``calibration_cv=0`` restores the in-sample fit;
    ``calibration_max_rows`` optionally caps the rows used by each inner medoid refit.
    """

    def __init__(self, opening_cost=0.05, opening_cost_0=None, opening_cost_1=None,
                 max_candidates=128, feature_weights=None, gamma=1.0,
                 min_overlap_ratio=0.1, random_state=42,
                 calibration_cv=3, calibration_max_rows=None):
        self.opening_cost = opening_cost
        self.opening_cost_0 = opening_cost_0
        self.opening_cost_1 = opening_cost_1
        self.max_candidates = max_candidates
        self.feature_weights = feature_weights
        self.gamma = gamma
        self.min_overlap_ratio = min_overlap_ratio
        self.random_state = random_state
        self.calibration_cv = calibration_cv
        self.calibration_max_rows = calibration_max_rows

    def _opening_cost_for(self, label):
        value = self.opening_cost_0 if label == 0 else self.opening_cost_1
        value = self.opening_cost if value is None else value
        if value < 0:
            raise ValueError("opening costs must be non-negative")
        return float(value)

    def _pairwise(self, X, C):
        return weighted_overlap_distance(
            X, C, ranges=self.feature_ranges_,
            feature_weights=self.feature_weights_, gamma=self.gamma,
            min_overlap_ratio=self.min_overlap_ratio,
        )

    def fit(self, X, y):
        """Fit medoids on all training rows, then the calibrator on cross-fitted geometry."""
        input_frame = X if isinstance(X, pd.DataFrame) else None
        values = np.asarray(X, dtype=np.float32)
        if values.ndim != 2 or not np.isfinite(np.asarray(y, dtype=float)).all():
            raise ValueError("X must be a 2D matrix and y must contain finite labels")
        labels = np.asarray(y, dtype=np.int32)
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("FacilityLocationMedoidClassifier supports binary labels 0 and 1")
        if not np.any(labels == 0) or not np.any(labels == 1):
            raise ValueError("Both classes must be represented")
        self._fit_prototype_stage(values, labels)
        self.feature_names_in_ = (np.asarray(input_frame.columns, dtype=object)
                                  if input_frame is not None else None)
        self.calibrator_, self.calibration_mode_ = _fit_out_of_sample_calibrator(
            self, values, labels,
        )
        return self

    def _calibration_features(self, X):
        """Geometry feature matrix that the logistic calibrator maps to P(default)."""
        return self.transform_geometry_features(X)

    def _fit_prototype_stage(self, values, labels):
        """Select medoids and per-class logs from the given rows only (no calibrator)."""
        values = np.asarray(values, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int32)
        self.X_train_ = values.copy()
        self.y_train_ = labels.copy()
        self.feature_weights_ =(np.ones(values.shape[1], dtype=np.float32)
                                 if self.feature_weights is None
                                 else np.asarray(self.feature_weights, dtype=np.float32))
        if self.feature_weights_.shape != (values.shape[1],):
            raise ValueError("feature_weights must match the number of input features")
        finite = values[np.isfinite(values)]
        self.feature_ranges_ = np.nanmax(values, axis=0) - np.nanmin(values, axis=0)
        self.feature_ranges_ = np.where(np.isfinite(self.feature_ranges_), self.feature_ranges_, 1.0)
        self.feature_ranges_ = np.maximum(self.feature_ranges_, np.float32(1e-8))
        rng = np.random.default_rng(self.random_state)
        selected_indices = []
        selected_labels = []
        logs = {}
        for label in (0, 1):
            class_rows = np.flatnonzero(labels == label)
            count = min(int(self.max_candidates), len(class_rows))
            candidates = np.sort(rng.choice(class_rows, size=count, replace=False))
            distance_matrix = self._pairwise(values[class_rows], values[candidates])
            weights = np.full(len(class_rows), 1.0 / len(class_rows), dtype=np.float32)
            opening_cost = self._opening_cost_for(label)
            first_costs = (distance_matrix * weights[:, None]).sum(axis=0)
            chosen = [int(np.argmin(first_costs))]
            nearest = distance_matrix[:, chosen[0]].copy()
            while len(chosen) < len(candidates):
                gains = (np.maximum(nearest[:, None] - distance_matrix, 0.0)
                         * weights[:, None]).sum(axis=0)
                gains[chosen] = -np.inf
                best = int(np.argmax(gains))
                if gains[best] <= opening_cost:
                    break
                chosen.append(best)
                nearest = np.minimum(nearest, distance_matrix[:, best])
            # Greedy openings are followed by deterministic one-for-one swap refinement.
            for _ in range(2):
                changed = False
                current_cost = float((nearest * weights).sum()) + opening_cost * len(chosen)
                for position in range(len(chosen)):
                    retained = [item for offset, item in enumerate(chosen) if offset != position]
                    base = (distance_matrix[:, retained].min(axis=1)
                            if retained else np.full(len(class_rows), np.inf, dtype=np.float32))
                    candidate_costs = (np.minimum(base[:, None], distance_matrix)
                                       * weights[:, None]).sum(axis=0) + opening_cost * len(chosen)
                    candidate_costs[chosen] = np.inf
                    replacement = int(np.argmin(candidate_costs))
                    if candidate_costs[replacement] + 1e-8 < current_cost:
                        chosen[position] = replacement
                        nearest = np.minimum(base, distance_matrix[:, replacement])
                        current_cost = float((nearest * weights).sum()) + opening_cost * len(chosen)
                        changed = True
                if not changed:
                    break
            medoid_indices = candidates[np.asarray(chosen, dtype=int)]
            selected_indices.extend(medoid_indices.tolist())
            selected_labels.extend([label] * len(medoid_indices))
            assignment = distance_matrix[:, chosen].argmin(axis=1)
            cluster_sizes = np.bincount(assignment, minlength=len(chosen))
            assignment_cost = float((nearest * weights).sum())
            logs[label] = {
                "n_selected_prototypes": int(len(chosen)),
                "opening_cost": float(opening_cost * len(chosen)),
                "assignment_cost": assignment_cost,
                "mean_within_cluster_distance": float(nearest.mean()),
                "cluster_sizes": cluster_sizes.tolist(),
            }
        self.medoid_indices_ = np.asarray(selected_indices, dtype=np.int64)
        self.class_centers_ = values[self.medoid_indices_].copy()
        self.center_masks_ = np.isfinite(self.class_centers_).astype(np.float32)
        self.class_labels_ = np.asarray(selected_labels, dtype=np.int32)
        self.medoid_records_ = self.class_centers_.copy()
        self.class_logs_ = logs
        self.n_selected_prototypes_ = len(self.medoid_indices_)
        self.center_variances_ = np.ones_like(self.class_centers_, dtype=np.float32)
        self.class_dispersion_ = {
            label: logs[label]["mean_within_cluster_distance"] for label in (0, 1)
        }
        self.geometry_feature_names_ = [
            "min_dist_c0", "mean_top3_dist_c0", "cluster_dispersion_c0",
            "min_dist_c1", "mean_top3_dist_c1", "cluster_dispersion_c1",
            "normalized_class_margin", "normal_abnormality_score",
        ]
        return self

    def transform_geometry_features(self, X):
        values = np.asarray(X, dtype=np.float32)
        distances = self._pairwise(values, self.class_centers_)
        output = []
        class_minimums = []
        for label in (0, 1):
            class_distances = distances[:, self.class_labels_ == label]
            sorted_distances = np.sort(class_distances, axis=1)
            class_minimums.append(sorted_distances[:, 0])
            output.extend((
                sorted_distances[:, 0],
                sorted_distances[:, :min(3, sorted_distances.shape[1])].mean(axis=1),
                np.full(len(values), self.class_dispersion_[label], dtype=np.float32),
            ))
        d0, d1 = class_minimums
        margin = (d1 - d0) / (d1 + d0 + np.float32(1e-8))
        output.extend((margin, d0))
        return np.column_stack(output).astype(np.float32)

    def predict_proba(self, X):
        return self.calibrator_.predict_proba(self.transform_geometry_features(X)).astype(np.float32)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int32)


def prototype_model_from_config(config, **overrides):
    """Build a selectable prototype model from the repository's prototype config."""
    settings = config.get("prototype", config)
    algorithm = str(settings.get("algorithm", "kmedian")).lower().replace("-", "_")
    common = {
        "feature_weights": overrides.pop("feature_weights", None),
        "random_state": overrides.pop("random_state", config.get("random_state", 42)),
    }
    if algorithm == "fl_median":
        location = settings.get("facility_location", {})
        return FacilityLocationMedoidClassifier(
            opening_cost=location.get("opening_cost", 0.05),
            opening_cost_0=location.get("opening_cost_0"),
            opening_cost_1=location.get("opening_cost_1"),
            max_candidates=location.get("max_candidates", 128),
            gamma=location.get("gamma", 1.0),
            min_overlap_ratio=location.get("min_overlap_ratio", 0.1),
            **common, **overrides,
        )
    center_updates = {
        "kmeans": "kmeans", "kmedoids": "kmedoids",
        "kmedian": "kmedians", "kmedians": "kmedians",
    }
    if algorithm not in center_updates:
        raise ValueError(f"Unsupported prototype algorithm: {algorithm}")
    return BalancedPrototypeClassifier(
        K=settings.get("K", 15), metric=settings.get("metric", "overlap_l2"),
        center_update=center_updates[algorithm], **common, **overrides,
    )


class MissingAwareKNNClassifier(ClassifierMixin, BaseEstimator):
    """Lazy k-NN using the prototype overlap distances in float32 mini-batches."""

    def __init__(self, k=51, metric="overlap_l2", weighting="inverse_distance",
                 feature_weights=None, batch_size=15000, max_reference=10000,
                 query_batch_size=512, random_state=42):
        self.k = k
        self.metric = metric
        self.weighting = weighting
        self.feature_weights = feature_weights
        self.batch_size = batch_size
        self.max_reference = max_reference
        self.query_batch_size = query_batch_size
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        if len(y) > self.max_reference:
            rng = np.random.default_rng(self.random_state)
            keep = []
            for label in np.unique(y):
                candidates = np.flatnonzero(y == label)
                quota = max(1, int(round(self.max_reference * len(candidates) / len(y))))
                keep.extend(rng.choice(candidates, size=min(quota, len(candidates)), replace=False))
            keep = np.asarray(sorted(keep), dtype=int)
            if len(keep) > self.max_reference:
                keep = rng.choice(keep, size=self.max_reference, replace=False)
            self.X_train_, self.y_train_ = X[keep], y[keep]
        else:
            self.X_train_, self.y_train_ = X, y
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        probabilities = np.empty((len(X), 2), dtype=np.float32)
        for start in tqdm(
            range(0, len(X), self.query_batch_size),
            total=(len(X) + self.query_batch_size - 1) // self.query_batch_size,
            desc="k-NN query batches", unit="batch", leave=False,
        ):
            stop = min(start + self.query_batch_size, len(X))
            probe = BalancedPrototypeClassifier(
                metric=self.metric, feature_weights=self.feature_weights
            )
            D = probe.distances(X[start:stop], self.X_train_, batch_size=self.query_batch_size)
            k = min(int(self.k), len(self.y_train_))
            nearest = np.argpartition(D, kth=k - 1, axis=1)[:, :k]
            neighbor_distance = np.take_along_axis(D, nearest, axis=1)
            neighbor_label = self.y_train_[nearest]
            if self.weighting == "inverse_distance":
                weight = 1.0 / (neighbor_distance + np.float32(1e-6))
            else:
                weight = np.ones_like(neighbor_distance, dtype=np.float32)
            positive = (weight * (neighbor_label == 1)).sum(axis=1) / weight.sum(axis=1)
            probabilities[start:stop] = np.column_stack((1 - positive, positive)).astype(np.float32)
        return probabilities

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int32)


class DualManifoldPrototypeClassifier(ClassifierMixin, BaseEstimator):
    """Combine balanced discriminative prototypes with normal-manifold outlier scores."""

    def __init__(self, K=30, metric="overlap_l2", feature_weights=None,
                 normal_weight=0.5, random_state=42):
        self.K = K
        self.metric = metric
        self.feature_weights = feature_weights
        self.normal_weight = normal_weight
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        minimum_class_count = int(np.bincount(y.astype(int), minlength=2).min())
        n_splits = min(3, minimum_class_count)
        if n_splits < 2:
            raise ValueError("Dual-Manifold calibration requires at least two rows per class")
        meta_oof = np.zeros((len(y), 2), dtype=np.float32)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        self.fold_models_ = []
        for train, valid in tqdm(
            splitter.split(X, y), total=n_splits,
            desc="Dual-Manifold calibration folds", unit="fold", leave=False,
        ):
            balanced = BalancedPrototypeClassifier(
                submodel="balanced_cluster", K=self.K, metric=self.metric,
                training_mode="supervised", center_update="kmedians",
                feature_weights=self.feature_weights, random_state=self.random_state,
            ).fit(X[train], y[train])
            outlier = BalancedPrototypeClassifier(
                submodel="outlier_cluster", K=min(self.K, int(np.sum(y[train] == 0))),
                metric=self.metric, outlier_score_mode="top_m", top_m=5,
                feature_weights=self.feature_weights, random_state=self.random_state,
            ).fit(X[train], y[train])
            self.fold_models_.append((balanced, outlier))
            meta_oof[valid, 0] = balanced.predict_proba(X[valid])[:, 1]
            meta_oof[valid, 1] = outlier.predict_proba(X[valid])[:, 1]

        self.balanced_ = BalancedPrototypeClassifier(
            submodel="balanced_cluster", K=self.K, metric=self.metric,
            training_mode="supervised", center_update="kmedians",
            feature_weights=self.feature_weights, random_state=self.random_state,
        ).fit(X, y)
        self.outlier_ = BalancedPrototypeClassifier(
            submodel="outlier_cluster", K=min(self.K, int(np.sum(y == 0))),
            metric=self.metric, outlier_score_mode="top_m", top_m=5,
            feature_weights=self.feature_weights, random_state=self.random_state,
        ).fit(X, y)
        self.stack_ = make_calibrated_stacker(max_iter=300, random_state=self.random_state)
        self.stack_.fit(meta_oof, y)
        self.isotonic_ = None  # calibration now lives inside stack_ (CalibratedClassifierCV)
        return self

    def predict_proba(self, X):
        fold_predictions = []
        for balanced, outlier in self.fold_models_:
            meta = np.column_stack((
                balanced.predict_proba(X)[:, 1],
                outlier.predict_proba(X)[:, 1],
            )).astype(np.float32)
            fold_predictions.append(self.stack_.predict_proba(meta)[:, 1].astype(np.float32))
        positive = np.clip(np.mean(fold_predictions, axis=0), 0, 1)
        return np.column_stack((1 - positive, positive)).astype(np.float32)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int32)

    def add_expert_prototypes(self, expert_df, labels=None, weights=None):
        self.balanced_.add_expert_prototypes(expert_df, labels=labels, weights=weights)
        return self

    def transform_meta_features(self, X):
        """Return component probabilities and distances for downstream stacking."""
        fold_features = []
        for balanced, outlier in self.fold_models_:
            balanced_probability = balanced.predict_proba(X)[:, 1]
            outlier_probability = outlier.predict_proba(X)[:, 1]
            balanced_distances = balanced.transform_distances(X)
            outlier_distances = outlier.transform_distances(X)
            balanced_geometry = balanced.transform_geometry_features(X)
            outlier_geometry = outlier.transform_geometry_features(X)
            fold_features.append(np.column_stack((
                balanced_probability, outlier_probability,
                balanced_distances, outlier_distances,
                balanced_geometry, outlier_geometry,
            )).astype(np.float32))
        return np.mean(fold_features, axis=0, dtype=np.float32)


def prototype_stratified_subset(X, y, retain=0.5, K=30, random_state=42):
    """Preserve diverse class-0 clusters rather than randomly dropping creditworthy rows."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    if not len(negative) or retain >= 1:
        return np.arange(len(y))
    count = max(1, int(len(negative) * retain))
    km = KMeans(n_clusters=min(K, len(negative)), n_init=3, random_state=random_state)
    labels = km.fit_predict(np.nan_to_num(X[negative], nan=0.0))
    kept = []
    for cluster in range(km.n_clusters):
        members = negative[labels == cluster]
        quota = max(1, int(round(count * len(members) / len(negative))))
        distances = np.linalg.norm(np.nan_to_num(X[members], nan=0.0) - km.cluster_centers_[cluster], axis=1)
        kept.extend(members[np.argsort(distances)[:quota]])
    return np.sort(np.concatenate([np.asarray(kept, dtype=int), positive]))


class FLMedianKMedoids:
    """Adaptive missing-aware FL-Median style facility-location clustering.

    This implementation minimizes sum of distances to facilities while selecting
    facilities greedily and refining assignments.  It avoids a full n-by-n matrix.
    """

    def __init__(self, lambda_value=1.0, max_medoids=30, metric="overlap_l2",
                 feature_weights=None, batch_size=4096, random_state=42):
        self.lambda_value = float(lambda_value)
        self.max_medoids = int(max_medoids)
        self.metric = metric
        self.feature_weights = feature_weights
        self.batch_size = int(batch_size)
        self.random_state = int(random_state)

    def fit(self, X, sample_weight=None):
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        if n == 0:
            self.cluster_centers_ = np.empty((0, X.shape[1]), dtype=np.float32)
            self.labels_ = np.empty(0, dtype=int)
            self.n_medoids_ = 0
            self.cost_ = 0.0
            return self
        probe = BalancedPrototypeClassifier(metric=self.metric, feature_weights=self.feature_weights)
        rng = np.random.default_rng(self.random_state)
        candidate_limit = min(n, max(256, min(n, self.max_medoids * 20)))
        candidates = rng.choice(n, size=candidate_limit, replace=False) if candidate_limit < n else np.arange(n)
        selected = [int(candidates[rng.integers(len(candidates))])]
        weight = np.ones(n, dtype=np.float32) if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)
        best = probe.distances(X, X[selected], batch_size=self.batch_size)[:, 0] ** 2
        for _ in range(min(self.max_medoids, len(candidates)) - 1):
            gains = np.empty(len(candidates), dtype=np.float32)
            for j, index in enumerate(candidates):
                new = probe.distances(X, X[[index]], batch_size=self.batch_size)[:, 0] ** 2
                gains[j] = np.dot(weight, np.maximum(best - np.minimum(best, new), 0.0))
                gains[j] -= self.lambda_value
            gain_index = int(np.argmax(gains))
            if gains[gain_index] <= 0:
                break
            selected.append(int(candidates[gain_index]))
            new = probe.distances(X, X[[selected[-1]]], batch_size=self.batch_size)[:, 0] ** 2
            best = np.minimum(best, new)
        self.cluster_centers_ = X[np.asarray(selected, dtype=int)].copy()
        self.center_masks_ = (~np.isnan(self.cluster_centers_)).astype(np.float32)
        distances = probe.distances(X, self.cluster_centers_, self.center_masks_, batch_size=self.batch_size)
        self.labels_ = np.argmin(distances, axis=1).astype(int)
        self.n_medoids_ = len(selected)
        self.cost_ = float((weight * np.min(distances, axis=1)).sum())
        return self

    def predict(self, X):
        probe = BalancedPrototypeClassifier(metric=self.metric, feature_weights=self.feature_weights)
        D = probe.distances(X, self.cluster_centers_, self.center_masks_, batch_size=self.batch_size)
        return np.argmin(D, axis=1).astype(int)

    def transform(self, X):
        probe = BalancedPrototypeClassifier(metric=self.metric, feature_weights=self.feature_weights)
        return probe.distances(X, self.cluster_centers_, self.center_masks_, batch_size=self.batch_size)


def build_hierarchical_prototypes(X, y=None, levels=(0.12, 0.20, 0.35),
                                  random_state=42, smoke=False):
    """Build coarse-to-fine FL-Median prototype levels on a bounded sample."""
    X = np.asarray(X, dtype=np.float32)
    n = len(X)
    if n == 0:
        return []
    rng = np.random.default_rng(random_state)
    sample_limit = min(n, 5000 if smoke else 30000)
    keep = rng.choice(n, size=sample_limit, replace=False) if sample_limit < n else np.arange(n)
    hierarchy = []
    for level_index, lambda_value in enumerate(levels):
        max_medoids = max(3, int(sample_limit * lambda_value))
        model = FLMedianKMedoids(
            lambda_value=lambda_value, max_medoids=max_medoids,
            random_state=random_state + level_index,
        ).fit(X[keep])
        distances = model.transform(X)
        hierarchy.append({"level": level_index + 1, "lambda": lambda_value,
                          "model": model, "distances": distances,
                          "n_prototypes": model.n_medoids_})
    return hierarchy
