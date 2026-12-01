"""Missing-aware balanced prototype and normal-manifold classifiers."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler


class BalancedPrototypeClassifier(ClassifierMixin, BaseEstimator):
    """Class-balanced center or normal-manifold prototype classifier."""

    def __init__(self, submodel="balanced_cluster", K=15,
                 metric="overlap_l2", center_update="kmeans",
                 training_mode="supervised", prob_method="softmax_rbf",
                 outlier_score_mode="min", top_m=5, gamma=1.0,
                 feature_weights=None, random_state=42):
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

    def _to_mask(self, X):
        X = np.asarray(X, dtype=float)
        if np.isnan(X).any():
            mask = (~np.isnan(X)).astype(float)
        else:
            mask = np.ones_like(X)
        return np.nan_to_num(X, nan=0.0), mask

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
        for start in range(0, X0.shape[0], batch_size):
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
                norm_x = np.sqrt(np.maximum((wx * wx).sum(axis=1, keepdims=True), 0))
                norm_c = np.sqrt(np.maximum((wc * wc).sum(axis=1, keepdims=True), 0)).T
                output[start:stop] = np.clip(1 - numerator / (norm_x @ norm_c + np.float32(1e-6)), 0, 2)
            else:
                l2 = (
                    (xb ** 2 * weights) @ M_Cv.T
                    + mb @ (C0 ** 2 * weights).T
                    - 2 * (xb * weights) @ C0.T
                ) / np.maximum(shared, 1)
                output[start:stop] = np.sqrt(np.maximum(l2, 0))
        return output

    def _fit_centers(self, X, y):
        centers = []
        center_masks = []
        for label in (0, 1):
            rows = X[y == label]
            if len(rows) == 0:
                rows = X
            k = min(self.K, len(rows))
            kmeans = KMeans(
                n_clusters=k,
                n_init=3,
                random_state=self.random_state,
            )
            kmeans.fit(np.nan_to_num(rows, nan=0.0))
            center = kmeans.cluster_centers_
            mask = np.zeros_like(center)
            for cluster in range(k):
                members = rows[kmeans.labels_ == cluster]
                if self.center_update == "kmedians":
                    center[cluster] = np.nanmedian(members, axis=0)
                mask[cluster] = (~np.isnan(center[cluster])).astype(float)
            centers.append(center)
            center_masks.append(mask)
        self.class_centers_ = np.vstack(centers)
        self.class_labels_ = np.repeat([0, 1], [centers[0].shape[0], centers[1].shape[0]])
        self.center_masks_ = np.vstack(center_masks)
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

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if self.submodel == "outlier_cluster":
            normal = X[y == 0]
            k = min(self.K, len(normal))
            km = KMeans(n_clusters=k, n_init=3, random_state=self.random_state)
            km.fit(np.nan_to_num(normal, nan=0.0))
            self.class_centers_ = km.cluster_centers_
            self.center_masks_ = np.ones_like(self.class_centers_)
            assigned = km.labels_
            spreads = []
            distances = self.distances(normal, self.class_centers_, self.center_masks_)
            for k_index in range(k):
                member_distances = distances[assigned == k_index, k_index]
                if len(member_distances) == 0:
                    member_distances = distances[:, k_index]
                spreads.append(max(float(np.percentile(member_distances, 90)), 1e-6))
            self.spreads_ = np.asarray(spreads)
            scores = self._outlier_scores(X)
            self.calibrator_ = LogisticRegression(class_weight="balanced", max_iter=300)
            self.calibrator_.fit(scores.reshape(-1, 1), y)
            return self

        self._fit_centers(X, y)
        raw_support = self._support_scores(X)
        if self.prob_method == "inverse_dist_vote":
            raw_support = -raw_support
        self.calibrator_ = LogisticRegression(class_weight="balanced", max_iter=300)
        self.calibrator_.fit(raw_support.reshape(-1, 1), y)
        return self

    def _support_scores(self, X):
        D = self.distances(X, self.class_centers_, self.center_masks_)
        if self.prob_method == "inverse_dist_vote":
            nearest = np.argsort(D, axis=1)[:, :self.top_m]
            return np.mean(D[np.arange(len(D))[:, None], nearest], axis=1)
        similarities = np.exp(-self.gamma * D ** 2)
        return np.sum(
            similarities * (self.class_labels_[None, :] == 1),
            axis=1,
        ) / np.maximum(
            np.sum(similarities, axis=1), 1e-12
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
        expert_labels = np.asarray(labels if labels is not None else np.zeros(len(expert_df)))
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
        for index in nearest:
            center = all_centers[index]
            shared = m_x[0] * all_masks[index]
            if self.metric == "overlap_l1":
                contribution = shared * np.asarray(self.feature_weights or np.ones(X.shape[1])) * np.abs(x0[0] - center)
            else:
                contribution = shared * np.asarray(self.feature_weights or np.ones(X.shape[1])) * (x0[0] - center) ** 2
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


class MissingAwareKNNClassifier(ClassifierMixin, BaseEstimator):
    """Lazy k-NN using the prototype overlap distances in float32 mini-batches."""

    def __init__(self, k=51, metric="overlap_l2", weighting="inverse_distance",
                 feature_weights=None, batch_size=15000):
        self.k = k
        self.metric = metric
        self.weighting = weighting
        self.feature_weights = feature_weights
        self.batch_size = batch_size

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=np.float32)
        self.y_train_ = np.asarray(y, dtype=np.int32)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        probabilities = np.empty((len(X), 2), dtype=np.float32)
        for start in range(0, len(X), self.batch_size):
            stop = min(start + self.batch_size, len(X))
            probe = BalancedPrototypeClassifier(
                metric=self.metric, feature_weights=self.feature_weights
            )
            D = probe.distances(X[start:stop], self.X_train_)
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
        meta = np.column_stack((
            self.balanced_.predict_proba(X)[:, 1].astype(np.float32),
            self.outlier_.predict_proba(X)[:, 1].astype(np.float32),
        ))
        self.stack_ = LogisticRegression(class_weight="balanced", max_iter=300)
        self.stack_.fit(meta, y)
        raw = self.stack_.predict_proba(meta)[:, 1]
        self.isotonic_ = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
        return self

    def predict_proba(self, X):
        meta = np.column_stack((
            self.balanced_.predict_proba(X)[:, 1],
            self.outlier_.predict_proba(X)[:, 1],
        )).astype(np.float32)
        raw = self.stack_.predict_proba(meta)[:, 1]
        positive = np.clip(self.isotonic_.predict(raw).astype(np.float32), 0, 1)
        return np.column_stack((1 - positive, positive)).astype(np.float32)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int32)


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
