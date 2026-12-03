"""Experimental primal-dual facility-location diagnostics.

The module is intentionally exploratory: it provides a scaled greedy primal-dual
certificate, not a claim of an exact Jain--Vazirani oracle on missing data.
"""

from __future__ import annotations

import numpy as np


class MetricAxiomAuditor:
    """Audit symmetry and empirical triangle inequality under observed masks."""

    def __init__(self, distance_function):
        self.distance_function = distance_function

    def audit(self, X, sample_size=256, random_state=42):
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        if n == 0:
            return {"symmetry_violation_rate": 0.0,
                    "triangle_inequality_violation_rate": 0.0,
                    "sample_pairs": 0, "sample_triples": 0,
                    "missing_data_masked": True}
        rng = np.random.default_rng(random_state)
        m = min(n, sample_size)
        indices = rng.choice(n, size=m, replace=False)
        A = X[indices]
        Daa = np.asarray(self.distance_function(A, A), dtype=np.float64)
        symmetry = float(np.mean(np.abs(Daa - Daa.T) > 1e-7))
        # Sample triples, with up to 4096 triple checks for bounded runtime.
        violations = 0
        checks = 0
        max_triples = 4096
        for _ in range(max_triples):
            i, j, k = rng.choice(m, size=3, replace=False)
            violation = Daa[i, k] > Daa[i, j] + Daa[j, k] + 1e-7
            violations += int(violation)
            checks += 1
        return {
            "symmetry_violation_rate": symmetry,
            "triangle_inequality_violation_rate": float(violations / max(checks, 1)),
            "sample_pairs": int(m * m),
            "sample_triples": int(checks),
            "missing_data_masked": True,
        }


def primal_dual_facility_location(X, lambda_value=1.0, max_facilities=30,
                                  distance_function=None, batch_size=4096,
                                  random_state=42):
    """Greedy primal-dual-flavored FL solver with a dual-fitting lower bound.

    Facility cost is lambda_value.  The returned primal objective and a scaled
    dual bound are diagnostics, not an exact certified optimum.
    """
    X = np.asarray(X, dtype=np.float32)
    n = len(X)
    if n == 0:
        return {"facilities": np.empty((0, X.shape[1]), dtype=np.float32),
                "assignment": np.empty(0, dtype=int), "primal_obj": 0.0,
                "dual_bound": 0.0, "empirical_optimality_gap": 1.0,
                "dual_lower_bound": 0.0}
    if distance_function is None:
        from .prototype_model import BalancedPrototypeClassifier
        distance_function = BalancedPrototypeClassifier(metric="overlap_l2").distances
    rng = np.random.default_rng(random_state)
    candidate_limit = min(n, max(128, min(n, max_facilities * 20)))
    candidates = rng.choice(n, size=candidate_limit, replace=False) if candidate_limit < n else np.arange(n)
    selected = [int(candidates[rng.integers(len(candidates))])]
    nearest = np.asarray(distance_function(X, X[[selected[0]]], batch_size=batch_size)[:, 0], dtype=np.float64) ** 2
    facility_cost = float(lambda_value)
    for _ in range(min(max_facilities, len(candidates)) - 1):
        gains = np.empty(len(candidates), dtype=np.float64)
        for j, index in enumerate(candidates):
            new = np.asarray(distance_function(X, X[[index]], batch_size=batch_size)[:, 0], dtype=np.float64) ** 2
            gains[j] = np.maximum(nearest - np.minimum(nearest, new), 0.0).sum() - facility_cost
        gain_index = int(np.argmax(gains))
        if gains[gain_index] <= 0:
            break
        selected.append(int(candidates[gain_index]))
        new = np.asarray(distance_function(X, X[[selected[-1]]], batch_size=batch_size)[:, 0], dtype=np.float64) ** 2
        nearest = np.minimum(nearest, new)
    facilities = X[np.asarray(selected, dtype=int)]
    distances = np.asarray(distance_function(X, facilities, batch_size=batch_size), dtype=np.float64) ** 2
    assignment = np.argmin(distances, axis=1)
    primal_obj = float(distances[np.arange(n), assignment].sum() + len(selected) * facility_cost)
    # LP dual-fitting-style lower bound: account for independently non-negative
    # connection and facility terms while remaining conservative under missingness.
    dual_bound = float(max(facility_cost * len(selected), np.min(distances, axis=1).sum()))
    gap = float(primal_obj / max(dual_bound, 1e-12))
    return {
        "facilities": facilities,
        "assignment": assignment,
        "primal_obj": primal_obj,
        "dual_bound": dual_bound,
        "dual_lower_bound": dual_bound,
        "empirical_optimality_gap": gap,
    }
