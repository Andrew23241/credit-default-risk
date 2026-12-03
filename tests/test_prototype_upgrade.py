import numpy as np
import pandas as pd

from src.distances import gower_distance, weighted_overlap_distance
from src.preprocessing import LeakFreePreprocessor
from src.prototype_model import (
    BalancedPrototypeClassifier,
    FacilityLocationMedoidClassifier,
    prototype_model_from_config,
)


def test_gower_handles_missing_mixed_features_and_is_symmetric():
    values = pd.DataFrame({
        "income": [0.0, np.nan, 10.0],
        "occupation": ["office", "retail", None],
    })

    distances = gower_distance(values, values)

    assert distances.shape == (3, 3)
    assert np.isfinite(distances).all()
    np.testing.assert_allclose(distances, distances.T)
    assert distances[0, 0] == 0


def test_weighted_overlap_penalizes_thin_profiles_and_is_symmetric():
    thin = np.array([[1.0, np.nan, np.nan, np.nan]], dtype=np.float32)
    complete = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    distance = weighted_overlap_distance(
        thin, complete, ranges=[1.0] * 4, gamma=1.0, min_overlap_ratio=0.5,
    )[0, 0]
    reverse = weighted_overlap_distance(
        complete, thin, ranges=[1.0] * 4, gamma=1.0, min_overlap_ratio=0.5,
    )[0, 0]

    assert distance > 1.0
    assert distance == reverse
    assert weighted_overlap_distance(
        complete, complete, ranges=[1.0] * 4, gamma=1.0,
        min_overlap_ratio=0.5,
    )[0, 0] == 0


def test_facility_location_opens_more_medoids_when_opening_cost_falls():
    X = np.array([
        [0.0], [0.1], [0.2], [4.0], [4.1], [4.2],
        [10.0], [10.1], [10.2], [14.0], [14.1], [14.2],
    ], dtype=np.float32)
    y = np.array([0] * 6 + [1] * 6)
    high_cost = FacilityLocationMedoidClassifier(
        opening_cost=1.0, max_candidates=12, random_state=3,
    ).fit(X, y)
    low_cost = FacilityLocationMedoidClassifier(
        opening_cost=0.001, max_candidates=12, random_state=3,
    ).fit(X, y)

    assert all(low_cost.class_logs_[label]["n_selected_prototypes"] >=
               high_cost.class_logs_[label]["n_selected_prototypes"]
               for label in (0, 1))
    assert len(low_cost.medoid_indices_) == low_cost.n_selected_prototypes_
    np.testing.assert_array_equal(low_cost.medoid_records_, X[low_cost.medoid_indices_])
    assert set(low_cost.medoid_indices_).issubset(set(range(len(X))))


def test_preprocessor_statistics_and_medoids_use_training_rows_only():
    train = np.array([[0.0, 1.0], [1.0, np.nan], [2.0, 3.0], [3.0, 4.0]])
    labels = np.array([0, 1, 0, 1])
    held_out = np.array([[1e6, -1e6]])
    preprocessor = LeakFreePreprocessor(
        feature_selection="all_equal", winsor_limits=(0.0, 1.0),
    ).fit(train, labels)
    lower = preprocessor.lower_.copy()
    upper = preprocessor.upper_.copy()
    center = preprocessor.scaler_.center_.copy()
    preprocessor.transform(held_out)

    np.testing.assert_array_equal(preprocessor.lower_, lower)
    np.testing.assert_array_equal(preprocessor.upper_, upper)
    np.testing.assert_array_equal(preprocessor.scaler_.center_, center)

    model = FacilityLocationMedoidClassifier(
        opening_cost=0.01, max_candidates=4, random_state=1,
    ).fit(train, labels)
    np.testing.assert_array_equal(model.medoid_records_, train[model.medoid_indices_])
    assert np.all(model.medoid_indices_ < len(train))


def test_ext_source_original_scale_is_preserved():
    train = np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 2.0]], dtype=np.float32)
    preprocessor = LeakFreePreprocessor(
        feature_selection="all_equal", feature_names=["EXT_SOURCE_1", "other"],
        winsor_limits=(0.0, 1.0),
    ).fit(train)

    transformed = preprocessor.transform(train)

    np.testing.assert_allclose(transformed[:, 0], train[:, 0])


def test_config_selects_supported_prototype_algorithms():
    assert prototype_model_from_config({"prototype": {"algorithm": "kmeans"}}).center_update == "kmeans"
    assert prototype_model_from_config({"prototype": {"algorithm": "kmedoids"}}).center_update == "kmedoids"
    assert prototype_model_from_config({"prototype": {"algorithm": "kmedian"}}).center_update == "kmedians"
    assert isinstance(
        prototype_model_from_config({"prototype": {"algorithm": "FL-Median"}}),
        FacilityLocationMedoidClassifier,
    )
    assert isinstance(
        prototype_model_from_config({"prototype": {"algorithm": "kmeans"}}),
        BalancedPrototypeClassifier,
    )