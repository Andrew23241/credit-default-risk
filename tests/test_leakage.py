"""Automated leakage tests for the fold-local feature path (audit R3.2-3).

(a) ``predict_kaggle.FoldFeatures`` fitted on outer-train rows: changing the labels of the
    outer-VALIDATION rows (in the frame's TARGET column and in the label vector) must leave
    the validation and Kaggle-test feature matrices and masks byte-identical. A positive
    control checks that changing outer-TRAIN labels does change them, so the test is not
    vacuous.
(b) ``FoldCategoricalEncoder.transform_training``: the out-of-fold target encoding (and the
    OOF neighbour-target feature) of a training row must not depend on that row's own label.
    The inner splitter is pinned to a label-independent fold assignment so that flipping one
    label leaves the inner folds unchanged; only then is the comparison meaningful.
(c) The ablation ``crossfit_feature`` path is covered in tests/test_ablation_crossfit.py.

Synthetic, schema-matched data only (no raw files); the file runs in well under 90 s.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from src import preprocessing
from src.data_loader import generate_synthetic_application
from src.predict_kaggle import FoldFeatures, _features
from src.preprocessing import FoldCategoricalEncoder

N_ROWS = 2400
TE_SUFFIX = "__target_mean"


def _frame(n_rows=N_ROWS, seed=11):
    """Synthetic application frame plus the columns that switch on the cohort and group
    target/statistic encodings (CODE_GENDER, NAME_EDUCATION_TYPE, ORGANIZATION_TYPE)."""
    frame = generate_synthetic_application(n_rows, seed=seed)
    rng = np.random.default_rng(seed + 1)
    n = len(frame)
    frame["CODE_GENDER"] = rng.choice(["M", "F"], n)
    frame["NAME_EDUCATION_TYPE"] = rng.choice(
        ["Secondary / secondary special", "Higher education", "Incomplete higher"], n)
    frame["ORGANIZATION_TYPE"] = rng.choice([f"Business Entity Type {i}" for i in range(6)], n)
    frame["annuity_to_income"] = frame["AMT_ANNUITY"] / frame["AMT_INCOME_TOTAL"]
    frame["CREDIT_ANNUITY_RATIO"] = frame["AMT_CREDIT"] / frame["AMT_ANNUITY"]
    return frame


def _features_from(frame, train, valid, test, y_train, top_k=20):
    X = _features(frame)  # drops TARGET and SK_ID_CURR, exactly as the inference path does
    features = FoldFeatures(random_state=42, top_k=top_k).fit(X.iloc[train], y_train)
    return features.transform(X.iloc[valid]), features.transform(X.iloc[test])


def _assert_identical(a, b):
    (Xa, ma), (Xb, mb) = a, b
    assert Xa.dtype == Xb.dtype and Xa.shape == Xb.shape
    assert Xa.tobytes() == Xb.tobytes()  # byte-identical (NaN-safe)
    assert np.asarray(ma).tobytes() == np.asarray(mb).tobytes()


@pytest.fixture(scope="module")
def split():
    frame = _frame()
    positions = np.random.default_rng(3).permutation(len(frame))
    n_valid = n_test = len(frame) // 5
    valid, test = np.sort(positions[:n_valid]), np.sort(positions[n_valid:n_valid + n_test])
    train = np.sort(positions[n_valid + n_test:])
    return frame, train, valid, test


@pytest.fixture(scope="module")
def baseline(split):
    frame, train, valid, test = split
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    return _features_from(frame, train, valid, test, y[train])


def test_validation_labels_do_not_change_validation_or_test_features(split, baseline):
    frame, train, valid, test = split
    changed = frame.copy()
    rng = np.random.default_rng(5)
    # Replace every validation label (and the frame's TARGET column) with random labels.
    changed.loc[changed.index[valid], "TARGET"] = rng.integers(0, 2, len(valid))
    assert (changed["TARGET"].to_numpy()[valid] != frame["TARGET"].to_numpy()[valid]).any()
    y_changed = changed["TARGET"].to_numpy(dtype=np.int32)
    valid_features, test_features = _features_from(changed, train, valid, test, y_changed[train])
    _assert_identical(baseline[0], valid_features)
    _assert_identical(baseline[1], test_features)


def test_positive_control_train_labels_do_change_features(split, baseline):
    """Sanity: the encoder does consume outer-train labels (otherwise the test above is vacuous)."""
    frame, train, valid, test = split
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    y_train = np.random.default_rng(9).permutation(y[train])
    valid_features, _ = _features_from(frame, train, valid, test, y_train)
    assert baseline[0][0].tobytes() != valid_features[0].tobytes()


class _LabelBlindSplitter:
    """Drop-in for StratifiedKFold whose folds depend only on (n_rows, n_splits, seed)."""

    def __init__(self, n_splits=5, shuffle=True, random_state=None):
        self._kfold = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)

    def split(self, X, y=None, groups=None):
        return self._kfold.split(np.zeros(len(X)))


def _encode_training(frame, y):
    X = _features(frame)
    encoder = FoldCategoricalEncoder(random_state=42).fit(X, y)
    return encoder.transform_training(X), list(encoder.feature_names_out_)


def test_oof_target_encoding_of_a_row_ignores_its_own_label(monkeypatch):
    monkeypatch.setattr(preprocessing, "StratifiedKFold", _LabelBlindSplitter)
    frame = _frame(n_rows=1500, seed=21)
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    before, names = _encode_training(frame, y)

    row = int(np.flatnonzero(y == 0)[0])
    y_flipped = y.copy()
    y_flipped[row] = 1
    after, names_after = _encode_training(frame, y_flipped)
    assert names == names_after

    label_columns = [i for i, name in enumerate(names)
                     if name.endswith(TE_SUFFIX) or name.startswith("neighbors_target_mean")]
    assert len(label_columns) >= 3  # occupation, organisation, cohort TE + neighbour mean
    # The flipped row's OOF encodings (indeed its whole training row) are unchanged ...
    assert before[row, label_columns].tobytes() == after[row, label_columns].tobytes()
    assert before[row].tobytes() == after[row].tobytes()
    # ... while rows in other inner folds, whose maps include the flipped row, do move.
    moved = ~np.isclose(before[:, label_columns], after[:, label_columns], equal_nan=True)
    assert moved.any()
