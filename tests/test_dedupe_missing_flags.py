"""Experiment E: opt-in de-duplication of the is_missing_* flags.

``data_loader.load_application`` adds ``is_missing_<col>`` for a fixed list of raw columns
and ``FoldCategoricalEncoder._engineer_numeric`` appends a second, identically named copy.
``patches/dedupe_missing_flags.patch`` adds ``dedupe_missing_flags`` (default OFF) to the
encoder, ``FoldFeatures`` and ``predict_kaggle_u1 --dedupe-missing``. These tests skip
until that patch is applied (``git apply patches/dedupe_missing_flags.patch``).

Synthetic data only; runs in seconds.
"""

import inspect
import pickle
from collections import Counter

import numpy as np
import pytest

from src.data_loader import generate_synthetic_application
from src.preprocessing import FoldCategoricalEncoder

PATCH_APPLIED = "dedupe_missing_flags" in inspect.signature(
    FoldCategoricalEncoder.__init__).parameters
pytestmark = pytest.mark.skipif(
    not PATCH_APPLIED, reason="patches/dedupe_missing_flags.patch not applied")

FLAGGED = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")


def _frame(n_rows=600, seed=3):
    """Synthetic numeric frame with data_loader-style flags (float32, as _features casts)."""
    frame = generate_synthetic_application(n_rows, seed=seed)
    frame = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore")
    rng = np.random.default_rng(seed)
    for column in FLAGGED:
        frame.loc[rng.random(len(frame)) < 0.2, column] = np.nan
        frame[f"is_missing_{column}"] = frame[column].isna().astype(np.float32)
    return frame


def _duplicated(names):
    return sorted(name for name, count in Counter(names).items() if count > 1)


def test_default_off_keeps_pre_patch_duplicates():
    frame = _frame()
    encoder = FoldCategoricalEncoder()
    assert encoder.dedupe_missing_flags is False
    names = encoder._engineer_numeric(frame).columns.tolist()
    assert _duplicated(names) == sorted(f"is_missing_{c}" for c in FLAGGED)
    assert encoder.deduped_missing_flags_ == []


def test_on_removes_only_identical_duplicates_and_keeps_information():
    frame = _frame()
    off = FoldCategoricalEncoder()._engineer_numeric(frame)
    encoder = FoldCategoricalEncoder(dedupe_missing_flags=True)
    on = encoder._engineer_numeric(frame)
    assert _duplicated(on.columns.tolist()) == []
    assert sorted(encoder.deduped_missing_flags_) == sorted(FLAGGED)
    assert on.shape[1] == off.shape[1] - len(FLAGGED)
    # Exactly one surviving flag per column, equal to isna() of the source column.
    for column in FLAGGED:
        flag = on.loc[:, f"is_missing_{column}"]
        np.testing.assert_array_equal(flag.to_numpy() == 1, frame[column].isna().to_numpy())
    # Every unique column of the OFF output is present with the same values.
    off_unique = off.loc[:, ~off.columns.duplicated()]
    assert set(off_unique.columns) == set(on.columns)
    np.testing.assert_array_equal(off_unique.to_numpy(), on[off_unique.columns].to_numpy())


def test_non_identical_flag_is_not_deduped():
    frame = _frame()
    bad = frame["is_missing_EXT_SOURCE_2"].copy()
    bad.iloc[0] = 1.0 - bad.iloc[0]
    frame["is_missing_EXT_SOURCE_2"] = bad
    encoder = FoldCategoricalEncoder(dedupe_missing_flags=True)
    encoder._engineer_numeric(frame)
    assert "EXT_SOURCE_2" not in encoder.deduped_missing_flags_
    assert {"EXT_SOURCE_1", "EXT_SOURCE_3"} <= set(encoder.deduped_missing_flags_)


def test_schema_fixed_at_fit_and_stable_on_new_rows():
    encoder = FoldCategoricalEncoder(dedupe_missing_flags=True)
    fit_names = encoder._engineer_numeric(_frame(seed=3)).columns.tolist()
    # New rows where one flag disagrees: the fit-time decision (and schema) must not change.
    other = _frame(seed=4)
    other["is_missing_EXT_SOURCE_1"] = 0.0
    assert encoder._engineer_numeric(other).columns.tolist() == fit_names


def test_pickled_pre_patch_encoder_loads_as_off():
    frame = _frame()
    encoder = FoldCategoricalEncoder(dedupe_missing_flags=True)
    del encoder.dedupe_missing_flags  # what an encoder pickled before the patch looks like
    restored = pickle.loads(pickle.dumps(encoder))
    names = restored._engineer_numeric(frame).columns.tolist()
    assert _duplicated(names) == sorted(f"is_missing_{c}" for c in FLAGGED)


def test_fold_features_and_u1_cli_passthrough():
    from src.predict_kaggle import FoldFeatures
    from src.predict_kaggle_u1 import _feature_params, column_names, parse_args

    assert FoldFeatures().dedupe_missing_flags is False
    assert FoldFeatures(dedupe_missing_flags=True).dedupe_missing_flags is True
    assert "dedupe_missing_flags" not in _feature_params({})  # default == pre-patch kwargs
    assert _feature_params({}, dedupe_missing=True)["dedupe_missing_flags"] is True
    assert parse_args([]).dedupe_missing is False
    assert parse_args(["--dedupe-missing"]).dedupe_missing is True
    assert column_names([42]) == ["u1_seed42"]
    assert column_names([42, 1], "_dedupe") == ["u1_seed42_dedupe", "u1_seed1_dedupe",
                                                "u1_bag2_dedupe"]
