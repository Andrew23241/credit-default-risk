import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.folds import FOLDS_PATH, get_folds, load_folds, make_folds


def _synthetic(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.arange(100000, 100000 + n))
    y = (rng.random(n) < 0.08).astype(int)
    return ids, y


def test_make_folds_equals_stratified_kfold_on_same_order(tmp_path):
    ids, y = _synthetic()
    path = tmp_path / "folds.csv"
    folds = make_folds(ids, y, path=path, tolerance=0.01)
    assert path.is_file() and (tmp_path / "folds.csv.sha256").is_file()
    frame = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y})
    ours = get_folds(frame, path=path)
    legacy = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    for (a_train, a_valid), (b_train, b_valid) in zip(ours, legacy):
        np.testing.assert_array_equal(a_train, b_train)
        np.testing.assert_array_equal(a_valid, b_valid)
    assert sorted(folds["fold"].unique()) == [1, 2, 3, 4, 5]


def test_get_folds_on_shuffled_subset_keeps_fixed_labels(tmp_path):
    ids, y = _synthetic()
    path = tmp_path / "folds.csv"
    table = make_folds(ids, y, path=path, tolerance=0.01).set_index("SK_ID_CURR")["fold"]
    frame = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y}).sample(frac=0.5, random_state=1)
    for number, (train, valid) in enumerate(get_folds(frame, path=path), start=1):
        assert (table.loc[frame["SK_ID_CURR"].to_numpy()[valid]] == number).all()
        assert (table.loc[frame["SK_ID_CURR"].to_numpy()[train]] != number).all()


def test_unknown_ids_and_tampering_are_rejected(tmp_path):
    ids, y = _synthetic()
    path = tmp_path / "folds.csv"
    make_folds(ids, y, path=path, tolerance=0.01)
    with pytest.raises(KeyError):
        get_folds(pd.DataFrame({"SK_ID_CURR": [1, 2], "TARGET": [0, 1]}), path=path)
    path.write_text(path.read_text() + "1,1\n")
    with pytest.raises(ValueError):
        load_folds(path, create=False)


@pytest.mark.skipif(not FOLDS_PATH.is_file(), reason="folds.csv not built")
def test_real_folds_file_is_balanced():
    folds = load_folds(create=False)
    assert len(folds) == 307_511
    raw = pd.read_csv("data/raw/application_train.csv", usecols=["SK_ID_CURR", "TARGET"])
    assert np.array_equal(folds["SK_ID_CURR"].to_numpy(), raw["SK_ID_CURR"].to_numpy())
    overall = raw["TARGET"].mean()
    for number in range(1, 6):
        rate = raw["TARGET"].to_numpy()[folds["fold"].to_numpy() == number].mean()
        assert abs(rate - overall) <= 0.002
