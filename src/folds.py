"""One fixed outer CV split shared by every experiment (audit R3.2-1, R3.2-2, R3.6-7).

The split is exactly ``StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`` applied
to the FULL ``application_train`` in loader order. ``load_application(sample_frac=1.0)``
keeps the raw CSV row order (it only left-merges relational aggregates onto the raw
frame), so the assignment can be built from the raw ``SK_ID_CURR``/``TARGET`` columns.

``data/processed/folds.csv`` stores ``SK_ID_CURR,fold`` (fold numbered 1..5); its sha256
is written next to it in ``folds.csv.sha256``. ``get_folds(frame)`` maps any frame (full
data or a stratified sample) onto that assignment by joining on ``SK_ID_CURR``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

FOLDS_PATH = Path("data/processed/folds.csv")
N_SPLITS = 5
RANDOM_STATE = 42
POSITIVE_RATE_TOLERANCE = 0.002
EXPECTED_TRAIN_ROWS = 307_511


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_folds(train_ids, y, path: Path | str | None = FOLDS_PATH,
               tolerance: float = POSITIVE_RATE_TOLERANCE) -> pd.DataFrame:
    """Assign folds with StratifiedKFold(5, shuffle=True, random_state=42) in the given order.

    ``train_ids``/``y`` must be the full application_train in loader order. Writes
    ``path`` (and ``path.sha256``) unless ``path`` is None.
    """
    ids = np.asarray(train_ids, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    if len(ids) != len(y):
        raise ValueError("train_ids and y must have the same length")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("SK_ID_CURR must be unique")
    fold = np.zeros(len(ids), dtype=np.int64)
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for number, (_, valid) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
        fold[valid] = number
    overall = y.mean()
    for number in range(1, N_SPLITS + 1):
        rate = y[fold == number].mean()
        if abs(rate - overall) > tolerance:
            raise AssertionError(
                f"fold {number} positive rate {rate:.5f} deviates from {overall:.5f} by > {tolerance}")
    folds = pd.DataFrame({"SK_ID_CURR": ids, "fold": fold})
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        folds.to_csv(path, index=False, lineterminator="\n")
        Path(f"{path}.sha256").write_text(_sha256(path) + "\n", encoding="utf-8")
    return folds


def build_folds_from_raw(raw_path: Path | str = "data/raw/application_train.csv",
                         path: Path | str = FOLDS_PATH) -> pd.DataFrame:
    """Create folds.csv from the raw CSV (same row order as load_application(1.0))."""
    raw = pd.read_csv(raw_path, usecols=["SK_ID_CURR", "TARGET"])
    if len(raw) != EXPECTED_TRAIN_ROWS:
        raise ValueError(f"Expected {EXPECTED_TRAIN_ROWS:,} training rows; found {len(raw):,}")
    return make_folds(raw["SK_ID_CURR"].to_numpy(), raw["TARGET"].to_numpy(), path=path)


def load_folds(path: Path | str = FOLDS_PATH, create: bool = True) -> pd.DataFrame:
    """Read folds.csv, creating it from the raw training CSV if absent; verify its hash."""
    path = Path(path)
    if not path.is_file():
        if not create:
            raise FileNotFoundError(path)
        return build_folds_from_raw(path=path)
    digest_path = Path(f"{path}.sha256")
    if digest_path.is_file():
        expected = digest_path.read_text(encoding="utf-8").strip()
        actual = _sha256(path)
        if expected != actual:
            raise ValueError(f"{path} sha256 {actual} does not match recorded {expected}")
    return pd.read_csv(path, dtype={"SK_ID_CURR": np.int64, "fold": np.int64})


def folds_sha256(path: Path | str = FOLDS_PATH) -> str | None:
    path = Path(path)
    return _sha256(path) if path.is_file() else None


def ensure_folds_sha256(path: Path | str = FOLDS_PATH) -> str:
    """Create folds.csv if needed (from the raw CSV), verify it, and return its sha256."""
    load_folds(path, create=True)
    return _sha256(Path(path))


def check_split_config(n_splits: int, random_state: int) -> None:
    """The outer split is fixed by folds.csv; refuse configs that claim a different one."""
    if int(n_splits) != N_SPLITS or int(random_state) != RANDOM_STATE:
        raise ValueError(
            f"Outer CV is fixed to StratifiedKFold({N_SPLITS}, shuffle=True, "
            f"random_state={RANDOM_STATE}) via {FOLDS_PATH}; config asked for "
            f"n_splits={n_splits}, random_state={random_state}")


def fold_assignment(frame: pd.DataFrame, path: Path | str = FOLDS_PATH) -> np.ndarray:
    """Fold number (1..5) for every row of ``frame`` (joined on SK_ID_CURR)."""
    if "SK_ID_CURR" not in frame:
        raise KeyError("frame needs an SK_ID_CURR column to look up folds")
    table = load_folds(path).set_index("SK_ID_CURR")["fold"]
    ids = frame["SK_ID_CURR"].to_numpy(dtype=np.int64)
    fold = table.reindex(ids).to_numpy()
    if np.isnan(fold.astype(np.float64)).any():
        missing = int(np.isnan(fold.astype(np.float64)).sum())
        raise KeyError(f"{missing} SK_ID_CURR values are not in {path}")
    return fold.astype(np.int64)


def get_folds(frame: pd.DataFrame, y=None, path: Path | str = FOLDS_PATH):
    """List of (train_idx, valid_idx) positional indices for ``frame``.

    Works for the full training set and for stratified samples (the sample keeps its
    rows' fixed fold labels). Every train and validation part must contain both classes.
    """
    fold = fold_assignment(frame, path)
    if y is None:
        y = frame["TARGET"].to_numpy()
    y = np.asarray(y)
    positions = np.arange(len(frame))
    folds = []
    for number in range(1, N_SPLITS + 1):
        valid = positions[fold == number]
        train = positions[fold != number]
        if len(valid) == 0:
            raise AssertionError(f"fold {number} is empty for this frame")
        for part, label in ((train, "train"), (valid, "valid")):
            if len(np.unique(y[part])) < 2:
                raise AssertionError(f"fold {number} {label} part lacks one class")
        folds.append((train, valid))
    return folds
