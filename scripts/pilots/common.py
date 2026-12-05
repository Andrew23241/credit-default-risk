"""Shared setup for Checkpoint C pilot studies (U1-U3, F1-F4, sanity checks).

Every pilot uses the same protocol so their numbers are comparable:
  * a stratified sample of application_train (default 20%) via ``load_application``;
  * the fixed outer folds from data/processed/folds.csv (``get_folds``), fold 1 by default;
  * a FoldCategoricalEncoder fitted on outer-train rows only (OOF target encodings for
    them), whose numeric output is fed to LightGBM directly (the E2 feature set);
  * outputs go to results/smoke/<stamp>_<name>/ (pilots are never official runs).

Encoded fold matrices are cached under results/smoke/_pilot_cache/ (atomic write) so that
several pilots can reuse one encoder fit. The cache key includes sample_frac, fold and the
folds.csv hash; delete the directory to force a rebuild.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_application, load_application_test  # noqa: E402
from src.external_data import add_external_features  # noqa: E402
from src.folds import ensure_folds_sha256, get_folds  # noqa: E402
from src.preprocessing import FoldCategoricalEncoder  # noqa: E402
from src.predict_kaggle import _features  # noqa: E402
from src.results_log import make_run_dir  # noqa: E402
from src.traditional_models import lightgbm  # noqa: E402

SEED = 42
CACHE_DIR = ROOT / "results" / "smoke" / "_pilot_cache"


def load_sample(sample_frac=0.2, with_test=False):
    """Return (frame, y, splits[, test_frame]) on the fixed folds."""
    frame = add_external_features(load_application(sample_frac=sample_frac))
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    splits = get_folds(frame, y)
    if with_test:
        return frame, y, splits, add_external_features(load_application_test())
    return frame, y, splits


def encoded_fold(frame, y, splits, fold=1, sample_frac=0.2, use_cache=True):
    """Encoder-only (E2-style) matrices for one outer fold, fitted on its outer-train rows.

    Returns dict(train, valid, names, train_idx, valid_idx, encode_seconds).
    """
    train_idx, valid_idx = splits[fold - 1]
    key = f"frac{sample_frac}_fold{fold}_{ensure_folds_sha256()[:12]}"
    path = CACHE_DIR / f"{key}.npz"
    if use_cache and path.exists():
        data = np.load(path, allow_pickle=False)
        return {"train": data["train"], "valid": data["valid"],
                "names": [str(n) for n in data["names"]],
                "train_idx": train_idx, "valid_idx": valid_idx,
                "encode_seconds": float(data["encode_seconds"])}
    X = _features(frame)
    start = time.perf_counter()
    enc = FoldCategoricalEncoder(n_splits=5, random_state=SEED).fit(X.iloc[train_idx], y[train_idx])
    train = enc.transform_training(X.iloc[train_idx]).astype(np.float32)
    valid = enc.transform(X.iloc[valid_idx]).astype(np.float32)
    seconds = time.perf_counter() - start
    train[~np.isfinite(train)] = np.nan
    valid[~np.isfinite(valid)] = np.nan
    names = np.asarray(enc.feature_names_out_, dtype=str)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, train=train, valid=valid, names=names, encode_seconds=seconds)
        os.replace(tmp, path)
    return {"train": train, "valid": valid, "names": list(names),
            "train_idx": train_idx, "valid_idx": valid_idx, "encode_seconds": seconds}


def baseline_lgbm(n_jobs=4, **overrides):
    """The project's current LightGBM configuration (src/traditional_models.lightgbm)."""
    model = lightgbm(SEED)
    model.set_params(n_jobs=n_jobs, **overrides)
    return model


def pilot_run_dir(name, sample_frac=0.2, args=None):
    return make_run_dir(f"pilot_{name}", sample_frac=sample_frac, smoke=True,
                        args=args or {}, folds_sha256=ensure_folds_sha256(), seed=SEED)


def write_summary(run_dir, summary):
    path = Path(run_dir) / "summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))
    return path
