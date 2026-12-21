"""Cache the U1 fold matrices (FoldFeatures fitted on outer-train rows only) for fast experiments.

Exactly the U1 path of src/predict_kaggle_u1.run: _load_frames -> _aligned_features ->
FoldFeatures(**_feature_params(config)).fit(outer-train) -> transform_training / transform.
Writes results/push/cache/fold{k}_{fit,valid,test}.npy (float32), meta.json (feature names,
SK_ID_CURR order, folds sha). Label use: only outer-train labels of each fold (as in U1).

Usage: python -m scripts.push.cache_folds --folds 1 2 3 4 5 --n-jobs 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.folds import ensure_folds_sha256, get_folds  # noqa: E402
from src.predict_kaggle import FoldFeatures, _aligned_features, _load_frames  # noqa: E402
from src.predict_kaggle_u1 import _feature_params  # noqa: E402

OUT = ROOT / "results" / "push" / "cache"


def one_fold(k, X_train, X_test, y, train, valid, params):
    t0 = time.perf_counter()
    feats = FoldFeatures(**params).fit(X_train.iloc[train], y[train])
    X_fit, _ = feats.transform_training(X_train.iloc[train])
    feats.strip_training_cache()
    X_valid, _ = feats.transform(X_train.iloc[valid])
    X_test_k, _ = feats.transform(X_test)
    for name, M in (("fit", X_fit), ("valid", X_valid), ("test", X_test_k)):
        np.save(OUT / f"fold{k}_{name}.npy", np.asarray(M, dtype=np.float32))
    width = np.asarray(X_fit).shape[1]
    names = [f"f{i}" for i in range(width)]
    for src in (feats.preprocessor_, feats.encoder_):
        cand = list(getattr(src, "feature_names_out_", []) or [])
        if len(cand) == width:
            names = cand
            break
    (OUT / f"fold{k}_names.json").write_text(json.dumps(names), encoding="utf-8")
    return k, np.asarray(X_fit).shape, time.perf_counter() - t0


def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path("config.yaml").read_text())
    train_frame, test_frame = _load_frames(None, 1.0)
    X_train, X_test = _aligned_features(train_frame, test_frame)
    y = train_frame["TARGET"].to_numpy(dtype=np.int32)
    folds = get_folds(train_frame, y)
    meta = {"folds_sha256": ensure_folds_sha256(),
            "train_ids": train_frame["SK_ID_CURR"].astype(int).tolist(),
            "test_ids": test_frame["SK_ID_CURR"].astype(int).tolist(),
            "y": y.tolist(),
            "folds": [{"train": tr.tolist(), "valid": va.tolist()} for tr, va in folds],
            "feature_params": {k: list(v) if isinstance(v, tuple) else v
                               for k, v in _feature_params(config).items()}}
    (OUT / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print("frames loaded; caching folds", a.folds, flush=True)
    res = Parallel(n_jobs=a.n_jobs, backend="loky")(
        delayed(one_fold)(k, X_train, X_test, y, *folds[k - 1], _feature_params(config))
        for k in a.folds)
    for k, shape, sec in res:
        print(f"fold {k}: fit matrix {shape}, {sec:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--n-jobs", type=int, default=2)
    main(p.parse_args())
