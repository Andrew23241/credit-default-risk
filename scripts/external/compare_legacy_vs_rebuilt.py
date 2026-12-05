"""Legacy-vs-rebuilt external-data comparison (Track A, step A8). PLANNED: the full run is
started by the orchestrator after the Checkpoint C pilots finish; until then only smoke
runs (results/smoke/) exist and their numbers are NOT results.

Design (one controlled factor: the external feature block):
  arms
    I   internal only           add_external_features(sources=())   (keeps internal ext_source_*)
    L   internal + legacy A,B,C  add_external_features(sources=("A","B","C"))
    R   internal + rebuilt       I  + every ext2_ column of data/external/features/external_features_train.parquet
    Ro  internal + rebuilt occ.  I  + ext2_ columns except the scenario column ext2_scn_*
  shared protocol
    * fixed outer folds data/processed/folds.csv (get_folds), same rows for every arm
    * FoldCategoricalEncoder fitted on outer-train rows only (E2-style matrices, as the pilots)
    * the project LightGBM (src.traditional_models.lightgbm, seed 42), n_jobs from --n-jobs
    * pooled out-of-fold predictions; AUROC/PR-AUC/Brier/KS via src.metrics.calculate_metrics;
      paired DeLong tests R-I, Ro-I, L-I, R-L on the same rows
  no Kaggle LB, no test-set statistic, no threshold tuning.

Commands:
    smoke (fast, results/smoke/):
        .venv/Scripts/python.exe scripts/external/compare_legacy_vs_rebuilt.py --sample-frac 0.02 --folds 1 --n-jobs 2
    full (orchestrator, after the pilots; results/runs/ because sample_frac=1 and not --smoke):
        .venv/Scripts/python.exe scripts/external/compare_legacy_vs_rebuilt.py --sample-frac 1.0 --folds 1 2 3 4 5 --n-jobs 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_application  # noqa: E402
from src.external_data import add_external_features  # noqa: E402
from src.folds import ensure_folds_sha256, get_folds  # noqa: E402
from src.metrics import calculate_metrics, delong_test  # noqa: E402
from src.predict_kaggle import _features  # noqa: E402
from src.preprocessing import FoldCategoricalEncoder  # noqa: E402
from src.results_log import make_run_dir  # noqa: E402
from src.traditional_models import lightgbm  # noqa: E402

SEED = 42
FEATURES = ROOT / "data" / "external" / "features" / "external_features_train.parquet"
PAIRS = [("R", "I"), ("Ro", "I"), ("L", "I"), ("R", "L")]


def arms(base: pd.DataFrame) -> dict[str, pd.DataFrame]:
    internal = add_external_features(base.copy(), sources=())
    legacy = add_external_features(base.copy(), sources=("A", "B", "C"))
    ext2 = pd.read_parquet(FEATURES)
    merged = internal.merge(ext2, on="SK_ID_CURR", how="left", validate="one_to_one")
    if len(merged) != len(internal) or not (merged["SK_ID_CURR"].to_numpy() == internal["SK_ID_CURR"].to_numpy()).all():
        raise ValueError("ext2 merge changed rows or order")
    scen = [c for c in ext2.columns if c.startswith("ext2_scn_")]
    return {"I": internal, "L": legacy, "R": merged, "Ro": merged.drop(columns=scen)}


def run_arm(frame: pd.DataFrame, y: np.ndarray, splits, folds, n_jobs: int):
    X = _features(frame)
    oof = np.full(len(y), np.nan)
    names = None
    for f in folds:
        tr, va = splits[f - 1]
        enc = FoldCategoricalEncoder(n_splits=5, random_state=SEED).fit(X.iloc[tr], y[tr])
        Xt = enc.transform_training(X.iloc[tr]).astype(np.float32)
        Xv = enc.transform(X.iloc[va]).astype(np.float32)
        Xt[~np.isfinite(Xt)] = np.nan
        Xv[~np.isfinite(Xv)] = np.nan
        model = lightgbm(SEED)
        model.set_params(n_jobs=n_jobs)
        model.fit(Xt, y[tr])
        oof[va] = model.predict_proba(Xv)[:, 1]
        names = enc.feature_names_out_
    return oof, list(names)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample-frac", type=float, default=0.02)
    ap.add_argument("--folds", type=int, nargs="+", default=[1])
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if not FEATURES.exists():
        raise FileNotFoundError(f"{FEATURES} missing: run scripts/build_external_features.py first")
    run_dir = make_run_dir("external_legacy_vs_rebuilt", sample_frac=a.sample_frac, smoke=a.smoke,
                           args=vars(a), folds_sha256=ensure_folds_sha256(), seed=SEED)
    print(f"run dir: {run_dir}")
    base = load_application(sample_frac=a.sample_frac)
    y = base["TARGET"].to_numpy(dtype=np.int32)
    splits = get_folds(base, y)
    frames = arms(base)
    rows_mask = np.zeros(len(y), dtype=bool)
    for f in a.folds:
        rows_mask[splits[f - 1][1]] = True
    preds, summary = {}, {"arms": {}, "pairs": {}, "folds": a.folds, "sample_frac": a.sample_frac,
                          "n_rows_evaluated": int(rows_mask.sum())}
    for name, fr in frames.items():
        t0 = time.perf_counter()
        oof, names = run_arm(fr, y, splits, a.folds, a.n_jobs)
        preds[name] = oof
        m = calculate_metrics(y[rows_mask], oof[rows_mask])
        summary["arms"][name] = {"metrics": m, "n_features": len(names),
                                 "ext2_features": [n for n in names if n.startswith("ext2_")],
                                 "legacy_ext_features": [n for n in names if n.startswith("ext_") and not n.startswith("ext_source")],
                                 "seconds": round(time.perf_counter() - t0, 1)}
        print(f"{name}: AUROC {m['AUROC']:.4f}  n_features {len(names)}  {summary['arms'][name]['seconds']} s")
    for p1, p2 in PAIRS:
        summary["pairs"][f"{p1}-{p2}"] = delong_test(y[rows_mask], preds[p1][rows_mask], preds[p2][rows_mask])
    pd.DataFrame({"SK_ID_CURR": base["SK_ID_CURR"].to_numpy(), "TARGET": y,
                  **{f"oof_{k}": v for k, v in preds.items()}}).to_csv(run_dir / "oof_predictions.csv", index=False)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary["pairs"], indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
