"""U1 tuned LightGBM (optionally seed-bagged) through the Kaggle FoldPipeline path.

R1 (``run_experiments``) evaluated U1 out-of-fold but writes no Kaggle test predictions.
This module refits U1 on the same fixed folds with the same per-fold ``FoldFeatures``
(encoder + preprocessor fitted on outer-train rows only, identical to ``predict_kaggle``),
scores the outer-validation rows and the Kaggle test rows through one code path, and
writes validated submission files. Nothing is uploaded.

* ``--seeds 42`` reproduces R1's U1 protocol: TunedLightGBMClassifier(random_state=42,
  fold=k), so the inner early-stopping split uses seed 42 + k as in R1.
* ``--seeds 42 1 2 3 4`` also builds the seed-bagged U1 (U5): the mean of the per-seed
  probabilities. Every seed only ever sees the outer-train rows.
* ``--r1-oof`` (optional) prints a parity check between the seed-42 OOF and R1's U1 OOF.
  It is a diagnostic; it never changes what is written.
* No statistic of the test predictions influences any choice.
* ``--dedupe-missing`` (opt-in, default OFF) drops the preprocessing copy of each
  ``is_missing_<col>`` flag that ``data_loader`` already created. Output names gain a
  ``_dedupe`` suffix so these runs never overwrite or alias the reported U1 rows.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

from .folds import check_split_config, ensure_folds_sha256, get_folds
from .metrics import calculate_metrics, delong_test
from .predict_kaggle import (FoldFeatures, FoldPipeline, _aligned_features, _load_frames,
                             oof_ecdf, validate_submission)
from .results_log import RunContext, metrics_to_master
from .traditional_models import TunedLightGBMClassifier


def _feature_params(config, dedupe_missing=False):
    preprocessing = config.get("preprocessing", {})
    params = dict(
        random_state=int(config.get("random_state", 42)),
        scaling=str(preprocessing.get("scaling", "robust")),
        feature_selection=str(preprocessing.get("feature_selection", "importance_weighted")),
        top_k=int(config.get("weighting", {}).get("top_k", 40)),
        winsor_limits=tuple(preprocessing.get("winsor_limits", (0.01, 0.99))),
    )
    if dedupe_missing:
        # Only passed when ON, so default runs build exactly the pre-patch FoldFeatures.
        params["dedupe_missing_flags"] = True
    return params


def column_names(seeds, suffix=""):
    """OOF/test column per seed, plus the bag column when more than one seed is used."""
    names = [f"u1_seed{seed}{suffix}" for seed in seeds]
    if len(seeds) > 1:
        names.append(f"u1_bag{len(seeds)}{suffix}")
    return names


def submission_name(column):
    return f"sub_lightgbm_tuned_{column}.csv"


def parity_report(oof_frame, r1_path, column="u1_seed42"):
    """Compare a fresh U1 OOF with R1's U1 OOF on the same rows (diagnostic only)."""
    r1 = pd.read_csv(r1_path)
    merged = oof_frame[["SK_ID_CURR", "TARGET", "fold", column]].merge(
        r1.rename(columns={"PREDICTION": "r1"}), on="SK_ID_CURR", suffixes=("", "_r1"))
    if len(merged) != len(oof_frame):
        raise ValueError(f"R1 OOF covers {len(merged)} of {len(oof_frame)} rows")
    if not (merged["fold"].to_numpy() == merged["fold_r1"].to_numpy()).all():
        raise ValueError("Fold assignment differs from R1")
    test = delong_test(merged["TARGET"].to_numpy(), merged[column].to_numpy(),
                       merged["r1"].to_numpy())
    return {
        "rows": int(len(merged)),
        "pearson": float(np.corrcoef(merged[column], merged["r1"])[0, 1]),
        "max_abs_diff": float(np.abs(merged[column] - merged["r1"]).max()),
        "auroc_new": float(test["auc1"]), "auroc_r1": float(test["auc2"]),
        "delta": float(test["delta"]), "p": float(test["p"]),
    }


def run(seeds=(42,), sample_frac=1.0, config_path="config.yaml", smoke=False,
        n_jobs=-1, r1_oof=None, persist=True, train_frame=None, run_ctx=None,
        dedupe_missing=False):
    config = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    random_state = int(config.get("random_state", 42))
    check_split_config(int(config.get("n_splits", 5)), random_state)
    seeds = [int(seed) for seed in seeds]
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError(f"--seeds must be distinct and non-empty; got {seeds}")
    suffix = "_dedupe" if dedupe_missing else ""
    ctx = run_ctx or RunContext(
        "predict_kaggle_u1" + suffix, sample_frac=sample_frac, smoke=smoke,
        args={"seeds": seeds, "sample_frac": sample_frac, "config": config_path,
              "smoke": smoke, "n_jobs": n_jobs, "r1_oof": r1_oof, "persist": persist,
              "dedupe_missing": bool(dedupe_missing)},
        seed=random_state, folds_sha256=ensure_folds_sha256())
    print(f"U1 Kaggle run directory: {ctx.run_dir} (official={ctx.official})")

    train_frame, test_frame = _load_frames(train_frame, sample_frac)
    test_ids = test_frame["SK_ID_CURR"].to_numpy(copy=True)
    X_train, X_test = _aligned_features(train_frame, test_frame)
    y = train_frame["TARGET"].to_numpy(dtype=np.int32)
    folds = get_folds(train_frame, y)
    feature_params = _feature_params(config, dedupe_missing=dedupe_missing)

    columns = column_names(seeds, suffix)
    oof = {name: np.full(len(y), np.nan, dtype=np.float64) for name in columns}
    test_by_fold = {name: np.zeros((len(folds), len(test_ids)), dtype=np.float64)
                    for name in columns}
    fold_column = np.zeros(len(y), dtype=np.int32)
    metric_rows, fit_rows = [], []
    pipeline_dir = ctx.path("pipelines")
    if persist:
        pipeline_dir.mkdir(parents=True, exist_ok=True)

    for fold_number, (train, valid) in enumerate(tqdm(folds, desc="U1 outer folds",
                                                      unit="fold"), start=1):
        fold_column[valid] = fold_number
        start = time.perf_counter()
        features = FoldFeatures(**feature_params).fit(X_train.iloc[train], y[train])
        X_fit, fit_mask = features.transform_training(X_train.iloc[train])
        features.strip_training_cache()
        X_valid, valid_mask = features.transform(X_train.iloc[valid])
        X_test_fold, test_mask = features.transform(X_test)
        feature_seconds = time.perf_counter() - start

        valid_by_seed, test_by_seed = [], []
        for seed in seeds:
            model = TunedLightGBMClassifier(random_state=seed, fold=fold_number, n_jobs=n_jobs)
            if smoke:
                model.set_params(max_estimators=400, patience=50)
            pipeline = FoldPipeline(model, feature_params=feature_params)
            pipeline.fit_matrix(features, X_fit, fit_mask, y[train])
            p_valid = pipeline.predict_proba_matrix(X_valid, valid_mask)[:, 1].astype(np.float64)
            p_test = pipeline.predict_proba_matrix(X_test_fold, test_mask)[:, 1].astype(np.float64)
            if fold_number == 1 and seed == seeds[0]:
                direct = pipeline.predict_proba(X_train.iloc[valid])[:, 1]
                if not np.array_equal(direct.astype(np.float64), p_valid):
                    raise AssertionError("FoldPipeline raw-frame and cached-matrix scores differ")
            if not (np.isfinite(p_valid).all() and np.isfinite(p_test).all()):
                raise ValueError(f"seed {seed} fold {fold_number}: non-finite probabilities")
            name = f"u1_seed{seed}{suffix}"
            oof[name][valid] = p_valid
            test_by_fold[name][fold_number - 1] = p_test
            valid_by_seed.append(p_valid)
            test_by_seed.append(p_test)
            metrics = calculate_metrics(y[valid], p_valid)
            metric_rows.append({"model": name, "fold": fold_number, **metrics})
            fit_rows.append({"model": name, "fold": fold_number, "seed": seed,
                             "fit_seconds": pipeline.fit_seconds_,
                             "feature_seconds": feature_seconds, **model.fit_info_})
            tqdm.write(f"fold={fold_number} {name} AUROC={metrics['AUROC']:.4f} "
                       f"trees={model.refit_n_estimators_} fit={pipeline.fit_seconds_:.0f}s")
            if persist:
                joblib.dump(pipeline, pipeline_dir / f"{name}_fold{fold_number}.joblib", compress=3)
            del pipeline
        if len(seeds) > 1:
            name = columns[-1]
            oof[name][valid] = np.mean(valid_by_seed, axis=0)
            test_by_fold[name][fold_number - 1] = np.mean(test_by_seed, axis=0)
            metric_rows.append({"model": name, "fold": fold_number,
                                **calculate_metrics(y[valid], oof[name][valid])})

    summary = {"seeds": seeds, "columns": columns, "n_train": int(len(y)),
               "n_test": int(len(test_ids)), "dedupe_missing": bool(dedupe_missing)}
    oof_frame = pd.DataFrame({"SK_ID_CURR": train_frame["SK_ID_CURR"].to_numpy(),
                              "TARGET": y, "fold": fold_column, **oof})
    test_frame_out = pd.DataFrame({"SK_ID_CURR": test_ids})
    for name in columns:
        if not np.isfinite(oof[name]).all():
            raise ValueError(f"{name} OOF predictions are incomplete")
        pooled = calculate_metrics(y, oof[name])
        summary[f"oof_auroc_{name}"] = pooled["AUROC"]
        summary[f"oof_brier_{name}"] = pooled["Brier"]
        test_mean = test_by_fold[name].mean(axis=0)
        test_frame_out[name] = test_mean
        test_frame_out[f"{name}__oof_ecdf"] = oof_ecdf(oof[name], test_mean)
        ctx.log([ctx.master_row(
            exp_id=f"kaggle_{name}", model=f"kaggle_{name}", feature_set="kaggle_pipeline",
            external_sources="A,B,C", ablation_tag="kaggle_u1" + suffix, fold="all", n_rows=len(y),
            **metrics_to_master(pooled))])
    if len(seeds) > 1:
        bag, single = columns[-1], columns[0]
        summary["delong_bag_vs_first_seed"] = delong_test(y, oof[bag], oof[single])
    if r1_oof:
        summary["parity_vs_r1"] = parity_report(oof_frame, r1_oof, columns[0])
        print("Parity vs R1:", json.dumps(summary["parity_vs_r1"]))

    oof_frame.to_csv(ctx.path("kaggle_oof_predictions.csv"), index=False)
    test_frame_out.to_csv(ctx.path("kaggle_test_predictions.csv"), index=False)
    np.savez_compressed(ctx.path("kaggle_test_predictions_by_fold.npz"), **test_by_fold)
    pd.DataFrame(metric_rows).to_csv(ctx.path("kaggle_fold_metrics.csv"), index=False)
    pd.DataFrame(fit_rows).to_csv(ctx.path("fit_info.csv"), index=False)

    output_dir = ctx.path("submissions")
    output_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    for name in columns:
        filename = submission_name(name)
        submission = pd.DataFrame({"SK_ID_CURR": test_ids, "TARGET": test_frame_out[name]})
        try:
            validate_submission(submission, test_ids)
            submission.to_csv(output_dir / filename, index=False)
            validate_submission(pd.read_csv(output_dir / filename), test_ids)
        except ValueError as error:
            failures.append(f"{filename}: {error}")
            (output_dir / filename).unlink(missing_ok=True)
            continue
        ctx.publish(Path("submissions") / filename)
        print(f"Validated {output_dir / filename}")
    Path(ctx.path("summary.json")).write_text(json.dumps(summary, indent=2, default=float))
    if failures:
        raise ValueError("Submission validation failed: " + "; ".join(failures))
    return ctx.run_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--r1-oof", default=None,
                        help="R1 oof/lightgbm_tuned_u1_all_features.csv for a parity check")
    parser.add_argument("--no-persist", action="store_true", help="do not joblib-dump pipelines")
    parser.add_argument("--dedupe-missing", action="store_true",
                        help="skip preprocessing is_missing_X flags that data_loader already made")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return run(seeds=args.seeds, sample_frac=args.sample_frac, config_path=args.config,
               smoke=args.smoke, n_jobs=args.n_jobs, r1_oof=args.r1_oof,
               persist=not args.no_persist, dedupe_missing=args.dedupe_missing)


if __name__ == "__main__":
    # Same pickling rule as predict_kaggle: dispatch to the package module so persisted
    # pipelines reference src.predict_kaggle.FoldPipeline, not __main__.
    from src import predict_kaggle_u1 as _package_module

    _package_module.main()
