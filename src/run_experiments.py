"""Leak-free stratified cross-validation benchmark for the full repository suite."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

from .data_loader import load_application
from .external_data import add_external_features
from .folds import check_split_config, ensure_folds_sha256, get_folds
from .metrics import calculate_metrics, choose_threshold, subgroup_metrics, threshold_metrics
from .preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor
from .results_log import RunContext, metrics_to_master, slugify
from .prototype_model import BalancedPrototypeClassifier, DualManifoldPrototypeClassifier, MissingAwareKNNClassifier
from .traditional_models import (HybridPrototypeGBDTClassifier, TunedLightGBMClassifier,
                                 catboost, lightgbm, logistic, tuned_lightgbm, xgboost)

# Suites selectable with --suites (comma list). "all" = every suite, the historical behaviour.
#   baselines  : LR / LightGBM / XGBoost / CatBoost / LightGBM tuned (U1) x feature tiers  [R1]
#   prototypes : Balanced Prototype metric/mode ablation + prototype feature tiers        [R2]
#   knn        : Missing-Aware k-NN benchmark                                              [R2]
#   proposed   : Dual-Manifold Prototype + Hybrid Prototype-GBDT stack                    [R2/R6]
#   external   : LightGBM external-source ablation (A/B/C via add_external_features)
#   export     : processed-dataset export + README + run_summary (writes data/processed
#                for official runs)
#   kaggle     : predict_kaggle (R6; normally launched separately)
SUITES = ("baselines", "prototypes", "knn", "proposed", "external", "export", "kaggle")
U1_LABEL = "LightGBM tuned (U1)"
MASTER_LOCK = Path("results") / ".results_master.lock"


def numeric_features(frame):
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    X = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore").copy()
    numeric = X.select_dtypes(include=[np.number]).columns
    X[numeric] = X[numeric].replace([np.inf, -np.inf], np.nan)
    for column in numeric:
        X[column] = X[column].astype(
            np.int32 if pd.api.types.is_integer_dtype(X[column]) else np.float32
        )
    return X, y


def append_result(rows, name, suite, y, prob, fit_seconds, infer_seconds, fold_metrics,
                  ctx=None, feature_set=None, external_sources="A,B,C", ablation_tag="",
                  n_features=None, n_prototypes=None):
    """Aggregate fold metrics; write per-fold rows into the run dir and results_master.

    Without ``ctx`` nothing is written to disk (smoke-safe default).
    """
    row = {"model": name, "suite": suite,
           "Fit_seconds_mean": float(fit_seconds.mean()),
           "Fit_seconds_std": float(fit_seconds.std(ddof=1) if len(fit_seconds) > 1 else 0),
           "Inference_seconds_mean": float(infer_seconds.mean()),
           "Inference_seconds_std": float(infer_seconds.std(ddof=1) if len(infer_seconds) > 1 else 0)}
    overall = calculate_metrics(y, prob)
    for metric in ("AUROC", "Gini", "PR-AUC", "Brier", "KS", "ECE",
                   "F1", "Sensitivity", "Specificity", "threshold"):
        if not fold_metrics or metric not in fold_metrics[0]:
            continue
        values = np.asarray([m[metric] for m in fold_metrics], dtype=np.float64)
        row[f"{metric}_mean"] = float(values.mean())
        row[f"{metric}_std"] = float(values.std(ddof=1) if len(values) > 1 else 0)
    rows.append(row)
    if ctx is None:
        return pd.DataFrame(rows)
    fold_path = ctx.path("fold_metrics.csv")
    fold_rows = []
    for fold, metrics in enumerate(fold_metrics, start=1):
        fold_rows.append({
            "model": name, "suite": suite, "fold": fold,
            **metrics,
            "Fit_seconds": float(fit_seconds[fold - 1]),
            "Inference_seconds": float(infer_seconds[fold - 1]),
        })
    pd.DataFrame(fold_rows).to_csv(
        fold_path, mode="a", header=not fold_path.exists() or fold_path.stat().st_size == 0,
        index=False,
    )
    ctx.publish("fold_metrics.csv", _legacy_name(ctx, "fold_metrics.csv"))
    common = dict(exp_id=slugify(name), model=name, feature_set=feature_set or suite,
                  external_sources=external_sources, ablation_tag=ablation_tag or suite,
                  n_features=n_features, n_prototypes=n_prototypes)
    master_rows = []
    for fold, metrics in enumerate(fold_metrics, start=1):
        master_rows.append(ctx.master_row(
            **common, fold=fold, train_time_s=float(fit_seconds[fold - 1]),
            n_rows=metrics.get("n_rows"),
            threshold_rule=metrics.get("threshold_rule"),
            threshold_source=metrics.get("threshold_source"),
            **metrics_to_master(metrics)))
    master_rows.append(ctx.master_row(
        **common, fold="all", train_time_s=float(np.sum(fit_seconds)), n_rows=len(y),
        threshold_rule=fold_metrics[0].get("threshold_rule") if fold_metrics else None,
        threshold_source=fold_metrics[0].get("threshold_source") if fold_metrics else None,
        **metrics_to_master(_summary_metrics(y, prob, fold_metrics))))
    log_master_locked(ctx, master_rows)
    return pd.DataFrame(rows)


def _legacy_name(ctx, filename):
    """Legacy publish name: unchanged for an all-suite run, suite-tagged otherwise, so
    parallel jobs with different --suites never overwrite each other's results/*.csv."""
    suffix = getattr(ctx, "legacy_suffix", "")
    if not suffix:
        return filename
    stem, dot, ext = filename.rpartition(".")
    return f"{stem}{suffix}.{ext}" if dot else f"{filename}{suffix}"


def log_master_locked(ctx, rows, lock_path=None, timeout_s=600.0, stale_s=600.0):
    """Append rows to results_master under an exclusive lock file.

    A per-run copy (``<run_dir>/results_master_rows.csv``) is always written first, so the
    rows can be re-merged if a shared append ever fails. The lock (O_CREAT|O_EXCL) serialises
    concurrent run_experiments jobs; a lock older than ``stale_s`` is treated as abandoned.
    """
    from .results_log import MASTER_COLUMNS

    rows = list(rows)
    local = ctx.path("results_master_rows.csv")
    pd.DataFrame([{c: r.get(c) for c in MASTER_COLUMNS} for r in rows],
                 columns=MASTER_COLUMNS).to_csv(
        local, mode="a", header=not local.exists() or local.stat().st_size == 0, index=False)
    lock_path = Path(lock_path) if lock_path is not None else ctx.root / MASTER_LOCK.name
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    handle = None
    while handle is None:
        try:
            handle = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > stale_s:
                    lock_path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"could not acquire {lock_path}; rows kept in {local}")
            time.sleep(0.2)
    try:
        os.write(handle, f"{os.getpid()} {ctx.run_id}".encode())
        return ctx.log(rows)
    finally:
        os.close(handle)
        lock_path.unlink(missing_ok=True)


def _summary_metrics(y, prob, fold_metrics):
    """Pooled-OOF ranking metrics; threshold metrics from summed per-fold confusion counts
    (each fold used its own training-fold threshold, so no single threshold is reported)."""
    summary = calculate_metrics(y, prob)
    if fold_metrics and all(key in fold_metrics[0] for key in ("TP", "FP", "TN", "FN")):
        tp, fp, tn, fn = (sum(m[key] for m in fold_metrics) for key in ("TP", "FP", "TN", "FN"))
        summary["Sensitivity"] = tp / (tp + fn) if tp + fn else float("nan")
        summary["Specificity"] = tn / (tn + fp) if tn + fp else float("nan")
        summary["F1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return summary


def prepare_fold_preprocessors(X, y, folds, scaling="robust", top_k=None,
                               fold_encoders=None):
    preprocessors = []
    for fold_number, (train, _) in enumerate(tqdm(
        folds, desc="Preprocessing folds", unit="fold", leave=False,
    )):
        encoder = (fold_encoders[fold_number] if fold_encoders is not None
                   else FoldCategoricalEncoder().fit(X.iloc[train], y[train]))
        preprocessor = LeakFreePreprocessor(
            scaling=scaling,
            feature_selection="top_k" if top_k is not None else "importance_weighted",
            top_k=top_k or 40,
            feature_names=encoder.feature_names_out_,
        ).fit(encoder.transform_training(X.iloc[train]), y[train])
        preprocessors.append((encoder, preprocessor))
    return preprocessors


def _set_fold(model, fold_number):
    """U1 tuned LightGBM seeds its inner early-stopping split with random_state + fold."""
    if isinstance(model, TunedLightGBMClassifier):
        model.set_params(fold=int(fold_number))
    return model


def _inner_threshold(factory, weights, Xt, y_train, rule="f1", holdout=0.2, seed=42,
                     fold_number=None):
    """Choose a decision threshold using only the outer-training fold.

    A clone of the model is fitted on a stratified (1 - holdout) share of the outer-train rows
    and scored on the remaining inner holdout; the threshold maximising ``rule`` there is then
    applied unchanged to the outer validation fold. The outer validation rows are never used.
    """
    from sklearn.model_selection import train_test_split

    inner_fit, inner_hold = train_test_split(
        np.arange(len(y_train)), test_size=holdout, stratify=y_train, random_state=seed,
    )
    clone = factory(weights)
    if fold_number is not None:
        _set_fold(clone, fold_number)
    clone.fit(Xt[inner_fit], y_train[inner_fit])
    inner_prob = clone.predict_proba(Xt[inner_hold])[:, 1]
    return choose_threshold(y_train[inner_hold], inner_prob, rule=rule)


def evaluate(X, y, folds, factory, scaling="robust", top_k=None, missing_aware=False,
             fold_preprocessors=None, model_label=None, threshold_rule="f1",
             threshold_holdout=0.2, fit_info=None):
    """Outer-fold CV. ``fit_info`` (optional list) collects per-fold ``model.fit_info_``
    (e.g. best_iteration of the U1 tuned LightGBM); the return value is unchanged."""
    oof = np.zeros(len(y), dtype=np.float32)
    fold_metrics, fit_times, infer_times = [], [], []
    fold_progress = tqdm(
        enumerate(folds, start=1), total=len(folds),
        desc=f"{model_label or 'CV'} folds", unit="fold", leave=False,
    )
    for fold_number, (train, test) in fold_progress:
        if fold_preprocessors is not None:
            encoder, preprocessor = fold_preprocessors[fold_number - 1]
            train_features = encoder.transform_training(X.iloc[train])
            validation_features = encoder.transform(X.iloc[test])
        else:
            encoder = FoldCategoricalEncoder().fit(X.iloc[train], y[train])
            train_features = encoder.transform_training(X.iloc[train])
            validation_features = encoder.transform(X.iloc[test])
            preprocessor = LeakFreePreprocessor(
                            scaling=scaling,
                            feature_selection="top_k" if top_k is not None else "importance_weighted",
                            top_k=top_k or 40,
                            feature_names=encoder.feature_names_out_,
                        ).fit(train_features, y[train])
        Xt, train_mask = preprocessor.transform_with_mask(train_features)
        Xv, test_mask = preprocessor.transform_with_mask(validation_features)
        Xt = Xt.astype(np.float32)
        Xv = Xv.astype(np.float32)
        if missing_aware:
            Xt[train_mask == 0] = np.nan
            Xv[test_mask == 0] = np.nan
        weights = preprocessor.weights_.astype(np.float32)
        model = _set_fold(factory(weights), fold_number)
        start = time.perf_counter(); model.fit(Xt, y[train]); fit_times.append(time.perf_counter() - start)
        if fit_info is not None and getattr(model, "fit_info_", None) is not None:
            fit_info.append({"fold": fold_number, **model.fit_info_})
        start = time.perf_counter(); prob = model.predict_proba(Xv)[:, 1].astype(np.float32); infer_times.append(time.perf_counter() - start)
        oof[test] = prob
        fold_result = calculate_metrics(y[test], prob)
        if threshold_rule:
            threshold = _inner_threshold(factory, weights, Xt, y[train], rule=threshold_rule,
                                         holdout=threshold_holdout, fold_number=fold_number)
            fold_result.update(threshold_metrics(y[test], prob, threshold))
            fold_result["threshold_rule"] = threshold_rule
            fold_result["threshold_source"] = f"inner_holdout_{threshold_holdout:g}_of_outer_train"
        fold_metrics.append(fold_result)
        fold_progress.set_postfix(
            fold=fold_number, model=model_label or getattr(factory, "__name__", "model"),
            AUROC=f"{fold_result['AUROC']:.4f}", Brier=f"{fold_result['Brier']:.4f}",
        )
    return oof, fold_metrics, np.asarray(fit_times), np.asarray(infer_times)


def legacy_oof_name(name):
    return name.lower().replace(' ', '_').replace('/', '_')


def save_oof(frame, name, oof, ctx=None, folds=None):
    """Save OOF predictions to <run_dir>/oof/<exp_id>.csv and publish them to
    results/oof_predictions/ only for official full runs. No-op without ``ctx``."""
    if ctx is None:
        return None
    data = {"SK_ID_CURR": frame["SK_ID_CURR"].to_numpy(),
            "TARGET": oof * 0 + frame["TARGET"].to_numpy(), "PREDICTION": oof}
    if folds is not None:
        fold_column = np.zeros(len(oof), dtype=np.int32)
        for number, (_, valid) in enumerate(folds, start=1):
            fold_column[valid] = number
        data["fold"] = fold_column
    path = ctx.oof_path(name)
    pd.DataFrame(data).to_csv(path, index=False)
    write_subgroups(ctx, frame, name, oof, data.get("fold"))
    ctx.publish(path.relative_to(ctx.run_dir),
                Path("oof_predictions") / f"{legacy_oof_name(name)}.csv")
    return path


def write_subgroups(ctx, frame, name, oof, fold_ids=None, column="NAME_CONTRACT_TYPE"):
    """Append Cash loans / Revolving loans (``column`` of the raw frame, row-aligned with
    ``oof``) AUROC, n and default rate to <run_dir>/subgroup_metrics.csv."""
    if ctx is None or column not in frame:
        return None
    rows = subgroup_metrics(frame["TARGET"].to_numpy(), oof, frame[column].to_numpy(),
                            fold_ids=fold_ids)
    path = ctx.path("subgroup_metrics.csv")
    columns = ["model", "subgroup_column", "subgroup", "n", "n_default", "default_rate",
               "AUROC", "AUROC_fold_mean", "AUROC_fold_std", "n_folds_scored"]
    pd.DataFrame([{"model": name, "subgroup_column": column, **row} for row in rows],
                 columns=columns).to_csv(
        path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)
    ctx.publish("subgroup_metrics.csv", _legacy_name(ctx, "subgroup_metrics.csv"))
    return path


def write_fit_info(ctx, name, fit_info):
    """Append per-fold fit diagnostics (U1 best_iteration etc.) to <run_dir>/fit_info.csv."""
    if ctx is None or not fit_info:
        return None
    path = ctx.path("fit_info.csv")
    columns = ["model", "fold", "best_iteration", "refit_n_estimators", "inner_auc",
               "inner_auc_curve_argmax", "es_metrics_tracked", "inner_split_seed",
               "inner_fit_rows", "inner_holdout_rows"]
    pd.DataFrame([{"model": name, **row} for row in fit_info], columns=columns).to_csv(
        path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)
    ctx.publish("fit_info.csv", _legacy_name(ctx, "fit_info.csv"))
    return path


def write_comparisons(ctx, rows):
    pd.DataFrame(rows).to_csv(ctx.path("all_comparisons.csv"), index=False)
    ctx.publish("all_comparisons.csv", _legacy_name(ctx, "all_comparisons.csv"))


def write_processed_readme(processed, processed_dir="data/processed"):
    processed_dir = Path(processed_dir)
    application_description = {}
    description_path = Path("data/raw/HomeCredit_columns_description.csv")
    if description_path.is_file():
        descriptions = pd.read_csv(description_path, encoding="latin1")
        descriptions = descriptions.loc[
            descriptions["Table"].astype(str).str.startswith("application_"),
            ["Row", "Description"],
        ].drop_duplicates("Row")
        application_description = descriptions.set_index("Row")["Description"].astype(str).to_dict()

    relational_columns = [c for c in processed.columns if c.startswith(
        ("bureau_", "previous_", "pos_", "installment_", "card_"))]
    external_columns = [c for c in processed.columns if c.startswith("ext_") or c in {
        "applicant_income_to_ext_occ_ratio", "ext_source_mean_x_occ_wage_ratio",
        "net_disposable_income_after_col", "annuity_to_net_disposable_income"}]
    base_columns = [c for c in processed.columns if c not in relational_columns + external_columns]
    relational_descriptions = {
        "bureau_credit_count": "Count of historical bureau credit records.",
        "bureau_debt": "Sum of reported bureau credit debt.",
        "bureau_credit_limit": "Sum of bureau credit limits.",
        "bureau_overdue_count": "Count of bureau records with overdue days greater than zero.",
        "bureau_debt_to_credit": "Aggregated bureau debt divided by aggregated credit limit.",
        "bureau_balance_months": "Count of monthly bureau-balance records across applicant accounts.",
        "bureau_balance_closed": "Count of bureau-balance records with closed status.",
        "bureau_balance_dpd": "Count of bureau-balance records with delinquency status 1-5.",
        "previous_application_count": "Count of prior applications.",
        "previous_approved_count": "Count of approved prior applications.",
        "previous_refused_count": "Count of refused prior applications.",
        "previous_credit_mean": "Mean credit amount across prior applications.",
        "previous_annuity_mean": "Mean annuity across prior applications.",
        "previous_days_decision_mean": "Mean days from prior application decision to current application.",
        "pos_completed_count": "Count of completed POS/CASH contracts.",
        "pos_dpd_mean": "Mean POS/CASH delinquency days.",
        "pos_dpd_def_mean": "Mean POS/CASH delinquency days excluding grace periods.",
        "installment_payment_ratio_mean": "Mean installment amount paid divided by amount due.",
        "installment_dpd_mean": "Mean positive days-past-due across installments.",
        "installment_late_count": "Count of late installment payments.",
        "card_utilization_mean": "Mean credit-card balance divided by actual credit limit.",
        "card_drawings_mean": "Mean current credit-card drawings.",
        "card_dpd_mean": "Mean credit-card delinquency days.",
    }
    external_descriptions = {
        "ext_cpi_mean": "Pooled World Bank 2010-2018 CPI mean broadcast to applicants; no country key is available.",
        "ext_cpi_volatility": "Pooled World Bank CPI standard deviation broadcast to applicants; no country key is available.",
        "ext_macro_stress_index": "Sum of the CPI mean and CPI volatility proxy.",
        "ext_occ_wage_index": "Pooled ILOSTAT total-sex hourly earnings by skill level mapped to OCCUPATION_TYPE keywords.",
        "ext_occ_wage_volatility": "Pooled ILOSTAT country/local-currency earnings dispersion by mapped occupation skill level.",
        "applicant_income_to_ext_occ_ratio": "Applicant annual income divided by the mapped ILOSTAT occupation-wage proxy.",
        "ext_oecd_annual_wage_benchmark": "Pooled OECD annual-wage benchmark broadcast to applicants; no country key is available.",
        "net_disposable_income_after_col": "Income less annuity and the pooled OECD annual-wage proxy.",
        "ext_source_mean_x_occ_wage_ratio": "EXT_SOURCE mean multiplied by applicant income-to-occupation wage ratio.",
        "annuity_to_net_disposable_income": "Loan annuity divided by estimated net disposable income.",
    }
    application_descriptions = {
        "annuity_to_income": "AMT_ANNUITY divided by AMT_INCOME_TOTAL.",
        "credit_to_income": "AMT_CREDIT divided by AMT_INCOME_TOTAL.",
        "ext_source_mean": "Row mean of EXT_SOURCE_1, EXT_SOURCE_2, and EXT_SOURCE_3.",
        "ext_source_min": "Row minimum of EXT_SOURCE_1, EXT_SOURCE_2, and EXT_SOURCE_3.",
    }

    def entries(columns, descriptions):
        lines = []
        for column in columns:
            description = descriptions.get(column)
            if description is None:
                description = application_descriptions.get(
                    column,
                    application_description.get(
                        column,
                        "Binary indicator: 1 if the corresponding application field is missing, else 0."
                        if column.startswith("is_missing_")
                        else "Application field or engineered application feature.",
                    ),
                )
            lines.append(f"  {column}: {description}")
        return lines

    target_distribution = processed["TARGET"].value_counts(normalize=True).sort_index()
    readme = [
        "HOME CREDIT PREPROCESSED DATASET", "",
        "Files: home_credit_preprocessed_with_external.csv and home_credit_preprocessed_with_external.parquet",
        f"Rows: {len(processed)}", f"Columns: {processed.shape[1]}",
        f"Target distribution: TARGET=0 {target_distribution.get(0, 0):.3%}; TARGET=1 {target_distribution.get(1, 0):.3%}",
        "One row per SK_ID_CURR; TARGET is the binary default label.", "",
        "MISSINGNESS AND MODEL PREPROCESSING",
        "Raw fields remain missing in these portable exports. Binary is_missing_* flags are included for informative application and occupation fields.",
        "For each stratified CV fold, percentile clipping [1%, 99%], median imputation, RobustScaler/QuantileTransformer, MI + LightGBM-gain ranking, and probability calibration are fit using training-fold data only.",
        "Prototype distance methods receive the training-derived observed-feature mask; they do not treat imputed values as observed.", "",
        f"(a) application_train and derived application features ({len(base_columns)} columns):",
        *entries(base_columns, {}), "",
        f"(b) six relational-table aggregates ({len(relational_columns)} columns):",
        *entries(relational_columns, relational_descriptions), "",
        f"(c) external data and interactions ({len(external_columns)} columns):",
        *entries(external_columns, external_descriptions), "",
        "EXTERNAL SOURCES, ORIGINAL FILENAMES, AND MAPPINGS",
        "world_bank_macro_cpi.csv (original API_FP.CPI.TOTL.ZG_DS2_en_csv_v2_64135.csv): pooled CPI summary for 2010-2018 broadcast to applicants; no Home Credit country key is available.",
        "ilostat_occupational_wages.csv (original EAR_EHRA_SEX_OCU_NB_M-20261201T0657.csv): total-sex earnings medians/dispersion for ILOSTAT high, medium, and low skill levels mapped to OCCUPATION_TYPE keywords; country/local-currency observations are pooled.",
        "oecd_regional_annual_wages.csv (original OECD.ELS.SAE,DSD_EARNINGS@AV_AN_WAGE,,complete,2026-12-01 06-58-56.csv): pooled OECD annual-wage benchmark broadcast to applicants; no Home Credit country key is available, so this is not a regional join.",
        "FAO_CP.csv was not supplied; optional FAOSTAT consumer price data: https://www.fao.org/faostat/en/#data/CP.",
        "Kaggle Home Credit: https://www.kaggle.com/c/home-credit-default-risk",
        "World Bank CPI: https://data.worldbank.org/indicator/FP.CPI.TOTL.ZG",
        "ILOSTAT: https://ilostat.ilo.org/data/",
        "OECD Data Explorer: https://data-explorer.oecd.org/", "",
        "USAGE: CSV is portable; Parquet supports faster columnar reads. Exclude SK_ID_CURR and TARGET from model inputs.",
    ]
    (processed_dir / "README_dataset.txt").write_text("\n".join(readme), encoding="utf-8")


def run(args):
    config = yaml.safe_load(Path(args.config).read_text()) if Path(args.config).exists() else {}
    random_state = int(config.get("random_state", 42)); n_splits = int(config.get("n_splits", 5))
    base_frame = load_application(sample_frac=args.sample_frac)
    frame = add_external_features(base_frame.copy())
    X, y = numeric_features(frame)
    if len(np.unique(y)) < 2:
        raise RuntimeError("Target contains fewer than two classes")
    for column in X.select_dtypes(include=[np.number]).columns:
        X[column] = X[column].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    check_split_config(n_splits, random_state)
    folds_hash = ensure_folds_sha256()
    folds = get_folds(frame, y)  # fixed data/processed/folds.csv joined on SK_ID_CURR
    fold_encoders = []
    for fold_number, (train, _) in enumerate(tqdm(
        folds, desc="OOF categorical encodings", unit="fold", leave=False,
    )):
        fold_encoders.append(FoldCategoricalEncoder().fit(X.iloc[train], y[train]))
    suites = parse_suites(getattr(args, "suites", "all"))
    all_suites = set(suites) == set(SUITES)
    n_jobs = int(getattr(args, "n_jobs", -1) or -1)
    exp_name = "run_experiments" if all_suites else "run_experiments_" + "_".join(suites)
    ctx = RunContext(exp_name, sample_frac=args.sample_frac, smoke=args.smoke,
                     args=args, seed=random_state, folds_sha256=folds_hash)
    # Suite-tagged legacy publish names so parallel jobs never overwrite each other.
    ctx.legacy_suffix = "" if all_suites else "_" + "_".join(suites)
    print(f"Run directory: {ctx.run_dir} (official={ctx.official}) suites={','.join(suites)} "
          f"n_jobs={n_jobs}")
    rows = []
    base_preprocessors = {}

    def prepared_base(tier):
        key = "all" if tier is None else str(tier)
        if key not in base_preprocessors:
            base_preprocessors[key] = prepare_fold_preprocessors(
                X, y, folds, top_k=tier, fold_encoders=fold_encoders
            )
        return base_preprocessors[key]

    if args.supplementary_only:
        tier_names = [f"Balanced Prototype overlap_l2 Top-{tier} Features" for tier in (20, 40, 80)]
        tier_names.append("Balanced Prototype overlap_l2 All Features")
        proposed_names = ["Dual-Manifold Prototype OOF-Calibrated", "Hybrid Prototype-GBDT OOF Stack"]
        replace_names = set(tier_names + proposed_names)
        comparison_path = Path("results/all_comparisons.csv")
        if ctx.official and comparison_path.exists():
            existing = pd.read_csv(comparison_path)
            rows = existing.loc[~existing["model"].isin(replace_names)].to_dict("records")
        supplements = [
            (name, "Prototype Feature Dimensionality", tier,
             lambda w, tier=tier: BalancedPrototypeClassifier(
                 K=30, metric="overlap_l2", training_mode="supervised",
                 center_update="kmedians", feature_weights=w,
                 random_state=random_state,
             ))
            for name, tier in zip(tier_names, (20, 40, 80, None))
        ]
        for name, suite, tier, factory in tqdm(
            supplements, desc="Supplementary model configurations", unit="config",
        ):
            oof, fm, ft, it = evaluate(X, y, folds, factory, top_k=tier,
                                       missing_aware=True, fold_preprocessors=prepared_base(tier),
                                       model_label=name)
            append_result(rows, name, suite, y, oof, ft, it, fm, ctx=ctx,
                          feature_set="all" if tier is None else f"top{tier}", n_features=tier)
            save_oof(frame, name, oof, ctx, folds)
            write_comparisons(ctx, rows)
        for name, factory in (
            ("Dual-Manifold Prototype OOF-Calibrated", lambda w: DualManifoldPrototypeClassifier(
                K=10, metric="overlap_l2", feature_weights=w, random_state=random_state)),
            ("Hybrid Prototype-GBDT OOF Stack", lambda w: HybridPrototypeGBDTClassifier(
                K=8, random_state=random_state, n_splits=2, feature_weights=w)),
        ):
            oof, fm, ft, it = evaluate(X, y, folds, factory, missing_aware=True,
                                       fold_preprocessors=prepared_base(None), model_label=name)
            append_result(rows, name, "Proposed Hybrid Methods", y, oof, ft, it, fm, ctx=ctx,
                          feature_set="all")
            save_oof(frame, name, oof, ctx, folds)
            write_comparisons(ctx, rows)
        processed_path = Path("data/processed/home_credit_preprocessed_with_external.parquet")
        if processed_path.exists():
            processed = pd.read_parquet(processed_path)
            write_processed_readme(processed, ctx.processed_dir())
            pd.DataFrame([{
                "artifact": "preprocessed_dataset", "rows": len(processed),
                "columns": processed.shape[1], "features": max(processed.shape[1] - 2, 0),
                "raw_target_default_rate": float(processed["TARGET"].mean()),
            }]).to_json(ctx.path("run_summary.json"), orient="records", indent=2)
            ctx.publish("run_summary.json")
        print(pd.DataFrame(rows).sort_values("AUROC_mean", ascending=False).head(30).to_string(index=False))
        from .predict_kaggle import run as predict_kaggle

        predict_kaggle(
            sample_frac=args.sample_frac, config_path=args.config,
            smoke=args.smoke, train_frame=frame, run_ctx=ctx,
        )
        return


    if "baselines" in suites:
        base_specs = [
            ("Logistic Regression", lambda w: logistic(random_state)),
            ("LightGBM", lambda w: limit_threads(lightgbm(random_state), n_jobs)),
            ("XGBoost", lambda w: limit_threads(xgboost(random_state), n_jobs)),
            ("CatBoost", lambda w: limit_threads(catboost(random_state), n_jobs)),
            (U1_LABEL, lambda w: tuned_lightgbm(random_state, n_jobs=n_jobs)),
        ]
        tiers = [None, 20, 40, 80]
        if args.smoke:
            # Smoke: baseline LightGBM vs U1 on the all-features and top-40 tiers only.
            tiers = [None, 40]
            base_specs = [spec for spec in base_specs if spec[0] in ("LightGBM", U1_LABEL)]
        for tier in tqdm(tiers, desc="Feature-tier configurations", unit="config"):
            suite = "All Features" if tier is None else f"Top-{tier} Features"
            for name, factory in tqdm(base_specs, desc=f"{suite} models", unit="model", leave=False):
                label = f"{name} ({suite})"
                try:
                    fit_info = []
                    oof, fm, ft, it = evaluate(X, y, folds, factory, top_k=tier,
                                               fold_preprocessors=prepared_base(tier),
                                               model_label=label, fit_info=fit_info)
                    append_result(rows, label, suite, y, oof, ft, it, fm, ctx=ctx,
                                  feature_set="all" if tier is None else f"top{tier}",
                                  n_features=tier)
                    write_comparisons(ctx, rows)
                    save_oof(frame, f"{name}_{suite}", oof, ctx, folds)
                    write_fit_info(ctx, label, fit_info)
                    gc.collect()
                except Exception as exc:
                    print(f"[WARN] {name} {suite}: {exc}", file=sys.stderr)

    if "prototypes" in suites:
        prototype_metrics = ("overlap_l2",) if args.smoke else ("overlap_l2", "overlap_l1", "overlap_cosine")
        prototype_modes = ("supervised",) if args.smoke else ("supervised", "em")
        for metric in tqdm(prototype_metrics, desc="Prototype metrics", unit="config"):
            for mode in tqdm(prototype_modes, desc=f"{metric} modes", unit="mode", leave=False):
                name = f"Balanced Prototype {mode} {metric} K30"
                try:
                    oof, fm, ft, it = evaluate(X, y, folds,
                        lambda w, metric=metric, mode=mode: BalancedPrototypeClassifier(K=15 if args.smoke else 30,
                            submodel="balanced_cluster", metric=metric, training_mode=mode,
                            center_update="kmedians" if mode == "supervised" else "kmeans",
                            feature_weights=w, random_state=random_state), top_k=None, missing_aware=True,
                            fold_preprocessors=prepared_base(None), model_label=name)
                    append_result(rows, name, "Prototype Ablation", y, oof, ft, it, fm, ctx=ctx,
                                  feature_set="all")
                    write_comparisons(ctx, rows)
                    save_oof(frame, name, oof, ctx, folds)
                except Exception as exc:
                    print(f"[WARN] {name}: {exc}", file=sys.stderr)

        prototype_tiers = (40,) if args.smoke else (20, 40, 80, None)
        for tier in tqdm(prototype_tiers, desc="Prototype feature tiers", unit="config"):
            tier_name = "All Features" if tier is None else f"Top-{tier} Features"
            name = f"Balanced Prototype overlap_l2 {tier_name}"
            try:
                oof, fm, ft, it = evaluate(
                    X, y, folds,
                    lambda w: BalancedPrototypeClassifier(
                        K=15 if args.smoke else 30, metric="overlap_l2",
                        training_mode="supervised", center_update="kmedians",
                        feature_weights=w, random_state=random_state,
                    ),
                    top_k=tier, missing_aware=True,
                    fold_preprocessors=prepared_base(tier),
                    model_label=name,
                )
                append_result(rows, name, "Prototype Feature Dimensionality", y,
                              oof, ft, it, fm, ctx=ctx,
                              feature_set="all" if tier is None else f"top{tier}", n_features=tier)
                write_comparisons(ctx, rows)
                save_oof(frame, name, oof, ctx, folds)
            except Exception as exc:
                print(f"[WARN] {name}: {exc}", file=sys.stderr)

    if "knn" in suites:
        knn_configs = [("overlap_l2", 15, "inverse_distance")] if args.smoke else [
            (metric, k, weighting)
            for metric in ("overlap_l2", "overlap_cosine")
            for k in (15, 51)
            for weighting in ("uniform", "inverse_distance")
        ]
        for metric, k, weighting in tqdm(knn_configs, desc="k-NN configurations", unit="config"):
            name = f"Missing-Aware k-NN k{k} {weighting} {metric}"
            try:
                oof, fm, ft, it = evaluate(X, y, folds,
                    lambda w, metric=metric, k=k, weighting=weighting: MissingAwareKNNClassifier(
                        k=k, metric=metric, weighting=weighting, feature_weights=w,
                        random_state=random_state), top_k=None, missing_aware=True,
                    fold_preprocessors=prepared_base(None), model_label=name)
                append_result(rows, name, "k-NN Benchmark", y, oof, ft, it, fm, ctx=ctx,
                              feature_set="all")
                write_comparisons(ctx, rows)
                save_oof(frame, name, oof, ctx, folds)
            except Exception as exc:
                print(f"[WARN] {name}: {exc}", file=sys.stderr)

    if "proposed" in suites:
        proposed_models = [
            ("Dual-Manifold Prototype OOF-Calibrated", lambda w: DualManifoldPrototypeClassifier(
                K=3 if args.smoke else 10, metric="overlap_l2",
                feature_weights=w, random_state=random_state)),
            ("Hybrid Prototype-GBDT OOF Stack", lambda w: HybridPrototypeGBDTClassifier(
                K=3 if args.smoke else 8, random_state=random_state, n_splits=2,
                feature_weights=w, fast_mode=args.smoke)),
        ]
        for name, factory in tqdm(proposed_models, desc="Proposed model configurations", unit="config"):
            try:
                oof, fm, ft, it = evaluate(X, y, folds, factory, top_k=None,
                                           missing_aware=True, fold_preprocessors=prepared_base(None),
                                           model_label=name)
                append_result(rows, name, "Proposed Hybrid Methods", y, oof, ft, it, fm, ctx=ctx,
                              feature_set="all")
                write_comparisons(ctx, rows)
                save_oof(frame, name, oof, ctx, folds)
                gc.collect()
            except Exception as exc:
                print(f"[WARN] {name}: {exc}", file=sys.stderr)

    if "external" in suites:
        external_sets = {"Internal Only": ()} if args.smoke else {
            "Internal Only": (), "+Macro": ("A",), "+Occupation": ("B",),
            "+Cost-of-Living": ("C",), "+All 3 External Sources": ("A", "B", "C")
        }
        for label, sources in tqdm(external_sets.items(), desc="External configurations", unit="config"):
            ef = add_external_features(base_frame.copy(), sources=sources)
            ex, ey = numeric_features(ef)
            try:
                ext_folds = get_folds(ef, ey)
                oof, fm, ft, it = evaluate(
                    ex, ey, ext_folds, lambda w: limit_threads(lightgbm(random_state), n_jobs),
                    top_k=None, model_label=f"LightGBM {label}",
                )
                append_result(rows, f"LightGBM {label}", "External Ablation", ey, oof, ft, it, fm,
                              ctx=ctx, feature_set="all", external_sources=",".join(sources),
                              ablation_tag=f"external:{label}")
                write_comparisons(ctx, rows)
                # OOF rows are aligned with ef (its own SK_ID_CURR order and folds).
                save_oof(ef, f"LightGBM {label}", oof, ctx, ext_folds)
            except Exception as exc:
                print(f"[WARN] External {label}: {exc}", file=sys.stderr)
            del ef, ex, ey; gc.collect()

    if "export" in suites:
        processed = frame.drop(columns=["TARGET"]).copy(); processed["TARGET"] = y
        processed_dir = ctx.processed_dir()
        for c in processed.select_dtypes(include=[np.float64]).columns:
            processed[c] = processed[c].astype(np.float32)
        processed.to_csv(processed_dir / "home_credit_preprocessed_with_external.csv", index=False)
        try:
            processed.to_parquet(processed_dir / "home_credit_preprocessed_with_external.parquet", index=False)
        except Exception as exc:
            print(f"[WARN] Parquet unavailable: {exc}", file=sys.stderr)

        write_processed_readme(processed, processed_dir)

        pd.DataFrame([{"artifact":"preprocessed_dataset", "rows":len(processed),
                       "columns":processed.shape[1], "features":max(processed.shape[1] - 2, 0),
                       "raw_target_default_rate":float(y.mean())}]).to_json(
            ctx.path("run_summary.json"), orient="records", indent=2
        )
        ctx.publish("run_summary.json")
    if rows:
        print(pd.DataFrame(rows).sort_values("AUROC_mean", ascending=False).head(30).to_string(index=False))
    if "kaggle" in suites:
        from .predict_kaggle import run as predict_kaggle

        predict_kaggle(
            sample_frac=args.sample_frac, config_path=args.config,
            smoke=args.smoke, train_frame=frame, run_ctx=ctx,
        )
    print(f"Run directory: {ctx.run_dir}")


def parse_suites(value):
    """Parse ``--suites`` ("all" or a comma list of SUITES) into an ordered tuple."""
    if value is None or str(value).strip().lower() in ("", "all"):
        return SUITES
    requested = [part.strip().lower() for part in str(value).split(",") if part.strip()]
    unknown = sorted(set(requested) - set(SUITES))
    if unknown:
        raise ValueError(f"unknown suite(s) {unknown}; choose from {list(SUITES)} or 'all'")
    return tuple(suite for suite in SUITES if suite in requested)


def limit_threads(model, n_jobs):
    """Cap a GBDT's thread count (n_jobs <= 0 keeps the model default, i.e. all cores)."""
    if n_jobs is None or int(n_jobs) <= 0:
        return model
    params = model.get_params(deep=False)
    if "n_jobs" in params:
        model.set_params(n_jobs=int(n_jobs))
    elif "thread_count" in params:
        model.set_params(thread_count=int(n_jobs))
    return model


def parse_args():
    parser = argparse.ArgumentParser(); parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--config", default="config.yaml"); parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--supplementary-only", action="store_true")
    parser.add_argument("--suites", default="all",
                        help="comma list of " + ",".join(SUITES) + " or 'all' (default: all)")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="thread cap for LightGBM/XGBoost/CatBoost/U1 (-1 = all cores)")
    return parser


if __name__ == "__main__":
    run(parse_args().parse_args())
