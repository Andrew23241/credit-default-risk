"""Leak-free stratified cross-validation benchmark for the full repository suite."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

from .data_loader import load_application
from .external_data import add_external_features
from .metrics import calculate_metrics
from .preprocessing import LeakFreePreprocessor
from .prototype_model import BalancedPrototypeClassifier, MissingAwareKNNClassifier
from .traditional_models import logistic, lightgbm, catboost, xgboost


def numeric_features(frame):
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    X = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore").select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan)
    for c in X.select_dtypes(include=[np.number]).columns:
        X[c] = X[c].astype(np.int32 if pd.api.types.is_integer_dtype(X[c]) else np.float32)
    return X, y


def append_result(rows, name, suite, y, prob, fit_seconds, infer_seconds, fold_metrics):
    row = {"model": name, "suite": suite,
           "Fit_seconds_mean": float(fit_seconds.mean()),
           "Fit_seconds_std": float(fit_seconds.std(ddof=1) if len(fit_seconds) > 1 else 0),
           "Inference_seconds_mean": float(infer_seconds.mean()),
           "Inference_seconds_std": float(infer_seconds.std(ddof=1) if len(infer_seconds) > 1 else 0)}
    overall = calculate_metrics(y, prob)
    for metric in ("AUROC", "PR-AUC", "Brier", "KS", "ECE"):
        values = np.asarray([m[metric] for m in fold_metrics], dtype=np.float64)
        row[f"{metric}_mean"] = float(values.mean())
        row[f"{metric}_std"] = float(values.std(ddof=1) if len(values) > 1 else 0)
    rows.append(row)
    return pd.DataFrame(rows)


def evaluate(X, y, folds, factory, scaling="robust", top_k=None):
    oof = np.zeros(len(y), dtype=np.float32)
    fold_metrics, fit_times, infer_times = [], [], []
    for train, test in folds:
        preprocessor = LeakFreePreprocessor(scaling=scaling,
                                            feature_selection="top_k" if top_k is not None else "importance_weighted",
                                            top_k=top_k or 40)
        Xt = preprocessor.fit_transform(X.iloc[train], y[train]).astype(np.float32)
        Xv = preprocessor.transform(X.iloc[test]).astype(np.float32)
        model = factory(preprocessor.weights_.astype(np.float32))
        start = time.perf_counter(); model.fit(Xt, y[train]); fit_times.append(time.perf_counter() - start)
        start = time.perf_counter(); prob = model.predict_proba(Xv)[:, 1].astype(np.float32); infer_times.append(time.perf_counter() - start)
        oof[test] = prob
        fold_metrics.append(calculate_metrics(y[test], prob))
    return oof, fold_metrics, np.asarray(fit_times), np.asarray(infer_times)


def save_oof(frame, name, oof):
    Path("results/oof_predictions").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"SK_ID_CURR": frame["SK_ID_CURR"].to_numpy(), "TARGET": oof * 0 + frame["TARGET"].to_numpy(), "PREDICTION": oof}).to_csv(
        f"results/oof_predictions/{name.lower().replace(' ', '_').replace('/', '_')}.csv", index=False)


def run(args):
    config = yaml.safe_load(Path(args.config).read_text()) if Path(args.config).exists() else {}
    random_state = int(config.get("random_state", 42)); n_splits = int(config.get("n_splits", 5))
    frame = load_application(sample_frac=args.sample_frac)
    frame = add_external_features(frame)
    X, y = numeric_features(frame)
    if len(np.unique(y)) < 2:
        raise RuntimeError("Target contains fewer than two classes")
    for c in X.columns:
        X[c] = X[c].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(cv.split(X, y))
    Path("results").mkdir(exist_ok=True); Path("results/oof_predictions").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    rows = []

    base_specs = [("Logistic Regression", "Traditional Baselines", lambda w: logistic(random_state)),
                  ("LightGBM", "Traditional Baselines", lambda w: lightgbm(random_state)),
                  ("XGBoost", "Traditional Baselines", lambda w: xgboost(random_state)),
                  ("CatBoost", "Traditional Baselines", lambda w: catboost(random_state))]
    tiers = [None, 20, 40, 80]
    if args.smoke:
        tiers = [40]
    for tier in tiers:
        suite = "All Features" if tier is None else f"Top-{tier} Features"
        for name, _, factory in base_specs:
            try:
                oof, fm, ft, it = evaluate(X, y, folds, factory, top_k=tier)
                out = append_result(rows, f"{name} ({suite})", suite, y, oof, ft, it, fm)
                out.to_csv("results/all_comparisons.csv", index=False)
                save_oof(frame, f"{name}_{suite}", oof)
                gc.collect()
            except Exception as exc:
                print(f"[WARN] {name} {suite}: {exc}", file=sys.stderr)

    for metric in ("overlap_l2", "overlap_l1", "overlap_cosine"):
        for mode in ("supervised", "em"):
            name = f"Balanced Prototype {mode} {metric} K30"
            try:
                oof, fm, ft, it = evaluate(X, y, folds,
                    lambda w, metric=metric, mode=mode: BalancedPrototypeClassifier(K=15 if args.smoke else 30,
                        submodel="balanced_cluster", metric=metric, training_mode=mode,
                        center_update="kmedians" if mode == "supervised" else "kmeans",
                        feature_weights=w, random_state=random_state), top_k=None)
                append_result(rows, name, "Prototype Ablation", y, oof, ft, it, fm)
                pd.DataFrame(rows).to_csv("results/all_comparisons.csv", index=False)
                save_oof(frame, name, oof)
            except Exception as exc:
                print(f"[WARN] {name}: {exc}", file=sys.stderr)

    for metric in ("overlap_l2", "overlap_cosine"):
        for k in (15, 51):
            for weighting in ("uniform", "inverse_distance"):
                name = f"Missing-Aware k-NN k{k} {weighting} {metric}"
                try:
                    oof, fm, ft, it = evaluate(X, y, folds,
                        lambda w, metric=metric, k=k, weighting=weighting: MissingAwareKNNClassifier(
                            k=k, metric=metric, weighting=weighting, feature_weights=w), top_k=None)
                    append_result(rows, name, "k-NN Benchmark", y, oof, ft, it, fm)
                    pd.DataFrame(rows).to_csv("results/all_comparisons.csv", index=False)
                    save_oof(frame, name, oof)
                except Exception as exc:
                    print(f"[WARN] {name}: {exc}", file=sys.stderr)

    external_sets = {"Internal Only": (), "+Macro": ("A",), "+Occupation": ("B",),
                     "+Cost-of-Living": ("C",), "+All 3 External Sources": ("A", "B", "C")}
    for label, sources in external_sets.items():
        ef = add_external_features(load_application(sample_frac=args.sample_frac), sources=sources)
        ex, ey = numeric_features(ef)
        try:
            oof, fm, ft, it = evaluate(ex, ey, list(cv.split(ex, ey)), lambda w: lightgbm(random_state), top_k=None)
            append_result(rows, f"LightGBM {label}", "External Ablation", ey, oof, ft, it, fm)
            pd.DataFrame(rows).to_csv("results/all_comparisons.csv", index=False)
            save_oof(frame, f"LightGBM {label}", oof)
        except Exception as exc:
            print(f"[WARN] External {label}: {exc}", file=sys.stderr)
        del ef, ex, ey; gc.collect()

    processed = frame.drop(columns=["TARGET"]).copy(); processed["TARGET"] = y
    processed_dir = Path("data/processed"); processed_dir.mkdir(parents=True, exist_ok=True)
    for c in processed.select_dtypes(include=[np.float64]).columns:
        processed[c] = processed[c].astype(np.float32)
    processed.to_csv(processed_dir / "home_credit_preprocessed_with_external.csv", index=False)
    try:
        processed.to_parquet(processed_dir / "home_credit_preprocessed_with_external.parquet", index=False)
    except Exception as exc:
        print(f"[WARN] Parquet unavailable: {exc}", file=sys.stderr)

    distribution = frame["TARGET"].value_counts(normalize=True).sort_index()
    readme = ["HOME CREDIT PREPROCESSED DATASET", "", f"Rows: {len(processed)}", f"Columns: {processed.shape[1]}",
              f"Target distribution: 0={distribution.get(0, 0):.3%}, 1={distribution.get(1, 0):.3%}",
              "Missingness: imputed inside each cross-validation training split; no full-dataset imputation.",
              "Winsorization: [1%, 99%], Robust/Quantile scaling and feature ranking are fold-local.",
              "", "DATA DICTIONARY", "(a) application_train: Kaggle application fields and derived applicant ratios.",
              "(b) bureau/bureau_balance/previous_application/POS_CASH_balance/installments_payments/credit_card_balance: one-row-per-applicant aggregates.",
              "(c) External: ext_cpi_*, ext_unemployment_rate, ext_occ_*, applicant_income_to_ext_occ_ratio, ext_regional_ppp_benchmark, net_disposable_income_after_col.",
              "", "PUBLIC SOURCES", "Kaggle Home Credit: https://www.kaggle.com/c/home-credit-default-risk",
              "World Bank CPI: https://data.worldbank.org/indicator/FP.CPI.TOTL.ZG",
              "ILOSTAT Earnings: https://rplumber.io/ILOSTAT/ (Data Explorer: https://ilostat.ilo.org/data/)",
              "OECD Wages: https://data-explorer.oecd.org/",]
    (processed_dir / "README_dataset.txt").write_text("\n".join(readme), encoding="utf-8")

    pd.DataFrame([{"artifact":"preprocessed_dataset","rows":len(processed),"features":processed.shape[1],"raw_target_default_rate":float(y.mean())}]).to_json("results/run_summary.json", orient="records", indent=2)
    print(pd.DataFrame(rows).sort_values("AUROC_mean", ascending=False).head(30).to_string(index=False))


def parse_args():
    parser = argparse.ArgumentParser(); parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--config", default="config.yaml"); parser.add_argument("--smoke", action="store_true")
    return parser


if __name__ == "__main__":
    run(parse_args().parse_args())
