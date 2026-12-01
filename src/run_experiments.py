"""Run the end-to-end stratified cross-validation benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

from .data_loader import load_application
from .external_data import add_external_features
from .metrics import calculate_metrics
from .preprocessing import LeakFreePreprocessor
from .prototype_model import BalancedPrototypeClassifier
from .traditional_models import logistic, lightgbm, catboost, xgboost


def numeric_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    target = frame["TARGET"].to_numpy()
    features = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore")
    features = features.select_dtypes(include=[np.number])
    features = features.replace([np.inf, -np.inf], np.nan)
    return features, target


def evaluate_model(model_factory, X, y, folds, scaling="robust",
                   feature_selection="importance_weighted", top_k=40,
                   feature_weights=None):
    predictions = np.zeros(len(y))
    fold_metrics = []
    for train, test in folds:
        preprocessor = LeakFreePreprocessor(
            scaling=scaling,
            feature_selection=feature_selection,
            top_k=top_k,
        )
        X_train = preprocessor.fit_transform(X.iloc[train], y[train])
        X_test = preprocessor.transform(X.iloc[test])
        model = model_factory(preprocessor.weights_)
        model.fit(X_train, y[train])
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(X_test)[:, 1]
        else:
            probability = model.predict(X_test)
        predictions[test] = probability
        fold_metrics.append(calculate_metrics(y[test], probability))
    aggregate = {
        metric: (float(np.nanmean([item[metric] for item in fold_metrics])),
                 float(np.nanstd([item[metric] for item in fold_metrics])))
        for metric in ("AUROC", "PR-AUC", "Brier", "KS", "ECE")
    }
    return predictions, aggregate


def summarize(name: str, suite: str, predictions, y, fold_aggregates=None):
    metrics = calculate_metrics(y, predictions)
    if fold_aggregates is None:
        fold_aggregates = {}
    row = {"model": name, "suite": suite}
    for metric in ("AUROC", "PR-AUC", "Brier", "KS", "ECE"):
        mean, std = fold_aggregates.get(metric, (metrics[metric], 0.0))
        row[f"{metric}_mean"] = mean
        row[f"{metric}_std"] = std
    return row


def run(args):
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    random_state = int(config.get("random_state", 42))
    n_splits = int(config.get("n_splits", 5))

    frame = load_application(sample_frac=args.sample_frac)
    frame = add_external_features(frame)
    X, y = numeric_features(frame)
    if len(np.unique(y)) < 2:
        raise RuntimeError("Target contains fewer than two classes")

    Path("results/oof_predictions").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(cv.split(X, y))
    rows = []

    # Baseline and prototype smoke/comparison suites.
    model_specs = [
        ("Logistic Regression", "Traditional Baselines",
         lambda weights: logistic(random_state)),
        ("LightGBM", "Traditional Baselines",
         lambda weights: lightgbm(random_state)),
        ("XGBoost", "Traditional Baselines",
         lambda weights: xgboost(random_state)),
        ("CatBoost", "Traditional Baselines",
         lambda weights: catboost(random_state)),
    ]
    ks = config.get("prototype", {}).get("ks_submodel1", [5, 15, 30])
    ks_outlier = config.get("prototype", {}).get("ks_submodel2", [10, 25])
    prototype_configs = []
    for submodel, ks_values in (("balanced_cluster", ks), ("outlier_cluster", ks_outlier)):
        modes = (
            ("supervised", "kmeans"),
            ("supervised", "kmedians"),
            ("em", "kmeans"),
            ("em", "kmedians"),
        ) if submodel == "balanced_cluster" else (
            ("supervised", "kmeans"),
        )
        score_modes = ("min", "top_m") if submodel == "outlier_cluster" else ("default",)
        for K in ks_values:
            if args.smoke and K > 15 and submodel == "balanced_cluster":
                continue
            for mode, update in modes:
                for metric in ("overlap_l2", "overlap_l1", "overlap_cosine"):
                    for score_mode in score_modes:
                        name = f"{submodel}_{mode}_{update}_{metric}_K{K}_{score_mode}"
                        prototype_configs.append(
                            (name, submodel, K, mode, update, metric, score_mode)
                        )
                        if args.smoke and len(prototype_configs) >= 12:
                            break
                    if args.smoke and len(prototype_configs) >= 12:
                        break
                if args.smoke and len(prototype_configs) >= 12:
                    break
            if args.smoke and len(prototype_configs) >= 12:
                break

    for name, submodel, K, mode, update, metric, score_mode in prototype_configs:
        try:
            def factory(weights, submodel=submodel, K=K, mode=mode,
                        update=update, metric=metric, score_mode=score_mode):
                return BalancedPrototypeClassifier(
                    submodel=submodel,
                    K=K,
                    metric=metric,
                    center_update=update,
                    training_mode=mode,
                    outlier_score_mode=score_mode,
                    top_m=5,
                    feature_weights=weights,
                    random_state=random_state,
                )

            predictions, aggregate = evaluate_model(
                factory, X, y, folds, feature_selection="importance_weighted"
            )
            rows.append(summarize(name, "Prototype Sub-Models", predictions, y, aggregate))
            pd.DataFrame({
                "SK_ID_CURR": frame["SK_ID_CURR"].to_numpy(),
                "TARGET": y,
                "PREDICTION": predictions,
            }).to_csv(f"results/oof_predictions/{name}.csv", index=False)
        except Exception as exc:
            print(f"[WARN] {name}: {exc}", file=sys.stderr)

    for name, suite, factory in model_specs:
        try:
            predictions, aggregate = evaluate_model(
                factory, X, y, folds, feature_selection="importance_weighted"
            )
            rows.append(summarize(name, suite, predictions, y, aggregate))
            pd.DataFrame({
                "SK_ID_CURR": frame["SK_ID_CURR"].to_numpy(),
                "TARGET": y,
                "PREDICTION": predictions,
            }).to_csv(f"results/oof_predictions/{name.lower().replace(' ', '_')}.csv", index=False)
        except Exception as exc:
            print(f"[WARN] {name}: {exc}", file=sys.stderr)

    # External data ablation: LightGBM and the first successful prototype config.
    external_sets = {
        "Internal Only": (),
        "Internal + A": ("A",),
        "Internal + B": ("B",),
        "Internal + C": ("C",),
        "Internal + A+B+C": ("A", "B", "C"),
    }
    for label, sources in external_sets.items():
        external_frame = add_external_features(
            load_application(sample_frac=args.sample_frac),
            sources=sources,
        )
        external_X, external_y = numeric_features(external_frame)
        try:
            predictions, aggregate = evaluate_model(
                lambda weights: lightgbm(random_state),
                external_X,
                external_y,
                list(cv.split(external_X, external_y)),
                feature_selection="importance_weighted",
            )
            rows.append(summarize(f"LightGBM {label}", "External Ablation",
                                  predictions, external_y, aggregate))
        except Exception as exc:
            print(f"[WARN] External LightGBM {label}: {exc}", file=sys.stderr)

    result = pd.DataFrame(rows)
    result.to_csv("results/all_comparisons.csv", index=False)
    pd.DataFrame(
        [{"artifact": "preprocessed_dataset", "rows": len(X), "features": X.shape[1]}]
    ).to_json("results/run_summary.json", orient="records", indent=2)

    processed = frame.drop(columns=["TARGET"])
    processed["TARGET"] = y
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed.to_csv(processed_dir / "home_credit_preprocessed_with_external.csv", index=False)
    try:
        processed.to_parquet(processed_dir / "home_credit_preprocessed_with_external.parquet",
                             index=False)
    except Exception as exc:
        print(f"[WARN] Parquet export unavailable: {exc}", file=sys.stderr)
    (processed_dir / "README_dataset.txt").write_text(
        "Schema-matched preprocessed dataset for credit-default benchmarking.\n"
        "Each fold was preprocessed on training data only. "
        "Synthetic fallback data are generated only when Kaggle application_train.csv is absent.\n",
        encoding="utf-8",
    )
    print(result.to_string(index=False))
    print("\nSaved results/all_comparisons.csv")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true",
                        help="Limit prototype configurations for quick verification")
    return parser


if __name__ == "__main__":
    args = parse_args().parse_args()
    run(args)
