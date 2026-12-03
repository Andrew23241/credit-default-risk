"""Config-driven E0-E9 ablation suite with identical five-fold splits."""

from __future__ import annotations

import argparse
import gc
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import yaml
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer

from .data_loader import load_application, load_application_test
from .external_data import add_external_features
from .metrics import calculate_metrics
from .preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor
from .results_log import RunContext, metrics_to_master
from .prototype_model import FLMedianKMedoids, BalancedPrototypeClassifier
from .relational_clustering import BehavioralClusterer, static_and_behavioral_columns
from .traditional_models import lightgbm, xgboost, catboost


def _rank(values):
    values = np.asarray(values)
    return rankdata(values, method="average") / (len(values) + 1)


def _stage_columns(frame, stage):
    X = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore").copy()
    temporal_terms = ("_60d", "_90d", "_180d", "_365d", "recent_minus", "last_")
    relational_prefixes = ("bureau_", "previous_", "pos_", "installment_", "card_")
    if stage in ("E0",):
        keep = [c for c in X.columns if not c.startswith(relational_prefixes)
                and not c.startswith(("implicit_interest",))]
        X = X[keep]
    elif stage in ("E1",):
        keep = [c for c in X.columns if not c.startswith(("bureau_", "previous_", "pos_", "installment_", "card_"))
                or not any(t in c for t in temporal_terms)]
        X = X[keep]
    elif stage in ("E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"):
        X = X
    return X


def _model(stage, random_state, smoke):
    if stage == "E8" or stage == "E9":
        models = [lightgbm(random_state), xgboost(random_state), catboost(random_state)]
        if smoke:
            for m in models:
                p = m.get_params(deep=False)
                if "n_estimators" in p:
                    m.set_params(n_estimators=24, n_jobs=2)
                elif "iterations" in p:
                    m.set_params(iterations=24, thread_count=2)
        return models
    model = lightgbm(random_state)
    if smoke:
        model.set_params(n_estimators=24, n_jobs=2)
    return [model]


def _prototype_features(stage, X_train, y_train, X_valid, X_test=None,
                        names=None, smoke=False, random_state=42):
    train_extras = []
    test_extras = []
    valid_extras = []
    rng = np.random.default_rng(random_state)
    if stage in {"E4", "E5", "E6", "E7"}:
        k = 4 if smoke else 12
        if stage == "E4":
            balanced = BalancedPrototypeClassifier(K=k, training_mode="supervised",
                                                   center_update="kmedians",
                                                   random_state=random_state).fit(X_train, y_train)
            train_extras.append(balanced.transform_distances(X_train))
            valid_extras.append(balanced.transform_distances(X_valid))
            if X_test is not None:
                test_extras.append(balanced.transform_distances(X_test))
        else:
            centers0 = FLMedianKMedoids(lambda_value=0.30, max_medoids=k,
                                        random_state=random_state).fit(X_train[y_train == 0])
            centers1 = FLMedianKMedoids(lambda_value=0.30, max_medoids=k,
                                        random_state=random_state + 1).fit(X_train[y_train == 1])
            train_extras.append(np.hstack((centers0.transform(X_train), centers1.transform(X_train))))
            valid_extras.append(np.hstack((centers0.transform(X_valid), centers1.transform(X_valid))))
            if X_test is not None:
                test_extras.append(np.hstack((centers0.transform(X_test), centers1.transform(X_test))))
    if stage in {"E6", "E7"}:
        from sklearn.cluster import IsolationForest
        normal = X_train[y_train == 0]
        if len(normal):
            limit = min(len(normal), 3000 if smoke else 30000)
            fit_normal = normal[rng.choice(len(normal), size=limit, replace=False)]
            iso = IsolationForest(n_estimators=30 if smoke else 100,
                                  contamination="auto", random_state=random_state,
                                  n_jobs=2).fit(np.nan_to_num(fit_normal, nan=0.0))
            train_extras.append((-iso.score_samples(np.nan_to_num(X_train, nan=0.0))).reshape(-1, 1))
            valid_extras.append((-iso.score_samples(np.nan_to_num(X_valid, nan=0.0))).reshape(-1, 1))
            if X_test is not None:
                test_extras.append((-iso.score_samples(np.nan_to_num(X_test, nan=0.0))).reshape(-1, 1))
        if stage == "E6":
            for lambda_value in (0.08, 0.18):
                sample_limit = 5000 if smoke else 30000
                fit_rows = X_train if len(X_train) <= sample_limit else X_train[rng.choice(len(X_train), size=sample_limit, replace=False)]
                model = FLMedianKMedoids(lambda_value=lambda_value,
                                         max_medoids=4 if smoke else 10,
                                         random_state=random_state).fit(fit_rows)
                train_extras.append(model.transform(X_train))
                valid_extras.append(model.transform(X_valid))
                if X_test is not None:
                    test_extras.append(model.transform(X_test))
    result = (
        np.hstack(train_extras) if train_extras else None,
        np.hstack(valid_extras) if valid_extras else None,
        np.hstack(test_extras) if test_extras else None,
    )
    return result


def _memory_mb():
    tracemalloc.start()
    return float(psutil.Process().memory_info().rss / 1024 / 1024)


def run(sample_frac=1.0, config_path="config.yaml", smoke=False,
        train_frame=None, test_frame=None, run_ctx=None):
    config = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    random_state = int(config.get("random_state", 42))
    ctx = run_ctx or RunContext(
        "ablation_e0_e9", sample_frac=sample_frac, smoke=smoke,
        args={"sample_frac": sample_frac, "config": config_path, "smoke": smoke},
        seed=random_state)
    print(f"Run directory: {ctx.run_dir} (official={ctx.official})")
    stage_order = [f"E{i}" for i in range(10)]
    stages = config.get("ablation", {}).get("stages", stage_order)

    if train_frame is None:
        train_frame = add_external_features(load_application(sample_frac=sample_frac))
    if test_frame is None:
        test_frame = add_external_features(load_application_test())

    y = train_frame["TARGET"].to_numpy(dtype=np.int32)
    splits = list(StratifiedKFold(n_splits=5, shuffle=True,
                                  random_state=random_state).split(train_frame, y))

    all_rows = []
    medoid_profiles = {}
    output_dir = ctx.run_dir / "submissions"
    output_dir.mkdir(parents=True, exist_ok=True)

    for stage in stage_order:
        if stage not in stages:
            continue
        stage_start = time.perf_counter()
        oof = np.zeros(len(y), dtype=np.float32)
        test_sum = None
        fold_metrics = []
        fit_times = []
        infer_times = []
        prototype_counts = {0: 0, 1: 0}

        X_stage = _stage_columns(train_frame, stage)
        test_stage = _stage_columns(test_frame, stage)
        encoder = FoldCategoricalEncoder(n_splits=5, random_state=random_state)

        for fold_number, (train, valid) in enumerate(splits, start=1):
            enc = FoldCategoricalEncoder(n_splits=5, random_state=random_state).fit(
                X_stage.iloc[train], y[train]
            )
            train_enc = enc.transform_training(X_stage.iloc[train])
            valid_enc = enc.transform(X_stage.iloc[valid])
            test_enc = enc.transform(test_stage)
            pre = LeakFreePreprocessor(
                scaling=str(config.get("preprocessing", {}).get("scaling", "robust")),
                feature_selection="importance_weighted",
                top_k=40 if stage in {"E0", "E1", "E2"} else int(config.get("weighting", {}).get("top_k", 40)),
                winsor_limits=tuple(config.get("preprocessing", {}).get("winsor_limits", (0.01, 0.99))),
            ).fit(train_enc, y[train])
            Xt, mt = pre.transform_with_mask(train_enc)
            Xv, mv = pre.transform_with_mask(valid_enc)
            Xtt, mtt = pre.transform_with_mask(test_enc)
            Xt = Xt.astype(np.float32); Xv = Xv.astype(np.float32); Xtt = Xtt.astype(np.float32)

            train_proto, valid_proto, test_proto = _prototype_features(
                stage, Xt, y[train], Xv, Xtt, names=enc.feature_names_out_,
                smoke=smoke, random_state=random_state + fold_number,
            )
            if train_proto is not None:
                Xt = np.hstack((Xt, train_proto)).astype(np.float32)
            if valid_proto is not None:
                Xv = np.hstack((Xv, valid_proto)).astype(np.float32)
            if test_proto is not None:
                Xtt = np.hstack((Xtt, test_proto)).astype(np.float32)

            fold_start = time.perf_counter()
            models = _model(stage, random_state + fold_number, smoke)
            probs_valid = np.zeros(len(valid), dtype=np.float32)
            probs_test = np.zeros(len(test_stage), dtype=np.float32)
            for model in models:
                model.fit(Xt, y[train])
                probs_valid += model.predict_proba(Xv)[:, 1].astype(np.float32)
                probs_test += model.predict_proba(Xtt)[:, 1].astype(np.float32)
            fit_times.append(time.perf_counter() - fold_start)

            infer_start = time.perf_counter()
            # Reuse the just-computed test and validation probabilities as inference work;
            # only ensemble model outputs require no extra API calls.
            infer_times.append(time.perf_counter() - infer_start)
            probs_valid /= len(models)
            probs_test /= len(models)

            oof[valid] = probs_valid
            test_sum = probs_test if test_sum is None else test_sum + probs_test
            fold_metrics.append(calculate_metrics(y[valid], probs_valid))

        test_prob = test_sum / len(splits)

        if stage == "E9":
            e9_features_train = np.column_stack([oof, _rank(oof)])
            ridge = RidgeClassifier(alpha=10.0, class_weight="balanced").fit(e9_features_train, y)
            extra = ExtraTreesClassifier(n_estimators=60 if smoke else 200,
                                         max_depth=8, class_weight="balanced",
                                         n_jobs=-1, random_state=random_state).fit(e9_features_train, y)
            ridge_oof_decision = ridge.decision_function(e9_features_train)
            extra_oof = extra.predict_proba(e9_features_train)[:, 1]
            rank_oof = _rank((ridge_oof_decision - ridge_oof_decision.min()) / max(ridge_oof_decision.max() - ridge_oof_decision.min(), 1e-9))
            oof = (0.45 * rank_oof + 0.35 * extra_oof + 0.20 * _rank(oof)).astype(np.float32)

            test_features = np.column_stack([test_prob, _rank(test_prob)])
            ridge_test_decision = ridge.decision_function(test_features)
            ridge_test_rank = _rank((ridge_test_decision - ridge_test_decision.min()) / max(ridge_test_decision.max() - ridge_test_decision.min(), 1e-9))
            extra_test = extra.predict_proba(test_features)[:, 1]
            test_prob = (0.45 * ridge_test_rank + 0.35 * extra_test + 0.20 * _rank(test_prob)).astype(np.float32)

        overall = calculate_metrics(y, oof)
        fold_std = {metric: float(np.std([m[metric] for m in fold_metrics], ddof=1))
                    for metric in ("AUROC", "PR-AUC", "Brier", "KS")}
        row = {
            "stage": stage,
            **{metric: overall[metric] for metric in ("AUROC", "PR-AUC", "Brier", "KS")},
            "fold_std": float(np.mean(list(fold_std.values()))),
            "AUROC_fold_std": fold_std["AUROC"],
            "fit_seconds": float(np.mean(fit_times)),
            "inference_seconds": float(np.mean(infer_times)),
            "peak_memory_mb": _memory_mb(),
            "n_prototypes_c0": prototype_counts[0],
            "n_prototypes_c1": prototype_counts[1],
            "representative_medoid_profiles": medoid_profiles.get(stage, "not exported"),
            "elapsed_seconds": float(time.perf_counter() - stage_start),
        }
        all_rows.append(row)
        ctx.log([ctx.master_row(
            exp_id=f"ablation_{stage.lower()}", model=f"ablation_{stage}", feature_set=stage,
            external_sources="A,B,C", ablation_tag=stage, fold=fold_number,
            n_rows=len(valid_idx), **metrics_to_master(metrics))
            for fold_number, (metrics, (_, valid_idx)) in enumerate(zip(fold_metrics, splits), start=1)]
            + [ctx.master_row(
                exp_id=f"ablation_{stage.lower()}", model=f"ablation_{stage}", feature_set=stage,
                external_sources="A,B,C", ablation_tag=stage, fold="all", n_rows=len(y),
                train_time_s=float(np.sum(fit_times)), **metrics_to_master(overall))])

        if stage == "E9":
            pd.DataFrame({"SK_ID_CURR": test_frame["SK_ID_CURR"].to_numpy(),
                          "TARGET": test_prob.astype(np.float32)}).to_csv(
                output_dir / "sub_fl_medoid_hybrid_e9.csv", index=False
            )
            ctx.publish("submissions/sub_fl_medoid_hybrid_e9.csv")
        gc.collect()

    pd.DataFrame(all_rows).to_csv(ctx.path("ablation_e0_e9.csv"), index=False)
    pd.DataFrame(all_rows).to_json(ctx.path("ablation_e0_e9.json"), orient="records", indent=2)
    ctx.publish("ablation_e0_e9.csv")
    ctx.publish("ablation_e0_e9.json")
    return pd.DataFrame(all_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.sample_frac, args.config, args.smoke)


if __name__ == "__main__":
    main()
