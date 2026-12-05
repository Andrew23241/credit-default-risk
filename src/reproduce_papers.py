"""Exact Team 19 literature reproduction: five papers, with/without external data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import OneClassSVM
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from tqdm.auto import tqdm

from .data_loader import load_application
from .external_data import add_external_features
from .folds import ensure_folds_sha256, get_folds
from .metrics import calculate_metrics
from .preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor
from .results_log import RunContext, metrics_to_master, slugify
from .traditional_models import lightgbm, xgboost


def _ocsvm_adaptive_boundary(Xt, y_train, Xv, seed, fold, max_normal=12000):
    """P1 OC-SVM with a logistic boundary fitted on scores the detector never saw (P0-03-13).

    The OneClassSVM is fitted on at most ``max_normal`` class-0 outer-train rows (as before).
    The boundary LogisticRegression is fitted on the decision scores of the remaining
    outer-train rows (the unused class-0 rows plus every class-1 row), so its map is learned
    on out-of-sample detector scores. Those rows over-represent class 1, so they are
    re-weighted to the outer-train class counts (training labels only). If no class-0 row is
    left over (outer-train has <= ``max_normal`` class-0 rows), the boundary falls back to
    the in-sample scores of all outer-train rows and the fallback is logged.
    """
    rng = np.random.default_rng(seed)
    all_normal = np.flatnonzero(y_train == 0)
    normal = all_normal
    if len(normal) > max_normal:
        normal = rng.choice(normal, size=max_normal, replace=False)
    detector = OneClassSVM(kernel="rbf", nu=0.08, gamma="scale").fit(Xt[normal])
    held = np.setdiff1d(np.arange(len(y_train)), normal)
    held_counts = np.bincount(y_train[held], minlength=2)
    if held_counts.min() > 0:
        train_counts = np.bincount(y_train, minlength=2)
        class_weight = train_counts / held_counts
        boundary_rows = held
        sample_weight = class_weight[y_train[held]]
    else:
        tqdm.write(f"[ocsvm fold {fold}] boundary fit set lacks a class (held-out counts "
                   f"{held_counts.tolist()}); falling back to in-sample detector scores.")
        boundary_rows = np.arange(len(y_train))
        sample_weight = None
    boundary_score = detector.decision_function(Xt[boundary_rows]).ravel()
    boundary = LogisticRegression(max_iter=300).fit(
        boundary_score.reshape(-1, 1), y_train[boundary_rows], sample_weight=sample_weight,
    )
    test_score = detector.decision_function(Xv).ravel()
    return boundary.predict_proba(test_score.reshape(-1, 1))[:, 1]


def evaluate_methods(X, y, cv, seed, ctx=None, external_label=""):
    methods = [
        ("P1 Song et al. 2023 — OC-SVM + Adaptive Boundary", "ocsvm"),
        ("P2 Weng et al. 2025 — RU-BMA-LGB", "ru_bma"),
        ("P3 Monje et al. 2026 — XGBoost + SMOTE", "xgb_smote"),
        ("P3 Monje et al. 2026 — k-NN", "knn"),
        ("P4 Zhang et al. 2025 — Class-Weighted LightGBM", "weighted_lgbm"),
        ("P4 Zhang et al. 2025 — SMOTE Gradient Boosting", "smote_gb"),
        ("P5 Kang et al. 2025 — SMOTE Random Forest", "smote_rf"),
        ("P5 Kang et al. 2025 — SMOTE Decision Tree", "smote_dt"),
        ("P5 Kang et al. 2025 — SMOTE XGBoost", "smote_xgb"),
    ]
    originals = {
        "ocsvm": "One-Class SVM on y=0 training cases with train-only logistic boundary adjustment.",
        "ru_bma": "Three-seed random-undersampling LightGBM ensemble weighted by inner-validation Brier loss.",
        "xgb_smote": "XGBoost fitted after fold-local SMOTE.",
        "knn": "51-neighbor distance-weighted k-NN; reference set capped at 20,000 training rows for tractable inference.",
        "weighted_lgbm": "Class-weighted LightGBM.",
        "smote_gb": "Gradient Boosting fitted after fold-local SMOTE.",
        "smote_rf": "Random Forest fitted after fold-local SMOTE.",
        "smote_dt": "Decision Tree fitted after fold-local SMOTE.",
        "smote_xgb": "XGBoost fitted after fold-local SMOTE.",
    }
    rows = []
    oof_predictions = {}
    splits = list(cv) if isinstance(cv, (list, tuple)) else list(cv.split(X, y))
    for name, kind in tqdm(methods, desc="Paper model configurations", unit="model"):
        fold_metrics = []
        oof = np.zeros(len(y), dtype=np.float32)
        fold_progress = tqdm(
            enumerate(splits, start=1), total=len(splits),
            desc=name[:32], unit="fold", leave=False,
        )
        for fold, (train, test) in fold_progress:
            encoder = FoldCategoricalEncoder().fit(X.iloc[train], y[train])
            train_features = encoder.transform_training(X.iloc[train])
            validation_features = encoder.transform(X.iloc[test])
            preprocessor = LeakFreePreprocessor(
                scaling="robust", feature_selection="importance_weighted", top_k=80,
                feature_names=encoder.feature_names_out_,
            )
            preprocessor.fit(train_features, y[train])
            Xt = preprocessor.transform(train_features).astype(np.float32)
            Xv = preprocessor.transform(validation_features).astype(np.float32)
            y_train = y[train]

            if kind == "ocsvm":
                probability = _ocsvm_adaptive_boundary(Xt, y_train, Xv, seed + fold, fold)
            elif kind == "ru_bma":
                fit_idx, valid_idx = train_test_split(np.arange(len(y_train)), test_size=0.15,
                                                      stratify=y_train, random_state=seed + fold)
                candidates, scores = [], []
                for model_seed in (seed, seed + 17, seed + 37):
                    sampler = RandomUnderSampler(sampling_strategy=0.5, random_state=model_seed)
                    sample_x, sample_y = sampler.fit_resample(Xt[fit_idx], y_train[fit_idx])
                    candidate = lightgbm(model_seed).fit(sample_x, sample_y)
                    candidates.append(candidate)
                    scores.append(brier_score_loss(y_train[valid_idx], candidate.predict_proba(Xt[valid_idx])[:, 1]))
                weights = np.exp(-np.asarray(scores) / 0.02)
                weights /= weights.sum()
                probability = sum(weight * model.predict_proba(Xv)[:, 1]
                                  for weight, model in zip(weights, candidates))
            elif kind == "knn":
                rng = np.random.default_rng(seed + fold)
                picks = []
                for label in np.unique(y_train):
                    candidates = np.flatnonzero(y_train == label)
                    quota = max(1, round(20000 * len(candidates) / len(y_train)))
                    picks.extend(rng.choice(candidates, min(quota, len(candidates)), replace=False))
                picks = np.asarray(picks)
                model = KNeighborsClassifier(n_neighbors=51, weights="distance", n_jobs=-1)
                model.fit(Xt[picks], y_train[picks])
                probability = model.predict_proba(Xv)[:, 1]
            else:
                if kind.startswith("smote"):
                    Xt_fit, y_fit = SMOTE(random_state=seed + fold, k_neighbors=5).fit_resample(Xt, y_train)
                else:
                    Xt_fit, y_fit = Xt, y_train
                if kind in {"xgb_smote", "smote_xgb"}:
                    model = xgboost(seed + fold)
                elif kind == "weighted_lgbm":
                    model = lightgbm(seed + fold)
                elif kind == "smote_gb":
                    model = GradientBoostingClassifier(n_estimators=150, random_state=seed + fold)
                elif kind == "smote_rf":
                    model = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=seed + fold)
                else:
                    model = DecisionTreeClassifier(class_weight="balanced", random_state=seed + fold)
                model.fit(Xt_fit, y_fit)
                probability = model.predict_proba(Xv)[:, 1]
            fold_result = calculate_metrics(y[test], probability)
            fold_metrics.append(fold_result)
            oof[test] = np.asarray(probability, dtype=np.float32)
            fold_progress.set_postfix(
                fold=fold, AUROC=f"{fold_result['AUROC']:.4f}",
                Brier=f"{fold_result['Brier']:.4f}",
            )

        if ctx is not None:
            sources = "A,B,C" if external_label == "With External Data" else ""
            ctx.log([ctx.master_row(
                exp_id=slugify(f"{name} {external_label}"), model=name, feature_set="top80",
                external_sources=sources, ablation_tag=f"paper:{external_label}",
                fold=fold_number, n_features=80, **metrics_to_master(metrics))
                for fold_number, metrics in enumerate(fold_metrics, start=1)]
                + [ctx.master_row(
                    exp_id=slugify(f"{name} {external_label}"), model=name, feature_set="top80",
                    external_sources=sources, ablation_tag=f"paper:{external_label}",
                    fold="all", n_features=80, n_rows=len(y),
                    **metrics_to_master(calculate_metrics(y, oof)))])

        def fmt(metric):
            values = np.asarray([m[metric] for m in fold_metrics])
            return f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"
        rows.append({
            "Paper / Method": name,
            "Original Reported Method": originals[kind],
            "AUROC": fmt("AUROC"), "PR-AUC": fmt("PR-AUC"),
            "Brier": fmt("Brier"), "KS": fmt("KS"),
        })
        oof_predictions[name] = oof
    return pd.DataFrame(rows), oof_predictions


def run(args):
    smoke = bool(getattr(args, "smoke", False))
    ctx = RunContext("reproduce_papers", sample_frac=args.sample_frac, smoke=smoke,
                     args=args, seed=42, folds_sha256=ensure_folds_sha256())
    print(f"Run directory: {ctx.run_dir} (official={ctx.official})")
    base = load_application(sample_frac=args.sample_frac)
    cv = get_folds(base)  # fixed folds.csv; add_external_features keeps row order
    all_rows = []
    paper_oof_dir = ctx.run_dir / "paper_oof_predictions"
    paper_oof_dir.mkdir(parents=True, exist_ok=True)
    thin_file_rows = []
    external_scores = base[[c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in base]]
    thin_file = external_scores.isna().sum(axis=1).to_numpy() >= 2 if not external_scores.empty else np.zeros(len(base), dtype=bool)
    for label, sources in (("Without External Data", ()), ("With External Data", ("A", "B", "C"))):
        frame = add_external_features(base.copy(), sources=sources)
        y = frame["TARGET"].to_numpy(dtype=np.int32)
        X = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore").copy()
        numeric = X.select_dtypes(include=[np.number]).columns
        X[numeric] = X[numeric].astype(np.float32)
        result, oof_predictions = evaluate_methods(X, y, cv, 42, ctx=ctx, external_label=label)
        result.insert(1, "External Mode", label)
        all_rows.append(result)
        for method_name, prediction in oof_predictions.items():
            slug = "".join(character.lower() if character.isalnum() else "_" for character in method_name).strip("_")
            output_path = paper_oof_dir / f"{slug}_{label.lower().replace(' ', '_')}.csv"
            pd.DataFrame({"SK_ID_CURR": base["SK_ID_CURR"].to_numpy(),
                          "TARGET": y, "PREDICTION": prediction}).to_csv(output_path, index=False)
            thin_metrics = calculate_metrics(y[thin_file], prediction[thin_file]) if thin_file.any() else {}
            thin_file_rows.append({"Paper / Method": method_name, "External Mode": label,
                                   "Thin-File Rows": int(thin_file.sum()),
                                   "Thin-File Default Rate": float(y[thin_file].mean()) if thin_file.any() else float("nan"),
                                   **{f"Thin-File {key}": value for key, value in thin_metrics.items()}})
    output = pd.concat(all_rows, ignore_index=True)
    output.to_csv(ctx.path("paper_reproduction_comparison.csv"), index=False)
    pd.DataFrame(thin_file_rows).to_csv(ctx.path("paper_thin_file_audit.csv"), index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    for row in output.itertuples(index=False):
        mean = float(str(row[3]).split("±")[0])
        ax.barh(f"{row[0]} | {row[1]}", mean)
    ax.set_xlabel("AUROC")
    fig.tight_layout()
    fig.savefig(ctx.path("figures/fig_reproduction_comparison.png"), dpi=300)
    plt.close(fig)
    for relative in ("paper_reproduction_comparison.csv", "paper_thin_file_audit.csv",
                     "paper_oof_predictions", "figures"):
        ctx.publish(relative)
    print(output.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
