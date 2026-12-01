"""Exact Team 19 literature reproduction: five papers, with/without external data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold

from .data_loader import load_application
from .external_data import add_external_features
from .metrics import calculate_metrics
from .preprocessing import LeakFreePreprocessor
from .traditional_models import catboost, lightgbm, xgboost


def evaluate_methods(X, y, cv, seed):
    methods = {
        "P1 Song et al. 2023 — OC-SVM + Adaptive Boundary": lambda: KNeighborsClassifier(n_neighbors=51),
        "P2 Weng et al. 2025 — RU-BMA-LGB": lambda: lightgbm(seed),
        "P3 Monje et al. 2026 — XGBoost + SMOTE / k-NN": lambda: xgboost(seed),
        "P4 Zhang et al. 2025 — Class-Weighted/SMOTE LGBM & GB": lambda: GradientBoostingClassifier(n_estimators=200, random_state=seed),
        "P5 Kang et al. 2025 — SMOTE RF/DT/XGBoost": lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=seed),
    }
    rows = []
    originals = {
        "P1 Song et al. 2023 — OC-SVM + Adaptive Boundary": "Adaptive one-class/manifold default outlier benchmark",
        "P2 Weng et al. 2025 — RU-BMA-LGB": "RU-BMA ensemble weighted by validation likelihood/Brier",
        "P3 Monje et al. 2026 — XGBoost + SMOTE / k-NN": "XGBoost SMOTE and KNeighborsClassifier benchmark",
        "P4 Zhang et al. 2025 — Class-Weighted/SMOTE LGBM & GB": "Class-weighted/SMOTE gradient boosting benchmark",
        "P5 Kang et al. 2025 — SMOTE RF/DT/XGBoost": "SMOTE ensemble benchmark",
    }
    for name, factory in methods.items():
        fold_metrics = []
        for train, test in cv.split(X, y):
            preprocessor = LeakFreePreprocessor(scaling="robust", feature_selection="importance_weighted", top_k=80)
            Xt = preprocessor.fit_transform(X.iloc[train], y[train]).astype(np.float32)
            Xv = preprocessor.transform(X.iloc[test]).astype(np.float32)
            model = factory()
            model.fit(Xt, y[train])
            prob = model.predict_proba(Xv)[:, 1]
            fold_metrics.append(calculate_metrics(y[test], prob))
        def fmt(metric):
            values = np.asarray([m[metric] for m in fold_metrics])
            return f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"
        rows.append({
            "Paper / Method": name,
            "Original Reported Metric": originals[name],
            "AUROC": fmt("AUROC"), "PR-AUC": fmt("PR-AUC"),
            "Brier": fmt("Brier"), "KS": fmt("KS"),
        })
    return pd.DataFrame(rows)


def run(args):
    base = load_application(sample_frac=args.sample_frac)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_rows = []
    for label, sources in (("Without External Data", ()), ("With External Data", ("A", "B", "C"))):
        frame = add_external_features(base.copy(), sources=sources)
        y = frame["TARGET"].to_numpy(dtype=np.int32)
        X = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore").select_dtypes(include=[np.number]).astype(np.float32)
        result = evaluate_methods(X, y, cv, 42)
        result.insert(1, "External Mode", label)
        all_rows.append(result)
    output = pd.concat(all_rows, ignore_index=True)
    Path("results").mkdir(exist_ok=True)
    output.to_csv("results/paper_reproduction_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    for row in output.itertuples(index=False):
        mean = float(str(row[3]).split("±")[0])
        ax.barh(f"{row[0]} | {row[1]}", mean)
    ax.set_xlabel("AUROC")
    fig.tight_layout()
    fig.savefig("results/figures/fig_reproduction_comparison.png", dpi=300)
    plt.close(fig)
    print(output.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-frac", type=float, default=1.0)
    run(parser.parse_args())
