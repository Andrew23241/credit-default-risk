"""Synthetic end-to-end tests for src.posthoc_full (no real data, writes only to tmp_path)."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from src import posthoc_full as ph
from src.results_log import RunContext

N = 1500
FEATURES = ["f0", "f1", "f2", "f3"]


class StubFeatures:
    """Duck-typed FoldFeatures: identity transform on numeric feature columns."""

    def __init__(self):
        self.selected_feature_names_ = list(FEATURES)
        self.weights_ = np.ones(len(FEATURES), dtype=np.float32)

    def encode(self, X_frame):
        return X_frame[FEATURES].to_numpy(np.float64)

    def transform(self, X_frame):
        X = X_frame[FEATURES].to_numpy(np.float32)
        return np.nan_to_num(X), np.isfinite(X).astype(np.float32)


class StubPipeline:
    def __init__(self, model):
        self.model, self.features_ = model, StubFeatures()

    def _model_input(self, X, mask):
        return np.asarray(X, dtype=np.float32)

    def predict_proba_matrix(self, X, mask):
        return self.model.predict_proba(self._model_input(X, mask))


@pytest.fixture
def synthetic(tmp_path):
    rng = np.random.default_rng(0)
    ids = np.arange(100001, 100001 + N)
    X = rng.normal(size=(N, len(FEATURES)))
    y = (rng.random(N) < 1 / (1 + np.exp(-(X[:, 0] * 1.5 - 2)))).astype(int)
    fold = rng.integers(1, 6, size=N)
    raw = pd.DataFrame({
        "SK_ID_CURR": ids, "TARGET": y,
        "CODE_GENDER": rng.choice(["F", "M"], N),
        "DAYS_BIRTH": -rng.integers(20 * 365, 68 * 365, N),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], N, p=[.85, .15]),
        "EXT_SOURCE_1": np.where(rng.random(N) < .5, np.nan, rng.random(N)),
        "EXT_SOURCE_2": rng.random(N), "EXT_SOURCE_3": np.where(rng.random(N) < .3, np.nan, rng.random(N)),
        "AMT_INCOME_TOTAL": rng.lognormal(12, .5, N), "AMT_CREDIT": rng.lognormal(13, .5, N),
        "AMT_ANNUITY": rng.lognormal(10, .4, N), "DAYS_EMPLOYED": np.where(
            rng.random(N) < .15, 365243, -rng.integers(0, 20 * 365, N)),
        "OCCUPATION_TYPE": rng.choice(["Laborers", "Core staff", None], N),
    })
    raw_path = tmp_path / "application_train.csv"
    raw.to_csv(raw_path, index=False)
    feature_frame = pd.DataFrame(X.astype(np.float32), columns=FEATURES)
    feature_frame.insert(0, "SK_ID_CURR", ids)
    feature_frame["TARGET"] = y
    # run_experiments-style OOF with fold_metrics thresholds; kaggle-style multi-column OOF
    oof = np.empty(N)
    pipe_dir = tmp_path / "kaggle" / "pipelines"
    pipe_dir.mkdir(parents=True)
    for k in range(1, 6):
        train, valid = fold != k, fold == k
        model = LGBMClassifier(n_estimators=20, num_leaves=7, verbosity=-1, n_jobs=1,
                               random_state=0).fit(X[train].astype(np.float32), y[train])
        oof[valid] = model.predict_proba(X[valid].astype(np.float32))[:, 1]
        joblib.dump(StubPipeline(model), pipe_dir / f"lightgbm_fold{k}.joblib")
    kaggle = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "fold": fold, "lightgbm": oof,
                           "noise": rng.random(N)})
    kaggle_path = tmp_path / "kaggle" / "kaggle_oof_predictions.csv"
    kaggle.to_csv(kaggle_path, index=False)
    exp = tmp_path / "exp"
    (exp / "oof").mkdir(parents=True)
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y.astype(float), "PREDICTION": oof,
                  "fold": fold}).to_csv(exp / "oof" / "lightgbm_all_features.csv", index=False)
    pd.DataFrame({"model": "LightGBM (All Features)", "fold": range(1, 6),
                  "threshold": [0.2, 0.25, 0.3, 0.35, 0.4], "threshold_rule": "f1",
                  "threshold_source": "inner_holdout_0.2_of_outer_train"}).to_csv(
        exp / "fold_metrics.csv", index=False)
    return {"tmp": tmp_path, "raw": raw_path, "ff": feature_frame, "pipes": pipe_dir,
            "kaggle": kaggle_path, "exp": exp / "oof" / "lightgbm_all_features.csv",
            "y": y, "fold": fold, "oof": oof}


def test_crossfit_threshold_never_uses_own_fold(synthetic):
    y, p, fold = synthetic["y"], synthetic["oof"].copy(), synthetic["fold"]
    base = ph.crossfit_thresholds(y, p, fold, "f1")
    p_mod = p.copy()
    p_mod[fold == 3] = np.random.default_rng(1).random((fold == 3).sum())  # perturb fold 3 only
    changed = ph.crossfit_thresholds(y, p_mod, fold, "f1")
    assert changed[3] == base[3]          # fold 3's threshold ignores fold 3 rows
    assert ph.crossfit_thresholds(y, p, fold, "youden").keys() == base.keys()


def test_inner_thresholds_are_read_from_run(synthetic):
    model = ph.load_models([synthetic["exp"]])[0]
    thresholds, source = ph.resolve_thresholds(model, "f1")
    assert source == "inner_oof_from_run" and thresholds[5] == 0.4
    _, source = ph.resolve_thresholds(model, "youden")   # rule mismatch -> cross-fit
    assert source == "crossfit_other_folds"


def test_calibration_and_ci_helpers():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0] * 30)
    p = np.clip(y * 0.6 + np.linspace(0.05, 0.3, len(y)), 0, 1)
    d = ph.brier_decomposition(y, p)
    assert d["brier"] == pytest.approx(np.mean((p - y) ** 2))
    assert abs(d["reliability"] - d["resolution"] + d["uncertainty"] + d["within_bin_residual"]
               - d["brier"]) < 1e-12
    auc, low, high = ph.auroc_delong_ci(y, p)
    assert low <= auc <= high
    rate, lo, hi = ph._wilson(3, 10)
    assert lo < rate < hi and rate == 0.3
    rows = ph.classwise_rows("m", y, p >= 0.5)
    assert {r["class"] for r in rows} >= {0, 1, "macro_avg"}


def test_end_to_end_synthetic(synthetic, tmp_path):
    ctx = RunContext("posthoc_full_test", sample_frac=0.05, smoke=True, root=tmp_path / "results")
    run_dir = ph.run([synthetic["kaggle"], synthetic["exp"]], pipelines_dir=synthetic["pipes"],
                     raw_path=synthetic["raw"], feature_frame=synthetic["ff"], ctx=ctx,
                     n_shap=150, medoid_rows=120, medoids_per_class=2, n_jobs=1)
    for name in ("calibration.csv", "fig_calibration.png", "confusion_matrix.csv",
                 "classwise_metrics.csv", "error_cases.csv", "subgroup_metrics_ci.csv",
                 "shap_global.csv", "fig_shap_global.png", "medoid_profiles.csv", "summary.json"):
        assert (run_dir / name).is_file(), name
    summary = json.loads((run_dir / "summary.json").read_text())
    assert set(summary["models"]) == {"lightgbm", "noise", "lightgbm_all_features"}
    assert summary["models"]["lightgbm_all_features"]["threshold_source"] == "inner_oof_from_run"
    assert summary["models"]["lightgbm"]["threshold_source"] == "crossfit_other_folds"
    for k, info in summary["shap"]["folds"].items():
        assert info["oof_parity_max_abs_diff"] < 1e-6        # each fold explains its own rows
        assert info["additivity_max_abs_err"] < 1e-4
    assert len(list((run_dir / "shap_cases").glob("shap_case_*.csv"))) == 3
    cm = pd.read_csv(run_dir / "confusion_matrix.csv")
    pooled = cm[(cm["scope"] == "pooled") & (cm["model"] == "lightgbm")].iloc[0]
    assert pooled[["TP", "FP", "TN", "FN"]].sum() == N
    sub = pd.read_csv(run_dir / "subgroup_metrics_ci.csv")
    assert {"CODE_GENDER", "age_band", "NAME_CONTRACT_TYPE", "thin_file_ge2_ext_missing",
            "income_band_quintile"} <= set(sub["variable"])
    for _, part in sub[sub["model"] == "lightgbm"].groupby("variable"):
        assert part["n"].sum() == N
    med = pd.read_csv(run_dir / "medoid_profiles.csv")
    assert set(med["source"]) == {"flmedian_foldlocal"} and set(med["class"]) == {0, 1}
    assert (med["distance_to_centre"] < 1e-3).all()          # FL-Median medoids are real rows (float32 sqrt noise)
    assert med["AGE_YEARS"].notna().all()
    errors = pd.read_csv(run_dir / "error_cases.csv")
    fn = errors[(errors["model"] == "lightgbm") & (errors["error_type"] == "FN")]
    assert (fn["TARGET"] == 1).all() and (fn["p"] < fn["threshold"]).all()
