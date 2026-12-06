"""Synthetic tests for scripts/findings/fe4_family_permutation.py (no real data, no models)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.findings import fe4_family_permutation as fe4  # noqa: E402


@pytest.mark.parametrize("name,family", [
    ("is_missing_EXT_SOURCE_1", "is_missing"),
    ("ORGANIZATION_TYPE__target_mean", "target_encoding"),
    ("previous_most_recent_product_combination__target_mean", "target_encoding"),
    ("ORGANIZATION_TYPE__frequency", "categorical_freq_ordinal"),
    ("NAME_EDUCATION_TYPE__ordinal", "categorical_freq_ordinal"),
    ("neighbors_target_mean_500", "neighbors"),
    ("EXT_SOURCE_2", "ext_source"),
    ("ext_source_1_2_product", "ext_source"),
    ("EXT_SOURCE_3__group_diff", "ext_source"),
    ("EXT_SOURCE_1_oof_residual", "ext_source"),
    ("ext_cpi_mean", "external"),
    ("ext2_something", "external"),
    ("ext_source_mean_x_occ_wage_ratio", "external"),
    ("net_disposable_income_after_col", "external"),
    ("bureau_debt", "bureau"),
    ("previous_refused_rate", "previous"),
    ("installment_dpd_mean", "installment"),
    ("pos_dpd_mean", "pos"),
    ("card_dpd_mean", "credit_card"),
    ("annuity_to_income", "app_derived"),
    ("implicit_interest_rate_6m", "app_derived"),
    ("AMT_CREDIT__log1p", "app_derived"),
    ("DAYS_BIRTH__years", "app_derived"),
    ("AMT_CREDIT__group_mean", "app_derived"),
    ("AMT_CREDIT", "app_raw"),
    ("FLAG_DOCUMENT_3", "app_raw"),
])
def test_assign_family(name, family):
    assert fe4.assign_family(name) == family


def _signal_data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    # columns 0,1 = two noisy copies of the same signal (redundant family), 2 = pure noise
    X = np.column_stack([z + 0.1 * rng.normal(size=n), z + 0.1 * rng.normal(size=n),
                         rng.normal(size=n)]).astype(np.float32)
    y = (z + 0.5 * rng.normal(size=n) > 1.0).astype(int)
    return X, y


def _score(X, mask):
    return X[:, 0] + X[:, 1]


def test_permutation_drops_signal_noise_and_restore():
    X, y = _signal_data()
    X0 = X.copy()
    rows, base = fe4.permutation_drops(_score, X, np.ones_like(X), y,
                                       {"pair": [0, 1], "single0": [0], "noise": [2]},
                                       repeats=2, rng=np.random.default_rng(1))
    assert np.array_equal(X, X0)  # input untouched
    d = pd.DataFrame(rows).groupby("group")["auroc_drop"].mean()
    assert base > 0.85
    assert abs(d["noise"]) < 1e-12  # score ignores column 2
    assert d["pair"] > 0.3
    # redundancy: the joint drop is far larger than one member's drop
    assert d["pair"] > 2 * d["single0"]


def test_joint_vs_sum():
    fam = pd.DataFrame({"family": ["A"] * 2, "seed": 42, "fold": 1, "auroc_drop": [0.3, 0.5]})
    singles = pd.DataFrame({"family": "A", "seed": 42, "fold": 1, "position": [0, 0, 1, 1],
                            "auroc_drop": [0.05, 0.07, 0.01, 0.03]})
    out = fe4.joint_vs_sum(fam, singles)
    row = out.iloc[0]
    assert row["joint_drop"] == pytest.approx(0.4)
    assert row["sum_single_drops"] == pytest.approx(0.08)
    assert row["gap_joint_minus_sum"] == pytest.approx(0.32)
    assert row["max_single_drop"] == pytest.approx(0.06)
    assert row["n_columns"] == 2


class _FakeFeatures:
    def __init__(self, names):
        self.selected_feature_names_ = names

    def transform(self, frame):
        X = frame[self.selected_feature_names_].to_numpy(dtype=np.float32)
        return X, np.isfinite(X).astype(np.int8)


class _FakePipeline:
    def __init__(self, names, w):
        self.features_ = _FakeFeatures(names)
        self.w = np.asarray(w, dtype=np.float64)

    def predict_proba_matrix(self, X, mask):
        p = 1 / (1 + np.exp(-(np.asarray(X, dtype=np.float64) @ self.w)))
        return np.column_stack([1 - p, p])


def test_run_end_to_end_with_parity(tmp_path):
    rng = np.random.default_rng(3)
    n = 3000
    names = ["EXT_SOURCE_2", "ext_source_mean", "ORGANIZATION_TYPE__target_mean",
             "bureau_debt", "is_missing_EXT_SOURCE_1", "AMT_CREDIT"]
    X = rng.normal(size=(n, len(names)))
    w = np.array([1.5, 1.0, 0.5, 0.3, 0.0, 0.1])
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(X @ w - 2)))).astype(int)
    frame = pd.DataFrame(X.astype(np.float32), columns=names)
    frame.insert(0, "SK_ID_CURR", np.arange(100000, 100000 + n))
    frame.insert(1, "TARGET", y)
    fold = np.arange(n) % 2 + 1
    splits = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in (1, 2)]
    pipe = _FakePipeline(names, w)
    p = pipe.predict_proba_matrix(X.astype(np.float32), None)[:, 1]
    run_dir = tmp_path / "u1"
    (run_dir / "pipelines").mkdir(parents=True)
    pd.DataFrame({"SK_ID_CURR": frame["SK_ID_CURR"], "TARGET": y, "fold": fold,
                  "u1_seed42": p}).to_csv(run_dir / "kaggle_oof_predictions.csv", index=False)
    fig = tmp_path / "fig.png"
    summary = fe4.run(seeds=(42,), folds=(1, 2), repeats=2,
                      single_families=("ext_source", "target_encoding"), run_dir=run_dir,
                      out_dir=tmp_path / "out", figure=fig, frame=frame, splits=splits,
                      loader=lambda path, n_jobs: pipe,
                      features_fn=lambda f: f.drop(columns=["TARGET", "SK_ID_CURR"]))
    out = tmp_path / "out"
    assert fig.is_file()
    assert summary["family_map_identical_across_folds"]
    assert summary["parity_max_abs_auroc_diff"] < 1e-6
    imp = pd.read_csv(out / "fe4_family_importance.csv").set_index("family")
    assert imp.loc["ext_source", "n_columns"] == 2
    assert imp.loc["ext_source", "n_cells"] == 4  # 2 folds x 2 repeats
    assert imp["drop_mean"].idxmax() == "ext_source"
    assert abs(imp.loc["is_missing", "drop_mean"]) < 1e-12  # zero weight
    jvs = pd.read_csv(out / "fe4_joint_vs_sum.csv").set_index("family")
    assert set(jvs.index) == {"ext_source", "target_encoding"}
    fmap = pd.read_csv(out / "fe4_family_map.csv")
    assert list(fmap["feature"]) == names
    assert json.loads((out / "summary.json").read_text())["n_features"] == len(names)
