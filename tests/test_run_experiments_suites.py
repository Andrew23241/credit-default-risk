"""Fast tests for run_experiments --suites, the U1 tuned LightGBM and subgroup metrics."""

from __future__ import annotations

import argparse
import functools

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import src.run_experiments as rx
from src.data_loader import generate_synthetic_application
from src.metrics import subgroup_metrics
from src.results_log import MASTER_COLUMNS, RunContext
from src.traditional_models import TunedLightGBMClassifier


# ----- suite selection -------------------------------------------------------------------
def test_parse_suites_all_and_subsets():
    assert rx.parse_suites("all") == rx.SUITES
    assert rx.parse_suites(None) == rx.SUITES
    assert rx.parse_suites("external, baselines") == ("baselines", "external")
    with pytest.raises(ValueError):
        rx.parse_suites("baselines,nope")


def test_cli_defaults_keep_historical_behaviour():
    args = rx.parse_args().parse_args([])
    assert args.suites == "all" and args.n_jobs == -1
    args = rx.parse_args().parse_args(["--suites", "baselines", "--n-jobs", "4"])
    assert rx.parse_suites(args.suites) == ("baselines",) and args.n_jobs == 4


class _DummyEncoder:
    def fit(self, X, y):
        return self


def _stub_pipeline(monkeypatch, tmp_path, calls):
    frame = generate_synthetic_application(400, seed=1)
    frame["NAME_CONTRACT_TYPE"] = np.where(np.arange(len(frame)) % 5 == 0,
                                           "Revolving loans", "Cash loans")
    monkeypatch.setattr(rx, "load_application", lambda sample_frac=1.0: frame.copy())
    monkeypatch.setattr(rx, "add_external_features",
                        lambda f, sources=("A", "B", "C"): f.copy())
    monkeypatch.setattr(rx, "check_split_config", lambda *a, **k: None)
    monkeypatch.setattr(rx, "ensure_folds_sha256", lambda: "test-sha")

    def folds(f, y=None):
        y = f["TARGET"].to_numpy() if y is None else y
        return list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))

    monkeypatch.setattr(rx, "get_folds", folds)
    monkeypatch.setattr(rx, "FoldCategoricalEncoder", _DummyEncoder)
    monkeypatch.setattr(rx, "prepare_fold_preprocessors", lambda *a, **k: None)
    monkeypatch.setattr(rx, "RunContext", functools.partial(RunContext, root=tmp_path))

    def fake_evaluate(X, y, folds_, factory, model_label=None, fit_info=None, **kwargs):
        calls.append(model_label)
        rng = np.random.default_rng(len(calls))
        oof = rng.random(len(y)).astype(np.float32)
        fm = [{"AUROC": 0.5, "Brier": 0.1, "n_rows": len(t)} for _, t in folds_]
        if fit_info is not None and model_label and model_label.startswith(rx.U1_LABEL):
            fit_info.extend({"fold": i, "best_iteration": 10} for i in range(1, 6))
        return oof, fm, np.ones(5), np.ones(5)

    monkeypatch.setattr(rx, "evaluate", fake_evaluate)
    return frame


def _args(suites):
    return argparse.Namespace(sample_frac=0.05, smoke=True, config="missing.yaml",
                              supplementary_only=False, suites=suites, n_jobs=2)


def test_suite_selection_runs_only_requested_sections(monkeypatch, tmp_path):
    calls = []
    frame = _stub_pipeline(monkeypatch, tmp_path, calls)
    rx.run(_args("baselines"))
    assert calls and all(c.startswith(("LightGBM (", rx.U1_LABEL)) for c in calls)
    assert any(c.startswith(rx.U1_LABEL) for c in calls)
    run_dir = next((tmp_path / "smoke").glob("*_run_experiments_baselines"))
    sub = pd.read_csv(run_dir / "subgroup_metrics.csv")
    assert set(sub["subgroup"]) == {"Cash loans", "Revolving loans"}
    assert sub.loc[sub["subgroup"] == "Revolving loans", "n"].iloc[0] == (np.arange(len(frame)) % 5 == 0).sum()
    oof = pd.read_csv(next((run_dir / "oof").glob("*.csv")))
    assert {"SK_ID_CURR", "fold", "PREDICTION"} <= set(oof.columns)
    assert set(oof["fold"]) == {1, 2, 3, 4, 5}
    fit_info = pd.read_csv(run_dir / "fit_info.csv")
    assert (fit_info["model"].str.startswith(rx.U1_LABEL)).all() and len(fit_info) == 5 * 2
    assert (run_dir / "results_master_rows.csv").exists()
    assert not (run_dir / "processed").exists()  # export suite not selected

    calls.clear()
    rx.run(_args("knn,external"))
    assert calls and all(c.startswith(("Missing-Aware k-NN", "LightGBM Internal")) for c in calls)
    assert any(c.startswith("Missing-Aware") for c in calls)
    assert any(c.startswith("LightGBM Internal") for c in calls)
    assert list((tmp_path / "smoke").glob("*_run_experiments_knn_external"))


# ----- results_master lock ----------------------------------------------------------------
def test_log_master_locked_appends_and_releases(tmp_path):
    ctx = RunContext("lock test", sample_frac=0.05, smoke=True, root=tmp_path)
    ctx.legacy_suffix = "_baselines"
    rows = [ctx.master_row(exp_id="m", model="M", fold="all", auroc=0.7)]
    rx.log_master_locked(ctx, rows)
    rx.log_master_locked(ctx, rows)
    master = pd.read_csv(tmp_path / "smoke" / "results_master_smoke.csv")
    assert len(master) == 2 and list(master.columns) == MASTER_COLUMNS
    assert not (tmp_path / rx.MASTER_LOCK.name).exists()
    assert len(pd.read_csv(ctx.run_dir / "results_master_rows.csv")) == 2
    assert rx._legacy_name(ctx, "all_comparisons.csv") == "all_comparisons_baselines.csv"


def test_log_master_locked_times_out_on_held_lock(tmp_path):
    ctx = RunContext("lock test", sample_frac=0.05, smoke=True, root=tmp_path)
    (tmp_path / rx.MASTER_LOCK.name).write_text("other")
    with pytest.raises(TimeoutError):
        rx.log_master_locked(ctx, [ctx.master_row(exp_id="m", model="M", fold="all")],
                             timeout_s=0.5, stale_s=3600)
    # rows are still kept in the per-run file
    assert len(pd.read_csv(ctx.run_dir / "results_master_rows.csv")) == 1


# ----- U1 tuned LightGBM ------------------------------------------------------------------
def test_tuned_lgbm_early_stops_on_auc_only():
    X, y = make_classification(n_samples=3000, n_features=20, n_informative=6,
                               weights=[0.9], flip_y=0.05, random_state=0)
    model = TunedLightGBMClassifier(learning_rate=0.1, max_estimators=400, patience=30,
                                    fold=3, n_jobs=2).fit(X, y)
    curve = model.inner_auc_curve_
    assert model.fit_info_["es_metrics_tracked"] == "auc"
    assert model.best_iteration_ == int(np.argmax(curve)) + 1
    assert model.fit_info_["inner_split_seed"] == 45
    assert model.refit_n_estimators_ == int(round(model.best_iteration_ / 0.9))
    assert model.model_.n_estimators == model.refit_n_estimators_
    assert model.model_.get_params()["class_weight"] is None
    assert len(curve) < 400 or model.best_iteration_ == 400  # stopped early or ran out
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), 2) and roc_auc_score(y, proba[:, 1]) > 0.7


def test_set_fold_only_touches_tuned_lgbm():
    model = rx._set_fold(TunedLightGBMClassifier(), 4)
    assert model.get_params()["fold"] == 4
    other = rx.lightgbm(42)
    assert rx._set_fold(other, 4) is other


# ----- subgroup metric helper -------------------------------------------------------------
def test_subgroup_metrics_matches_direct_computation():
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 2, n)
    p = np.clip(y * 0.3 + rng.random(n) * 0.7, 0, 1)
    groups = np.where(rng.random(n) < 0.2, "Revolving loans", "Cash loans").astype(object)
    groups[:3] = None
    folds = np.arange(n) % 5 + 1
    rows = {r["subgroup"]: r for r in subgroup_metrics(y, p, groups, fold_ids=folds)}
    assert set(rows) == {"Cash loans", "Revolving loans", "<missing>"}
    cash = groups == "Cash loans"
    assert rows["Cash loans"]["n"] == cash.sum()
    assert rows["Cash loans"]["default_rate"] == pytest.approx(y[cash].mean())
    assert rows["Cash loans"]["AUROC"] == pytest.approx(roc_auc_score(y[cash], p[cash]))
    per_fold = [roc_auc_score(y[cash & (folds == f)], p[cash & (folds == f)]) for f in range(1, 6)]
    assert rows["Cash loans"]["AUROC_fold_mean"] == pytest.approx(np.mean(per_fold))
    single = subgroup_metrics([0, 0, 1], [0.1, 0.2, 0.3], ["a", "a", "b"])
    assert all(np.isnan(r["AUROC"]) for r in single)
