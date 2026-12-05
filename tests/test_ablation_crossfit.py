"""Leakage and wiring tests for the E0-E9 / G0-G3 ablation runner (audit P0-03-14/15).

Synthetic data only; the whole file runs in well under a minute.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from src import ablation_experiments as ab
from src.data_loader import generate_synthetic_application


class _MemorisingGenerator:
    """Records the row ids it was fitted on; features = [seen-in-fit flag, 1-NN label]."""

    log = []

    def fit(self, X, y):
        self.ids_ = X[:, 0].astype(int)
        self.X_, self.y_ = X[:, 1:], np.asarray(y)
        self.transformed_ = []
        _MemorisingGenerator.log.append(self)
        return self

    def transform(self, X):
        ids = X[:, 0].astype(int)
        self.transformed_.append(ids)
        seen = np.isin(ids, self.ids_).astype(np.float32)
        nearest = np.argmin(((X[:, None, 1:] - self.X_[None]) ** 2).sum(axis=2), axis=1)
        return np.column_stack((seen, self.y_[nearest]))


def test_crossfit_train_rows_never_come_from_a_model_fitted_on_them():
    rng = np.random.default_rng(0)
    n_train, n_valid = 300, 100
    X = np.column_stack((np.arange(n_train + n_valid), rng.normal(size=(n_train + n_valid, 3))))
    y = rng.integers(0, 2, n_train + n_valid)  # random labels: nothing to learn
    _MemorisingGenerator.log = []
    result = ab.crossfit_feature(_MemorisingGenerator, X[:n_train], y[:n_train],
                                 X[n_train:], X[n_train:], n_inner=3, seed=7)
    inner, full = _MemorisingGenerator.log[:3], _MemorisingGenerator.log[3]
    for generator in inner:  # each inner model transforms only rows it did not see
        transformed = np.concatenate(generator.transformed_)
        assert not np.intersect1d(transformed, generator.ids_).size
    held = np.sort(np.concatenate([np.concatenate(g.transformed_) for g in inner]))
    assert np.array_equal(held, np.arange(n_train))  # every train row covered exactly once
    assert np.array_equal(np.sort(full.ids_), np.arange(n_train))  # full fit = outer-train
    assert result.train[:, 0].max() == 0 and result.valid[:, 0].max() == 0
    # A memorising 1-NN feature would reproduce the label in-sample (100%); cross-fitted ~50%.
    assert abs(np.mean(result.train[:, 1] == y[:n_train]) - 0.5) < 0.12
    assert result.test.shape == (n_valid, 2)


def test_isolation_forest_import_and_finite_score():
    from sklearn.ensemble import IsolationForest

    assert ab.IsolationForest is IsolationForest
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5)).astype(np.float32)
    y = (rng.random(400) < 0.2).astype(int)
    X[y == 1] += 3.0
    feature = ab.IsolationForestFeature(n_estimators=20, max_fit_rows=200,
                                        random_state=3, n_jobs=1).fit(X, y)
    score = feature.transform(X)
    assert score.shape == (400, 1) and np.isfinite(score).all()
    assert roc_auc_score(y, score[:, 0]) > 0.8  # shifted rows are anomalous w.r.t. y=0


def test_lda_feature_is_finite_and_directional():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 6))
    y = (rng.random(500) < 0.3).astype(int)
    X[:, 0] += 1.5 * y
    X[:, 1] = X[:, 0] * 0.999 + rng.normal(scale=1e-3, size=500)  # near-collinear column
    score = ab.LDAFeature().fit(X, y).transform(X)
    assert np.isfinite(score).all() and roc_auc_score(y, score[:, 0]) > 0.75


def test_crossfit_stacker_on_noise_is_near_chance():
    rng = np.random.default_rng(3)
    n = 4000
    base = rng.random((n, 3))
    y = (rng.random(n) < 0.3).astype(int)
    folds = rng.integers(1, 6, n)
    oof, test, _ = ab.crossfit_stacker(base, y, folds, base_test=rng.random((50, 3)), seed=42)
    assert np.isfinite(oof).all() and test.shape == (50,)
    assert abs(roc_auc_score(y, oof) - 0.5) < 0.05


def _synthetic_cache():
    frame = generate_synthetic_application(n_rows=500, seed=11)
    y = frame["TARGET"].to_numpy(np.int32)
    X = frame.drop(columns=["TARGET", "SK_ID_CURR"])
    settings = ab.resolve_settings({}, smoke=True)
    settings.update({"n_estimators": 5, "n_jobs": 1, "fl_fit_rows": 120,
                     "prototype_fit_rows": 200, "iforest_estimators": 10, "fixed_k": 3,
                     "fl_max_medoids": 3, "hier_max_medoids": 3})
    rows = np.random.default_rng(0).permutation(len(y))
    train, valid = np.sort(rows[:400]), np.sort(rows[400:])
    return ab.FoldCache(1, X, X.iloc[:30], y, train, valid, settings, seed=42), settings


def test_stage_matrices_e3_adds_indicators_and_e8_keeps_prototypes():
    cache, settings = _synthetic_cache()
    width = {}
    for stage in ("E2", "E3", "E4", "E7", "E8", "G1", "G3"):
        Xt, Xv, Xtest, info = cache.stage_matrices(stage)
        assert Xt.shape[0] == 400 and Xv.shape[0] == 100 and Xtest.shape[0] == 30
        assert Xt.shape[1] == Xv.shape[1] == Xtest.shape[1]
        width[stage] = Xt.shape[1]
        if stage in ("E4", "E7", "E8"):
            assert info["n_prototypes_c0"] > 0 and info["n_prototypes_c1"] > 0
    assert width["E3"] > width["E2"]  # missingness indicators
    assert width["E8"] == width["E7"]  # E8 keeps every prototype / one-class feature
    assert width["E4"] == width["E3"] + 2 * min(settings["top_m"], settings["fixed_k"]) + 2
    assert width["E7"] > width["E4"]
    assert width["G1"] == width["E3"] + 1 and width["G3"] == width["E3"] + 2
    for name in ("proto_fixed", "proto_fl", "proto_hier", "iforest", "lda"):
        assert np.isfinite(cache.block(name)["train"]).all()


def test_stage_expansion_adds_prerequisites():
    compute, reported = ab._expand_stages(["E9", "G0", "G1"])
    assert compute == ["E3", "E8", "E9", "G0", "G1"]
    assert reported == ["E9", "G0", "G1"]


def test_geometry_stage_alone_pulls_in_e3_reference():
    compute, reported = ab._expand_stages(["G2"])
    assert compute == ["E3", "G2"]
    assert reported == ["G2"]
