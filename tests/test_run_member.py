"""scripts.push.run_member: alternative ensemble members (xgb / cat / dart / mlp) under the U1
protocol analogue. Synthetic data only (tiny caps), plus an end-to-end run of main() against a
synthetic push directory (monkeypatched rp.PUSH / rp._META) that checks output format and that
the inner holdout never contains outer valid rows."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.push import run_member as rm
from scripts.push import run_push as rp

TINY = {"xgb": dict(max_rounds=60, patience=10), "cat": dict(max_rounds=60, patience=10),
        "dart": dict(max_rounds=40, patience=10), "mlp": dict(max_epochs=3, patience=2)}


def synth(n=1200, d=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    logit = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3] - 1.5
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int32)
    X[rng.random(n) < 0.3, 4] = np.nan       # informative-free missing column
    X[:, 5] = 3.0                             # constant column
    X[rng.random(n) < 0.2, 6] = np.inf        # inf -> NaN
    X[:, 7] = np.where(np.isnan(X[:, 4]), np.nan, X[:, 7])  # same missing pattern as col 4
    return X, y


@pytest.mark.parametrize("name", ["xgb", "cat", "dart", "mlp"])
def test_learner_fits_and_predicts_probabilities(name):
    X, y = synth()
    Xv, _ = synth(n=300, seed=1)
    m = rm.make_learner(name, None, seed=42, fold=1, n_jobs=1, **TINY[name])
    m.fit(X, y)
    p = m.predict(Xv)
    assert p.shape == (300,) and p.dtype == np.float64
    assert np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1
    assert m.predict_proba(Xv).shape == (300, 2)
    assert 1 <= m.best_ <= TINY[name].get("max_rounds", TINY[name].get("max_epochs"))
    assert m.refit_n_ == max(1, round(m.best_ / 0.9))
    fi = m.fit_info_
    assert fi["inner_holdout_rows"] == 120 and fi["inner_fit_rows"] == 1080
    assert fi["inner_split_seed"] == 43
    # learns something on an easy synthetic signal
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, m.predict(X)) > 0.6


def test_inner_split_matches_u1_lightgbm():
    """Same inner holdout rows as TunedLightGBMClassifier for a given (seed, fold)."""
    from sklearn.model_selection import train_test_split
    _, y = synth()
    fi, ho = rm.inner_split(y, 42, 3)
    fi2, ho2 = train_test_split(np.arange(len(y)), test_size=0.10, stratify=y, random_state=45)
    assert np.array_equal(ho, ho2) and np.array_equal(fi, fi2)
    assert not np.intersect1d(fi, ho).size and len(fi) + len(ho) == len(y)


def test_tabular_prep_label_free_and_shapes():
    X, _ = synth()
    prep = rm.TabularPrep(seed=0, max_indicators=300).fit(X)
    assert 5 not in prep.keep_                       # constant column dropped
    assert list(prep.ind_) == [4, 6]                 # col 7 = duplicate pattern of col 4
    Z = prep.transform(X)
    assert Z.dtype == np.float32 and Z.shape == (len(X), prep.n_out_)
    assert np.isfinite(Z).all()
    assert set(np.unique(Z[:, -1])) <= {0.0, 1.0}


def test_tabular_prep_indicator_cap_and_dedup():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, 20)).astype(np.float32)
    for j in range(19):  # missing rate 0.06 + 0.02 j (deterministic prefixes)
        X[: int((0.06 + 0.02 * j) * n), j] = np.nan
    X[:, 19] = np.where(np.isnan(X[:, 18]), np.nan, 1.0)  # identical pattern to col 18
    prep = rm.TabularPrep(max_indicators=5).fit(X)
    assert list(prep.ind_) == [14, 15, 16, 17, 18]  # highest min(p,1-p); col 19 deduplicated


def _fake_push(tmp_path, n=900, n_test=150, d=10):
    rng = np.random.default_rng(3)
    y = (rng.random(n) < 0.25).astype(int)
    train_ids = np.arange(100000, 100000 + n)
    test_ids = np.arange(500000, 500000 + n_test)
    order = rng.permutation(n)
    folds = []
    for k in range(2):
        va = np.sort(order[k::2])
        tr = np.setdiff1d(np.arange(n), va)
        folds.append({"train": tr.tolist(), "valid": va.tolist()})
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[:, 0] += 1.5 * y
    Xt = rng.normal(size=(n_test, d)).astype(np.float32)
    for k, f in enumerate(folds, 1):
        for blk, cols in (("cache", slice(0, 6)), ("syn", slice(6, d))):
            dd = tmp_path / blk
            dd.mkdir(exist_ok=True)
            np.save(dd / f"fold{k}_fit.npy", X[f["train"]][:, cols])
            np.save(dd / f"fold{k}_valid.npy", X[f["valid"]][:, cols])
            np.save(dd / f"fold{k}_test.npy", Xt[:, cols])
            w = range(d)[cols]
            (dd / f"fold{k}_names.json").write_text(json.dumps([f"{blk}{j}" for j in w]))
    v2 = pd.DataFrame(rng.normal(size=(n + n_test, 3)).astype(np.float32),
                      columns=["a2_x", "a2_y", "b2_z"],
                      index=pd.Index(np.r_[train_ids, test_ids], name="SK_ID_CURR"))
    v2.to_parquet(tmp_path / "features_v2.parquet")
    meta = {"train_ids": train_ids.tolist(), "test_ids": test_ids.tolist(), "y": y.tolist(),
            "folds": folds}
    return meta


@pytest.mark.parametrize("smoke", [False, True])
def test_main_end_to_end_format_and_no_valid_in_holdout(tmp_path, monkeypatch, smoke):
    meta = _fake_push(tmp_path)
    monkeypatch.setattr(rp, "PUSH", tmp_path)
    monkeypatch.setattr(rp, "_META", meta)
    seen = []
    orig = rm.make_learner

    def spy(name, lr, seed, fold, n_jobs, smoke=False, mlp_refit=True, **over):
        m = orig(name, lr, seed, fold, n_jobs, smoke=smoke, mlp_refit=mlp_refit, **TINY[name])
        fit = m.fit

        def fit_spy(X, y):
            seen.append((fold, len(X)))
            return fit(X, y)
        m.fit = fit_spy
        return m
    monkeypatch.setattr(rm, "make_learner", spy)
    a = rm.build_parser().parse_args(
        ["--tag", "t", "--learner", "xgb", "--blocks", "base", "v2", "syn", "--folds", "1", "2",
         "--seeds", "42", "7", "--test", "--n-jobs", "1", "--drop", "b2_"]
        + (["--smoke", "--smoke-frac", "0.3"] if smoke else []))
    rows, info = rm.main(a)
    tag = "smoke_t" if smoke else "t"
    d = tmp_path / "runs" / tag
    met = pd.read_csv(d / "metrics.csv")
    assert list(met.columns) == ["fold", "seed", "AUROC", "n_features", "trees", "fit_s", "load_s"]
    assert (met["n_features"] == 6 + 2 + 4).all()           # base 6 + v2 (b2_ dropped) 2 + syn 4
    folds = [1] if smoke else [1, 2]
    assert sorted(met["fold"].unique()) == folds
    for k in folds:
        f = meta["folds"][k - 1]
        n_va = len(info["folds"][str(k)].get("smoke_valid_rows", f["valid"]))
        for s in (42, 7):
            pv = np.load(d / f"fold{k}_seed{s}_valid.npy")
            pt = np.load(d / f"fold{k}_seed{s}_test.npy")
            assert pv.dtype == np.float64 and pv.shape == (n_va,)
            assert pt.shape == (150,) and ((pt >= 0) & (pt <= 1)).all()
        # global inner-holdout rows: subset of the fit part, disjoint from the valid part
        fit_rows = np.asarray(info["folds"][str(k)].get("smoke_fit_rows", f["train"]))
        y = np.asarray(meta["y"])[fit_rows]
        _, ho = rm.inner_split(y, 42, k)
        assert not np.intersect1d(fit_rows[ho], f["valid"]).size
    assert all(n == (len(info["folds"][str(k)].get("smoke_fit_rows", meta["folds"][k - 1]["train"])))
               for k, n in seen)
    assert json.loads((d / "info.json").read_text())["learner"] == "xgb"
