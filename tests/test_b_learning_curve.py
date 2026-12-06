import numpy as np
import pandas as pd
import pytest

from scripts.findings import b_learning_curve as b


def test_nested_stratified_subsamples():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.08).astype(int)
    fr = [0.05, 0.10, 0.25, 0.50, 1.0]
    subs = b.nested_subsamples(y, fr, seed=43)
    assert len(subs[1.0]) == len(y)
    for small, big in zip(fr[:-1], fr[1:]):
        assert set(subs[small]) <= set(subs[big])
    for f in fr[:-1]:
        s = subs[f]
        assert abs(len(s) - f * len(y)) <= 2
        assert abs(y[s].mean() - y.mean()) < 0.005
    again = b.nested_subsamples(y, fr, seed=43)
    assert all(np.array_equal(subs[f], again[f]) for f in fr)
    assert not np.array_equal(subs[0.5], b.nested_subsamples(y, fr, seed=44)[0.5])


def test_parse_fractions():
    assert b.parse_fractions("1.0,0.05,0.10,0.05") == [0.05, 0.10, 1.0]
    with pytest.raises(ValueError):
        b.parse_fractions("0,0.5")
    with pytest.raises(ValueError):
        b.parse_fractions("1.5")


def _oof_files(tmp_path, n=300):
    rng = np.random.default_rng(1)
    ids = np.arange(100000, 100000 + n)
    y = (rng.random(n) < 0.2).astype(int)
    fold = np.arange(n) % 5 + 1
    p1, p2 = rng.random(n), rng.random(n)
    pd.DataFrame({"SK_ID_CURR": ids[::-1], "TARGET": y[::-1].astype(float),
                  "PREDICTION": p1[::-1], "fold": fold[::-1]}).to_csv(tmp_path / "r1.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "fold": fold, "u1_seed42": p2,
                  "u1_seed1": p1}).to_csv(tmp_path / "u1.csv", index=False)
    return ids, y, fold, p1, p2


def test_load_reused_full_aligns_and_checks(tmp_path):
    ids, y, fold, p1, p2 = _oof_files(tmp_path)
    out = b.load_reused_full(ids, y, fold, tmp_path / "r1.csv", tmp_path / "u1.csv")
    assert np.allclose(out["lgbm"], p1) and np.allclose(out["u1"], p2)
    bad = fold.copy()
    bad[0] = bad[0] % 5 + 1
    with pytest.raises(ValueError, match="fold"):
        b.load_reused_full(ids, y, bad, tmp_path / "r1.csv", tmp_path / "u1.csv")
    with pytest.raises(ValueError, match="missing"):
        b.load_reused_full(np.append(ids, 1), np.append(y, 0), np.append(fold, 1),
                           tmp_path / "r1.csv", tmp_path / "u1.csv")


def _synthetic_oof(n=4000, fractions=(0.05, 0.1, 0.25, 0.5, 1.0), n_full=200000):
    rng = np.random.default_rng(2)
    y = (rng.random(n) < 0.1).astype(int)
    z = rng.normal(size=n)
    oof = pd.DataFrame({"SK_ID_CURR": np.arange(n), "TARGET": y, "fold": np.arange(n) % 5 + 1})
    n_by = {}
    for f in fractions:
        n_by[f] = f * n_full
        for model, base in (("lgbm", 0.8), ("u1", 0.9)):
            signal = base * (1 - 0.4 * f ** -0.5 / 0.05 ** -0.5)   # grows with f
            score = signal * y + z + 0.3 * rng.normal(size=n)
            oof[b.column_name(model, f)] = 1.0 / (1.0 + np.exp(-(score - 2.0)))
    return oof, list(fractions), n_by, n_full


def test_pooled_tables_and_delong():
    oof, fr, n_by, _ = _synthetic_oof()
    pooled, dl = b.pooled_tables(oof, fr, n_train_by_fraction=n_by)
    assert len(pooled) == 2 * len(fr) and len(dl) == len(fr)
    assert {"AUROC", "PR-AUC", "Brier", "ECE"} <= set(pooled.columns)
    u1 = pooled[pooled.model == "u1"].set_index("fraction")["AUROC"]
    assert u1.loc[1.0] > u1.loc[0.05]
    assert (dl["delta_u1_minus_lgbm"] == dl["auroc_u1"] - dl["auroc_lgbm"]).all()


def test_power_law_recovers_known_curve():
    n = np.array([0.05, 0.1, 0.25, 0.5, 1.0]) * 246000
    auc = b.power_law(n / n[-1], 0.80, 0.01, 0.4)
    a, bb, c = b.fit_power_law(n, auc, n[-1])
    assert abs(a - 0.80) < 1e-3 and abs(bb - 0.01) < 1e-3 and abs(c - 0.4) < 0.05
    assert np.isnan(b.fit_power_law(n[:2], auc[:2], n[-1])[0])


def test_power_law_tables_labelled_and_bootstrapped():
    oof, fr, n_by, n_full = _synthetic_oof()
    tab = b.power_law_tables(oof, fr, n_by, n_full, n_boot=5)
    assert (tab["label"].str.contains("EXTRAPOLATION")).all()
    assert {"lgbm", "u1", "u1-lgbm"} <= set(tab["model"])
    assert {"a_asymptote", "backtest_error", "auroc_at_2x", "fit_at_bound"} <= set(tab["quantity"])


def test_reuse_full_requires_full_sample():
    with pytest.raises(ValueError, match="sample-frac"):
        b.run(sample_frac=0.05, reuse_full=True)
