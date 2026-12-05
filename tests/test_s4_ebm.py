import json

import numpy as np
import pytest

pytest.importorskip("interpret")

from scripts.findings.s4_ebm import ebm_terms, find_f4_pilot, ladder, run_arms  # noqa: E402


def _data(n=1200, p=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[rng.random(size=X.shape) < 0.05] = np.nan  # EBM must accept missing values
    logit = 1.5 * np.nan_to_num(X[:, 0]) - np.nan_to_num(X[:, 1]) + np.nan_to_num(X[:, 2] * X[:, 3])
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int32)
    return X, y, [f"f{j}" for j in range(p)]


def test_run_arms_shapes_and_signal(tmp_path):
    X, y, names = _data()
    preds, metrics, delong, ex = run_arms(X[:900], y[:900], X[900:], y[900:], names,
                                          top_k=5, interactions=2, n_jobs=1,
                                          outer_bags=1, max_rounds=200)
    assert set(preds) == {"free_lgbm", "lgbm_top5", "ebm_top5", "gam_top5"}
    assert all(len(p) == 300 for p in preds.values())
    assert {0, 1} <= set(ex["top_cols"])  # true signal columns selected
    assert (metrics.set_index("variant").loc["ebm_top5", "AUROC"]) > 0.7
    assert len(delong) == 5 and all("p" in d for d in delong)
    terms = ebm_terms(ex["ebm"])
    assert terms["is_interaction"].sum() <= 2
    assert ebm_terms(ex["gam"])["is_interaction"].sum() == 0

    # ladder against a fake F4 pilot with identical labels
    f4 = tmp_path / "20990101T000000Z_pilot_f4_interpretability_cost"
    f4.mkdir()
    (f4 / "summary.json").write_text(json.dumps({
        "protocol": "sample_frac=0.2, outer fold 1 only, seed 42, n_jobs=4",
        "metrics": [{"variant": "woe_oof", "n_features": 30, "AUROC": 0.7, "PR-AUC": 0.2,
                     "Brier": 0.07}]}), encoding="utf-8")
    np.savez(f4 / "valid_predictions.npz", y=y[900:], woe_oof=preds["free_lgbm"])
    d, s = find_f4_pilot(0.2, 1, smoke_dir=tmp_path)
    assert d == f4 and find_f4_pilot(0.05, 1, smoke_dir=tmp_path) == (None, None)
    lad, cross, note = ladder(d, s, metrics, y[900:], preds, ex["tag"])
    assert len(lad) == 1 + len(metrics) and len(cross) == 2 and "identical" in note
    _, cross2, note2 = ladder(d, s, metrics, 1 - y[900:], preds, ex["tag"])
    assert cross2 == [] and "differ" in note2
