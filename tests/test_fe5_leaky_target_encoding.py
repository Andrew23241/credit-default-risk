import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from scripts.findings.fe5_leaky_target_encoding import (
    ARMS, build_replacements, fold_rows, knn_target_mean, patched, run_arms,
    smoothed_target_map, split_seen, summarize, te_columns)


def test_smoothed_map_formula():
    v = pd.Series(["a", "a", "b"])
    m = smoothed_target_map(v, [1, 0, 1], prior=0.5, smoothing=2.0)
    assert abs(m["a"] - (1 + 1.0) / (2 + 2)) < 1e-12
    assert abs(m["b"] - (1 + 1.0) / (1 + 2)) < 1e-12


def test_te_columns_unseen_category_gets_prior():
    cats = {"c": pd.Series(["a", "a", "b", "z"])}
    y = np.array([1, 0, 1, 0])
    out = te_columns(cats, y, fit_rows=[0, 1, 2], apply_rows=[3], smoothing=1.0)
    assert abs(out[0, 0] - 2 / 3) < 1e-6


def test_knn_includes_self_when_query_in_fit():
    Z = np.array([[0.0], [10.0], [20.0], [30.0]], dtype=np.float32)
    y = np.array([1, 0, 0, 0])
    insample = knn_target_mean(Z, y, Z, k=1, n_jobs=1)
    assert np.array_equal(insample, y.astype(np.float32))


def test_patched_restores():
    M = np.zeros((3, 4), dtype=np.float32)
    with patched(M, [1, 3], np.ones((3, 2))):
        assert M[:, [1, 3]].sum() == 6
    assert M.sum() == 0


def test_split_seen_stratified():
    y = np.array([0] * 80 + [1] * 20)
    m = split_seen(y, fold=1)
    assert m.sum() == 50 and y[m].sum() == 10


def _synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    # a pure-noise high-cardinality category: any lift from encoding it is leakage
    cat = pd.Series(rng.integers(0, 150, n).astype(str))
    Z = rng.normal(size=(n, 2)).astype(np.float32)
    y = (rng.random(n) < 0.3).astype(int)
    return {"c": cat}, Z, y


def test_leaky_arms_inflate_on_noise_and_fold_safe_does_not():
    cats, Z, y = _synthetic()
    idx = np.arange(len(y))
    tr, va = idx[:400], idx[400:]
    seen = split_seen(y[va], fold=1)
    rep = build_replacements(cats, Z, y, tr, va, seen, k=5, n_jobs=1)
    # base matrices: [te, knn] fold-safe (train in-sample is replaced only by c arms)
    from scripts.findings.fe5_leaky_target_encoding import te_columns as tc
    rng = np.random.default_rng(1)
    safe_train_te = rng.random((len(tr), 1)).astype(np.float32)  # stand-in OOF column
    Xtr = np.column_stack([safe_train_te, rng.random(len(tr))]).astype(np.float32)
    Xva = np.column_stack([tc(cats, y, tr, va), rep["knn_safe_valid"]]).astype(np.float32)
    before = (Xtr.copy(), Xva.copy())
    preds, secs = run_arms(lambda: LogisticRegression(), Xtr, y[tr], Xva, y[va],
                           [0], [1], rep, seen)
    assert set(preds) == set(ARMS)
    assert np.array_equal(Xtr, before[0]) and np.array_equal(Xva, before[1])
    rows = fold_rows(1, y[va], preds, seen, secs)
    df = pd.DataFrame(rows).set_index("arm")
    # labels of the validation rows leak into b_both -> clear inflation on pure noise
    assert df.loc["b_both", "auroc_valid"] > df.loc["a_fold_safe", "auroc_valid"] + 0.1
    # b_split: leaked half is optimistic vs the truly unseen half
    assert df.loc["b_split", "auroc_seen"] > df.loc["b_split", "auroc_unseen"] + 0.1
    oof = pd.DataFrame({"y": y[va], "v_seen": seen, "fold": 1, **preds})
    s = summarize(pd.DataFrame(rows), oof).set_index("arm")
    assert s.loc["a_fold_safe", "inflation_vs_a_mean"] == 0.0
    assert "pooled_delta_vs_a" in s.columns
