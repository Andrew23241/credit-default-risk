"""Tests for scripts/push/stack_multi.py on synthetic data (no real files touched)."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from scripts.push import stack_multi as sm


def _signal(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2.0 + 1.2 * a + 1.2 * b)))).astype(int)
    # two members each seeing a different half of the signal -> a combination must help
    Z = np.column_stack([1.2 * a + 0.3 * rng.normal(size=n), 1.2 * b + 0.3 * rng.normal(size=n)])
    fold = rng.integers(1, 6, n)
    cell = rng.integers(0, sm.N_CELLS, n)
    return Z, y, fold, cell


def test_logit_clip_and_roundtrip():
    p = np.array([0.0, 0.2, 0.5, 1.0])
    z = sm.logit(p)
    assert np.isfinite(z).all()
    np.testing.assert_allclose(1 / (1 + np.exp(-z[1:3])), p[1:3])


def test_rank_avg_ecdf_on_fit_scale():
    Z = np.column_stack([np.arange(10.0), np.arange(10.0)[::-1]])
    m = sm.RankAvg().fit(Z)
    s = m.score(np.array([[-1.0, 100.0], [100.0, -1.0], [4.0, 5.0]]))
    np.testing.assert_allclose(s, [0.5, 0.5, 0.5])
    s2 = m.score(np.array([[9.0, 9.0], [0.0, 0.0]]))
    assert np.all((s2 >= 0) & (s2 <= 1))
    one = sm.RankAvg().fit(Z[:, :1]).score(np.array([[-5.0], [4.0], [50.0]]))
    np.testing.assert_allclose(one, [0.0, 0.45, 1.0])


def test_crossfit_combiners_beat_single_member():
    Z, y, fold, cell = _signal()
    s_a, inf_a = sm.crossfit(sm.BestSingle, Z, y, cell, fold)
    assert set(inf_a) == {1, 2, 3, 4, 5}
    a_auc = roc_auc_score(y, s_a)
    for cls in (sm.RankAvg, sm.LogitLR, sm.NonNegLogit, sm.SegLR):
        s, _ = sm.crossfit(cls, Z, y, cell, fold)
        assert not np.isnan(s).any()
        assert roc_auc_score(y, s) > a_auc + 0.03, cls.name


def test_crossfit_never_sees_held_fold():
    Z, y, fold, cell = _signal(2000)

    class Spy(sm.BestSingle):
        seen = []

        def fit(self, Z, y, cell=None):
            Spy.seen.append(len(y))
            return super().fit(Z, y, cell)

    sm.crossfit(Spy, Z, y, cell, fold)
    assert Spy.seen == [int((fold != k).sum()) for k in range(1, 6)]


def test_nonneg_weights_nonnegative_and_drop_inverted_member():
    Z, y, fold, cell = _signal()
    Z3 = np.column_stack([Z, -Z[:, 0] + 0.1])  # inverted copy of member 0
    m = sm.NonNegLogit().fit(Z3, y)
    assert np.all(m.w_ >= 0)
    assert m.w_[2] < 1e-6
    assert m.converged_
    lr = sm.LogitLR().fit(Z, y)
    info = lr.info()
    assert len(info["coef_raw"]) == 2 and all(c > 0 for c in info["coef_raw"])
    # raw-scale coefficients reproduce the pipeline's decision function
    np.testing.assert_allclose(info["intercept_raw"] + Z @ np.array(info["coef_raw"]),
                               lr.score(Z), rtol=1e-6, atol=1e-8)


def test_seg_design_shape():
    Z = np.ones((5, 3))
    cell = np.array([0, 1, 11, 5, 5])
    X = sm.SegLR().design(Z, cell)
    assert X.shape == (5, 3 + 12 + 36)
    assert X[2, 3 + 11] == 1 and X[2, 3 + 12 + 0 * 12 + 11] == 1


def test_segment_cells_mapping():
    c = sm.segment_cells([0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 0, 1, 1], [0, 1, 3, 4, 10, 0, 2])
    assert c.tolist() == [0, 1, 1, 11, 8, 9, 4]
    assert c.max() < sm.N_CELLS


def test_segments_from_raw(tmp_path):
    pd.DataFrame({"SK_ID_CURR": [1, 1, 3]}).to_csv(tmp_path / "bureau.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": [1, 2, 2, 2, 2, 3], "X": 0}).to_csv(
        tmp_path / "previous_application.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": [1, 2], "EXT_SOURCE_3": [0.5, np.nan], "TARGET": [0, 1]}).to_csv(
        tmp_path / "application_train.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": [3, 4], "EXT_SOURCE_3": [np.nan, 0.1]}).to_csv(
        tmp_path / "application_test.csv", index=False)
    c = sm.segments_from_raw(tmp_path, [1, 2, 3, 4])
    # 1: bureau, ext ok, 1 prev -> 6+0+1; 2: no bureau, missing, 4 prev -> 0+3+2
    # 3: bureau, missing, 1 prev -> 6+3+1; 4: none, ok, 0 prev -> 0
    assert c.tolist() == [7, 5, 10, 0]


def test_choose_rule():
    good = {"delta": 0.002, "p": 0.01}
    weak = {"delta": 0.002, "p": 0.2}
    aucs = {"a_best_single": 0.80, "b_rank_avg": 0.801, "c_lr": 0.802}
    assert sm.choose(aucs, {"b_rank_avg": good, "c_lr": good})[0] == "c_lr"
    assert sm.choose(aucs, {"b_rank_avg": good, "c_lr": weak})[0] == "a_best_single"
    assert sm.choose({"a_best_single": 0.81, "c_lr": 0.80}, {"c_lr": good})[0] == "a_best_single"


# ----------------------------------------------------------------------------- file-level

def _meta(n_tr=3000, n_te=400, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_tr)
    folds = [{"train": np.setdiff1d(perm, perm[k::5]).tolist(), "valid": np.sort(perm[k::5]).tolist()}
             for k in range(5)]
    train_ids = (100000 + np.arange(n_tr)).tolist()
    test_ids = (900000 + np.arange(n_te)).tolist()
    a = rng.normal(size=n_tr)
    y = (rng.random(n_tr) < 1 / (1 + np.exp(-(-2 + 1.5 * a)))).astype(int)
    return {"train_ids": train_ids, "test_ids": test_ids, "y": y.tolist(), "folds": folds}, a


def _write_run(d, meta, a, seeds, folds, noise, seed):
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    for k in folds:
        va = np.asarray(meta["folds"][k - 1]["valid"])
        for s in seeds:
            z = 1.5 * a[va] + noise * rng.normal(size=len(va)) - 2
            np.save(d / f"fold{k}_seed{s}_valid.npy", 1 / (1 + np.exp(-z)))
            np.save(d / f"fold{k}_seed{s}_test.npy", rng.random(len(meta["test_ids"])))


def test_load_run_member_seed_filter_and_missing_folds(tmp_path):
    meta, a = _meta()
    _write_run(tmp_path / "r", meta, a, [42, 1], [1, 2, 3], 1.0, 0)
    oof, tests, used = sm.load_run_member(tmp_path / "r", meta)
    assert used == {1: [1, 42], 2: [1, 42], 3: [1, 42]}
    va = np.asarray(meta["folds"][0]["valid"])
    exp = (np.load(tmp_path / "r" / "fold1_seed42_valid.npy") + np.load(tmp_path / "r" / "fold1_seed1_valid.npy")) / 2
    np.testing.assert_allclose(oof[va], exp)
    assert np.isnan(oof[np.asarray(meta["folds"][4]["valid"])]).all()
    _, _, used42 = sm.load_run_member(tmp_path / "r", meta, seeds=[42])
    assert used42 == {1: [42], 2: [42], 3: [42]}
    assert len(tests[1]) == 2


def test_load_nn_member_with_ids(tmp_path):
    meta, _ = _meta()
    d = tmp_path / "nn"
    d.mkdir()
    tid = np.asarray(meta["train_ids"])
    va = np.asarray(meta["folds"][0]["valid"])
    ids = tid[va][:50]
    (d / "fold1_names.json").write_text(json.dumps(["nn_logit", "nn_prev", "nn_bur"]))
    M = np.zeros((50, 3), np.float32)
    M[:, 0] = np.arange(50)
    np.save(d / "fold1_valid.npy", M)
    np.save(d / "fold1_valid_ids.npy", ids)
    np.save(d / "fold1_test.npy", np.ones((len(meta["test_ids"]), 3), np.float32))
    oof, tests, used = sm.load_nn_member(d, meta)
    assert used == {1: 50}
    np.testing.assert_allclose(oof[va[:50]], np.arange(50))
    assert np.isnan(oof).sum() == len(tid) - 50
    assert tests[1][0].shape == (len(meta["test_ids"]),)


def _setup_repo(tmp_path, monkeypatch, meta, a, partial=True):
    push = tmp_path / "push"
    raw = tmp_path / "raw"
    (push / "cache").mkdir(parents=True)
    raw.mkdir()
    (push / "cache" / "meta.json").write_text(json.dumps(meta))
    _write_run(push / "runs" / "A", meta, a, [42], [1, 2, 3, 4, 5], 1.2, 1)
    _write_run(push / "runs" / "B", meta, a, [42, 1], [1, 2, 3, 4] if partial else [1, 2, 3, 4, 5], 1.2, 2)
    rng = np.random.default_rng(3)
    tid, teid = np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"])
    pd.DataFrame({"SK_ID_CURR": rng.choice(tid, 2000)}).to_csv(raw / "bureau.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": rng.choice(np.r_[tid, teid], 5000)}).to_csv(
        raw / "previous_application.csv", index=False)
    tr = pd.DataFrame({"SK_ID_CURR": tid, "TARGET": meta["y"], "EXT_SOURCE_3": rng.random(len(tid)),
                       "AMT": rng.normal(size=len(tid)), "CAT": "x"})
    tr.loc[rng.random(len(tid)) < 0.2, "EXT_SOURCE_3"] = np.nan
    te = pd.DataFrame({"SK_ID_CURR": teid, "EXT_SOURCE_3": rng.random(len(teid)),
                       "AMT": rng.normal(1.0, size=len(teid)), "CAT": "y"})
    tr.to_csv(raw / "application_train.csv", index=False)
    te.to_csv(raw / "application_test.csv", index=False)
    u1 = tmp_path / "u1.csv"
    pd.DataFrame({"SK_ID_CURR": tid, "u1_bag3": 1 / (1 + np.exp(-(1.5 * a - 2 + rng.normal(size=len(a)))))}
                 ).to_csv(u1, index=False)
    monkeypatch.setattr(sm, "PUSH", push)
    monkeypatch.setattr(sm, "RAW", raw)
    monkeypatch.setattr(sm, "U1_OOF", u1)
    return push


def test_main_partial_folds_end_to_end(tmp_path, monkeypatch):
    meta, a = _meta()
    push = _setup_repo(tmp_path, monkeypatch, meta, a, partial=True)
    args = sm.parse(["--name", "t", "--tags", "A", "B", "--test-like", "--n-jobs", "1",
                     "--test-like-frac", "1.0"])
    res = sm.main(args)
    assert res["common_folds"] == [1, 2, 3, 4]
    assert any("restricted" in n for n in res["notes"])
    assert res["n_rows"] == sum(len(meta["folds"][k]["valid"]) for k in range(4))
    assert set(res["combiners"]) == set(sm.COMBINERS)
    assert res["chosen"] in sm.COMBINERS
    assert res["test"]["written"] is False  # partial folds, no --allow-partial
    assert res["test_like"]["adversarial"]["adv_auroc"] > 0.6  # AMT is shifted
    assert res["test_like"]["rows_top_quintile"] > 0
    oof = np.load(push / "stack" / "t" / "oof.npy")
    assert np.isnan(oof[np.asarray(meta["folds"][4]["valid"])]).all()
    assert (~np.isnan(oof)).sum() == res["n_rows"]
    assert (push / "stack" / "t" / "table.md").exists()
    for c in sm.COMBINERS:
        assert "vs_u1" in res["combiners"][c]


def test_main_complete_writes_submission(tmp_path, monkeypatch):
    meta, a = _meta(seed=1)
    push = _setup_repo(tmp_path, monkeypatch, meta, a, partial=False)
    res = sm.main(sm.parse(["--name", "full", "--tags", "A", "B"]))
    assert res["common_folds"] == [1, 2, 3, 4, 5]
    assert res["test"]["written"]
    sub = pd.read_csv(push / "stack" / "full" / "submission_full.csv")
    assert list(sub.columns) == ["SK_ID_CURR", "TARGET"]
    assert len(sub) == len(meta["test_ids"])
    assert sub["TARGET"].between(0, 1).all()
    # smoke: prefix, row subsample, first 2000 (here all 400) test rows
    res_s = sm.main(sm.parse(["--name", "x", "--tags", "A", "B", "--smoke"]))
    assert res_s["name"] == "smoke_x" and res_s["n_rows"] < res["n_rows"]
    assert (push / "stack" / "smoke_x" / "submission_smoke_x.csv").exists()


def test_adversarial_scores_detects_shift():
    rng = np.random.default_rng(0)
    tr = pd.DataFrame({"SK_ID_CURR": np.arange(2000), "TARGET": 0,
                       "f": rng.normal(size=2000), "g": rng.normal(size=2000)})
    te = pd.DataFrame({"SK_ID_CURR": 10_000 + np.arange(500), "f": rng.normal(1.5, size=500),
                       "g": rng.normal(size=500)})
    s, a, ncol = sm.adversarial_scores(tr, te, n_jobs=1, params={"n_estimators": 30})
    assert ncol == 2 and a > 0.75
    assert len(s) == 2000 and s.index[0] == 0
