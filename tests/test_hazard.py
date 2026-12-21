"""Tests for src/hazard.py (HAZ block): panel construction, Markov projection, leakage protocol."""
import numpy as np
import pandas as pd
import pytest

from src import hazard as hz


def _frame(rows):
    df = pd.DataFrame(rows, columns=["cur", "loan", "month", "state"])
    df["term"] = 12.0
    df["rem"] = 0.5
    return df


def test_build_panel_running_features():
    rows = []
    rows += [(1, 10, m, s) for m, s in zip(range(-6, 0), [0, 1, 2, 0, 0, 4])]
    rows += [(1, 11, m, s) for m, s in zip([-10, -9, -7], [0, 0, 0])]
    rows += [(2, 12, m, s) for m, s in zip(range(-8, 0), [0, 0, 0, 1, 2, 3, 3, 3])]
    rows += [(3, 13, m, s) for m, s in zip(range(-5, 0), [-1, 0, -1, 0, 0])]
    rows += [(3, 14, m, s) for m, s in zip(range(-12, 0), [0] + [4] * 11)]
    df = _frame(rows).sample(frac=1.0, random_state=0)  # unsorted input
    p = hz.build_panel(df, src=0)
    X = pd.DataFrame(p["X_t"], columns=hz.FEATS)
    X["cur"], X["month"], X["next"], X["bt6"] = p["cur_t"], p["month_t"], p["next_t"], p["bt6_t"]
    a = X[X.cur == 1].sort_values("month")
    a10 = a[a.month >= -6]
    assert a10["next"].tolist() == [1, 2, 0, 0, 4]
    assert np.isnan(a10["msld"].iloc[0]) and a10["msld"].iloc[1:].tolist() == [0, 0, 1, 2]
    assert a10["cures"].tolist() == [0, 0, 0, 1, 1]
    assert a10["worst"].tolist() == [0, 1, 2, 2, 2]
    assert a10["mob"].tolist() == [0, 1, 2, 3, 4]
    a11 = a[a.month < -6]
    assert a11["month"].tolist() == [-10] and a11["next"].tolist() == [0]  # gap -9 -> -7 dropped
    b = X[X.cur == 2].sort_values("month")
    assert b["bt6"].tolist() == [1, 1, -1, -1, -1, -1, -1]
    c = X[X.cur == 3].sort_values("month")
    # unknown -3 dropped (not first row); -4 -> -2 not consecutive; 0 -> 4 transitions of loan 14
    assert sorted(c["month"].tolist()) == [-12, -2]
    assert len(c) == 2
    # running loans: loan 12 (state 3 at -1) and loan 13 (state 0 at -1); not 10, 11, 14
    assert sorted(zip(p["cur_o"].tolist(), p["state_o"].tolist())) == [(2, 3), (3, 0)]
    assert set(p["present"].tolist()) == {1, 2, 3}


def test_closed_run_compaction_keeps_backtest_window():
    df = _frame([(1, 1, m, s) for m, s in zip(range(-20, 0), [0] * 3 + [4] * 17)])
    p = hz.build_panel(df, src=2)
    # transitions: -20->-19, -19->-18, -18->-17(closed); last state 0 row has full 6-month window
    assert p["next_t"].tolist() == [0, 0, 4]
    assert p["bt6_t"].tolist() == [0, 0, 0]


def test_step_features_updates():
    X0 = np.zeros((2, len(hz.FEATS)), np.float32)
    F = hz.FI
    X0[:, F["mob"]] = 5
    X0[:, F["rem"]] = [0.5, np.nan]
    X0[:, F["term"]] = [10, np.nan]
    X0[:, F["msld"]] = [3, np.nan]
    X0[:, F["worst"]] = [1, 0]
    X0[:, F["util"]] = [np.nan, 0.4]
    X0[:, F["util_chg3"]] = [np.nan, 0.2]
    X = hz.step_features(X0, 0, 4)
    assert X[:, F["mob"]].tolist() == [8, 8]
    assert X[0, F["rem"]] == pytest.approx(0.2) and np.isnan(X[1, F["rem"]])
    assert X[0, F["msld"]] == 6 and np.isnan(X[1, F["msld"]])
    assert X[:, F["worst"]].tolist() == [1, 0]
    assert X[1, F["util_chg3"]] == 0
    X = hz.step_features(X0, 2, 1)
    assert X[:, F["msld"]].tolist() == [0, 0] and X[:, F["worst"]].tolist() == [2, 2]
    assert X[:, F["bucket"]].tolist() == [2, 2]
    assert X[1, F["util_chg3"]] == pytest.approx(0.2)  # origin value kept at t = 1


def test_projection_equals_markov_chain():
    rng = np.random.default_rng(0)
    M = rng.dirichlet(np.ones(5), size=4)  # rows: source states 0..3

    def predict(X):
        return M[X[:, hz.FI["bucket"]].astype(int)].astype(np.float32)

    s0 = np.array([0, 1, 2, 3, 0])
    X0 = np.zeros((5, len(hz.FEATS)), np.float32)
    r = hz.project(predict, X0, s0, chunk=2)
    T = np.zeros((5, 5)); T[:4] = M; T[4, 4] = 1
    # first passage into {2, 3}: absorbing copy
    A = np.zeros((6, 6)); A[:5, :5] = T
    A[:, 5] += A[:, 2] + A[:, 3]; A[:, 2] = A[:, 3] = 0; A[5, 5] = 1
    A[2] = 0; A[3] = 0; A[2, 5] = A[3, 5] = 1  # unreachable after zeroing; keeps rows stochastic
    for i, s in enumerate(s0):
        e = np.zeros(6); e[s] = 1
        # first step leaves s via T (s itself may be 2/3, which is not counted as hit at t = 0)
        v = np.zeros(6); v[:5] = T[s]; v[5] = v[2] + v[3]; v[2] = v[3] = 0
        hits = {1: v[5]}
        for t in range(2, 13):
            v = v @ A
            hits[t] = v[5]
        for h in hz.HORIZONS:
            assert r[f"hit{h}"][i] == pytest.approx(hits[h], abs=1e-5)
        e5 = np.zeros(5); e5[s] = 1
        assert r["delq6"][i] == pytest.approx((e5 @ np.linalg.matrix_power(T, 6))[1:4].sum(), abs=1e-5)


def test_roll_prob():
    P = np.array([[0.7, 0.1, 0.1, 0.05, 0.05], [0.3, 0.3, 0.2, 0.1, 0.1]])
    assert hz.roll_prob(P, np.array([0, 1])) == pytest.approx([0.25, 0.3])


def _synthetic_panels(n_app=400, seed=0, id_feature=False):
    """Markov panels whose transitions depend on bucket and months on book."""
    rng = np.random.default_rng(seed)
    base = np.array([[0.90, 0.05, 0.005, 0.005, 0.04], [0.45, 0.30, 0.20, 0.02, 0.03],
                     [0.15, 0.15, 0.30, 0.37, 0.03], [0.05, 0.05, 0.10, 0.77, 0.03]])
    panels, loan = {}, 0
    for name, src in hz.SRC.items():
        rows = []
        for a in range(1, n_app + 1):
            risk = 1.0 + (a % 5) * 0.5
            for _ in range(rng.integers(0, 3)):
                loan += 1
                L = int(rng.integers(4, 24))
                start = -int(rng.integers(1, 6)) - L + 1
                s = 0
                for m in range(start, start + L):
                    rows.append((a, loan, m, s, risk))
                    if s == 4:
                        continue
                    p = base[s].copy(); p[1:4] *= risk; p /= p.sum()
                    s = int(rng.choice(5, p=p))
        df = pd.DataFrame(rows, columns=["cur", "loan", "month", "state", "risk"])
        df["term"] = 24.0
        df["rem"] = 0.5
        df["log_amt"] = df["cur"].astype(float) if id_feature else df["risk"]
        df["train_ok"] = True
        panels[name] = hz.build_panel(df, src)
    return panels


def _ids(n_app=400):
    ids = np.arange(1, n_app + 1)
    va = ids % 7 == 0
    return ids[~va][:-40], ids[va], ids[~va][-40:]


class _Recorder:
    def __init__(self, seen, log):
        self.seen, self.log = seen, log

    def predict(self, X):
        self.log.update(X[:, hz.FI["log_amt"]].astype(int).tolist())
        P = np.full((len(X), 5), 0.2, np.float32)
        return P


def test_leakage_protocol_inner_crossfit():
    panels = _synthetic_panels(id_feature=True)
    tr, va, te = _ids()
    recs = []

    def fit(X, y, w, es, seed):
        seen = set(X[:, hz.FI["log_amt"]].astype(int).tolist())
        rec = _Recorder(seen, set())
        recs.append(rec)
        return rec, {"best_iter": 1}

    F, diag = hz.fold_features(panels, tr, va, te, seed=7, fit=fit, log=lambda s: None)
    full, in0, in1 = recs
    assert full.seen <= set(tr.tolist())
    assert not (full.seen & (set(va.tolist()) | set(te.tolist())))
    # each inner model scores only applicants it never saw, and the two inner fit sets split tr
    assert in0.log and in1.log
    assert not (in0.seen & in0.log) and not (in1.seen & in1.log)
    assert in0.log <= set(tr.tolist()) and in1.log <= set(tr.tolist())
    assert not (in0.seen & in1.seen)
    # outer-valid / test applicants scored only by the full model (back-test too)
    assert (set(va.tolist()) | set(te.tolist())) & full.log
    assert not (full.log & set(tr.tolist()))
    assert list(F.columns) == hz.NAMES


def test_end_to_end_lightgbm():
    panels = _synthetic_panels(n_app=600, seed=1)
    tr, va, te = _ids(600)

    def fit(X, y, w, es, seed):
        return hz.fit_transition_model(X, y, w, es, seed, n_jobs=1, rounds=40,
                                       params={"num_leaves": 7, "min_child_samples": 20,
                                               "learning_rate": 0.15})

    F, diag = hz.fold_features(panels, tr, va, te, seed=3, fit=fit, log=lambda s: None)
    assert list(F.columns) == hz.NAMES and len(set(hz.NAMES)) == len(hz.NAMES)
    assert all(c.startswith("hz_") for c in hz.NAMES)
    assert F.dtypes.eq(np.float32).all()
    assert len(F) == len(np.unique(np.concatenate([tr, va, te])))
    v = F.to_numpy()
    assert not np.isinf(v).any()
    p = F[["hz_p30_3m", "hz_p30_6m", "hz_p30_12m"]].dropna()
    assert ((p.diff(axis=1).iloc[:, 1:] >= -1e-6).all()).all()  # monotone in horizon
    assert (p.to_numpy() >= 0).all() and (p.to_numpy() <= 1).all()
    bt = diag["backtest_6m"]["all"]
    assert bt["n"] > 50 and bt["auroc"] > 0.6
    roll = diag["valid_one_step_roll"]
    assert abs(roll["obs_rate"] - roll["pred_rate"]) < 0.05
    # riskier synthetic applicants (higher a % 5) project higher hazard
    ff = F.join(pd.Series(F.index % 5, index=F.index, name="r"))
    m = ff.groupby("r")["hz_max_haz_6m"].mean()
    assert m.iloc[-1] > m.iloc[0]


def test_backtest_from_current_and_timing_diag():
    panels = _synthetic_panels(n_app=300, seed=2)
    tr, va, te = _ids(300)

    def fit(X, y, w, es, seed):
        return hz.fit_transition_model(X, y, w, es, seed, n_jobs=1, rounds=20,
                                       params={"num_leaves": 7, "min_child_samples": 20})

    F, diag = hz.fold_features(panels, tr, va, te, seed=5, fit=fit, log=lambda s: None)
    bt = diag["backtest_6m"]
    assert bt["from_current"]["n"] <= bt["all"]["n"]
    assert set(diag["score_timing"]) == set(panels)
    # valid / test applicants with no panel rows anywhere get NaN, never 0
    assert F.loc[F["hz_n_running"].isna()].isna().all(axis=None)
