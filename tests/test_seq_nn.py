"""SEQ-MIL: packing, model, cross-fit protocol and gated stacker on synthetic data (fast)."""

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.push import stack_gated as sg
from src import seq_mil as sm
from src import seq_pack as sp

N_APP = 80
BIG = 7  # applicant with 40 previous loans (truncation to 32)


def make_raw(d, seed=0):
    rng = np.random.default_rng(seed)
    prev, pos, ins, cc, bur, bb = [], [], [], [], [], []
    pid, bid = 1000, 5000
    risk = rng.random(N_APP + 1) < 0.3
    for a in range(1, N_APP + 1):
        n_p = 40 if a == BIG else int(rng.integers(0, 5))
        if a == 3:
            n_p = 0
        for _ in range(n_p):
            pid += 1
            prev.append((pid, a, -int(rng.integers(1, 2000)), float(rng.uniform(1e4, 1e6)),
                         str(rng.choice(["Cash loans", "Consumer loans"]))))
            for mth in range(-30, 0):
                if rng.random() < 0.6:
                    dpd = int(rng.integers(5, 30)) if risk[a] and rng.random() < 0.5 else 0
                    pos.append((pid, a, mth, 24.0, 10.0, "Active", dpd, 0))
            for j in range(3):
                day = -int(rng.integers(1, 900))
                ins.append((pid, a, 1.0, j + 1, float(day), float(day + (10 if risk[a] else -2)),
                            100.0, 100.0))
        if a == 3:
            continue
        for _ in range(int(rng.integers(0, 4))):
            bid += 1
            bur.append((a, bid, -int(rng.integers(1, 3000)), float(rng.uniform(1e4, 1e6)),
                        str(rng.choice(["Active", "Closed"]))))
            for mth in range(-30, 1):
                bb.append((bid, mth, "1" if risk[a] and rng.random() < 0.3 else "C"))
    # deterministic probes
    pid += 1
    prev.append((pid, 1, -1, 5e4, "Cash loans"))
    pos += [(pid, 1, -1, 10.0, 4.0, "Active", 5, 2), (pid, 1, -25, 10.0, 9.0, "Active", 7, 0)]
    ins += [(pid, 1, 1.0, 1, -10.0, -5.0, 100.0, 30.0), (pid, 1, 1.0, 1, -10.0, -4.0, 100.0, 20.0)]
    cc.append((pid, 1, -2, 500.0, 1000.0, 0.0, 300.0, 100.0, 50.0, 0))
    bid += 1
    bur.append((2, bid, -1, 1e5, "Active"))
    bb += [(bid, 0, "C"), (bid, -1, "X")]
    P = pd.DataFrame(prev, columns=["SK_ID_PREV", "SK_ID_CURR", "DAYS_DECISION", "AMT_CREDIT",
                                    "NAME_CONTRACT_TYPE"])
    P.to_csv(d / "previous_application.csv", index=False)
    pd.DataFrame(pos, columns=["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "CNT_INSTALMENT",
                               "CNT_INSTALMENT_FUTURE", "NAME_CONTRACT_STATUS", "SK_DPD",
                               "SK_DPD_DEF"]).to_csv(d / "POS_CASH_balance.csv", index=False)
    pd.DataFrame(ins, columns=["SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_VERSION",
                               "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
                               "AMT_INSTALMENT", "AMT_PAYMENT"]).to_csv(
        d / "installments_payments.csv", index=False)
    pd.DataFrame(cc, columns=["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE",
                              "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_CURRENT",
                              "AMT_INST_MIN_REGULARITY", "AMT_PAYMENT_TOTAL_CURRENT",
                              "AMT_RECIVABLE", "SK_DPD"]).to_csv(d / "credit_card_balance.csv",
                                                                index=False)
    B = pd.DataFrame(bur, columns=["SK_ID_CURR", "SK_ID_BUREAU", "DAYS_CREDIT", "AMT_CREDIT_SUM",
                                   "CREDIT_ACTIVE"])
    B.to_csv(d / "bureau.csv", index=False)
    pd.DataFrame(bb, columns=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"]).to_csv(
        d / "bureau_balance.csv", index=False)
    ps = P.drop(columns="SK_ID_PREV").assign(order_time=P.DAYS_DECISION)
    ps["NAME_CONTRACT_TYPE"] = ps["NAME_CONTRACT_TYPE"].astype("category").cat.codes
    bs = B.drop(columns="SK_ID_BUREAU").assign(order_time=B.DAYS_CREDIT)
    bs["CREDIT_ACTIVE"] = bs["CREDIT_ACTIVE"].astype("category").cat.codes
    y = risk[1:].astype(int)
    return P, B, ps, bs, y


@pytest.fixture(scope="module")
def packed_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    P, B, ps, bs, y = make_raw(d)
    out = d / "pack"
    sp.pack(out, d, ps, bs, chunksize=50, log=lambda s: None)
    return out, P, B, y


def test_pack_truncation_and_order(packed_dir):
    out, P, _, _ = packed_dir
    k = sm.Packed(out)
    li, seg, cnt, rank = k.loans("prev", np.array([BIG, 3, 999]))
    assert cnt.tolist() == [32, 0, 0]
    days = P[P.SK_ID_CURR == BIG].DAYS_DECISION.sort_values(ascending=False).to_numpy()[:32]
    pos = np.searchsorted(k.tabs["prev"]["ids"], BIG)
    j = k.meta["tables"]["prev"]["static_names"].index("DAYS_DECISION")
    stored = np.asarray(k.tabs["prev"]["static"][li, j], dtype=np.float64) * 365.25
    assert np.allclose(stored, days, atol=1.0)
    assert rank.tolist() == list(range(32))
    assert k.tabs["prev"]["start"][pos] == li[0]


def test_pack_grid_values(packed_dir):
    out, P, _, _ = packed_dir
    k = sm.Packed(out)
    t = k.tabs["prev"]
    ch = t["channels"]
    li, _, _, _ = k.loans("prev", np.array([1]))
    probe = li[0]  # DAYS_DECISION -1 -> most recent loan of applicant 1
    r = t["seqrow"][probe]
    assert r >= 0
    g = np.asarray(t["seq"][r], dtype=np.float32)
    assert g[23, ch.index("pos_obs")] == 1
    assert np.isclose(g[23, ch.index("pos_dpd")], np.log1p(5), atol=1e-2)
    assert np.isclose(g[23, ch.index("pos_remain")], 0.4, atol=1e-2)
    assert g[:23, ch.index("pos_obs")].sum() == 0  # month -25 is outside the window
    # instalment due day -10 -> month -1; two partial payments 30 + 20 of 100 due
    assert g[23, ch.index("ins_obs")] == 1
    assert np.isclose(g[23, ch.index("ins_paid_due")], 0.5, atol=1e-2)
    assert np.isclose(g[23, ch.index("ins_due")], np.log1p(100), atol=2e-2)
    assert np.isclose(g[23, ch.index("ins_under")], np.log1p(1), atol=1e-2)
    assert np.isclose(g[22, ch.index("cc_util")], 0.5, atol=1e-2)
    assert np.isclose(g[22, ch.index("cc_pay_min")], np.log1p(1 / 3), atol=1e-2)
    b = k.tabs["bur"]
    li, _, _, _ = k.loans("bur", np.array([2]))
    gb = np.asarray(b["seq"][b["seqrow"][li[0]]], dtype=np.float32)
    assert gb[23, b["channels"].index("bb_st_C")] == 1 and gb[22, b["channels"].index("bb_st_X")] == 1
    assert b["cards"][0] == 3  # 2 categories + missing


def test_pack_keep_ids(tmp_path):
    P, B, ps, bs, _ = make_raw(tmp_path, seed=1)
    meta = sp.pack(tmp_path / "pk", tmp_path, ps, bs, keep_ids=np.array([1, 2]), chunksize=40,
                   log=lambda s: None)
    k = sm.Packed(tmp_path / "pk")
    assert set(k.tabs["prev"]["ids"]) <= {1, 2}
    assert meta["tables"]["prev"]["n_loans"] == int(P.SK_ID_CURR.isin([1, 2]).sum())


def test_model_forward_and_empty(packed_dir):
    out, _, _, y = packed_dir
    k = sm.Packed(out)
    ids = np.arange(1, N_APP + 1)
    sc = sm.FoldScaler(k, ids[:60])
    model = sm.SeqMIL(sc.dims(k))
    assert 20_000 < sm.n_params(model) < 150_000
    P = sm.predict(model, k, sc, np.array([3, 1, 2, 999]))
    assert P.shape == (4, len(sm.OUT_NAMES))
    assert np.isfinite(P[:, :3]).all()
    assert np.isnan(P[0, 3]) and np.isnan(P[3, 4])  # no loans -> no attention stats
    assert 0 < P[1, 3] <= 1
    # batch composition does not change an applicant's prediction
    P2 = sm.predict(model, k, sc, np.array([1]))
    assert np.allclose(P2[0, :3], P[1, :3], atol=1e-5)


def test_fit_learns_signal(packed_dir):
    out, _, _, y = packed_dir
    k = sm.Packed(out)
    ids = np.arange(1, N_APP + 1)
    torch.set_num_threads(1)
    sc = sm.FoldScaler(k, ids)
    model, info = sm.fit_model(k, sc, ids, y, max_epochs=3, batch=16, holdout=0.25,
                               lr=5e-3, log=lambda s: None)
    assert info["epochs"] >= 1 and np.isfinite(info["best_holdout_auc"])
    P = sm.predict(model, k, sc, ids)
    assert np.isfinite(P[:, 0]).all()


def test_crossfit_never_scores_own_training_rows():
    fit_ids = np.arange(100, 400)
    y = (fit_ids % 7 == 0).astype(int)
    other = [np.arange(1000, 1010), np.arange(2000, 2005)]
    seen = []

    def fit_fn(packed, scaler, ids, yy, seed, log, **kw):
        assert set(ids) <= set(fit_ids)
        seen.append(set(ids.tolist()))
        return len(seen) - 1, {"best_holdout_auc": 0.5, "epochs": 1}

    def predict_fn(model, packed, scaler, ids):
        out = np.zeros((len(ids), len(sm.OUT_NAMES)), np.float32)
        out[:, 0] = model
        out[:, 1] = [i in seen[model] for i in ids]
        out[:, sm.OUT_NAMES.index("nn_prev_attrank")] = 6.0 * (model == 2)  # ranks 0, 0, 6: mean 2, median 0
        return out

    P_fit, (P_a, P_b), infos = sm.crossfit_predict(None, fit_ids, y, other, n_inner=3, seed=43,
                                                   fit_fn=fit_fn, predict_fn=predict_fn,
                                                   scaler=object(), log=lambda s: None)
    assert len(infos) == 3
    assert (P_fit[:, 1] == 0).all()  # every fit row scored by a model that did not train on it
    g = sm.inner_groups(fit_ids, 3, 43)
    assert np.array_equal(P_fit[:, 0], g)
    uniq = np.unique(fit_ids)
    ref = np.random.default_rng(43).integers(0, 3, len(uniq))
    assert np.array_equal(g, ref[np.searchsorted(uniq, fit_ids)])
    assert np.allclose(P_a[:, 0], 1.0) and np.allclose(P_b[:, 0], 1.0)  # mean of 0, 1, 2
    # attention ranks of valid / test: median over inner networks (an integer rank), not the mean
    assert np.allclose(P_a[:, sm.OUT_NAMES.index("nn_prev_attrank")], 0.0)


def test_segment_cells():
    c = sg.segment_cells([0, 1, 2, 3, 5, 6, 20, 21, 100], [0, 1, 0, 0, 1, 0, 1, 0, 1])
    assert c.tolist() == [0, 3, 2, 4, 5, 6, 7, 8, 9]


def test_gated_stacker_crossfit():
    rng = np.random.default_rng(0)
    n = 6000
    cell = rng.integers(0, sg.N_CELLS, n)
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2 + z + 1.5 * u * (cell == 1))))).astype(int)
    g = z + rng.normal(scale=0.5, size=n)
    nn_ = u + rng.normal(scale=0.5, size=n)
    assert sg.design(g, nn_, cell, True).shape == (n, 2 + 3 * sg.N_CELLS)
    part = np.zeros(n, int)
    part[n // 2:] = 1
    sp_, _ = sg.crossfit(g, nn_, cell, y, part, gated=False)
    sgt, C = sg.crossfit(g, nn_, cell, y, part, gated=True)
    assert np.isfinite(sgt).all() and set(C) == {0, 1}
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, sgt) > roc_auc_score(y, g)
    assert roc_auc_score(y, sgt) > roc_auc_score(y, sp_)


def test_static_matrix_days_sentinel_and_cats():
    st = pd.DataFrame({"SK_ID_CURR": [1, 1, 2], "DAYS_FIRST_DRAWING": [365243.0, -730.5, np.nan],
                       "AMT_CREDIT": [0.0, 1e3, -5.0], "NAME_CONTRACT_TYPE": [0, -1, 2],
                       "order_time": [1, 2, 3]})
    X, num, C, cards = sp._static_matrix(st, np.array([0, 1, 2]), ["NAME_CONTRACT_TYPE"])
    assert num == ["DAYS_FIRST_DRAWING", "AMT_CREDIT"]
    d = X[:, 0].astype(np.float64)
    assert np.isnan(d[0]) and np.isclose(d[1], -2.0, atol=1e-2) and np.isnan(d[2])
    assert np.isclose(float(X[2, 1]), -np.log1p(5), atol=1e-2)
    assert C[:, 0].tolist() == [1, 0, 3] and cards == [4]
