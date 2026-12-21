"""Fast synthetic tests for the deep members (TabM, DAE) and the evo evaluator's static check."""
import numpy as np


def _data(n=900, d=24, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[rng.random((n, d)) < 0.1] = np.nan
    y = (np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, 1]) + rng.normal(size=n) > 1.2).astype(int)
    return X, y


def test_tabm_member_fits_and_predicts():
    from scripts.push.run_tabm import TabMMember
    X, y = _data()
    m = TabMMember(seed=1, fold=1, n_jobs=1, max_epochs=2, patience=1, top_k=16).fit(X, y)
    p = m.predict(X[:50])
    assert p.shape == (50,) and np.all((p >= 0) & (p <= 1))
    assert set(m.hold_idx_).isdisjoint(set(m.inner_fit_idx_))
    assert m.fit_info_["refit_used"] is False


def test_dae_member_fits_and_predicts():
    from scripts.push.run_dae import make_dae
    X, y = _data()
    m = make_dae(seed=1, fold=1, n_jobs=1, smoke=True).fit(X, y)
    p = m.predict(X[:40])
    assert p.shape == (40,) and np.all((p >= 0) & (p <= 1))


def test_evo_static_check_rejects_labels():
    from src.evo_eval import static_check
    assert static_check("def build(T):\n    return T('application')[['TARGET']]\n")
    assert not static_check("def build(T):\n    return T('application')[['SK_ID_CURR']]\n")


def test_linear_scorecard_member():
    from scripts.push.run_linear import LinMember
    X, y = _data()
    m = LinMember(seed=1, fold=1, n_jobs=1).fit(X, y)
    p = m.predict(X[:30])
    assert p.shape == (30,) and np.all((p > 0) & (p < 1))
    assert m.bin_.transform(X[:5]).sum(1).A.ravel().tolist() == [len(m.cols_)] * 5
