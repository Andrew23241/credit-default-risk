import numpy as np
import pandas as pd

from scripts.findings.n1_missingness_only import (auc_vs_half, compare, missing_indicators,
                                                  oriented_count, run_arms)


def _synthetic(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    X = pd.DataFrame({
        "EXT_SOURCE_1": np.where(rng.random(n) < 0.2 + 0.4 * y, np.nan, rng.random(n)),
        "AMT_INCOME": rng.random(n),                      # never missing -> dropped
        "OWN_CAR_AGE": np.where(rng.random(n) < 0.5, np.nan, rng.random(n)),  # pure noise
        "SIGNAL": np.where(rng.random(n) < 0.1 + 0.5 * y, np.nan, rng.random(n)),
        "ALWAYS": np.full(n, np.nan),                     # always missing -> dropped
    })
    return X, y


def test_missing_indicators_drops_constant_and_prefix():
    X, _ = _synthetic(200)
    tr = np.arange(150)
    M, names = missing_indicators(X, tr)
    assert names == ["EXT_SOURCE_1", "OWN_CAR_AGE", "SIGNAL"]
    assert M.shape == (200, 3) and set(np.unique(M)) <= {0.0, 1.0}
    _, names_x = missing_indicators(X, tr, drop_prefixes=("EXT_SOURCE",))
    assert names_x == ["OWN_CAR_AGE", "SIGNAL"]


def test_auc_vs_half_and_orientation():
    y = np.r_[np.zeros(50, int), np.ones(50, int)]
    perfect = auc_vs_half(y, y.astype(float))
    assert perfect["auroc"] == 1.0 and perfect["p_vs_half"] < 1e-6
    sign, s = oriented_count(-y.astype(float), np.arange(100), y)
    assert sign == -1.0 and auc_vs_half(y, s)["auroc"] == 1.0


def test_run_arms_end_to_end():
    X, y = _synthetic()
    tr, va = np.arange(1500), np.arange(1500, 2000)
    base = X.fillna(-1).to_numpy(np.float32)
    preds, info, imp = run_arms(X, y, tr, va, base[tr], base[va], n_jobs=1,
                                lgbm_overrides={"n_estimators": 30, "verbose": -1})
    assert set(preds) == {"baseline", "miss_ind", "miss_ind_no_ext", "miss_count",
                          "miss_count_lgbm"}
    assert info["n_indicators"] == 3 and info["n_indicators_no_ext"] == 2
    arms, pairs = compare(y[va], preds)
    a = arms.set_index("arm")["auroc"]
    assert a["miss_ind"] > 0.65 and a["miss_count"] > 0.6
    assert imp["indicator"].iloc[0] in {"SIGNAL", "EXT_SOURCE_1"}
    assert {"baseline", "miss_count", "miss_ind_no_ext"} <= set(pairs["vs"])


def test_drop_prefixes_case_insensitive_removes_engineered_ext():
    import numpy as np
    import pandas as pd
    from scripts.findings.n1_missingness_only import missing_indicators
    rng = np.random.default_rng(0)
    a = np.where(rng.random(50) < 0.3, np.nan, 1.0)
    X = pd.DataFrame({"EXT_SOURCE_1": a, "ext_source_mean": a, "ext_source_1_2_product": a,
                      "OTHER": np.where(rng.random(50) < 0.3, np.nan, 1.0)})
    _, names = missing_indicators(X, np.arange(50), drop_prefixes=("EXT_SOURCE",))
    assert names == ["OTHER"]
