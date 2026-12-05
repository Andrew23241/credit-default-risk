import numpy as np
import pandas as pd

from scripts.findings.h5_shift_coverage import analyse, coverage_weights


def test_weights_match_test_mix():
    tr = pd.DataFrame({"has_a": [True] * 8 + [False] * 2})
    te = pd.DataFrame({"has_a": [True] * 5 + [False] * 5})
    w, unc, _ = coverage_weights(tr, te, ["has_a"])
    assert unc == 0.0
    assert np.isclose(w[tr["has_a"]].sum() / w.sum(), 0.5)


def test_analyse_identity_when_no_shift():
    rng = np.random.default_rng(0)
    n = 400
    flags = pd.DataFrame({"split": ["train"] * n + ["test"] * n,
                          "has_a": np.tile([True, False], n)},
                         index=pd.Index(range(2 * n), name="SK_ID_CURR"))
    y = rng.integers(0, 2, n)
    oof = pd.DataFrame({"SK_ID_CURR": range(n), "y": y, "oof": y + rng.normal(0, 1, n)})
    res, cov, sub, _ = analyse(oof, flags)
    assert abs(res["joint_gap_vs_overall"]) < 1e-9
    assert set(sub["table"]) == {"a"}
