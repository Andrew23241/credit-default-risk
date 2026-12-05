import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "u7", Path(__file__).resolve().parents[1] / "scripts/findings/u7_small_data_curve.py")
u7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u7)


def test_stratified_subsample_keeps_rate_and_size():
    y = np.r_[np.zeros(920, int), np.ones(80, int)]
    rows = u7.stratified_subsample(y, 100, np.random.default_rng(0))
    assert len(rows) == 100 and len(np.unique(rows)) == 100
    assert y[rows].sum() == 8


def test_aggregate_synthetic_long_frame():
    import pandas as pd
    rows = []
    for frac in (0.01, 0.02):
        for rep in range(3):
            for arm, auc in (("E3", 0.70), ("E4", 0.71), ("E5", 0.69)):
                rows.append({"fraction": frac, "repeat": rep, "arm": arm, "n_train": 100,
                             "AUROC": auc + 0.001 * rep})
            for arm, delta, p in (("E4-E3", 0.01, 0.01), ("E5-E3", -0.01, 0.5)):
                rows.append({"fraction": frac, "repeat": rep, "arm": arm, "n_train": 100,
                             "delta": delta, "p": p})
    long = pd.DataFrame(rows)
    full = {"E3": 0.78, "E4": 0.779, "E5": 0.778}
    agg, dagg = u7.aggregate(long, full, 1000)
    fold1 = agg[agg["source"] == "fold1_subsample"]
    assert len(fold1) == 6 and (fold1["n_repeats"] == 3).all()
    e3 = fold1[(fold1["fraction"] == 0.01) & (fold1["arm"] == "E3")].iloc[0]
    assert np.isclose(e3["AUROC_mean"], 0.701) and np.isclose(e3["AUROC_sd"], 0.001)
    r4 = agg[agg["source"] == "R4_5fold_oof"].set_index("arm")
    assert (r4["fraction"] == 1.0).all() and r4.loc["E4", "AUROC_mean"] == 0.779
    d = dagg.set_index(["fraction", "arm"])
    assert d.loc[(0.01, "E4-E3"), "n_p_lt_005"] == 3
    assert d.loc[(0.02, "E5-E3"), "n_p_lt_005"] == 0
    assert np.isclose(d.loc[(0.02, "E5-E3"), "delta_mean"], -0.01)
