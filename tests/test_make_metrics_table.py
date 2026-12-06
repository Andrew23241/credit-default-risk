import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "mmt", Path(__file__).resolve().parents[1] / "scripts/make_metrics_table.py")
mmt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mmt)


def _data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    p = np.clip(0.1 + 0.3 * y + rng.normal(0, 0.15, n), 0, 1)
    fold = np.arange(n) % 5 + 1
    return y, p, fold


def test_approval_threshold_uses_other_folds_only():
    y, p, fold = _data()
    base = mmt.crossfit_approval_thresholds(p, fold)
    p2 = p.copy()
    p2[fold == 3] = 0.999          # change fold 3 scores only
    moved = mmt.crossfit_approval_thresholds(p2, fold)
    assert moved[3] == base[3]      # fold 3's own cut-off ignores fold 3
    assert moved[1] != base[1]


def test_apply_thresholds_counts_and_rates():
    y, p, fold = _data()
    out = mmt.apply_thresholds(y, p, fold, mmt.crossfit_approval_thresholds(p, fold))
    assert out["TP"] + out["FP"] + out["TN"] + out["FN"] == len(y)
    assert abs(out["FlagRate"] - 0.2) < 0.03
    assert 0 <= out["MCC"] <= 1 and out["Sensitivity"] > 0.5
