import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.findings import i8_prior_shift as i8  # noqa: E402


def _synthetic(n=6000, seed=0):
    """Calibrated scores: y ~ Bernoulli(p)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(-2.6, 1.0, n)
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"SK_ID_CURR": np.arange(n) + 100000, "TARGET": y,
                         "fold": rng.integers(1, 6, n), i8.BAG: p,
                         "NAME_CONTRACT_TYPE": np.where(rng.random(n) < 0.1, "Revolving loans",
                                                        "Cash loans"),
                         "AMT_CREDIT": rng.uniform(5e4, 1e6, n)})


def test_weights_hit_target_rate():
    y = _synthetic()["TARGET"].to_numpy()
    for pi_new in (0.02, 0.12, 0.3):
        w = i8.prior_weights(y, pi_new)
        assert np.average(y, weights=w) == pytest.approx(pi_new)
        assert w.mean() == pytest.approx(1.0)


def test_prior_correction_identity_and_inverse():
    p = np.linspace(0.01, 0.99, 50)
    assert i8.prior_correct(p, 0.08, 0.08) == pytest.approx(p)
    q = i8.prior_correct(p, 0.16, 0.08)
    assert i8.prior_correct(q, 0.08, 0.16) == pytest.approx(p, rel=1e-6)
    r1, r0 = 0.16 / 0.08, 0.84 / 0.92
    assert q == pytest.approx(r1 * p / (r1 * p + r0 * (1 - p)))


def test_best_cutoff_matches_bruteforce():
    rng = np.random.default_rng(3)
    s = rng.integers(0, 30, 300).astype(float)
    g = rng.normal(0, 1, 300)
    thr, _ = i8.best_cutoff(s, g)
    cands = [-np.inf] + sorted(set(s))
    best = max(g[s <= t].sum() for t in cands)
    assert g[s <= thr].sum() == pytest.approx(best)


def test_correction_restores_calibration_under_prior_shift():
    df = _synthetic(20000, seed=1)
    cal, folds, thr = i8.prior_shift_tables(df, [0.02, None, 0.2])
    for rate in (0.02, 0.2):
        raw = cal[(cal.target_rate == rate) & (cal.variant == "raw")].iloc[0]
        cor = cal[(cal.target_rate == rate) & (cal.variant == "prior_corrected")].iloc[0]
        assert raw["default_rate"] == pytest.approx(rate)
        assert cor["ece_uniform10"] < raw["ece_uniform10"]
        assert abs(cor["mean_pd"] - rate) < abs(raw["mean_pd"] - rate)
    # AUROC invariant under class re-weighting
    a = cal.loc[cal.variant == "raw", "auroc_weighted"].to_numpy()
    assert np.allclose(a, a[0])
    # oracle profit is the in-sample maximum over all rules
    for _, r in thr.iterrows():
        for k in ("approve_all", "breakeven_raw", "breakeven_corrected", "crossfit"):
            assert r["oracle_insample_profit_pa"] >= r[f"{k}_profit_pa"] - 1e-9
    assert len(folds) == 3 * 5


def test_contract_tables_and_run(tmp_path, monkeypatch):
    df = _synthetic(4000, seed=2)
    ct, prof = i8.contract_tables(df)
    assert set(ct.contract_type) == {"ALL", "Cash loans", "Revolving loans"}
    assert ct.loc[ct.contract_type == "ALL", "n"].iloc[0] == len(df)
    assert len(prof) == 3 * len(i8.MARGINS) * len(i8.LGDS)
    # end-to-end driver on synthetic files
    oof = tmp_path / "oof.csv"
    raw = tmp_path / "application_train.csv"
    df[["SK_ID_CURR", "TARGET", "fold", i8.BAG]].to_csv(oof, index=False)
    df[["SK_ID_CURR", "NAME_CONTRACT_TYPE", "AMT_CREDIT"]].to_csv(raw, index=False)
    out = i8.main(["--oof", str(oof), "--raw", str(raw), "--out", str(tmp_path / "o"),
                   "--skip-fold-check"])
    for f in ("prior_shift_calibration.csv", "prior_shift_by_fold.csv",
              "prior_shift_thresholds.csv", "contract_type_calibration.csv",
              "contract_type_profit.csv", "summary.json"):
        assert (Path(out) / f).exists()
    s = json.loads((Path(out) / "summary.json").read_text(encoding="utf-8"))
    assert len(s["target_rates"]) == 5
