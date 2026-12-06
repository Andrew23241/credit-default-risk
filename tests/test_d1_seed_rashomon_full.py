import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.findings import d1_seed_rashomon_full as d1  # noqa: E402


def _synthetic(tmp_path, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.arange(100000, 100000 + n)
    y = rng.random(n) < 0.1
    base = rng.normal(size=n) + 1.5 * y
    oof = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y.astype(int),
                        "fold": rng.integers(1, 6, n)})
    for k, name in enumerate(d1.SEEDS):
        oof[name] = 1 / (1 + np.exp(-(base + 0.2 * rng.normal(size=n) - 2)))
    oof[d1.BAG] = oof[list(d1.SEEDS)].mean(axis=1)
    raw = pd.DataFrame({"SK_ID_CURR": ids,
                        "CODE_GENDER": rng.choice(["F", "M"], n),
                        "DAYS_BIRTH": -rng.integers(20 * 365, 70 * 365, n),
                        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n),
                        "EXT_SOURCE_1": np.where(rng.random(n) < 0.4, np.nan, rng.random(n)),
                        "EXT_SOURCE_2": rng.random(n),
                        "EXT_SOURCE_3": np.where(rng.random(n) < 0.2, np.nan, rng.random(n))})
    op, rp = tmp_path / "oof.csv", tmp_path / "raw.csv"
    oof.to_csv(op, index=False)
    raw.to_csv(rp, index=False)
    return op, rp, oof


def test_identical_seeds_have_zero_ambiguity(tmp_path):
    op, rp, oof = _synthetic(tmp_path)
    for name in d1.SEEDS[1:]:
        oof[name] = oof[d1.SEEDS[0]]
    oof.to_csv(op, index=False)
    out, summ = d1.main(["--oof", str(op), "--raw", str(rp), "--c3-dir", str(tmp_path / "none"),
                         "--out", str(tmp_path / "out"), "--skip-fold-check"])
    assert summ["u1_3seeds"]["ambiguity"] == 0.0
    assert summ["u1_3seeds"]["discrepancy"] == 0.0


def test_end_to_end_outputs_and_crossfit(tmp_path):
    op, rp, oof = _synthetic(tmp_path, seed=1)
    out, summ = d1.main(["--oof", str(op), "--raw", str(rp), "--c3-dir", str(tmp_path / "none"),
                         "--out", str(tmp_path / "out"), "--skip-fold-check"])
    for f in ("d1_sets.csv", "d1_subgroups.csv", "d1_bag_vs_seeds.csv", "d1_per_applicant.csv",
              "summary.json"):
        assert (Path(out) / f).exists()
    pa = pd.read_csv(Path(out) / "d1_per_applicant.csv")
    # cross-fitted threshold for fold 1 is chosen on folds 2-5 only
    s = oof[d1.SEEDS[0]].to_numpy()
    t1 = np.quantile(s[oof["fold"] != 1], 0.8)
    m = (oof["fold"] == 1).to_numpy()
    assert (pa.loc[m, "approve__u1_seed42"].to_numpy() == (s[m] <= t1)).all()
    amb = pa[[f"approve__{n}" for n in d1.SEEDS]].sum(axis=1)
    assert ((amb > 0) & (amb < 3)).mean() == pytest.approx(summ["u1_3seeds"]["ambiguity"])
    assert 0.0 < summ["u1_3seeds"]["ambiguity"] < 0.5
    assert abs(summ["approval_rate_bag"] - 0.8) < 0.03


def test_subset_ambiguity_hand_example():
    pa = pd.DataFrame({"approve__a": [1, 1, 0, 0], "approve__b": [1, 0, 0, 0],
                       "approve__c": [1, 1, 0, 1]}).astype(bool)
    out = d1.subset_ambiguity(pa, ["a", "b", "c"], k=2)
    assert out["c3_gbm_a+b"].tolist() == [False, True, False, False]
    assert out["c3_gbm_a+c"].tolist() == [False, False, False, True]
    assert d1.subset_ambiguity(pa, ["a", "b", "c"], k=3)["c3_gbm_a+b+c"].mean() == 0.5


def test_bag_vs_seeds_counts():
    D = np.array([[1, 0], [0, 0], [1, 1]], dtype=bool)
    bag = np.array([1, 1, 1], dtype=bool)
    df = d1.bag_vs_seeds(D, bag, ["s1", "s2"], [0, 1, 0])
    assert df.loc[0, "n_disagree"] == 1 and df.loc[1, "n_disagree"] == 2
    assert df.loc[0, "default_rate_in_flipped"] == 1.0
