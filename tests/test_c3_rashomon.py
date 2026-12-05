import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.findings import c3_rashomon as c3  # noqa: E402


def test_crossfit_threshold_uses_other_parts_only():
    p = np.array([0.1, 0.2, 0.9, 0.95, 0.3, 0.4])
    parts = np.array([0, 0, 1, 1, 2, 2])
    approve, thr = c3.crossfit_approve(p, parts, 0.5)
    assert thr[0] == pytest.approx(np.quantile([0.9, 0.95, 0.3, 0.4], 0.5))
    assert thr[1] == pytest.approx(np.quantile([0.1, 0.2, 0.3, 0.4], 0.5))
    assert approve.tolist() == [True, True, False, False, True, True]


def test_crossfit_approval_rate_close_to_target():
    rng = np.random.default_rng(0)
    p = rng.random(5000)
    approve, _ = c3.crossfit_approve(p, rng.integers(0, 5, 5000), 0.8)
    assert abs(approve.mean() - 0.8) < 0.02


def test_multiplicity_hand_example():
    D = np.array([[1, 1, 1], [0, 0, 0], [1, 0, 1], [1, 1, 0]], dtype=bool)
    P = np.array([[.1, .1, .1], [.9, .9, .9], [.3, .6, .3], [.2, .2, .7]])
    res, amb, rsd = c3.multiplicity(D, P, y=[0, 1, 1, 0])
    assert res["ambiguity"] == pytest.approx(0.5)
    assert amb.tolist() == [False, False, True, True]
    # pairs: (0,1) differ on row 2; (0,2) on row 3; (1,2) on rows 2,3
    assert res["discrepancy"] == pytest.approx(0.5)
    assert res["mean_pairwise_disagreement"] == pytest.approx((0.25 + 0.25 + 0.5) / 3)
    assert res["default_rate_ambiguous"] == pytest.approx(0.5)
    assert rsd[0] == pytest.approx(0) and rsd[1] == pytest.approx(0)


def test_identical_models_have_no_multiplicity():
    rng = np.random.default_rng(1)
    p = rng.random(1000)
    P = np.column_stack([p, p, p])
    D = np.column_stack([c3.crossfit_approve(P[:, k], np.arange(1000) % 5, 0.8)[0]
                         for k in range(3)])
    res, _, _ = c3.multiplicity(D, P)
    assert res["ambiguity"] == 0 and res["discrepancy"] == 0 and res["rank_sd_max"] < 1e-12


def test_pairwise_and_rashomon_set():
    D = np.array([[1, 0], [1, 1], [0, 1]], dtype=bool)
    pw = c3.pairwise_disagreement(D, ["a", "b"])
    assert pw.loc[0, "n_disagree"] == 2
    assert pw.loc[0, "a_approves_b_rejects"] == 1 and pw.loc[0, "b_approves_a_rejects"] == 1
    assert c3.rashomon_set({"a": 0.79, "b": 0.785, "c": 0.77}, 0.01) == ["a", "b"]


def test_subgroups_and_table():
    df = pd.DataFrame({"CODE_GENDER": ["F", "M", "F", "XNA"],
                       "DAYS_BIRTH": [-365.25 * 30, -365.25 * 50, -365.25 * 22, -365.25 * 70],
                       "NAME_CONTRACT_TYPE": ["Cash loans"] * 3 + ["Revolving loans"],
                       "EXT_SOURCE_1": [np.nan, 0.5, np.nan, 0.1],
                       "EXT_SOURCE_2": [np.nan, 0.5, 0.2, 0.1],
                       "EXT_SOURCE_3": [0.3, np.nan, np.nan, 0.1]})
    g = c3.subgroups(df)
    assert g["age_band"].tolist() == ["25-34", "45-54", "<25", "65+"]
    assert g["thin_file"].tolist() == ["thin", "thick", "thin", "thick"]
    D = np.array([[1, 0], [1, 1], [0, 0], [1, 0]], dtype=bool)
    P = np.array([[.2, .6], [.1, .1], [.9, .9], [.3, .7]])
    t = c3.subgroup_table(D, P, [0, 0, 1, 0], g)
    f = t[(t.attribute == "CODE_GENDER") & (t.group == "F")].iloc[0]
    assert f["n"] == 2 and f["ambiguity"] == pytest.approx(0.5)
    assert f["ambiguity_ratio"] == pytest.approx(0.5 / 0.5)


def test_part_full_end_to_end_on_synthetic_oofs(tmp_path):
    rng = np.random.default_rng(2)
    n = 600
    ids = np.arange(100000, 100000 + n)
    y = rng.binomial(1, 0.1, n)
    fold = rng.integers(1, 6, n)
    signal = y + rng.normal(0, 1, n)
    oof_dir = tmp_path / "oof"
    oof_dir.mkdir()
    for k, m in enumerate(["m1", "m2", "m3"]):
        pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y.astype(float),
                      "PREDICTION": 1 / (1 + np.exp(-(signal + rng.normal(0, 0.3 + k * .1, n)))),
                      "fold": fold}).to_csv(oof_dir / f"{m}.csv", index=False)
    raw = pd.DataFrame({"SK_ID_CURR": ids, "CODE_GENDER": rng.choice(["F", "M"], n),
                        "DAYS_BIRTH": -rng.integers(20 * 365, 70 * 365, n),
                        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n),
                        "EXT_SOURCE_1": np.where(rng.random(n) < .5, np.nan, .5),
                        "EXT_SOURCE_2": .5,
                        "EXT_SOURCE_3": np.where(rng.random(n) < .2, np.nan, .5)})
    raw.to_csv(tmp_path / "raw.csv", index=False)
    out = c3.main(["--part", "full", "--oof-dir", str(oof_dir), "--models", "m1", "m2", "m3",
                   "--raw", str(tmp_path / "raw.csv"), "--out-root", str(tmp_path / "res"),
                   "--epsilon", "1"])
    sets = pd.read_csv(out / "c3_full_sets.csv")
    assert set(sets["set"]) >= {"rashomon_eps", "all_given"}
    assert (sets["ambiguity"] >= sets["discrepancy"] - 1e-12).all()
    per = pd.read_csv(out / "c3_full_per_applicant.csv")
    assert len(per) == n and abs(per["approve__m1"].mean() - 0.8) < 0.05
    assert (out / "summary.json").exists()
