"""Experiment A (src.ablation_u1): stage parsing, DeLong/Holm bookkeeping, R4 reference join
and a tiny synthetic end-to-end run with resume. Synthetic data only."""

import json

import numpy as np
import pandas as pd
import pytest

from src import ablation_u1 as au
from src.data_loader import generate_synthetic_application
from src.folds import load_folds


def test_parse_stages_adds_reference_and_rejects_ensemble():
    assert au.parse_stages("G1,E5") == ["E3", "E5", "G1"]
    assert au.parse_stages(["e4"]) == ["E3", "E4"]
    with pytest.raises(ValueError):
        au.parse_stages("E8")
    with pytest.raises(ValueError):
        au.parse_stages("E0")
    assert au.parse_folds(None) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        au.parse_folds([0, 2])


def test_column_names_and_primary():
    assert au.column_names("E4", [42]) == ["E4_seed42"]
    assert au.column_names("E4", [42, 1]) == ["E4_seed42", "E4_seed1", "E4_bag2"]
    assert au.primary_column("G1", [42, 1, 2]) == "G1_bag3"


def test_holm_matches_hand_computation():
    adjusted = au.holm([0.01, 0.04, 0.03])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])
    assert au.holm([0.9]) == [0.9]


def _oof(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    signal = y + rng.normal(0, 1.2, n)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    return pd.DataFrame({
        "SK_ID_CURR": np.arange(n), "TARGET": y, "fold": np.arange(n) % 5 + 1,
        "E3_seed42": sigmoid(signal + rng.normal(0, 0.8, n)),
        "E4_seed42": sigmoid(signal + rng.normal(0, 0.8, n)),
        "G1_seed42": sigmoid(signal),  # strictly less noise -> higher AUROC than E3
    })


def test_compare_to_reference_pooled_and_per_fold():
    oof = _oof()
    summary, per_fold = au.compare_to_reference(oof, ["E3", "E4", "G1"], [42])
    assert list(summary["stage"]) == ["E3", "E4", "G1"]
    e3 = summary.set_index("stage").loc["E3"]
    assert pd.isna(e3["delta_AUROC"])
    g1 = summary.set_index("stage").loc["G1"]
    assert g1["delta_AUROC"] > 0 and g1["delong_p"] < 1e-3
    assert g1["delong_p_holm"] >= g1["delong_p"] and g1["n_folds"] == 5
    assert len(per_fold) == 10 and set(per_fold["fold"]) == {1, 2, 3, 4, 5}
    # identical columns -> zero delta
    same = oof.assign(E4_seed42=oof["E3_seed42"])
    summary, per_fold = au.compare_to_reference(same, ["E3", "E4"], [42])
    assert summary.set_index("stage").loc["E4", "delta_AUROC"] == 0
    assert (per_fold["delta_AUROC"] == 0).all()


def test_r4_reference_joins_on_ids_and_checks_folds(tmp_path):
    oof = _oof(1000)
    (tmp_path / "oof").mkdir()
    for stage in ("E3", "G1"):
        pd.DataFrame({"SK_ID_CURR": oof["SK_ID_CURR"], "fold": oof["fold"],
                      "oof": oof[f"{stage}_seed42"] * 0.5}).to_csv(
            tmp_path / "oof" / f"ablation_{stage.lower()}.csv", index=False)
    table = au.r4_reference(oof, ["E3", "G1"], [42], tmp_path).set_index("stage")
    # monotone rescale -> identical AUROC, tuned_minus_r4 == 0
    assert abs(table.loc["G1", "tuned_minus_r4"]) < 1e-12
    assert np.isclose(table.loc["G1", "r4_delta_vs_E3"], table.loc["G1", "tuned_delta_vs_E3"])
    assert au.r4_reference(oof, ["E3"], [42], tmp_path / "missing").empty
    bad = pd.read_csv(tmp_path / "oof" / "ablation_e3.csv")
    bad["fold"] = bad["fold"] % 5 + 1
    bad.to_csv(tmp_path / "oof" / "ablation_e3.csv", index=False)
    with pytest.raises(ValueError, match="Fold"):
        au.r4_reference(oof, ["E3", "G1"], [42], tmp_path)


def test_u1_reference(tmp_path):
    oof = _oof(1000)
    oof.rename(columns={"E3_seed42": "u1_seed42"})[["SK_ID_CURR", "fold", "u1_seed42"]].to_csv(
        tmp_path / "u1.csv", index=False)
    table = au.u1_reference(oof, ["E3", "G1"], [42], tmp_path / "u1.csv").set_index("stage")
    assert table.loc["E3", "stage_minus_u1"] == 0 and table.loc["G1", "stage_minus_u1"] > 0
    assert au.u1_reference(oof, ["E3"], [42], tmp_path / "missing.csv").empty


def _synthetic_frame(n=700):
    frame = generate_synthetic_application(n_rows=n, seed=3)
    frame["SK_ID_CURR"] = load_folds()["SK_ID_CURR"].to_numpy()[:n]
    return frame


def test_end_to_end_two_folds_two_seeds_and_resume(tmp_path):
    frame = _synthetic_frame()
    kwargs = dict(stages="E4,G1", folds=[1, 2], seeds=[42, 1], sample_frac=0.01,
                  config_path=str(tmp_path / "none.yaml"), smoke=True, n_jobs=1,
                  r4_dir=None, u1_oof=None, train_frame=frame, results_root=tmp_path)
    run_dir = au.run(**kwargs)
    assert run_dir.parent.name == "smoke"  # non-official
    oof = pd.read_csv(run_dir / "ablation_u1_oof.csv")
    expected = {f"{s}_{c}" for s in ("E3", "E4", "G1") for c in ("seed42", "seed1", "bag2")}
    assert expected <= set(oof.columns)
    assert set(oof["fold"]) == {1, 2} and oof["SK_ID_CURR"].is_unique
    assert np.isfinite(oof[sorted(expected)].to_numpy()).all()
    assert np.allclose(oof["E4_bag2"], (oof["E4_seed42"] + oof["E4_seed1"]) / 2)
    summary = pd.read_csv(run_dir / "ablation_u1_summary.csv").set_index("stage")
    assert summary.loc["E4", "column"] == "E4_bag2" and summary.loc["G1", "n_folds"] == 2
    assert summary.loc["G1", "n_features"] == summary.loc["E3", "n_features"] + 1
    assert len(pd.read_csv(run_dir / "ablation_u1_fold_delong.csv")) == 4
    assert len(pd.read_csv(run_dir / "ablation_u1_seed_delong.csv")) == 4
    timings = json.loads((run_dir / "timings.json").read_text())
    assert timings["process_peak_mb_session"] > 0 and set(timings["fold_seconds"]) == {"1", "2"}

    # resume: nothing is refitted, aggregate files are identical
    before = oof.copy()
    again = au.run(**{**kwargs, "resume": run_dir})
    assert again == run_dir
    assert json.loads((run_dir / "timings.json").read_text())["folds_this_session"] == []
    pd.testing.assert_frame_equal(before, pd.read_csv(run_dir / "ablation_u1_oof.csv"))
    with pytest.raises(ValueError, match="differs"):
        au.run(**{**kwargs, "resume": run_dir, "seeds": [42]})
