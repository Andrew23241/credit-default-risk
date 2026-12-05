import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.findings.c4_confident_learning import (  # noqa: E402
    analyse_oof, calibrate_joint, confident_joint, evaluate_variants, find_label_issues,
    flag_counts, flag_groups, inner_oof, parse_args, per_class_thresholds, prob_matrix, profile,
    variant_training_sets)


def test_thresholds_and_joint_hand_example():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.9, 0.8, 0.1])
    t = per_class_thresholds(y, prob_matrix(p))
    assert np.allclose(t, [np.mean([0.9, 0.8, 0.1]), np.mean([0.8, 0.1])])  # t0=0.6, t1=0.45
    C, _, j_hat = confident_joint(y, p)
    # row2 (y=0, p=.9) -> class 1; row4 (y=1, p=.1) -> class 0
    assert list(j_hat) == [0, 0, 1, 1, 0]
    assert C.tolist() == [[2, 1], [1, 1]]
    mask, margin, info = find_label_issues(y, p)
    assert list(mask) == [False, False, True, False, True]
    assert np.isclose(margin[2], 0.8) and np.isclose(margin[4], -0.8 + 1.6)
    assert info["confident_joint"] == [[2, 1], [1, 1]]


def test_calibrate_joint_rows_sum_to_class_counts():
    y = np.array([0] * 6 + [1] * 4)
    C = np.array([[3, 1], [1, 1]])
    cal = calibrate_joint(C, y)
    assert np.allclose(cal.sum(axis=1), [6, 4])


def test_detects_injected_flips_better_than_chance():
    rng = np.random.default_rng(0)
    n = 4000
    y_true = rng.integers(0, 2, n)
    p = np.clip(np.where(y_true == 1, rng.beta(8, 2, n), rng.beta(2, 8, n)), 0, 1)
    flip = rng.random(n) < 0.05
    y_obs = np.where(flip, 1 - y_true, y_true)
    for method in ["confident_joint", "prune_by_noise_rate"]:
        mask, _, _ = find_label_issues(y_obs, p, method)
        precision = (mask & flip).sum() / max(mask.sum(), 1)
        recall = (mask & flip).sum() / flip.sum()
        assert precision > 0.3 and recall > 0.6, (method, precision, recall)


def test_flag_counts_and_groups():
    y = np.array([0, 1, 1, 0])
    m = np.array([True, True, False, False])
    c = flag_counts(y, m)
    assert c["n_flagged"] == 2 and c["n_flagged_y1"] == 1 and c["share_flagged_within_y0"] == 0.5
    assert list(flag_groups(y, m)) == ["flag_y0_highp", "flag_y1_lowp", "clean_y1", "clean_y0"]


def test_variant_sets():
    y = np.array([0, 0, 0, 1, 1, 1])
    m = np.array([True, False, False, False, True, False])
    sets = {name: (idx, lab, w) for name, idx, lab, w in variant_training_sets(y, m, 0.25)}
    assert len(sets["drop_flagged"][0]) == 4
    assert list(sets["relabel_flagged"][1]) == [1, 0, 0, 1, 0, 1]
    assert list(sets["downweight_flagged_w0.25"][2]) == [0.25, 1, 1, 1, 0.25, 1]
    idx, lab, _ = sets["random_drop_control"]
    assert len(idx) == 4 and lab.sum() == 2


def test_profile_sentinel_and_age():
    raw = pd.DataFrame({"DAYS_BIRTH": [-365.25 * 30, -365.25 * 50], "DAYS_EMPLOYED": [365243, -100],
                        "CODE_GENDER": ["F", "M"]})
    prof = profile(raw, ["flag_y1_lowp", "clean_y0"])
    get = lambda g, s, c: prof.query("group == @g and stat == @s and column == @c")["value"].iloc[0]  # noqa: E731
    assert np.isclose(get("flag_y1_lowp", "median", "AGE_YEARS"), 30)
    assert get("flag_y1_lowp", "mean", "DAYS_EMPLOYED_IS_SENTINEL") == 1.0
    assert get("clean_y0", "share", "CODE_GENDER=M") == 1.0


def test_inner_oof_and_variants_with_light_model():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 4))
    y = (X[:, 0] + rng.normal(scale=0.8, size=600) > 0).astype(int)
    factory = lambda: LogisticRegression(max_iter=200)  # noqa: E731
    p = inner_oof(X[:400], y[:400], n_splits=3, model_factory=factory)
    assert p.shape == (400,) and 0 <= p.min() and p.max() <= 1
    mask, _, _ = find_label_issues(y[:400], p)
    table, preds = evaluate_variants(X[:400], y[:400], X[400:], y[400:], mask, 0.5, model_factory=factory)
    assert set(table["variant"]) == set(preds)
    assert table.loc[table.variant != "baseline_all_rows", "delong_p"].between(0, 1).all()


def test_analyse_oof_per_fold():
    df = pd.DataFrame({"SK_ID_CURR": range(6), "TARGET": [0, 0, 1, 1, 0, 1],
                       "PREDICTION": [0.1, 0.9, 0.8, 0.1, 0.2, 0.7], "fold": [1, 1, 1, 2, 2, 2]})
    mask, _, info, per_fold = analyse_oof(df)
    assert sum(r["n_flagged"] for r in per_fold) == mask.sum()


def test_cli_defaults_and_njobs_guard():
    a = parse_args([])
    assert (a.mode, a.sample_frac, a.fold, a.n_jobs) == ("pilot", 0.2, 1, 2)
    import pytest
    with pytest.raises(SystemExit):
        parse_args(["--n-jobs", "4"])


def test_profile_sentinel_from_loader_indicator():
    # pilot frames from src.data_loader have 365243 already replaced by NaN plus an indicator
    raw = pd.DataFrame({"DAYS_BIRTH": [-365.25 * 30, -365.25 * 50], "DAYS_EMPLOYED": [np.nan, -100.0],
                        "is_unemployed_pensioner": [1, 0], "CODE_GENDER": ["F", "M"]})
    prof = profile(raw, ["flag_y1_lowp", "clean_y0"])
    get = lambda g, s, c: prof.query("group == @g and stat == @s and column == @c")["value"].iloc[0]  # noqa: E731
    assert get("flag_y1_lowp", "mean", "DAYS_EMPLOYED_IS_SENTINEL") == 1.0
    assert get("clean_y0", "mean", "DAYS_EMPLOYED_IS_SENTINEL") == 0.0
