"""Unit tests for the multi-fold findings runner (F2/F4) and the F3 post-hoc mode.

No data files or result directories are touched: everything runs on synthetic frames in
pytest's tmp_path.
"""

import numpy as np
import pandas as pd
import pytest

from scripts import findings_full as ff
from scripts.pilots import f2_ext_source_dependence as f2
from scripts.pilots import f3_conformal_reject as f3
from scripts.pilots import f4_interpretability_cost as f4


# ----- CLI / run placement ------------------------------------------------------------------

def test_pilot_defaults_unchanged():
    a2, a4 = f2.parse_args([]), f4.parse_args([])
    for a in (a2, a4):
        assert a.sample_frac == 0.2 and a.folds == [1] and a.n_jobs == 4
        assert a.cache == "auto" and not a.smoke and not a.pooled
        assert not ff.use_pooled_mode(a)
    a3 = f3.parse_args([])
    assert a3.oof_csv is None and a3.score_column is None
    assert a3.alphas == [0.05, 0.10, 0.20] and a3.n_repeats == 20


def test_multi_fold_switches_to_pooled_mode():
    a = f2.parse_args(["--sample-frac", "0.05", "--folds", "2", "1", "--n-jobs", "2"])
    assert ff.use_pooled_mode(a) and ff.normalise_folds(a.folds) == [1, 2]
    assert ff.use_pooled_mode(f4.parse_args(["--pooled"]))
    with pytest.raises(SystemExit):
        f2.parse_args(["--folds", "6"])


def test_f3_requires_oof_and_score_together():
    with pytest.raises(SystemExit):
        f3.parse_args(["--oof-csv", "x.csv"])
    with pytest.raises(SystemExit):
        f3.parse_args(["--score-column", "p"])


def test_official_only_for_full_data_all_folds_no_smoke():
    assert ff.run_is_official(1.0, [1, 2, 3, 4, 5], smoke=False)
    assert not ff.run_is_official(1.0, [1, 2, 3, 4, 5], smoke=True)
    assert not ff.run_is_official(1.0, [1, 2], smoke=False)
    assert not ff.run_is_official(0.2, [1, 2, 3, 4, 5], smoke=False)


def test_cache_policy_never_writes_full_matrices_to_smoke_cache():
    assert ff.resolve_cache("auto", 0.2) == "pilot"
    assert ff.resolve_cache("on", 0.05) == "pilot"
    assert ff.resolve_cache("auto", 1.0) == "off"
    assert ff.resolve_cache("on", 1.0) == "full"
    assert ff.resolve_cache("off", 0.2) == "off"
    assert "smoke" not in ff.FULL_CACHE_DIR.parts
    assert ff.FULL_CACHE_DIR.parts[-2:] == ("runs", "_cache")


# ----- pooled OOF -------------------------------------------------------------------------

def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    frame = pd.DataFrame({"SK_ID_CURR": np.arange(100000, 100000 + n), "TARGET": y})
    return frame, y, rng


def test_build_oof_and_metrics_table():
    frame, y, rng = _frame()
    idx = np.arange(len(y))
    outs = {}
    for fold, part in enumerate(np.array_split(idx, 2), start=1):
        good = np.clip(0.3 + 0.4 * y[part] + rng.normal(0, 0.2, len(part)), 0, 1)
        outs[fold] = {"valid_idx": part, "preds": {"a": good, "b": rng.random(len(part))}}
    oof = ff.build_oof(frame, y, outs, ["a", "b"])
    assert list(oof.columns[:3]) == ["SK_ID_CURR", "fold", "TARGET"]
    assert len(oof) == len(y) and set(oof["fold"]) == {1, 2}
    np.testing.assert_array_equal(oof["SK_ID_CURR"], frame["SK_ID_CURR"])
    tab = ff.arm_metrics_table(oof, ["a", "b"], reference="b").set_index("arm")
    assert tab.loc["a", "AUROC"] > tab.loc["b", "AUROC"]
    assert tab.loc["a", "delta_vs_reference"] == pytest.approx(
        tab.loc["a", "AUROC"] - tab.loc["b", "AUROC"])
    assert pd.isna(tab.loc["b"].get("delta_vs_reference"))
    pf = ff.per_fold_table(oof, ["a", "b"])
    assert list(pf["fold"]) == [1, 2] and pf["n"].sum() == len(y)


def test_build_oof_rejects_a_row_scored_twice():
    frame, y, _ = _frame(50)
    outs = {1: {"valid_idx": np.arange(30), "preds": {"a": np.zeros(30)}},
            2: {"valid_idx": np.arange(20, 50), "preds": {"a": np.zeros(30)}}}
    with pytest.raises(AssertionError):
        ff.build_oof(frame, y, outs, ["a"])


# ----- F2 / F4 fixed definitions ------------------------------------------------------------

def test_f2_ext_column_rule():
    assert f2.is_ext_column("EXT_SOURCE_1")
    assert f2.is_ext_column("ext_source_mean")
    assert f2.is_ext_column("neighbors_target_mean_500")
    assert not f2.is_ext_column("ext_cpi_yoy")
    assert not f2.is_ext_column("AMT_CREDIT")


def test_f2_subgroups_from_raw_columns():
    raw = pd.DataFrame({"EXT_SOURCE_1": [np.nan, 0.1, np.nan, np.nan],
                        "EXT_SOURCE_2": [0.2, 0.2, np.nan, np.nan],
                        "EXT_SOURCE_3": [0.3, np.nan, 0.3, np.nan],
                        "bureau_credit_count": [np.nan, 0, 3, 1]})
    groups, n_missing, info = f2.subgroup_masks(raw)
    g = dict(groups)
    np.testing.assert_array_equal(n_missing, [1, 1, 2, 3])
    np.testing.assert_array_equal(g["thin_file (>=2 EXT missing)"], [False, False, True, True])
    np.testing.assert_array_equal(g["no_bureau_history"], [True, True, False, False])
    assert info["column"] == "bureau_credit_count"


def test_f4_monotone_list_is_the_fixed_pilot_list():
    expected = {
        "EXT_SOURCE_1": -1, "EXT_SOURCE_2": -1, "EXT_SOURCE_3": -1,
        "credit_to_income": 1, "annuity_to_income": 1,
        "DAYS_BIRTH": 1, "DAYS_BIRTH__years": 1, "DAYS_BIRTH__months": 1,
        "DAYS_EMPLOYED": 1, "DAYS_EMPLOYED__years": 1, "DAYS_EMPLOYED__months": 1,
        "NAME_EDUCATION_TYPE__ordinal": -1,
        "REGION_RATING_CLIENT": 1, "REGION_RATING_CLIENT_W_CITY": 1,
        "bureau_overdue_count": 1, "bureau_balance_dpd": 1,
        "installment_late_count": 1, "installment_dpd_mean": 1,
        "pos_dpd_mean": 1, "pos_dpd_def_mean": 1, "card_dpd_mean": 1,
        "previous_refused_rate": 1,
    }
    assert f4.MONOTONE == expected
    assert f4.HEADLINE_SCORECARD == "woe_oof"
    assert f4.ARMS == ["free_lgbm", "monotone_lgbm", "woe_insample", "woe_oof", "lgbm_top30"]


def test_f4_fit_fold_uses_only_given_training_rows():
    rng = np.random.default_rng(1)
    n_tr, n_va, d = 600, 200, 6
    Xtr = rng.normal(size=(n_tr, d)).astype(np.float32)
    ytr = (Xtr[:, 0] + rng.normal(0, 1, n_tr) > 1.0).astype(int)
    Xva = rng.normal(size=(n_va, d)).astype(np.float32)
    names = ["EXT_SOURCE_1", "AMT_CREDIT", "a", "b", "c", "NAME_X__frequency"]
    raw = pd.DataFrame({"NAME_X": pd.array(rng.choice(["u", "v", None], n_tr + n_va),
                                           dtype="string")})
    r = f4.fit_fold(Xtr, ytr, Xva, names, raw, raw.iloc[:n_tr], raw.iloc[n_tr:], n_jobs=1)
    assert set(r["preds"]) == set(f4.ARMS)
    for p in r["preds"].values():
        assert p.shape == (n_va,) and np.isfinite(p).all()
    assert [a["feature"] for a in r["applied"]] == ["EXT_SOURCE_1"]
    assert any(s["binned_on"] == "raw:NAME_X" for s in r["specs"])


# ----- F3 post-hoc --------------------------------------------------------------------------

def _f3_files(tmp_path, n=1000, with_target=True, with_fold=True):
    rng = np.random.default_rng(3)
    ids = np.arange(200000, 200000 + n)
    y = (rng.random(n) < 0.1).astype(int)
    fold = np.tile(np.arange(1, 6), n // 5)
    folds_csv = tmp_path / "folds.csv"
    pd.DataFrame({"SK_ID_CURR": ids, "fold": fold}).to_csv(folds_csv, index=False)
    raw = tmp_path / "application_train.csv"
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "X": 0}).to_csv(raw, index=False)
    score = np.clip(0.1 + 0.5 * y + rng.normal(0, 0.2, n), 0, 1)
    oof = pd.DataFrame({"SK_ID_CURR": ids, "score_a": score})
    if with_fold:
        oof["fold"] = fold
    if with_target:
        oof["TARGET"] = y
    path = tmp_path / "oof.csv"
    oof.sample(frac=1.0, random_state=0).to_csv(path, index=False)
    return path, raw, folds_csv, y


def test_f3_load_oof_joins_labels_and_folds(tmp_path):
    path, raw, folds_csv, y = _f3_files(tmp_path, with_target=False, with_fold=False)
    oof, source = f3.load_oof(path, "score_a", raw_train=raw, folds_path=folds_csv)
    assert source == str(raw) and oof.attrs["fold_source"] == "folds.csv"
    lab = pd.read_csv(raw).set_index("SK_ID_CURR")["TARGET"]
    np.testing.assert_array_equal(oof["TARGET"], lab.reindex(oof["SK_ID_CURR"]).to_numpy())
    fl = pd.read_csv(folds_csv).set_index("SK_ID_CURR")["fold"]
    np.testing.assert_array_equal(oof["fold"], fl.reindex(oof["SK_ID_CURR"]).to_numpy())


def test_f3_load_oof_rejects_wrong_folds_and_missing_column(tmp_path):
    path, raw, folds_csv, _ = _f3_files(tmp_path)
    oof, source = f3.load_oof(path, "score_a", raw_train=raw, folds_path=folds_csv)
    assert source == "oof_file" and oof.attrs["fold_source"] == "oof_file"
    bad = pd.read_csv(path)
    bad["fold"] = bad["fold"] % 5 + 1
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError):
        f3.load_oof(path, "score_a", raw_train=raw, folds_path=folds_csv)
    with pytest.raises(KeyError):
        f3.load_oof(path, "nope", raw_train=raw, folds_path=folds_csv)


def test_f3_posthoc_is_fold_wise(tmp_path):
    path, raw, folds_csv, _ = _f3_files(tmp_path)
    oof, _ = f3.load_oof(path, "score_a", raw_train=raw, folds_path=folds_csv)
    pooled, per_fold = f3.posthoc_rows(oof, [0.1, 0.2], n_repeats=3)
    methods = {"conformal_mondrian", "threshold_matched", "threshold_symmetric"}
    assert set(pooled["method"]) == methods
    assert len(pooled) == 3 * 2 * 3 and len(per_fold) == 3 * 2 * 3 * 5
    # every pooled row is the concatenation of the five per-fold evaluation halves
    sums = per_fold.groupby(["repeat", "alpha", "method"])["n_eval"].sum()
    pooled_n = pooled.set_index(["repeat", "alpha", "method"])["n_eval"]
    assert (sums.reindex(pooled_n.index) == pooled_n).all()
    assert (pooled_n < len(oof)).all() and (pooled_n > 0.45 * len(oof)).all()
    conf = pooled[pooled.method == "conformal_mondrian"]
    shares = conf[["share_approve", "share_reject", "share_review", "share_empty"]].sum(axis=1)
    np.testing.assert_allclose(shares, 1.0)
    # same seeds -> identical result
    again, _ = f3.posthoc_rows(oof, [0.1, 0.2], n_repeats=3)
    pd.testing.assert_frame_equal(pooled, again)


def test_f3_split_seed_differs_by_fold_and_repeat():
    seeds = {f3.split_seed(f, k) for f in range(1, 6) for k in range(20)}
    assert len(seeds) == 100 and f3.split_seed(1, 0) == 42 + 1000
