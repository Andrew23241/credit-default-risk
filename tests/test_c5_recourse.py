import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "c5", Path(__file__).resolve().parents[1] / "scripts" / "findings" / "c5_recourse.py")
c5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c5)


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    income = rng.lognormal(11, 0.5, n)
    credit = income * rng.uniform(1, 6, n)
    annuity = credit * rng.uniform(0.03, 0.1, n)
    annuity[:5] = np.nan
    goods = credit * rng.uniform(0.8, 1.0, n)
    inst = rng.uniform(5e3, 5e4, n)
    bench = 40000.0
    f = pd.DataFrame({
        "SK_ID_CURR": np.arange(n), "TARGET": rng.integers(0, 2, n),
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods, "installment_max_due": inst,
        "CODE_GENDER": rng.choice(["F", "M"], n),
        "DAYS_BIRTH": -rng.integers(7000, 25000, n),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n),
    })
    f["annuity_to_income"] = f["AMT_ANNUITY"] / f["AMT_INCOME_TOTAL"]
    f["credit_to_income"] = f["AMT_CREDIT"] / f["AMT_INCOME_TOTAL"]
    f["CREDIT_ANNUITY_RATIO"] = f["AMT_CREDIT"] / f["AMT_ANNUITY"]
    f["downpayment_gap"] = f["AMT_GOODS_PRICE"] - f["AMT_CREDIT"]
    f["annuity_to_max_installment"] = f["AMT_ANNUITY"] / f["installment_max_due"]
    f["net_disposable_income_after_col"] = f["AMT_INCOME_TOTAL"] - f["AMT_ANNUITY"].fillna(0) - bench
    f["annuity_to_net_disposable_income"] = f["AMT_ANNUITY"] / f["net_disposable_income_after_col"]
    return f, bench


def _recompute(f, bench):
    """Derived columns from scratch, mirroring src/data_loader and src/external_data."""
    out = {}
    out["annuity_to_income"] = f["AMT_ANNUITY"] / f["AMT_INCOME_TOTAL"]
    out["credit_to_income"] = f["AMT_CREDIT"] / f["AMT_INCOME_TOTAL"]
    out["CREDIT_ANNUITY_RATIO"] = f["AMT_CREDIT"] / f["AMT_ANNUITY"]
    out["downpayment_gap"] = f["AMT_GOODS_PRICE"] - f["AMT_CREDIT"]
    out["annuity_to_max_installment"] = f["AMT_ANNUITY"] / f["installment_max_due"]
    ndi = f["AMT_INCOME_TOTAL"] - f["AMT_ANNUITY"].fillna(0) - bench
    out["net_disposable_income_after_col"] = ndi
    out["annuity_to_net_disposable_income"] = f["AMT_ANNUITY"] / ndi
    return out


def test_zero_reduction_is_exact_identity():
    f, _ = _frame()
    pd.testing.assert_frame_equal(c5.apply_credit_reduction(f, 0.0), f)


@pytest.mark.parametrize("mode", ["scale", "keep"])
def test_reduction_matches_from_scratch_recompute(mode):
    f, bench = _frame()
    g = c5.apply_credit_reduction(f, 0.3, goods_mode=mode)
    np.testing.assert_allclose(g["AMT_CREDIT"], f["AMT_CREDIT"] * 0.7)
    np.testing.assert_allclose(g["AMT_ANNUITY"], f["AMT_ANNUITY"] * 0.7)
    goods = f["AMT_GOODS_PRICE"] * (0.7 if mode == "scale" else 1.0)
    np.testing.assert_allclose(g["AMT_GOODS_PRICE"], goods)
    for col, val in _recompute(g, bench).items():
        np.testing.assert_allclose(g[col], val, rtol=1e-9, err_msg=col)
    # implied term unchanged; untouched columns untouched
    np.testing.assert_allclose(g["CREDIT_ANNUITY_RATIO"], f["CREDIT_ANNUITY_RATIO"])
    pd.testing.assert_series_equal(g["AMT_INCOME_TOTAL"], f["AMT_INCOME_TOTAL"])
    assert f["AMT_CREDIT"].iloc[0] != g["AMT_CREDIT"].iloc[0]  # input not mutated in place


def test_dtype_preserved_float32():
    f, _ = _frame()
    f = f.astype({c: np.float32 for c in f.select_dtypes("float").columns})
    g = c5.apply_credit_reduction(f, 0.5)
    assert g["AMT_CREDIT"].dtype == np.float32 and g["downpayment_gap"].dtype == np.float32


def test_recourse_search_min_x_and_nonmonotone():
    f, _ = _frame(n=4)
    f["AMT_CREDIT"] = [100.0, 100.0, 100.0, 100.0]
    f["k"] = [0.9, 0.5, 0.05, 0.0]   # score = k * credit/100 -> approve when <= threshold

    def score(rows):
        s = rows["k"].to_numpy() * rows["AMT_CREDIT"].to_numpy() / 100.0
        s = np.where((rows["k"].to_numpy() == 0.0) & (rows["AMT_CREDIT"].to_numpy() < 75), 1.0, s)
        return s

    P, min_x, nonmono = c5.recourse_search(score, f, 0.2, [0.1, 0.5, 0.8])
    assert P.shape == (4, 3)
    # row0: 0.81,0.45,0.18 -> 0.8 ; row1: 0.45,0.25,0.10 -> 0.8 ; row2: approved at 0.1
    np.testing.assert_allclose(min_x[:3], [0.8, 0.8, 0.1])
    # row3: approved at 0.1 (score 0), rejected at 0.5/0.8 (score 1) -> non-monotone
    assert min_x[3] == 0.1 and nonmono.tolist() == [False, False, False, True]

    P2, min_x2, _ = c5.recourse_search(lambda r: np.ones(len(r)), f, 0.2, [0.5])
    assert np.isnan(min_x2).all()


def test_group_and_gap_tables():
    f, _ = _frame(n=400, seed=1)
    rng = np.random.default_rng(2)
    p0 = rng.random(400)
    t = float(np.quantile(p0, 0.8))
    rejected = p0 > t
    nrej = int(rejected.sum())
    # men need 50%, women 10%; one rejected applicant infeasible
    gender = f["CODE_GENDER"].to_numpy()[rejected]
    min_x = np.where(gender == "M", 50.0, 10.0)
    min_x[0] = np.nan
    app = c5.build_applicants(f, p0, t, min_x, np.zeros(nrej, bool), rejected)
    assert app["rejected"].sum() == nrej and app["feasible"].sum() == nrej - 1
    assert (app.loc[~app["rejected"], "min_reduction_pct"].isna()).all()
    table = c5.group_table(app)
    g = table[table["attribute"] == "CODE_GENDER"].set_index("group")
    assert g.loc["M", "median_reduction_pct"] == 50 and g.loc["F", "median_reduction_pct"] == 10
    assert g["feasible_ci_low"].le(g["feasible_share"]).all()
    gaps = c5.gap_table(table, min_n=1).set_index("attribute")
    assert gaps.loc["CODE_GENDER", "median_reduction_pct_gap"] == 40
    assert gaps.loc["CODE_GENDER", "median_reduction_pct_max_group"] == "M"
    row = app[app["feasible"]].iloc[0]
    assert row["reduction_amt"] == pytest.approx(row["AMT_CREDIT"] * row["min_reduction_pct"] / 100)


def test_age_band_years_only():
    assert list(c5.age_band([-365.25 * 20, -365.25 * 40])) == ["<25", "35-44"]


def test_cli_validation():
    a = c5.parse_args([])
    assert a.sample_frac == 0.2 and a.fold == 1 and a.n_jobs == 2 and a.grid[0] == 5 and a.grid[-1] == 90
    with pytest.raises(SystemExit):
        c5.parse_args(["--n-jobs", "4"])
    with pytest.raises(SystemExit):
        c5.parse_args(["--grid", "0"])


def test_fold_encoder_retransforms_modified_rows():
    """Real encoder on synthetic data: x=0 reproduces the encoding; x>0 moves AMT features."""
    from src.data_loader import generate_synthetic_application
    from src.predict_kaggle import _features
    from src.preprocessing import FoldCategoricalEncoder

    f = generate_synthetic_application(600, seed=3)
    f["CREDIT_ANNUITY_RATIO"] = f["AMT_CREDIT"] / f["AMT_ANNUITY"]
    f["annuity_to_income"] = f["AMT_ANNUITY"] / f["AMT_INCOME_TOTAL"]
    y = f["TARGET"].to_numpy()
    enc = FoldCategoricalEncoder(n_splits=3, random_state=0)
    enc.fit(_features(f.iloc[:500]), y[:500])
    valid = f.iloc[500:].reset_index(drop=True)
    base = enc.transform(_features(valid))
    same = enc.transform(_features(c5.apply_credit_reduction(valid, 0.0)))
    np.testing.assert_array_equal(base, same)
    moved = enc.transform(_features(c5.apply_credit_reduction(valid, 0.5)))
    names = list(enc.feature_names_out_)
    i = names.index("AMT_CREDIT__log1p")
    np.testing.assert_allclose(moved[:, i], np.log1p(valid["AMT_CREDIT"].to_numpy() * 0.5), rtol=1e-5)
    j = names.index("CREDIT_ANNUITY_RATIO")
    np.testing.assert_allclose(moved[:, j], base[:, j], rtol=1e-6)


def test_gap_bootstrap_ci_and_sign():
    f, _ = _frame(n=600, seed=4)
    rng = np.random.default_rng(5)
    p0 = rng.random(600)
    t = float(np.quantile(p0, 0.5))
    rejected = p0 > t
    gender = f["CODE_GENDER"].to_numpy()[rejected]
    min_x = np.where(gender == "M", 60.0, 20.0)
    app = c5.build_applicants(f, p0, t, min_x, np.zeros(int(rejected.sum()), bool), rejected)
    gaps = c5.gap_table(c5.group_table(app), min_n=10)
    boot = c5.gap_bootstrap(app, gaps, n_boot=100).set_index(["attribute", "metric"])
    r = boot.loc[("CODE_GENDER", "median_reduction_pct")]
    assert r["gap"] == 40 and r["group_high"] == "M" and r["ci_excludes_0"]
    assert r["ci_low"] <= r["gap"] <= r["ci_high"]
    # rejection and reduction are random w.r.t. age -> the max-min age gaps should cover 0
    assert not boot.loc[("age_band", "rejection_rate"), "ci_excludes_0"]
    assert not boot.loc[("age_band", "median_reduction_pct"), "ci_excludes_0"]


def test_stable_min_x():
    P = np.array([[0.9, 0.1, 0.9, 0.1],   # approved at 0.2, falls back at 0.3 -> stable 0.4
                  [0.9, 0.1, 0.1, 0.1],   # stable from 0.2
                  [0.1, 0.9, 0.9, 0.9],   # never stable
                  [0.9, 0.9, 0.9, 0.9]])
    out = c5.stable_min_x(P, 0.5, [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(out[:2], [0.4, 0.2])
    assert np.isnan(out[2]) and np.isnan(out[3])
