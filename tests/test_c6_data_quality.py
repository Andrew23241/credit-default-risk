import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "c6", Path(__file__).resolve().parents[1] / "scripts" / "findings" / "c6_data_quality.py")
c6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c6)


def _app(n=200, seed=0, target=True):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(n) + (0 if target else 10_000),
        "CODE_GENDER": rng.choice(["M", "F"], n).astype(object),
        "NAME_FAMILY_STATUS": "Married",
        "ORGANIZATION_TYPE": "Self",
        "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner"], n),
        "AMT_INCOME_TOTAL": rng.uniform(5e4, 3e5, n),
        "AMT_CREDIT": rng.uniform(1e5, 1e6, n),
        "DAYS_EMPLOYED": -rng.integers(1, 5000, n).astype(float),
        "DAYS_BIRTH": -rng.integers(8000, 20000, n).astype(float),
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(1, 3000, n).astype(float),
        "OBS_30_CNT_SOCIAL_CIRCLE": rng.integers(0, 5, n).astype(float),
        "DEF_30_CNT_SOCIAL_CIRCLE": 0.0,
        "OBS_60_CNT_SOCIAL_CIRCLE": rng.integers(0, 5, n).astype(float),
        "DEF_60_CNT_SOCIAL_CIRCLE": 0.0,
        "CNT_CHILDREN": 0,
    })
    if target:
        df["TARGET"] = (rng.uniform(size=n) < 0.3).astype(int)
    return df


def test_artefact_flags_and_audit():
    tr, te = _app(), _app(50, seed=1, target=False)
    tr.loc[:9, "DAYS_EMPLOYED"] = 365243
    tr.loc[10, "DAYS_EMPLOYED"] = 5.0
    tr.loc[11, "CODE_GENDER"] = "XNA"
    tr.loc[12, "AMT_INCOME_TOTAL"] = 1.17e8
    tr.loc[13, "AMT_CREDIT"] = 0.0
    tr.loc[14, "DAYS_LAST_PHONE_CHANGE"] = 0.0
    tr.loc[15, "OBS_30_CNT_SOCIAL_CIRCLE"] = 348
    tr.loc[16, "DEF_60_CNT_SOCIAL_CIRCLE"] = 9
    tr.loc[17, "CNT_CHILDREN"] = 19
    te.loc[:4, "DAYS_EMPLOYED"] = 365243
    table, ftr, fte = c6.audit_table(tr, te)
    t = table.set_index("artefact")
    assert t.loc["days_employed_sentinel", "train_n"] == 10
    assert t.loc["days_employed_sentinel", "test_n"] == 5
    assert np.isclose(t.loc["days_employed_sentinel", "test_share"], 0.1)
    assert t.loc["days_positive_non_sentinel", "train_n"] == 1  # sentinel not double counted
    for k in ("code_gender_xna", "income_extreme", "amt_nonpositive", "phone_change_zero",
              "social_circle_extreme", "social_def_gt_obs", "children_ge_10"):
        assert t.loc[k, "train_n"] == 1, k
    assert t.loc["any_artefact", "train_n"] == 18
    ct = c6.sentinel_crosstab(tr, te)
    assert ct["n_sentinel"].sum() == 15


def test_duplicates():
    tr, te = _app(20), _app(5, seed=1, target=False)
    tr.loc[1, tr.columns.difference(["SK_ID_CURR", "TARGET"])] = tr.loc[0, tr.columns.difference(["SK_ID_CURR", "TARGET"])]
    tr.loc[0, "TARGET"], tr.loc[1, "TARGET"] = 0, 1
    te.loc[0, te.columns.difference(["SK_ID_CURR"])] = tr.loc[3, te.columns.difference(["SK_ID_CURR"])]
    d = c6.duplicate_info(tr, te)
    assert d["train_rows_in_duplicate_groups"] == 2
    assert d["train_duplicate_groups_with_conflicting_target"] == 1
    assert d["test_rows_matching_a_train_row"] == 1


def test_group_auc_table():
    rng = np.random.default_rng(0)
    n = 2000
    y = (rng.uniform(size=n) < 0.3).astype(int)
    flag = rng.uniform(size=n) < 0.3
    p = np.where(flag, rng.uniform(size=n), y + rng.normal(0, 0.5, n))  # useless inside flag
    g = c6.group_auc_table(y, p, pd.DataFrame({"f": flag}))
    a = g.set_index("group")["auroc"]
    assert a["out"] > 0.8 and abs(a["in"] - 0.5) < 0.1
    r = g.set_index("group").loc["in"]
    assert r["auroc_ci_low"] < r["auroc"] < r["auroc_ci_high"]


def _matrix(n=600, seed=0):
    rng = np.random.default_rng(seed)
    names = ["DAYS_EMPLOYED", "DAYS_EMPLOYED__years", "is_unemployed_pensioner",
             "is_missing_DAYS_EMPLOYED", "days_employed_to_birth", "AMT_INCOME_TOTAL",
             "annuity_to_income", "DAYS_LAST_PHONE_CHANGE", "DAYS_LAST_PHONE_CHANGE__years",
             "is_missing_DAYS_LAST_PHONE_CHANGE", "OBS_30_CNT_SOCIAL_CIRCLE", "x"]
    X = rng.normal(size=(n, len(names))).astype(np.float32)
    s = rng.uniform(size=n) < 0.2
    X[:, 2] = s
    X[:, 3] = s
    X[s, 0] = X[s, 1] = X[s, 4] = np.nan
    X[:, 5] = np.exp(rng.normal(12, 1, n))
    X[:5, 7] = 0
    X[:5, 8] = 0
    X[:, 9] = 0
    X[:, 10] = rng.poisson(2, n)
    X[0, 10] = 348
    y = ((X[:, 11] + 2 * s + rng.normal(0, 1, n)) > 1).astype(int)
    return X, y, names, s


def test_neutralisers():
    X, y, names, s = _matrix()
    tr, va = X[:400], X[400:]
    a, b, n = c6.sentinel_flags_removed(tr, va, names)
    assert "is_unemployed_pensioner" not in n and "is_missing_DAYS_EMPLOYED" not in n
    assert a.shape[1] == len(names) - 2 and "DAYS_EMPLOYED" in n
    a, b, n = c6.sentinel_masked(tr, va, names)
    assert not np.isnan(a[:, n.index("DAYS_EMPLOYED")]).any()
    assert np.allclose(a[s[:400], n.index("DAYS_EMPLOYED")],
                       np.nanmedian(tr[~s[:400], 0]))
    assert np.isnan(tr[s[:400], 0]).all()  # input not modified
    a, b, n = c6.income_winsorized(tr, va, names, {"winsor_q": 0.05})
    j = n.index("AMT_INCOME_TOTAL")
    assert a[:, j].max() <= np.nanquantile(tr[:, j], 0.95) + 1e-3
    assert b[:, j].max() <= np.nanquantile(tr[:, j], 0.95) + 1e-3
    assert np.array_equal(a[:, n.index("x")], tr[:, names.index("x")])
    a, b, n = c6.phone_change_zero_nan(tr, va, names)
    assert np.isnan(a[:5, 7]).all() and np.isnan(a[:5, 8]).all() and (a[:5, 9] == 1).all()
    assert (a[5:, 9] == 0).all()
    a, b, n = c6.social_circle_clipped(tr, va, names)
    assert a[0, 10] < 348
    a, b, n = c6.apply_variant("all_neutralised", tr, va, names)
    assert "is_unemployed_pensioner" not in n
    v = c6.align_valid(b, n, names)
    assert v.shape == va.shape and np.isnan(v[:, names.index("is_unemployed_pensioner")]).all()


def test_run_variants_smoke():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    X, y, names, s = _matrix(800, seed=2)
    tr, va, ytr, yva = X[:500], X[500:], y[:500], y[500:]
    keep = np.ones(500, bool)
    keep[:3] = False

    def mk():
        return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=500))

    t = c6.run_variants(tr, va, names, ytr, yva, mk, ["sentinel_masked", "xna_gender_rows_dropped"],
                        keep, s[500:], log=lambda *_: None)
    assert list(t["variant"]) == ["baseline", "sentinel_masked", "sentinel_masked",
                                  "xna_gender_rows_dropped", "xna_gender_rows_dropped"]
    b = t.iloc[0]
    assert b["delta_vs_baseline"] == 0 and b["auroc"] > 0.7
    m = t[(t.variant == "sentinel_masked") & (t["mode"] == "retrain")].iloc[0]
    assert m["auroc"] < b["auroc"]  # planted sentinel signal is lost
    assert t[t.variant == "xna_gender_rows_dropped"]["n_train"].iloc[0] == 497
    assert {"auroc_sentinel", "auroc_non_sentinel", "delong_p"} <= set(t.columns)


def test_sentinel_proxies():
    tr = _app()
    tr.loc[:9, "DAYS_EMPLOYED"] = 365243
    tr["ORGANIZATION_TYPE"] = np.where(tr["DAYS_EMPLOYED"].eq(365243), "XNA", "Self")
    tr["FLAG_EMP_PHONE"] = np.where(tr["DAYS_EMPLOYED"].eq(365243), 0, 1)
    tr.loc[10, "FLAG_EMP_PHONE"] = 0
    p = c6.sentinel_proxies(tr).set_index("proxy")
    assert p.loc["ORGANIZATION_TYPE == XNA", "n_both"] == 10
    assert p.loc["ORGANIZATION_TYPE == XNA", "row_agreement"] == 1.0
    assert p.loc["FLAG_EMP_PHONE == 0", "n_proxy_not_sentinel"] == 1
