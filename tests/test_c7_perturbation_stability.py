import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "c7", ROOT / "scripts" / "findings" / "c7_perturbation_stability.py")
c7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c7)


@pytest.fixture(scope="module")
def synth_frame(tmp_path_factory):
    """Synthetic application frame built by the project's own loader (+ external features)."""
    from src.data_loader import load_application
    from src.external_data import add_external_features
    empty = tmp_path_factory.mktemp("raw_empty")
    frame = load_application(raw_dir=empty, sample_frac=0.1)
    if not (ROOT / "data" / "external").is_dir():
        return frame
    return add_external_features(frame, external_dir=ROOT / "data" / "external")


def _mini(n=6):
    return pd.DataFrame({
        "AMT_INCOME_TOTAL": np.full(n, 100000.0, np.float32),
        "AMT_CREDIT": np.full(n, 500000.0, np.float32),
        "AMT_ANNUITY": np.full(n, 25000.0, np.float32),
        "AMT_GOODS_PRICE": np.full(n, 450000.0, np.float32),
        "DAYS_EMPLOYED": np.array([-1000, -10, np.nan, -400, -5000, -20], np.float32),
        "DAYS_BIRTH": np.full(n, -12000, np.int32),
        "CNT_CHILDREN": np.array([0, 1, 2, 0, 3, 0], np.int32),
        "CNT_FAM_MEMBERS": np.array([1, 2, 4, 2, 5, 1], np.float32),
        "annuity_to_income": np.float32(0.25), "credit_to_income": np.float32(5.0),
        "CREDIT_ANNUITY_RATIO": np.float32(20.0), "downpayment_gap": np.float32(-50000.0),
        "days_employed_to_birth": np.zeros(n, np.float32),
    })


def test_recompute_reproduces_loader(synth_frame):
    assert c7.recompute_identity_diff(synth_frame) < 1e-6
    present = [c for c in c7.DERIVED_COLUMNS if c in synth_frame]
    assert "credit_to_income" in present and "days_employed_to_birth" in present


def test_income_perturbation_propagates(synth_frame):
    f = synth_frame
    pf, elig = c7.perturb(f, "income_+10pct")
    assert elig.all()
    np.testing.assert_allclose(pf["AMT_INCOME_TOTAL"], f["AMT_INCOME_TOTAL"] * 1.1, rtol=1e-6)
    np.testing.assert_allclose(pf["credit_to_income"], f["credit_to_income"] / 1.1, rtol=1e-5)
    if "applicant_income_to_ext_occ_ratio" in f:
        np.testing.assert_allclose(pf["applicant_income_to_ext_occ_ratio"],
                                   f["applicant_income_to_ext_occ_ratio"] * 1.1, rtol=1e-5)
    untouched = [c for c in f.columns if c not in c7.DERIVED_COLUMNS
                 and c not in ("AMT_INCOME_TOTAL",)]
    pd.testing.assert_frame_equal(pf[untouched], f[untouched])
    pc, _ = c7.perturb(f, "credit_-5pct")
    np.testing.assert_allclose(pc["CREDIT_ANNUITY_RATIO"], f["CREDIT_ANNUITY_RATIO"] * 0.95,
                               rtol=1e-5)
    np.testing.assert_allclose(pc["AMT_ANNUITY"], f["AMT_ANNUITY"])


def test_employment_and_children():
    f = _mini()
    pf, elig = c7.perturb(f, "employed_-30d")
    assert list(elig) == [True, True, False, True, True, True]
    assert pf["DAYS_EMPLOYED"].iloc[0] == -970 and pf["DAYS_EMPLOYED"].iloc[1] == 0
    assert np.isnan(pf["DAYS_EMPLOYED"].iloc[2])
    np.testing.assert_allclose(pf["days_employed_to_birth"], pf["DAYS_EMPLOYED"] / -12000.0)
    pu, _ = c7.perturb(f, "employed_+30d")
    assert pu["DAYS_EMPLOYED"].iloc[0] == -1030
    pc, elig = c7.perturb(f, "children_-1")
    assert list(elig) == [False, True, True, False, True, False]
    assert list(pc["CNT_CHILDREN"]) == [0, 0, 1, 0, 2, 0]
    assert list(pc["CNT_FAM_MEMBERS"]) == [1, 1, 3, 2, 4, 1]
    assert pc["CNT_CHILDREN"].dtype == f["CNT_CHILDREN"].dtype
    pn, _ = c7.perturb(f, "children_+1", family_comove=False)
    assert list(pn["CNT_CHILDREN"]) == [1, 2, 3, 1, 4, 1]
    assert list(pn["CNT_FAM_MEMBERS"]) == list(f["CNT_FAM_MEMBERS"])


def test_stability_stats_by_hand():
    p0 = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    p1 = np.array([0.1, 0.5, 0.3, 0.35, 0.3])
    st = c7.stability_stats(p0, p1, cutoff=0.4)
    # approvals before: rows 0-3; after: 0,2,3,4 -> flips rows 1 (A->R) and 4 (R->A)
    assert st["n_flips"] == 2 and np.isclose(st["flip_share"], 0.4)
    assert np.isclose(st["approve_to_reject_share"], 0.2)
    assert np.isclose(st["reject_to_approve_share"], 0.2)
    assert np.isclose(st["mean_abs_dpd"], (0.3 + 0.05 + 0.6) / 5)
    assert np.isclose(st["mean_dpd"], (0.3 - 0.05 - 0.6) / 5)
    st2 = c7.stability_stats(p0, p1, 0.4, eligible=np.array([1, 0, 1, 1, 0], bool))
    assert st2["n_eligible"] == 3 and st2["n_flips"] == 0
    assert np.isclose(c7.approval_cutoff(np.arange(101) / 100, 0.8), 0.8)
    d = c7.paired_flip_diff([1, 0, 0, 0], [1, 1, 1, 0])
    assert np.isclose(d["diff"], 0.5) and d["n"] == 4


class _Linear:
    """Fake classifier: PD falls with column 0 (income) scaled by ``w``."""

    def __init__(self, w):
        self.w = w

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(self.w * (X[:, 0] - 1.0)))
        return np.column_stack([1 - p, p])


def test_evaluate_and_direction():
    rng = np.random.default_rng(0)
    X = rng.normal(1.0, 0.5, (2000, 3))
    Xp = X.copy()
    Xp[:, 0] *= 1.1
    masks = {"income_+10pct": np.ones(len(X), bool)}
    models = {"default": _Linear(1.0), "tuned_u1": _Linear(4.0)}
    table, paired, base = c7.evaluate(models, X, {"income_+10pct": Xp}, masks, 0.8)
    assert set(table.model) == {"default", "tuned_u1"}
    d = table.set_index("model")
    assert (d["mean_dpd"] < 0).all() and (d["approve_to_reject_share"] == 0).all()
    assert d.loc["tuned_u1", "flip_share"] >= d.loc["default", "flip_share"] > 0
    assert paired.iloc[0]["diff"] >= 0
    summ = c7.direction_summary(table)
    assert summ["default:income_+10pct"]["rewarded"] is True
    assert np.isclose(base["default"][1], np.quantile(base["default"][0], 0.8))


def test_cli_rejects_high_n_jobs():
    with pytest.raises(SystemExit):
        c7.main(["--n-jobs", "4"])


def test_loan_rescale_keeps_term(synth_frame):
    f = synth_frame
    pl, elig = c7.perturb(f, "loan_-5pct")
    for c in ("AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"):
        if c in f:
            np.testing.assert_allclose(pl[c], f[c] * 0.95, rtol=1e-6)
    np.testing.assert_allclose(pl["CREDIT_ANNUITY_RATIO"], f["CREDIT_ANNUITY_RATIO"], rtol=1e-5)
    np.testing.assert_allclose(pl["credit_to_income"], f["credit_to_income"] * 0.95, rtol=1e-5)
    np.testing.assert_allclose(pl["AMT_INCOME_TOTAL"], f["AMT_INCOME_TOTAL"])
