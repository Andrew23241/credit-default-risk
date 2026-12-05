import importlib.util
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier

spec = importlib.util.spec_from_file_location(
    "s2", Path(__file__).resolve().parents[1] / "scripts/findings/s2_table_loo.py")
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)


def test_family_of_prefixes_and_missing_indicators():
    assert s2.family_of("bureau_balance_dpd") == "bureau"
    assert s2.family_of("is_missing_bureau_debt") == "bureau"
    assert s2.family_of("is_missing_is_missing_card_dpd_mean") == "credit_card"
    assert s2.family_of("previous_most_recent_product_combination__target_mean") == "previous_application"
    assert s2.family_of("installment_max_due") == "installments"
    assert s2.family_of("annuity_to_max_installment") == "installments"
    assert s2.family_of("pos_dpd_mean") == "pos_cash"
    for app in ("AMT_CREDIT", "implicit_interest_rate_6m", "ext_source_mean", "is_missing_ELEVATORS_AVG",
                "neighbors_target_mean_500", "annuity_to_income__group_mean", "credit_to_income"):
        assert s2.family_of(app) == "application", app


def _synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    names = ["AMT_X", "bureau_a", "bureau_b", "previous_a", "installment_a", "pos_a",
             "card_a", "is_missing_card_a"]
    X = rng.normal(size=(n, len(names))).astype(np.float32)
    X[rng.random(n) < 0.5, 6] = np.nan
    X[:, 7] = np.isnan(X[:, 6])
    logit = 1.5 * X[:, 1] + 1.0 * X[:, 0] - 2.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y, names


def test_arms_permutation_and_coverage_on_synthetic():
    X, y, names = _synthetic()
    fmap = s2.family_map(names)
    arms_cols = s2.arm_columns(fmap)
    assert set(arms_cols) == {"full", "app_only"} | {f"drop_{f}" for f in s2.FAMILIES}
    assert list(arms_cols["app_only"]) == [0]
    assert 6 not in arms_cols["drop_credit_card"] and 7 not in arms_cols["drop_credit_card"]

    tr, va = np.arange(1000), np.arange(1000, 1500)
    factory = lambda: LGBMClassifier(n_estimators=40, num_leaves=7, verbosity=-1, n_jobs=1,
                                     random_state=0)
    arms, model, p_full = s2.run_arms(X[tr], y[tr], X[va], y[va], fmap, factory, log=lambda *_: None)
    assert len(arms) == 7 and len(p_full) == 500
    by = arms.set_index("arm")
    # bureau carries the signal: dropping it must hurt clearly, dropping noise must not
    assert by.loc["drop_bureau", "delta_full_minus_arm"] > 0.05
    assert by.loc["drop_bureau", "delong_p"] < 0.01
    assert abs(by.loc["drop_pos_cash", "delta_full_minus_arm"]) < 0.03

    perm = s2.grouped_permutation(model, X[va], y[va], fmap, n_repeats=2, seed=0).set_index("family")
    assert perm.loc["bureau", "perm_auc_drop_mean"] > perm.loc["credit_card", "perm_auc_drop_mean"]
    assert perm.loc["bureau", "n_features"] == 2 and perm.loc["credit_card", "n_features"] == 2

    cov = s2.coverage(X[va], fmap)
    assert cov["bureau"] == 1.0 and 0.3 < cov["credit_card"] < 0.7
