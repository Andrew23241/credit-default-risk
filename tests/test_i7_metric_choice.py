import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, matthews_corrcoef, f1_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.findings import i7_metric_choice as i7  # noqa: E402


def _data(n=8000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.08).astype(int)
    p = 1 / (1 + np.exp(-(rng.normal(size=n) + 1.8 * y - 3.0)))
    fold = rng.integers(1, 6, n)
    return y, p, fold


def test_hard_metrics_match_sklearn():
    y, p, _ = _data()
    pred = p >= 0.2
    h = i7.hard_metrics(y, pred)
    assert np.isclose(h["accuracy"], accuracy_score(y, pred))
    assert np.isclose(h["MCC"], matthews_corrcoef(y, pred))
    assert np.isclose(h["F1"], f1_score(y, pred))
    assert np.isclose(h["balanced_accuracy"], balanced_accuracy_score(y, pred))
    h0 = i7.hard_metrics(y, np.zeros(len(y), bool))
    assert h0["MCC"] == 0.0 and h0["F1"] == 0.0 and np.isclose(h0["accuracy"], 1 - y.mean())


def test_trivial_rows_and_accuracy_paradox():
    y, p, fold = _data(seed=1)
    df, thr = i7.build_table(y, fold, {"m": p})
    t = df.set_index(["model", "threshold_rule"])
    an = t.loc[("all_negative", "none (always 0)")]
    assert an["AUROC"] == 0.5 and np.isclose(an["PR_AUC"], y.mean())
    pc = df[df.model == "prior_constant"].iloc[0]
    assert np.isclose(pc["brier_skill"], 0.0) and pc["positive_rate"] == 0
    # accuracy ranks the trivial all-negative model at or near the top, MCC puts it at the bottom
    assert an["rank_accuracy"] <= 3  # of 6 rows
    assert an["rank_MCC"] > t.loc[("m", "F1 (cross-fitted)"), "rank_MCC"]
    # random-at-prior flags ~prior share
    rp = df[df.model == "random_at_prior_rate"].iloc[0]
    assert abs(rp["positive_rate"] - y.mean()) < 0.02 and abs(rp["AUROC"] - 0.5) < 0.05
    # F1 threshold cross-fitted per fold and improves F1 over 0.5
    assert set(thr["m"]) == set(np.unique(fold).tolist())
    assert t.loc[("m", "F1 (cross-fitted)"), "F1"] > t.loc[("m", "0.5"), "F1"]
    assert t.loc[("m", "0.5"), "brier_skill"] > 0


def test_crossfit_f1_uses_other_folds_only():
    y, p, fold = _data(seed=2)
    thr, per = i7.crossfit_f1_threshold(y, p, fold)
    p2 = p.copy()
    p2[fold == 1] = np.random.default_rng(9).random((fold == 1).sum())  # perturb fold 1 only
    _, per2 = i7.crossfit_f1_threshold(y, p2, fold)
    assert per2[1] == per[1]
    assert np.all(thr[fold == 1] == per[1])


def test_main_end_to_end(tmp_path):
    y, p, fold = _data(n=3000, seed=3)
    oof = tmp_path / "oof.csv"
    pd.DataFrame({"SK_ID_CURR": np.arange(len(y)), "TARGET": y, "fold": fold,
                  "u1_bag3": p}).to_csv(oof, index=False)
    r1 = tmp_path / "r1"
    r1.mkdir()
    pd.DataFrame({"SK_ID_CURR": np.arange(len(y)), "TARGET": y.astype(float),
                  "PREDICTION": np.clip(p * 0.9, 0, 1), "fold": fold}).to_csv(
        r1 / "lightgbm_all_features.csv", index=False)
    out = i7.main(["--oof", str(oof), "--r1-dir", str(r1), "--out", str(tmp_path / "o"),
                   "--skip-fold-check"])
    df = pd.read_csv(out / "metric_table.csv")
    assert {"u1_bag3", "r1_lightgbm", "all_negative"} <= set(df.model)
    assert (out / "fig_metric_choice.png").stat().st_size > 10_000
    s = json.loads((out / "summary.json").read_text())
    assert np.isclose(s["prevalence"], y.mean())
