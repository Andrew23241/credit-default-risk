import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from scripts.findings import o10_cost_pareto as o10

N = 500


@pytest.fixture()
def runs(tmp_path):
    rng = np.random.default_rng(0)
    ids = np.arange(N) + 100000
    y = (rng.random(N) < 0.2).astype(int)
    fold = np.arange(N) % 5 + 1
    good = 1 / (1 + np.exp(-(2 * y + rng.normal(0, 1, N))))
    weak = 1 / (1 + np.exp(-(0.5 * y + rng.normal(0, 1, N))))

    r1 = tmp_path / "r1"; (r1 / "oof").mkdir(parents=True)
    fm = []
    for model, p, sec in (("Fast Model (All Features)", weak, 1.0),
                          ("Slow Model (All Features)", good, 100.0),
                          ("Partial Model (All Features)", good, 0.1)):
        nf = 2 if model.startswith("Partial") else 5
        for f in range(1, nf + 1):
            fm.append({"model": model, "fold": f, "AUROC": 0.7, "Fit_seconds": sec,
                       "Inference_seconds": 0.01})
        pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "PREDICTION": p, "fold": fold}).to_csv(
            r1 / "oof" / f"{o10._slug(model)}.csv", index=False)
    pd.DataFrame(fm).to_csv(r1 / "fold_metrics.csv", index=False)

    r6 = tmp_path / "r6"; r6.mkdir()
    t = [{"fold": f, "model": m, "encoder_fit_s": 2.0, "preprocessor_fit_s": 1.0,
          "transform_train_valid_s": 1.0, "model_fit_s": s, "valid_inference_s": 0.1}
         for f in range(1, 6) for m, s in (("lightgbm", 3.0), ("dual", 50.0))]
    pd.DataFrame(t).to_csv(r6 / "kaggle_fold_timings.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "fold": fold, "lightgbm": good,
                  "dual": weak, "stacked": good}).to_csv(r6 / "kaggle_oof_predictions.csv",
                                                         index=False)

    u1 = tmp_path / "u1"; u1.mkdir()
    pd.DataFrame([{"model": f"u1_seed{s}", "fold": f, "seed": s, "fit_seconds": 10.0,
                   "feature_seconds": 7.0} for f in range(1, 6) for s in (42, 1)]).to_csv(
        u1 / "fit_info.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "fold": fold, "u1_seed42": good,
                  "u1_seed1": good, "u1_bag3": good}).to_csv(u1 / "kaggle_oof_predictions.csv",
                                                             index=False)

    r4 = tmp_path / "r4"; (r4 / "oof").mkdir(parents=True)
    rows = []
    for st, sec in (("E0", 2.0), ("E8", 20.0), ("E9", 0.01), ("G0", 2.0)):
        rows.append({"stage": st, "description": st, "AUROC": 0.7, "n_folds": 5,
                     "fit_seconds": sec, "feature_seconds": 1.0, "inference_valid_seconds": 0.1,
                     "rss_mb_max": 1000.0})
        if st != "G0":
            pd.DataFrame({"SK_ID_CURR": ids, "fold": fold, "oof": weak}).to_csv(
                r4 / "oof" / f"ablation_{st.lower()}.csv", index=False)
    pd.DataFrame(rows).to_csv(r4 / "ablation_e0_e9.csv", index=False)
    (r4 / "ablation_timings.json").write_text(json.dumps({"process_peak_mb": 2000.0}))

    f4 = tmp_path / "f4"; (f4 / "oof").mkdir(parents=True)
    pd.DataFrame({"SK_ID_CURR": ids, "fold": fold, "TARGET": y, "free_lgbm": good,
                  "woe_oof": weak}).to_csv(f4 / "oof" / "f4_oof.csv", index=False)
    (f4 / "summary.json").write_text(json.dumps(
        {"fit_seconds": {"free_lgbm": 9.0, "woe_oof": 0.5}}))

    h2 = tmp_path / "h2"; h2.mkdir()
    pd.DataFrame([{"fold": f, "arm": a, "auroc": 0.99, "brier": 0.01, "seconds": 0.001}
                  for f in range(1, 6) for a in ("none", "smote")]).to_csv(
        h2 / "h2_per_fold_long.csv", index=False)

    paths = {"r1": r1, "r6": r6, "u1": u1, "r4": r4, "f2": tmp_path / "missing_f2", "f4": f4,
             "r2": tmp_path / "missing_r2", "h2": h2,
             "labels": u1 / "kaggle_oof_predictions.csv"}
    return paths, y, good, weak


def test_pareto_front_basic():
    t = [1, 2, 3, 4, np.nan]
    s = [0.70, 0.69, 0.75, 0.75, 0.99]
    assert o10.pareto_front(t, s).tolist() == [True, False, True, False, False]


def test_build_table(runs):
    paths, y, good, weak = runs
    tab, skipped = o10.build_table(paths)
    assert "r2" in skipped  # missing source is skipped, not fatal
    m = tab.set_index("model")
    assert "Partial Model (All Features)" not in m.index  # fewer than 5 folds
    assert m.loc["Slow Model (All Features)", "fit_seconds_total"] == pytest.approx(500.0)
    assert m.loc["Slow Model (All Features)", "auroc_pooled_oof"] == pytest.approx(
        roc_auc_score(y, good))
    # stacked R6 = sum of base fits; E9 = E8 fits + stacker; G0 dropped
    assert m.loc["R6 stacked (L2 LR on all R6 models)", "fit_seconds_total"] == pytest.approx(265.0)
    assert m.loc["R6 lightgbm", "feature_seconds_total"] == pytest.approx(20.0)
    assert m.loc["R4 E9 E9", "fit_seconds_total"] == pytest.approx(100.05)
    assert not any(k.startswith("R4 G0") for k in m.index)
    assert m.loc["R4 E0 E0", "auroc_pooled_oof"] == pytest.approx(roc_auc_score(y, weak))
    assert m.loc["U1 u1_bag3 (3-seed bag)", "fit_seconds_total"] == pytest.approx(100.0)
    # H2: fold-mean only, never on the front despite tiny time and high AUROC
    assert not m.loc["H2 none", "on_pareto_auroc"]
    assert np.isnan(m.loc["H2 none", "auroc_pooled_oof"])
    # front: cheapest point and the best-AUROC cheapest point
    front = set(tab.loc[tab["on_pareto_auroc"], "model"])
    assert "F4 woe_oof" in front  # 0.5 s, cheapest
    assert "F4 free_lgbm" in front  # 9 s, strong model (ties R6 lightgbm at 15 s)
    assert "R6 lightgbm" not in front  # same AUROC, slower -> dominated
    assert "Slow Model (All Features)" not in front


def test_main_writes_outputs(runs, tmp_path):
    paths, *_ = runs
    out = tmp_path / "out"
    argv = [x for k, v in paths.items() for x in (f"--{k}", str(v))] + ["--out", str(out)]
    summary = o10.main(argv)
    assert (out / "cost_pareto.csv").exists() and (out / "fig_cost_pareto.png").exists()
    s = json.loads((out / "summary.json").read_text())
    assert s["n_rows"] == summary["n_rows"] > 0
    assert "20 logical" in s["hardware"]
