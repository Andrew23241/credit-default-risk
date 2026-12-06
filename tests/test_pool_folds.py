import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from scripts.findings import pool_folds as pf
from scripts.findings import run_fold_series as rfs

N_PER_FOLD = 400


def _meta(d, fold, frac=1.0, sha="abc", **extra):
    (d / "run_meta.json").write_text(json.dumps(
        {"args": {"sample_frac": frac, "fold": fold, "n_jobs": 2, **extra},
         "folds_sha256": sha}), encoding="utf-8")
    (d / "summary.json").write_text("{}", encoding="utf-8")


def _fold_rows(fold, rng):
    ids = np.arange(N_PER_FOLD) + 1000 * fold
    y = (rng.random(N_PER_FOLD) < 0.2).astype(int)
    good = y + rng.normal(0, 0.8, N_PER_FOLD)
    weak = y + rng.normal(0, 3.0, N_PER_FOLD)
    return ids, y, good, weak


def _folds_csv(tmp_path, folds=(1, 2, 3, 4, 5)):
    ids = np.concatenate([np.arange(N_PER_FOLD) + 1000 * f for f in folds])
    p = tmp_path / "folds.csv"
    pd.DataFrame({"SK_ID_CURR": ids, "fold": np.repeat(folds, N_PER_FOLD)}).to_csv(p, index=False)
    return p


def _make_n2(smoke, stamp, fold, rng, frac=1.0, **extra):
    d = smoke / f"{stamp}_pilot_n2_topk_curve"; d.mkdir()
    _meta(d, fold, frac, **extra)
    ids, y, good, weak = _fold_rows(fold, rng)
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "lgbm_top5": weak, "lgbm_top30": good * 0.9,
                  "lgbm_top696": good, "woe_oof_top30": weak}).to_csv(
        d / "valid_predictions.csv", index=False)
    return d, ids, y, good, weak


def test_n2_pooling_matches_direct_computation(tmp_path):
    rng = np.random.default_rng(0)
    smoke = tmp_path / "smoke"; smoke.mkdir()
    _make_n2(smoke, "20260101T000000Z", 1, rng, frac=0.2)  # other fraction: ignored
    ys, goods, weaks = [], [], []
    for f in range(1, 6):
        _, _, y, g, w = _make_n2(smoke, f"20260102T00000{f}Z", f, rng)
        ys.append(y); goods.append(g); weaks.append(w)
    dirs = pf.find_fold_dirs("n2", smoke)
    assert sorted(dirs) == [1, 2, 3, 4, 5]
    out = pf.main(["--finding", "n2", "--smoke-dir", str(smoke), "--out", str(tmp_path / "o"),
                   "--folds-csv", str(_folds_csv(tmp_path))])
    arms = pd.read_csv(out / "pooled_arms.csv").set_index("arm")
    y, g = np.concatenate(ys), np.concatenate(goods)
    assert arms.loc["lgbm_top696", "pooled_auroc"] == pytest.approx(roc_auc_score(y, g))
    assert arms.loc["lgbm_top696", "n"] == 5 * N_PER_FOLD
    pairs = pd.read_csv(out / "pooled_delong.csv")
    assert set(zip(pairs["arm"], pairs["vs"])) == {
        ("lgbm_top5", "lgbm_top696"), ("lgbm_top30", "lgbm_top696"),
        ("woe_oof_top30", "lgbm_top696"), ("woe_oof_top30", "lgbm_top30")}
    # lgbm_top30 is a monotone rescale of lgbm_top696 -> identical ranking, delta 0
    row = pairs[(pairs["arm"] == "lgbm_top30")].iloc[0]
    assert row["pooled_delta"] == pytest.approx(0.0, abs=1e-12)
    weak_row = pairs[(pairs["arm"] == "lgbm_top5")].iloc[0]
    assert weak_row["pooled_delta"] < 0 and weak_row["folds_delta_positive"] == 0
    summ = json.loads((out / "summary.json").read_text())
    assert summ["reference_arm"] == "lgbm_top696" and summ["n_rows"] == 5 * N_PER_FOLD
    oof = pd.read_csv(out / "pooled_oof_predictions.csv")
    assert {"SK_ID_CURR", "TARGET", "fold"} <= set(oof.columns)
    with pytest.raises(SystemExit):  # refuses to overwrite
        pf.main(["--finding", "n2", "--smoke-dir", str(smoke), "--out", str(tmp_path / "o")])


def test_missing_fold_inconsistent_args_and_wrong_fold_detected(tmp_path):
    rng = np.random.default_rng(1)
    smoke = tmp_path / "smoke"; smoke.mkdir()
    for f in range(1, 5):
        _make_n2(smoke, f"20260102T00000{f}Z", f, rng)
    with pytest.raises(FileNotFoundError):
        pf.find_fold_dirs("n2", smoke)
    _make_n2(smoke, "20260102T000005Z", 5, rng, ks="5,all")
    with pytest.raises(ValueError, match="args differ"):
        pf.check_consistency(pf.find_fold_dirs("n2", smoke))
    # folds.csv that puts fold-1 ids in fold 2 must be rejected
    dirs = {1: pf.find_fold_dirs("n2", smoke, folds=(1,))[1]}
    bad = tmp_path / "bad_folds.csv"
    pd.DataFrame({"SK_ID_CURR": np.arange(N_PER_FOLD) + 1000, "fold": 2}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="folds.csv"):
        pf.pool_predictions("n2", dirs, bad)


def test_duplicate_ids_across_folds_rejected(tmp_path):
    rng = np.random.default_rng(2)
    smoke = tmp_path / "smoke"; smoke.mkdir()
    d1, *_ = _make_n2(smoke, "20260102T000001Z", 1, rng)
    d2, *_ = _make_n2(smoke, "20260102T000002Z", 2, rng)
    t = pd.read_csv(d1 / "valid_predictions.csv"); t.to_csv(d2 / "valid_predictions.csv", index=False)
    with pytest.raises(ValueError, match="more than one fold"):
        pf.pool_predictions("n2", {1: d1, 2: d2}, None)


def test_s4_npz_and_c1_oof_dir_and_n1_csv(tmp_path):
    rng = np.random.default_rng(3)
    smoke = tmp_path / "smoke"; smoke.mkdir()
    for f in (1, 2):
        ids, y, g, w = _fold_rows(f, rng)
        d = smoke / f"2026010{f}T000000Z_pilot_s4_ebm"; d.mkdir(); _meta(d, f)
        np.savez(d / "valid_predictions.npz", y=y, sk_id_curr=ids, free_lgbm=g, lgbm_top50=w,
                 ebm_top50=g + 0.1, gam_top50=g)
        d = smoke / f"2026010{f}T000000Z_pilot_c1_feature_corrclust"; d.mkdir(); _meta(d, f)
        (d / "oof").mkdir()
        for name, p in (("lightgbm_e2_full", g), ("lightgbm_e2_rep_pivot_tau0.8", w)):
            pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "PREDICTION": p, "fold": f}).to_csv(
                d / "oof" / f"{name}.csv", index=False)
        d = smoke / f"2026010{f}T000000Z_pilot_findings_n1_missingness_only"; d.mkdir(); _meta(d, f)
        pd.DataFrame({"row": ids, "TARGET": y, "baseline": g, "miss_ind": w, "miss_ind_no_ext": w,
                      "miss_count": w, "miss_count_lgbm": w}).to_csv(
            d / "valid_predictions.csv", index=False)
    fc = _folds_csv(tmp_path, (1, 2))
    for finding, n_pairs in (("s4", 5), ("c1", 1), ("n1", 6)):
        out = pf.main(["--finding", finding, "--smoke-dir", str(smoke), "--folds", "1", "2",
                       "--out", str(tmp_path / f"o_{finding}"), "--folds-csv", str(fc)])
        assert len(pd.read_csv(out / "pooled_delong.csv")) == n_pairs
        summ = json.loads((out / "summary.json").read_text())
        assert any("not a 5-fold result" in c for c in summ["caveats"])
    s4 = pd.read_csv(tmp_path / "o_s4" / "pooled_delong.csv")
    assert s4.loc[(s4.arm == "ebm_top50") & (s4.vs == "free_lgbm"), "pooled_delta"].iloc[0] \
        == pytest.approx(0.0, abs=1e-12)


def test_c7_counts_pooled_exactly(tmp_path):
    smoke = tmp_path / "smoke"; smoke.mkdir()
    for f, (k_def, k_u1, dlt) in enumerate([(10, 5, -0.002), (30, 10, -0.004)], start=1):
        d = smoke / f"2026010{f}T000000Z_pilot_c7_perturbation_stability"; d.mkdir(); _meta(d, f)
        pd.DataFrame({"model": ["default", "tuned_u1"], "perturbation": "loan_+5pct",
                      "n_flips": [k_def, k_u1], "n_eligible": 1000,
                      "flip_share": [k_def / 1000, k_u1 / 1000], "mean_abs_dpd": 0.01}).to_csv(
            d / "c7_stability_by_perturbation.csv", index=False)
        pd.DataFrame({"perturbation": ["loan_+5pct"], "model_a": "default", "model_b": "tuned_u1",
                      "diff": [dlt], "ci_low": [dlt - pf.Z975 * 0.001],
                      "ci_high": [dlt + pf.Z975 * 0.001], "n": 1000}).to_csv(
            d / "c7_paired_flip_diff.csv", index=False)
    out = pf.main(["--finding", "c7", "--smoke-dir", str(smoke), "--folds", "1", "2",
                   "--out", str(tmp_path / "o")])
    fl = pd.read_csv(out / "pooled_flip_shares.csv").set_index("model")
    assert fl.loc["default", "pooled_flip_share"] == pytest.approx(40 / 2000)
    assert fl.loc["default", "wilson_ci_low"] < 0.02 < fl.loc["default", "wilson_ci_high"]
    dd = pd.read_csv(out / "pooled_paired_flip_diff.csv").iloc[0]
    assert dd["fe_diff_approx"] == pytest.approx(-0.003)  # equal SEs -> plain mean
    assert dd["fe_se_approx"] == pytest.approx(0.001 / np.sqrt(2))
    assert "No per-row predictions" in json.loads((out / "summary.json").read_text())["pooling"]


def test_run_fold_series_commands_and_logging(tmp_path):
    cmds = rfs.build_commands("n2", 1.0, [1, 2], 2, ["--no-woe"], python="py")
    assert cmds[1] == ["py", "scripts/findings/n2_topk_curve.py", "--sample-frac", "1.0",
                       "--fold", "2", "--n-jobs", "2", "--no-woe"]
    with pytest.raises(ValueError):
        rfs.build_commands("c7", 1.0, [1], 4)
    with pytest.raises(ValueError):
        rfs.build_commands("n1", 1.0, [6], 2)
    r = rfs.run_one([sys.executable, "-c", "x = bytearray(30 * 2**20); import time; time.sleep(1)"],
                    poll=0.1)
    assert r["returncode"] == 0 and r["wall_seconds"] > 0.9 and r["peak_tree_rss_mb"] > 20


def test_n2_k_star_arm_and_full_row_count(tmp_path):
    rng = np.random.default_rng(3)
    smoke = tmp_path / "smoke"; smoke.mkdir()
    k_star = {1: 30, 2: 696, 3: 30, 4: 5, 5: 696}
    expected = []
    for f in range(1, 6):
        d, ids, y, g, w = _make_n2(smoke, f"20260102T00000{f}Z", f, rng)
        (d / "summary.json").write_text(json.dumps({"k_star_inner": k_star[f]}), encoding="utf-8")
        t = pd.read_csv(d / "valid_predictions.csv")
        expected.append(t[f"lgbm_top{k_star[f]}"].to_numpy())
    out = pf.main(["--finding", "n2", "--smoke-dir", str(smoke), "--out", str(tmp_path / "o"),
                   "--folds-csv", str(_folds_csv(tmp_path))])
    oof = pd.read_csv(out / "pooled_oof_predictions.csv")
    assert np.allclose(oof["lgbm_k_star_inner"].to_numpy(), np.concatenate(expected))
    pairs = pd.read_csv(out / "pooled_delong.csv")
    assert ("lgbm_k_star_inner", "lgbm_top696") in set(zip(pairs["arm"], pairs["vs"]))
    summ = json.loads((out / "summary.json").read_text())
    assert summ["k_star_inner_per_fold"] == {str(f): k for f, k in k_star.items()}
    # a full 5-fold pool must cover every row of folds.csv
    big = tmp_path / "folds_big.csv"
    t = pd.read_csv(_folds_csv(tmp_path))
    pd.concat([t, pd.DataFrame({"SK_ID_CURR": [999999], "fold": [1]})]).to_csv(big, index=False)
    with pytest.raises(ValueError, match="rows"):
        pf.pool_predictions("n2", pf.find_fold_dirs("n2", smoke), big)
