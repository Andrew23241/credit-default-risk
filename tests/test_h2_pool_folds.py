import json

import numpy as np
import pandas as pd
import pytest

from scripts.findings.h2_pool_folds import find_fold_dirs, load_long, main, pool_arms, pool_delong

COLS = ["arm", "auroc", "pr_auc", "brier", "ece10", "mean_pred", "observed_rate",
        "auroc_platt", "brier_platt", "ece10_platt", "mean_pred_platt",
        "delong_delta_vs_none", "delong_ci_low", "delong_ci_high", "delong_p"]


def _write_run(root, stamp, fold, frac, deltas, sha="abc"):
    d = root / f"{stamp}_pilot_h2_imbalance_calibration"
    d.mkdir()
    (d / "run_meta.json").write_text(json.dumps(
        {"args": {"sample_frac": frac, "fold": fold}, "folds_sha256": sha}), encoding="utf-8")
    rows = [["none", 0.78 + fold / 1000, 0.27, 0.066, 0.002, 0.08, 0.08, 0.78, 0.066, 0.002, 0.08,
             np.nan, np.nan, np.nan, np.nan]]
    for arm, (dlt, se, p) in deltas.items():
        rows.append([arm, 0.78 + dlt, 0.27, 0.17, 0.29, 0.37, 0.08, 0.78, 0.066, 0.002, 0.08,
                     dlt, dlt - 1.959963984540054 * se, dlt + 1.959963984540054 * se, p])
    pd.DataFrame(rows, columns=COLS).to_csv(d / "h2_arms.csv", index=False)
    return d


def test_newest_full_run_per_fold_and_pooling(tmp_path):
    smoke = tmp_path / "smoke"; smoke.mkdir()
    _write_run(smoke, "20260101T000000Z", 1, 0.2, {"rus": (0.5, 0.01, 0.9)})  # pilot, ignored
    _write_run(smoke, "20260101T000001Z", 1, 1.0, {"rus": (0.9, 0.01, 0.9)})  # older, superseded
    for f, dlt in zip(range(1, 6), [-0.001, -0.002, -0.003, -0.004, -0.005]):
        _write_run(smoke, f"20260102T00000{f}Z", f, 1.0, {"rus": (dlt, 0.001, 0.01 if f < 5 else 0.2)})
    dirs = find_fold_dirs(smoke)
    assert sorted(dirs) == [1, 2, 3, 4, 5]
    assert dirs[1].name.startswith("20260102")

    long, shas = load_long(dirs)
    arms = pool_arms(long).set_index("arm")
    assert arms.loc["none", "auroc_mean"] == pytest.approx(0.783)
    assert arms.loc["none", "auroc_sd"] == pytest.approx(np.std([0.781, 0.782, 0.783, 0.784, 0.785], ddof=1))

    dl = pool_delong(long).set_index("arm")
    assert dl.loc["rus", "delta_mean"] == pytest.approx(-0.003)
    assert dl.loc["rus", "n_folds_neg"] == 5
    assert dl.loc["rus", "n_folds_sig_neg"] == 4
    # equal SE -> fixed effect = plain mean, SE = se/sqrt(5)
    assert dl.loc["rus", "approx_fixed_effect_delta"] == pytest.approx(-0.003)
    assert dl.loc["rus", "approx_fixed_effect_se"] == pytest.approx(0.001 / np.sqrt(5))


def test_main_refuses_missing_fold_and_mismatched_sha(tmp_path):
    smoke = tmp_path / "smoke"; smoke.mkdir()
    for f in range(1, 5):
        _write_run(smoke, f"20260102T00000{f}Z", f, 1.0, {"rus": (-0.001, 0.001, 0.3)})
    with pytest.raises(SystemExit):
        main(["--smoke-dir", str(smoke), "--out", str(tmp_path / "out")])
    _write_run(smoke, "20260102T000005Z", 5, 1.0, {"rus": (-0.001, 0.001, 0.3)}, sha="other")
    with pytest.raises(ValueError):
        main(["--smoke-dir", str(smoke), "--out", str(tmp_path / "out")])


def test_main_writes_outputs_and_refuses_overwrite(tmp_path):
    smoke = tmp_path / "smoke"; smoke.mkdir()
    for f in range(1, 6):
        _write_run(smoke, f"20260102T00000{f}Z", f, 1.0, {"rus": (-0.001, 0.001, 0.3)})
    out = tmp_path / "out"
    assert main(["--smoke-dir", str(smoke), "--out", str(out)]) == 0
    for name in ["h2_pooled_arms.csv", "h2_pooled_delong.csv", "h2_per_fold_long.csv", "summary.json"]:
        assert (out / name).exists()
    with pytest.raises(SystemExit):
        main(["--smoke-dir", str(smoke), "--out", str(out)])
