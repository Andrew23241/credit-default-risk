import numpy as np
import pandas as pd
import pytest

from src.predict_kaggle_u1 import column_names, parity_report, submission_name


def test_column_names_single_and_bag():
    assert column_names([42]) == ["u1_seed42"]
    assert column_names([42, 1, 2]) == ["u1_seed42", "u1_seed1", "u1_seed2", "u1_bag3"]
    assert submission_name("u1_bag5") == "sub_lightgbm_tuned_u1_bag5.csv"


def test_parity_report_identical_and_fold_mismatch(tmp_path):
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.2).astype(int)
    p = np.clip(0.2 + 0.3 * y + rng.normal(0, 0.1, n), 0.001, 0.999)
    frame = pd.DataFrame({"SK_ID_CURR": np.arange(n), "TARGET": y,
                          "fold": np.arange(n) % 5 + 1, "u1_seed42": p})
    r1 = frame.rename(columns={"u1_seed42": "PREDICTION"})
    r1.to_csv(tmp_path / "r1.csv", index=False)
    rep = parity_report(frame, tmp_path / "r1.csv")
    assert rep["rows"] == n and rep["max_abs_diff"] < 1e-12 and abs(rep["delta"]) < 1e-12
    r1.assign(fold=(r1["fold"] % 5) + 1).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="Fold"):
        parity_report(frame, tmp_path / "bad.csv")
