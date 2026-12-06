import numpy as np
import pandas as pd

from scripts.findings.u4_blend_calibrate import load_oof, load_test


def test_merges_two_oof_and_two_test_files_on_id(tmp_path):
    ids = np.arange(100, 110)
    fold = np.arange(10) % 5 + 1
    y = np.array([0, 1] * 5)
    d1, d2 = tmp_path / "r6", tmp_path / "u1"
    d1.mkdir(); d2.mkdir()
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "fold": fold, "lightgbm": np.linspace(0, 1, 10)}
                 ).to_csv(d1 / "kaggle_oof_predictions.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": ids[::-1], "TARGET": y[::-1], "fold": fold[::-1],
                  "u1_bag3": np.linspace(1, 0, 10)}).to_csv(d2 / "kaggle_oof_predictions.csv", index=False)
    oof = load_oof([d1 / "kaggle_oof_predictions.csv", d2 / "kaggle_oof_predictions.csv"])
    assert list(oof.columns) == ["SK_ID_CURR", "fold", "TARGET", "lightgbm", "u1_bag3"]
    assert np.allclose(oof["lightgbm"], oof["u1_bag3"])  # aligned by id despite reversed order

    tid = np.arange(500, 505)
    pd.DataFrame({"SK_ID_CURR": tid, "lightgbm": [.1, .2, .3, .4, .5],
                  "lightgbm__oof_ecdf": [0] * 5}).to_csv(d1 / "kaggle_test_predictions.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": tid[::-1], "u1_bag3": [.5, .4, .3, .2, .1],
                  "u1_bag3__oof_ecdf": [0] * 5}).to_csv(d2 / "kaggle_test_predictions.csv", index=False)
    test = load_test([d1 / "kaggle_test_predictions.csv", d2 / "kaggle_test_predictions.csv"],
                     ["lightgbm", "u1_bag3"])
    assert list(test["SK_ID_CURR"]) == list(tid)          # first file's order kept
    assert np.allclose(test["lightgbm"], test["u1_bag3"])  # joined on SK_ID_CURR
    assert not any(c.endswith("__oof_ecdf") for c in test.columns)
