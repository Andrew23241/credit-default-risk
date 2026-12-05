"""P0-02-F: add_external_features must not zero-fill internal ext_source_* columns."""
import numpy as np
import pandas as pd
import pytest

from src.external_data import add_external_features


def _frame():
    return pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4],
        "EXT_SOURCE_1": [0.2, np.nan, 0.5, np.nan],
        "EXT_SOURCE_2": [0.4, 0.6, np.nan, 0.1],
        "EXT_SOURCE_3": [np.nan, 0.3, 0.7, 0.2],
        "ext_source_1_3_product": [np.nan, np.nan, 0.35, np.nan],
        "ext_source_std": [np.nan, 0.2, 0.1, 0.05],
        "AMT_INCOME_TOTAL": [100000.0, 200000.0, 150000.0, 90000.0],
        "AMT_ANNUITY": [10000.0, 25000.0, np.nan, 9000.0],
        "OCCUPATION_TYPE": ["Laborers", None, "Managers", "Drivers"],
    })


@pytest.mark.parametrize("sources", [(), ("A",), ("B",), ("C",), ("A", "B", "C")])
def test_internal_ext_source_nans_survive(sources):
    frame = _frame()
    try:
        out = add_external_features(frame, sources=sources)
    except FileNotFoundError:
        pytest.skip("external source files not available")
    for column in ("ext_source_1_3_product", "ext_source_std"):
        assert out[column].isna().sum() == frame[column].isna().sum(), column
    assert out["SK_ID_CURR"].tolist() == frame["SK_ID_CURR"].tolist()
