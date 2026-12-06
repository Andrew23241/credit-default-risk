import numpy as np
import pandas as pd

from scripts.morning_after import build_candidate_table, parse_run_dir, u1_columns


def _oof(path, ids, y, cols):
    df = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "fold": (np.arange(len(ids)) % 5) + 1, **cols})
    df.to_csv(path, index=False)
    return path


def test_candidate_table_sorted_on_shared_rows(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    ids = np.arange(1000, 1000 + n)
    y = rng.integers(0, 2, n)
    good = y + rng.normal(0, 0.5, n)
    weak = y + rng.normal(0, 2.0, n)
    a = _oof(tmp_path / "a.csv", ids, y, {"weak": weak, "nosub": good})
    # second file covers only a subset of rows, in a different order
    keep = rng.permutation(n)[:400]
    b = _oof(tmp_path / "b.csv", ids[keep], y[keep], {"good": good[keep]})
    subs = {k: tmp_path / f"sub_{k}.csv" for k in ("weak", "good")}
    for p in subs.values():
        p.write_text("SK_ID_CURR,TARGET\n")
    kt = tmp_path / "kaggle.csv"
    pd.DataFrame({"model": ["weak"], "public_lb": [0.9], "private_lb": [0.95],
                  "notes": [f"File {subs['weak'].as_posix()}; x"]}).to_csv(kt, index=False)
    sources = [{"label": "A", "oof": a, "columns": {"weak": subs["weak"],
                                                     "nosub": tmp_path / "missing.csv"}},
               {"label": "B", "oof": b, "columns": {"good": subs["good"]}}]
    table, missing = build_candidate_table(sources, kt)
    assert list(table["candidate"]) == ["B:good", "A:weak"]       # sorted by OOF AUROC
    assert table.loc[0, "cv_pick"] and not table.loc[1, "cv_pick"]
    assert (table["n_rows"] == 400).all()                           # shared rows only
    assert list(missing["candidate"]) == ["A:nosub"]
    assert table.loc[0, "delta_top_minus_this"] == 0.0 and table.loc[1, "delta_top_minus_this"] > 0
    # LB attached by exact submission path, but it never changes the order
    assert table.loc[1, "private_lb_descriptive"] == 0.95
    assert np.isnan(table.loc[0, "private_lb_descriptive"])


def test_target_mismatch_raises(tmp_path):
    ids = np.arange(10)
    y = np.array([0, 1] * 5)
    a = _oof(tmp_path / "a.csv", ids, y, {"m": np.linspace(0, 1, 10)})
    b = _oof(tmp_path / "b.csv", ids, 1 - y, {"n": np.linspace(0, 1, 10)})
    s = tmp_path / "s.csv"; s.write_text("x\n")
    import pytest
    with pytest.raises(ValueError):
        build_candidate_table([{"label": "A", "oof": a, "columns": {"m": s}},
                               {"label": "B", "oof": b, "columns": {"n": s}}])


def test_helpers():
    assert u1_columns({"columns": ["u1_seed42", "u1_seed1", "u1_bag2"]}) == (
        ["u1_seed42", "u1_seed1", "u1_bag2"], "u1_bag2")
    assert u1_columns({"columns": ["u1_seed42"]})[1] == "u1_seed42"
    assert parse_run_dir("{...}\nrun_dir results/smoke/x_u4\n") == "results/smoke/x_u4"
    assert parse_run_dir("run_dir: results/runs/y\n") == "results/runs/y"
