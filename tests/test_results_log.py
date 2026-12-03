import csv
import json

import pandas as pd
import pytest

from src.results_log import (
    MASTER_COLUMNS,
    RunContext,
    append_results_master,
    env_info,
    is_official,
    slugify,
)


def test_env_info_has_provenance_fields():
    info = env_info()
    for key in ("python", "platform", "cpu_model", "n_cores_logical", "ram_total_gb",
                "packages", "git_commit", "git_dirty"):
        assert key in info
    assert {"numpy", "pandas", "scikit-learn", "lightgbm", "scipy"} <= set(info["packages"])


def test_is_official_only_for_full_non_smoke():
    assert is_official(1.0, False)
    assert not is_official(1.0, True)
    assert not is_official(0.05, False)


def test_smoke_run_never_publishes_or_touches_master(tmp_path):
    ctx = RunContext("unit smoke", sample_frac=0.05, smoke=True, root=tmp_path)
    assert ctx.run_dir.parent == tmp_path / "smoke"
    meta = json.loads((ctx.run_dir / "run_meta.json").read_text())
    assert meta["smoke"] is True and meta["official"] is False and "env" in meta
    pd.DataFrame({"a": [1]}).to_csv(ctx.path("all_comparisons.csv"), index=False)
    assert ctx.publish("all_comparisons.csv") is None
    assert not (tmp_path / "all_comparisons.csv").exists()
    assert ctx.processed_dir() == ctx.run_dir / "processed"
    ctx.log([ctx.master_row(exp_id="x", model="X", fold="all", auroc=0.7)])
    assert not (tmp_path / "results_master.csv").exists()
    with (tmp_path / "smoke" / "results_master_smoke.csv").open() as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == MASTER_COLUMNS and len(rows) == 2


def test_official_run_publishes_and_appends(tmp_path):
    ctx = RunContext("unit full", sample_frac=1.0, smoke=False, root=tmp_path)
    assert ctx.run_dir.parent == tmp_path / "runs"
    pd.DataFrame({"a": [1]}).to_csv(ctx.path("oof/m.csv"), index=False)
    ctx.publish("oof/m.csv", "oof_predictions/m.csv")
    assert (tmp_path / "oof_predictions" / "m.csv").is_file()
    append_results_master([ctx.master_row(exp_id="x", model="X", fold=1)], root=tmp_path)
    append_results_master([ctx.master_row(exp_id="x", model="X", fold=2)], root=tmp_path)
    master = pd.read_csv(tmp_path / "results_master.csv")
    assert list(master.columns) == MASTER_COLUMNS and len(master) == 2


def test_master_refuses_foreign_header(tmp_path):
    (tmp_path / "results_master.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        append_results_master([{"exp_id": "x", "sample_frac": 1.0, "smoke": False}], root=tmp_path)


def test_slugify_matches_legacy_oof_stems():
    assert slugify("LightGBM (All Features)") == slugify("lightgbm_all_features")
    assert slugify("Dual-Manifold Prototype OOF-Calibrated") == slugify(
        "dual-manifold_prototype_oof-calibrated")
