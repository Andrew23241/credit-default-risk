"""Consistency checks for the model card appendix (o11) and its markdown twin.

Static checks only (no LaTeX compiler needed): balanced braces / environments, ASCII
source, and spot checks that headline numbers in the card match the result files they
cite. Result-file checks are skipped when the (git-ignored) result files are absent.
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "report" / "latex" / "appendix" / "model_card.tex"
MD = ROOT / "docs" / "MODEL_CARD.md"
BS = chr(92)


def _strip_comments(text):
    out = []
    for line in text.split("\n"):
        cut = None
        for i, ch in enumerate(line):
            if ch == "%" and (i == 0 or line[i - 1] != BS):
                cut = i
                break
        out.append(line[:cut] if cut is not None else line)
    return "\n".join(out)


def _tex():
    return TEX.read_text(encoding="utf-8")


def test_files_exist():
    assert TEX.exists()
    assert MD.exists()


def test_tex_is_ascii_and_balanced():
    raw = _tex()
    assert all(ord(c) < 128 for c in raw)
    body = re.sub(re.escape(BS) + r"[{}%&_#$]", "", _strip_comments(raw))
    assert body.count("{") == body.count("}")
    assert body.count("$") % 2 == 0
    stack = []
    for kind, env in re.findall(re.escape(BS) + r"(begin|end)\{(\w+)\}", body):
        if kind == "begin":
            stack.append(env)
        else:
            assert stack.pop() == env
    assert stack == []


def test_numeric_table_rows_have_src():
    """Every table data row (ends with \\\\) carrying a decimal number cites a source."""
    for line in _tex().split("\n"):
        if re.search(r"\d\.\d", line) and BS * 2 in line and "&" in line:
            assert "% SRC:" in line, line


def test_psi_pending_or_present():
    psi_dir = ROOT / "results" / "findings" / "o9_psi_drift_full"
    text = _tex()
    if not psi_dir.exists():
        assert BS + "resultpending{PSI" in text


def _need(path):
    if not path.exists():
        pytest.skip(f"missing result file {path}")
    return path


def test_headline_metrics_match_table():
    table = pd.read_csv(_need(ROOT / "tables" / "main_metrics_full.csv"))
    bag = table[table["model"].str.contains("3-seed bag")].iloc[0]
    text = _tex()
    md = MD.read_text(encoding="utf-8")
    for column, digits in (("AUROC", 4), ("Gini", 4), ("PR-AUC", 4), ("KS", 4),
                           ("f1_F1", 4), ("approve80_Sensitivity", 4)):
        value = f"{bag[column]:.{digits}f}"
        assert value in text, (column, value)
        assert value in md, (column, value)


def test_fairness_numbers_match_h7():
    path = _need(ROOT / "results" / "runs" / "20261205T161414Z_findings_h7_fairness"
                 / "h7_subgroups.csv")
    sub = pd.read_csv(path).set_index(["attribute", "group"])
    text = _tex()
    for key in (("CODE_GENDER", "F"), ("CODE_GENDER", "M"), ("age_band", "<25")):
        row = sub.loc[key]
        assert f"{int(row['n']):,}".replace(",", "{,}") in text
        assert f"{100 * row['approval_rate']:.1f}\\%" in text
        assert f"{row['auroc']:.3f}" in text


def test_bag_calibration_matches_posthoc():
    path = _need(ROOT / "results" / "runs" / "20261206T014254Z_posthoc_full"
                 / "calibration_summary.csv")
    cal = pd.read_csv(path).set_index("model").loc["u1_bag3"]
    text = _tex()
    assert f"{cal['mean_pd']:.4f}" in text
    assert f"{cal['ece_uniform10']:.4f}" in text


def test_c6_sentinel_matches():
    path = _need(ROOT / "results" / "findings" / "c6_data_quality_full" / "summary.json")
    audit = {a["artefact"]: a for a in json.loads(path.read_text())["audit"]}
    sentinel = audit["days_employed_sentinel"]
    text = _tex()
    assert f"{sentinel['train_n']:,}".replace(",", "{,}") in text
    assert f"{100 * sentinel['train_share']:.1f}\\%" in text
