"""Regenerate only the CV-vs-private figure of qa_shift_adversarial and add
de-duplicated rank-agreement numbers to its summary.json (partD).

No model training. Reads tables/kaggle_submissions.csv only (descriptive use).
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/qa/qa_shift_figure_refresh.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.qa.qa_shift_adversarial import KAGGLE, make_figure  # noqa: E402

OUT = ROOT / "results" / "findings" / "qa_shift_adversarial" / "20261214T000000Z"
FIG = ROOT / "docs" / "qa" / "figs" / "qa_shift_cv_vs_private.png"


def main():
    t0 = time.time()
    make_figure(FIG, OUT / "cv_vs_private.csv")
    k = pd.read_csv(KAGGLE).dropna(subset=["cv_auroc_oof", "private_lb"])
    post = k[k["submission_stage"] == "post-fix"]
    distinct = post[~post["model"].str.contains("seed")]
    no_dual = distinct[~distinct["model"].str.contains("Dual")]
    gap = (post["private_lb"] - post["cv_auroc_oof"]).abs()
    s_path = OUT / "summary.json"
    s = json.loads(s_path.read_text(encoding="utf-8"))
    d = s["partD_cv_vs_private"]
    d["n_postfix"] = int(len(post))
    d["spearman_postfix_distinct_models"] = float(spearmanr(distinct["cv_auroc_oof"], distinct["private_lb"]).statistic)
    d["n_postfix_distinct_models"] = int(len(distinct))
    d["spearman_postfix_distinct_no_dual"] = float(spearmanr(no_dual["cv_auroc_oof"], no_dual["private_lb"]).statistic)
    d["n_postfix_distinct_no_dual"] = int(len(no_dual))
    d["postfix_max_abs_gap_model"] = str(post.loc[gap.idxmax(), "model"])
    d["postfix_max_abs_gap_excl_dual"] = float(gap[~post["model"].str.contains("Dual")].max())
    d["note_dedup"] = ("4 of the 11 points are U1 variants (bag + seeds 42/1/2); distinct-model rho excludes the 3 "
                       "single-seed rows. Figure regenerated 2026-12-14 by scripts/qa/qa_shift_figure_refresh.py.")
    d["refresh_seconds"] = round(time.time() - t0, 2)
    s_path.write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
