"""Re-score past fold-1 block screens on the test-like lens (analysis only, no training).

Every block screen (fold 1, LR 0.05, seed 42) was decided on pooled fold-1 AUROC. The Kaggle test
population is 99 % cash loans with 87 % bureau_balance coverage (scripts/push/analyze_gap.py), so
here each candidate-vs-reference pair is re-scored on the fold-1 valid rows that are cash loans with
bureau_balance history ("test-like-2", TL2) and on the remaining rows, with paired DeLong.
Writes results/push/analysis/rescreen_tl2.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push.analyze_gap import covariates  # noqa: E402
from scripts.push.stack_multi import _dl  # noqa: E402

PUSH = ROOT / "results" / "push"
PAIRS = [("s_v2_lr05", "s_base_lr05", "v2"), ("s_v2ll_lr05", "s_v2_lr05", "ll"),
         ("s_x_lpd", "s_v2ll_lr05", "lpd"), ("s_x_aff", "s_v2ll_lr05", "aff"),
         ("s_x_link", "s_v2ll_lr05", "link"), ("s_x_linky", "s_v2ll_lr05", "linky"),
         ("s_x_sell", "s_v2ll_lr05", "sell"), ("s_x_rp", "s_v2ll_lr05", "rp"),
         ("s_x_dec", "s_v2ll_lr05", "dec"), ("s_x_nn", "s_v2ll_lr05", "nn feature"),
         ("s_x_haz", "s_v2ll_lr05", "haz"), ("s_x_lpdaff", "s_x_lpd", "aff over lpd"),
         ("s_x_lpdevo", "s_x_lpd", "evo_block"), ("s_y_lpd2", "s_x_lpd", "lpd2"),
         ("s_y_knn2", "s_x_lpd", "knn2"), ("s_y_ll2", "s_x_lpd", "ll2"), ("s_z_ll3", "s_y_ll2", "ll3")]


def main():
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(meta["y"])
    cov, _, _ = covariates(np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"]))
    va = np.asarray(meta["folds"][0]["valid"])
    tl = (cov["cash"].to_numpy() & cov["bb"].to_numpy())[va]
    yv = y[va]
    rows = []
    for cand, ref, block in PAIRS:
        fc, fr = PUSH / "runs" / cand / "fold1_seed42_valid.npy", PUSH / "runs" / ref / "fold1_seed42_valid.npy"
        if not (fc.exists() and fr.exists()):
            continue
        a, b = np.load(fc), np.load(fr)
        r = {"block": block, "candidate": cand, "reference": ref}
        for lens, m in (("pooled", np.ones(len(va), bool)), ("tl2", tl), ("rest", ~tl)):
            d = _dl(yv[m], a[m], b[m])
            r.update({f"{lens}_delta": d["delta"], f"{lens}_p": d["p"], f"{lens}_ci_low": d["ci_low"],
                      f"{lens}_ci_high": d["ci_high"]})
        r["n_tl2"], r["pos_tl2"] = int(tl.sum()), int(yv[tl].sum())
        rows.append(r)
    df = pd.DataFrame(rows)
    (PUSH / "analysis").mkdir(parents=True, exist_ok=True)
    df.to_csv(PUSH / "analysis" / "rescreen_tl2.csv", index=False)
    pd.set_option("display.width", 220)
    print(df[["block", "pooled_delta", "pooled_p", "tl2_delta", "tl2_ci_low", "tl2_ci_high", "tl2_p",
              "rest_delta", "rest_p"]].round(5).to_string(index=False))
    print("fold-1 TL2 rows", rows[0]["n_tl2"], "positives", rows[0]["pos_tl2"])


if __name__ == "__main__":
    main()
