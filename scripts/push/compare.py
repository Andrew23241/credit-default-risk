"""Paired comparison of push runs (and the reported U1 OOF) on their common folds.

Each run's prediction for a fold = mean over the seeds it has for that fold.
'u1' refers to the reported U1 3-seed bag OOF (results/runs/20261205T174713Z_predict_kaggle_u1).

Usage: python -m scripts.push.compare s_v2_lr05 s_base_lr05 [u1 ...]
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import calculate_metrics, delong_test  # noqa: E402

PUSH = ROOT / "results" / "push"
U1_OOF = ROOT / "results" / "runs" / "20261205T174713Z_predict_kaggle_u1" / "kaggle_oof_predictions.csv"


def load(tag, meta):
    n = len(meta["y"])
    if tag == "u1":
        o = pd.read_csv(U1_OOF)
        s = pd.Series(o["u1_bag3"].to_numpy(), index=o["SK_ID_CURR"].to_numpy())
        p = s.reindex(meta["train_ids"]).to_numpy()
        return p, {1, 2, 3, 4, 5}
    p = np.full(n, np.nan)
    folds = set()
    for k in range(1, 6):
        files = glob.glob(str(PUSH / "runs" / tag / f"fold{k}_seed*_valid.npy"))
        if files:
            va = np.asarray(meta["folds"][k - 1]["valid"])
            p[va] = np.mean([np.load(f) for f in files], axis=0)
            folds.add(k)
    return p, folds


def main(tags):
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(meta["y"])
    preds = {t: load(t, meta) for t in tags}
    common = set.intersection(*[f for _, f in preds.values()])
    idx = np.concatenate([np.asarray(meta["folds"][k - 1]["valid"]) for k in sorted(common)])
    print(f"common folds {sorted(common)}, rows {len(idx)}")
    for t, (p, f) in preds.items():
        print(f"  {t:28s} AUROC {calculate_metrics(y[idx], p[idx])['AUROC']:.5f}  (folds {sorted(f)})")
    ref = tags[-1]
    for t in tags[:-1]:
        r = delong_test(y[idx], preds[t][0][idx], preds[ref][0][idx])
        print(f"  {t} - {ref}: {r['delta']:+.5f} [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] p={r['p']:.3g}")


if __name__ == "__main__":
    main(sys.argv[1:])
