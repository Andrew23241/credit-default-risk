"""Pooled OOF AUROC + Kaggle submission file for a push run.

OOF: per valid row the mean over the available seeds; pooled AUROC over the folds present
(paired DeLong vs the U1 bag on the same rows). Test: mean over all fold x seed test predictions.
Writes results/push/runs/<tag>/submission_<tag>.csv (SK_ID_CURR, TARGET) and oof_summary.json.
Usage: python -m scripts.push.make_submission <tag> [--seeds 42 1 2]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.metrics import calculate_metrics, delong_test  # noqa: E402

PUSH = ROOT / "results" / "push"
U1 = ROOT / "results" / "runs" / "20261205T174713Z_predict_kaggle_u1"


def main(a):
    m = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(m["y"]); tid = np.asarray(m["train_ids"]); teid = np.asarray(m["test_ids"])
    d = PUSH / "runs" / a.tag
    oof = np.full(len(y), np.nan); tests = []; used = {}
    for k in range(1, 6):
        va = np.asarray(m["folds"][k - 1]["valid"])
        seeds = [s for s in a.seeds if (d / f"fold{k}_seed{s}_valid.npy").exists()]
        if not seeds:
            continue
        used[k] = seeds
        oof[va] = np.mean([np.load(d / f"fold{k}_seed{s}_valid.npy") for s in seeds], axis=0)
        tests += [np.load(d / f"fold{k}_seed{s}_test.npy") for s in seeds
                  if (d / f"fold{k}_seed{s}_test.npy").exists()]
    ok = ~np.isnan(oof)
    met = calculate_metrics(y[ok], oof[ok])
    u1f = sorted(U1.rglob("*oof*.csv"))
    out = {"tag": a.tag, "folds_seeds": used, "rows": int(ok.sum()),
           "AUROC": met["AUROC"], "PR_AUC": met.get("PR-AUC", met.get("PR_AUC")),
           "ECE": met.get("ECE"), "n_test_preds": len(tests)}
    if u1f:
        u = pd.read_csv(u1f[0]).set_index("SK_ID_CURR")["u1_bag3"].reindex(tid).to_numpy()
        dl = delong_test(y[ok], oof[ok], u[ok])
        out["vs_u1"] = {kk: float(v) for kk, v in dl.items()}
        out["u1_AUROC_same_rows"] = float(dl["auc2"])
    print(json.dumps(out, indent=1, default=str))
    (d / "oof_summary.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    if len(used) == 5 and tests:
        sub = pd.DataFrame({"SK_ID_CURR": teid, "TARGET": np.mean(tests, axis=0)})
        f = d / f"submission_{a.tag}.csv"
        sub.to_csv(f, index=False)
        print("wrote", f, sub.shape, "test preds averaged:", len(tests))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    main(p.parse_args())
