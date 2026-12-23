"""Block `fe` for run_push: the peer-relative and amount-roundness families of the residual probe
(scripts/push/probe_residual.py), as a fold-safe LightGBM block (label-free).

- peer (36 columns): log income, log credit/income, log annuity/income, log term, EXT_SOURCE_2,
  EXT_SOURCE_3 minus the median of the applicant's peer group (occupation, organisation, region id,
  occupation x region, organisation x region, age band x gender). Medians come from fold k's
  outer-train (fit) rows only and are applied unchanged to the fit, valid and Kaggle test rows; a group
  unseen in the fit rows gets the fit-row global median. A missing variable stays missing (LightGBM
  handles NaN; the probe filled 0 for its logistic regression).
- round (18 columns): per amount (income, credit, annuity, goods price) has-cents, trailing zeros,
  multiple of 4,500, multiple of 22,500; credit above goods price; (credit - goods) / credit.
No TARGET is read. Writes results/push/fe/fold{k}_{fit,valid,test}.npy + fold{k}_names.json.

Usage: python -m scripts.push.build_fe --folds 1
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
from scripts.push.probe_residual import PEER_GROUPS, load_app  # noqa: E402

PUSH = ROOT / "results" / "push"
OUT = PUSH / "fe"


def fe_block(frames):
    """frames = [(keys, vals, rnd)] for fit, valid, test. Returns [(X float32, names)] per part."""
    kf, vf, _ = frames[0]
    meds = {g: vf.groupby(kf[g].to_numpy()).median() for g in PEER_GROUPS}
    glob = vf.median()
    out = []
    for keys, vals, rnd in frames:
        cols, names = [], []
        for g in PEER_GROUPS:
            m = meds[g].reindex(keys[g].to_numpy())
            m = m.fillna(glob).to_numpy(float)
            cols.append(vals.to_numpy(float) - m)
            names += [f"fe_peer_{g}_{v}" for v in vals.columns]
        cols.append(rnd.to_numpy(float))
        names += [f"fe_{c}" for c in rnd.columns]
        out.append((np.hstack(cols).astype(np.float32), names))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1])
    a = ap.parse_args()
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    train_ids, test_ids = np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"])
    tr_all = load_app(train_ids)
    te = load_app(test_ids, "application_test.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    for k in a.folds:
        f = meta["folds"][k - 1]
        parts = []
        for idx in (np.asarray(f["train"]), np.asarray(f["valid"])):
            parts.append(tuple(x.iloc[idx] for x in tr_all))
        parts.append(te)
        mats = fe_block(parts)
        for (x, _), p in zip(mats, ("fit", "valid", "test")):
            np.save(OUT / f"fold{k}_{p}.npy", x)
        (OUT / f"fold{k}_names.json").write_text(json.dumps(mats[0][1]), encoding="utf-8")
        print(f"fe fold {k}: fit {mats[0][0].shape} valid {mats[1][0].shape} test {mats[2][0].shape}; "
              f"NaN share fit {np.isnan(mats[0][0]).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
