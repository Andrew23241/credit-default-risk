"""Paired comparison of two push runs on chosen folds, pooled and on the test-like-2 lens.

test-like-2 (TL2) = cash loans whose applicant has bureau_balance history (the Kaggle test is 99 %
cash loans and 87 % of its applicants have bureau_balance; scripts/push/analyze_gap.py).
Seeds are matched: only seeds present in BOTH runs for every chosen fold are averaged.
Usage: python -m scripts.push.lens_compare CAND REF [--folds 2 3 4 5] [--out results/push/analysis/x.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push.analyze_gap import covariates  # noqa: E402
from scripts.push.stack_multi import _dl  # noqa: E402

PUSH = ROOT / "results" / "push"


def seeds_of(tag, k):
    return {int(f.stem.split("seed")[1].split("_")[0]) for f in (PUSH / "runs" / tag).glob(f"fold{k}_seed*_valid.npy")}


def main(a):
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(meta["y"])
    cov, _, _ = covariates(np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"]))
    tl_all = cov["cash"].to_numpy() & cov["bb"].to_numpy()
    rows, sa, sb, seeds = [], [], [], {}
    for k in a.folds:
        s = sorted(seeds_of(a.cand, k) & seeds_of(a.ref, k))
        assert s, f"no common seed in fold {k}"
        seeds[k] = s
        va = np.asarray(meta["folds"][k - 1]["valid"])
        rows.append(va)
        sa.append(np.mean([np.load(PUSH / "runs" / a.cand / f"fold{k}_seed{x}_valid.npy") for x in s], 0))
        sb.append(np.mean([np.load(PUSH / "runs" / a.ref / f"fold{k}_seed{x}_valid.npy") for x in s], 0))
    idx, A, B = np.concatenate(rows), np.concatenate(sa), np.concatenate(sb)
    yy, tl = y[idx], tl_all[idx]
    res = {"cand": a.cand, "ref": a.ref, "folds": a.folds, "seeds": {str(k): v for k, v in seeds.items()},
           "n_rows": int(len(idx)), "n_tl2": int(tl.sum()), "pos_tl2": int(yy[tl].sum())}
    for lens, m in (("pooled", np.ones(len(idx), bool)), ("tl2", tl), ("rest", ~tl)):
        res[lens] = _dl(yy[m], A[m], B[m])
        d = res[lens]
        print(f"{a.cand} - {a.ref} [{lens:6s}] folds {a.folds}: {d['delta']:+.5f} [{d['ci_low']:+.5f}, "
              f"{d['ci_high']:+.5f}] p={d['p']:.3g}  ({d['auc1']:.5f} vs {d['auc2']:.5f})")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cand")
    p.add_argument("ref")
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--out", default=None)
    main(p.parse_args())
