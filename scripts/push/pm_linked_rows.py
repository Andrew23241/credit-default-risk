"""Kaggle-only track: compare ko_f5_pm with ko_f5_link on the rows the linkage can act on.

Linked rows = OOF rows that have a labelled earlier partner under either matcher (pm: pm_yw > 0;
linky: ly_partner_y_n > 0) in their fold's valid features. Also the share of such rows in the OOF
and in the Kaggle test (fold-1 test features), which says how much of the test the track touches.
Usage: python -m scripts.push.pm_linked_rows [--out results/push/analysis/KO_pm_linked.json]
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
from scripts.push.stack_multi import _dl  # noqa: E402

PUSH = ROOT / "results" / "push"


def col(block, k, part, name):
    names = json.loads((PUSH / block / f"fold{k}_names.json").read_text(encoding="utf-8"))
    return np.load(PUSH / block / f"fold{k}_{part}.npy", mmap_mode="r")[:, names.index(name)]


def linked(k, part):
    a = np.nan_to_num(col("pm", k, part, "pm_yw")) > 0
    b = (np.nan_to_num(col("linky", k, part, "ly_partner_y_n")) > 0) | ~np.isnan(col("linky", k, part, "ly_dup_y"))
    return a, b


def main(o):
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(meta["y"])
    idx, A, B, P, L = [], [], [], [], []
    for k in range(1, 6):
        va = np.asarray(meta["folds"][k - 1]["valid"])
        idx.append(va)
        A.append(np.load(PUSH / "runs" / o.cand / f"fold{k}_seed42_valid.npy"))
        B.append(np.load(PUSH / "runs" / o.ref / f"fold{k}_seed42_valid.npy"))
        a, b = linked(k, "valid")
        P.append(a); L.append(b)
    idx, A, B, P, L = map(np.concatenate, (idx, A, B, P, L))
    yy = y[idx]
    ta, tb = linked(1, "test")
    res = {"cand": o.cand, "ref": o.ref,
           "share_oof": {"pm": float(P.mean()), "linky": float(L.mean()), "either": float((P | L).mean())},
           "share_test": {"pm": float(ta.mean()), "linky": float(tb.mean()), "either": float((ta | tb).mean())}}
    for lens, m in (("linked_either", P | L), ("pm_only", P & ~L), ("both", P & L), ("unlinked", ~(P | L))):
        if m.sum() > 50 and 0 < yy[m].sum() < m.sum():
            d = _dl(yy[m], A[m], B[m])
            d.update(n=int(m.sum()), pos=int(yy[m].sum()))
            res[lens] = d
            print(f"{o.cand} - {o.ref} [{lens:13s}] n={m.sum():6d}: {d['delta']:+.5f} [{d['ci_low']:+.5f}, "
                  f"{d['ci_high']:+.5f}] p={d['p']:.3g}  ({d['auc1']:.5f} vs {d['auc2']:.5f})")
    print("linked share OOF", {k: round(v, 4) for k, v in res["share_oof"].items()},
          "test", {k: round(v, 4) for k, v in res["share_test"].items()})
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default="ko_f5_pm")
    ap.add_argument("--ref", default="ko_f5_link")
    ap.add_argument("--out", default=str(PUSH / "analysis" / "KO_pm_linked.json"))
    main(ap.parse_args())
