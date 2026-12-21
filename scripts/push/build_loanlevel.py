"""Build cross-fitted loan-level target-propagation features per outer fold.

Uses results/push/cache/meta.json (fold indices, ids, labels). For fold k only the labels of
the outer-train applicants are used (inner 5-fold grouped cross-fit for those applicants).
Writes results/push/loanlevel/fold{k}_{fit,valid,test}.npy and fold{k}_names.json, with rows
in the same order as the cached U1 fold matrices.

Usage: python -m scripts.push.build_loanlevel --folds 1 2 3 4 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.loan_level import fold_features, load_tables  # noqa: E402

OUT = ROOT / "results" / "push" / "loanlevel"


def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    m = json.loads((ROOT / "results" / "push" / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(m["y"], dtype=np.int32)
    train_ids = np.asarray(m["train_ids"])
    test_ids = np.asarray(m["test_ids"])
    tables = load_tables()
    for k in a.folds:
        t0 = time.perf_counter()
        tr = np.asarray(m["folds"][k - 1]["train"])
        va = np.asarray(m["folds"][k - 1]["valid"])
        y_by_id = pd.Series(y[tr], index=train_ids[tr])
        parts, names = [[], [], []], []
        for name, table in tables.items():
            F_tr, F_va, F_te, nm = fold_features(table, name, y_by_id, train_ids[tr],
                                                 train_ids[va], test_ids, seed=42 + k)
            for i, F in enumerate((F_tr, F_va, F_te)):
                parts[i].append(F)
            names += nm
        for p, mats in zip(("fit", "valid", "test"), parts):
            np.save(OUT / f"fold{k}_{p}.npy", np.hstack(mats).astype(np.float32))
        (OUT / f"fold{k}_names.json").write_text(json.dumps(names), encoding="utf-8")
        print(f"fold {k}: {len(names)} loan-level features, {time.perf_counter() - t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    main(p.parse_args())
