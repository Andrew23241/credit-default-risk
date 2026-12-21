"""Build LINK blocks per outer fold: results/push/link/ (label-free) and results/push/linky/
(partner labels from the fold's outer-train rows only). Rows follow the cached U1 order."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.linkage import label_features, label_free_features, link_pairs  # noqa: E402

PUSH = ROOT / "results" / "push"


def save(block, k, frames, ids_parts):
    d = PUSH / block
    d.mkdir(parents=True, exist_ok=True)
    names = list(frames.columns)
    for p, ids in zip(("fit", "valid", "test"), ids_parts):
        np.save(d / f"fold{k}_{p}.npy", frames.reindex(ids).to_numpy(np.float32))
    (d / f"fold{k}_names.json").write_text(json.dumps(names), encoding="utf-8")


def main():
    m = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(m["y"]); tid = np.asarray(m["train_ids"]); teid = np.asarray(m["test_ids"])
    pairs = link_pairs(str(ROOT / "data" / "raw") + "/")
    lf = label_free_features(pairs)
    print("pairs", len(pairs), "rows with link features", len(lf), flush=True)
    for k in range(1, 6):
        tr = np.asarray(m["folds"][k - 1]["train"]); va = np.asarray(m["folds"][k - 1]["valid"])
        parts = (tid[tr], tid[va], teid)
        save("link", k, lf, parts)
        lab = label_features(pairs, pd.Series(y[tr], index=tid[tr]))
        save("linky", k, lab, parts)
        print(f"fold {k}: linky coverage fit {lab.index.isin(tid[tr]).sum()} valid {lab.index.isin(tid[va]).sum()} test {lab.index.isin(teid).sum()}", flush=True)


if __name__ == "__main__":
    main()
