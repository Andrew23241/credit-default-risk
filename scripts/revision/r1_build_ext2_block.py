"""Phase R1.4 (st7_restack in configs/external_equivalence.yaml): the All_rebuilt external block for the
push pipeline.

Writes results/push/ext2r/fold{k}_{fit,valid,test}.npy and fold{k}_names.json in the row order of the
push cache (results/push/cache/meta.json), so scripts.push.run_push can load it as the generic block
"ext2r". Per raw column: float32 value (inf -> NaN) and is_missing_<column>, the same form the
encoder gives a numeric column. The columns are fixed lookups by occupation / region (no labels are
used), so every fold gets the same values; the per-fold files only follow the run_push block layout.

Usage (system Python, push environment):
  python scripts/revision/r1_build_ext2_block.py            # all 5 folds
  python scripts/revision/r1_build_ext2_block.py --smoke    # writes results/push/smoke_ext2r instead
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
PUSH = ROOT / "results" / "push"
FEAT = ROOT / "data" / "external" / "features"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / "configs" / "external_equivalence.yaml").read_text(encoding="utf-8"))
    cols = list(cfg["arms"]["All_rebuilt"])
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    train_ids, test_ids = np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"])
    tr_feat = pd.read_parquet(FEAT / "external_features_train.parquet").set_index("SK_ID_CURR")
    te_feat = pd.read_parquet(FEAT / "external_features_test.parquet").set_index("SK_ID_CURR")
    for part, feat, ids in (("train", tr_feat, train_ids), ("test", te_feat, test_ids)):
        if not pd.Index(ids).isin(feat.index).all():
            raise ValueError(f"{part}: ids missing from the external feature file")
        if feat.index.has_duplicates:
            raise ValueError(f"{part}: duplicate SK_ID_CURR in the external feature file")

    def block(feat, ids):
        v = feat.reindex(ids)[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        v[~np.isfinite(v)] = np.nan
        out = np.empty((len(ids), 2 * len(cols)), dtype=np.float32)
        out[:, 0::2] = v.astype(np.float32)
        out[:, 1::2] = np.isnan(v).astype(np.float32)
        return out

    names = [n for c in cols for n in (c, f"is_missing_{c}")]
    full_train, full_test = block(tr_feat, train_ids), block(te_feat, test_ids)
    out = PUSH / ("smoke_ext2r" if a.smoke else "ext2r")
    out.mkdir(parents=True, exist_ok=True)
    folds = [1] if a.smoke else [1, 2, 3, 4, 5]
    for k in folds:
        tr = np.asarray(meta["folds"][k - 1]["train"])
        va = np.asarray(meta["folds"][k - 1]["valid"])
        np.save(out / f"fold{k}_fit.npy", full_train[tr])
        np.save(out / f"fold{k}_valid.npy", full_train[va])
        np.save(out / f"fold{k}_test.npy", full_test)
        (out / f"fold{k}_names.json").write_text(json.dumps(names), encoding="utf-8")
    summary = {"columns": cols, "names": names, "folds": folds,
               "train_rows": int(len(train_ids)), "test_rows": int(len(test_ids)),
               "missing_share_train": {c: float(np.isnan(full_train[:, 2 * i]).mean()) for i, c in enumerate(cols)},
               "missing_share_test": {c: float(np.isnan(full_test[:, 2 * i]).mean()) for i, c in enumerate(cols)},
               "distinct_train": {c: int(pd.Series(full_train[:, 2 * i]).nunique()) for i, c in enumerate(cols)}}
    (out / "block_info.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
