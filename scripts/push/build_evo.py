"""Build the label-free EVO block from the evolutionary feature search's merged survivors.

Runs results/push/evo/cands/merged_survivors.py :: build(src.evo_eval.Tables()) once (per-applicant,
label-free), applies the evaluator's column cleaning, and writes block 'evo' as
results/push/evo_block/fold{k}_{fit,valid,test}.npy + fold{k}_names.json for k = 1..5. Because the
features are label-free, the same frame is reindexed to train_ids[folds[k-1].train] (fit),
train_ids[folds[k-1].valid] (valid) and test_ids (test), in the cached U1 row order; float32.
(results/push/evo is the search workspace, hence the block directory name evo_block.)

Usage: python -m scripts.push.build_evo
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import evo_eval as ev  # noqa: E402

PUSH = ROOT / "results" / "push"
OUT = PUSH / "evo_block"
CAND = PUSH / "evo" / "cands" / "merged_survivors.py"


def main():
    t0 = time.perf_counter()
    F = ev.load_candidate(CAND)(ev.Tables())
    if F.index.name != "SK_ID_CURR" and "SK_ID_CURR" in F.columns:
        F = F.set_index("SK_ID_CURR")
    F = F.loc[~F.index.duplicated()].select_dtypes(include=[np.number, "bool"]).astype(np.float32)
    F = F.replace([np.inf, -np.inf], np.nan)
    names = [str(c) for c in F.columns]
    print(f"built {F.shape} in {time.perf_counter() - t0:.0f}s", flush=True)

    m = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    tid = np.asarray(m["train_ids"]); teid = np.asarray(m["test_ids"])
    OUT.mkdir(parents=True, exist_ok=True)
    for k in range(1, 6):
        tr = np.asarray(m["folds"][k - 1]["train"]); va = np.asarray(m["folds"][k - 1]["valid"])
        cov = {}
        for p, ids in (("fit", tid[tr]), ("valid", tid[va]), ("test", teid)):
            M = F.reindex(ids).to_numpy(np.float32)
            np.save(OUT / f"fold{k}_{p}.npy", M)
            cov[p] = float(np.mean(~np.isnan(M).all(1)))
        (OUT / f"fold{k}_names.json").write_text(json.dumps(names), encoding="utf-8")
        print(f"fold {k}: {len(names)} cols, row coverage {cov}", flush=True)


if __name__ == "__main__":
    main()
