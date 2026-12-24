"""Diagnostic of the person-matching model against the old exact key (Kaggle-only track).

For old exact-key pairs (age at ID issue and age at registration equal), split by the matcher's
decision: the decoy's expected number of chance pairs, the field levels of the rejected pairs, and the
fold-1 outer-train label link (P(y = 1 | partner y = 1) vs P(y = 1 | partner y = 0)) by lag band. Labels
are used only for this check, never for the matcher. Writes results/push/pm/diagnostic.json.
Usage: python -m scripts.push.pm_diagnostic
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
from src import person_match as pm  # noqa: E402

PUSH = ROOT / "results" / "push"


def main():
    real = pd.read_parquet(PUSH / "pm" / "cand_real.parquet")
    dec = pd.read_parquet(PUSH / "pm" / "decoy_patterns.parquet")
    keep = pd.read_parquet(PUSH / "pm" / "pairs.parquet")
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y, tid = np.asarray(meta["y"]), np.asarray(meta["train_ids"])
    ids = pm.load(str(ROOT / "data" / "raw") + "/")["a"].id.to_numpy()
    real["id_l"], real["id_r"] = ids[real.r_l], ids[real.r_r]
    w = keep.set_index(["id_l", "id_r"]).w
    real["w"] = w.reindex(pd.MultiIndex.from_arrays([real.id_l, real.id_r])).fillna(0).to_numpy()
    lag = real.lag_signed.abs()
    key = (real.k1 == 1) & (real.k2 == 1)
    rej, acc = real[key & (lag <= 365) & (real.w < 0.5)], real[key & (lag <= 365) & (real.w >= 0.5)]
    out = {"old_key_le365_rejected": int(len(rej)), "old_key_le365_accepted": int(len(acc)),
           "decoy_expected_chance_key_le365": float(dec[(dec.k1 == 1) & (dec.k2 == 1) & (dec.lag <= 3)].n.sum() / 4),
           "rejected_levels": {f: {int(k): int(v) for k, v in rej[f].value_counts().sort_index().items()}
                               for f in ("prev", "bur", "dir", "k3", "k4", "lag")}}
    tr1 = np.asarray(meta["folds"][0]["train"])
    pool = pd.Series(y[tr1], index=tid[tr1])
    bands = (("lag 0", 0, 0), ("lag 1-180", 1, 180), ("lag 181-365", 181, 365), ("lag > 365", 366, 10 ** 6))
    groups = {"old key rejected": rej, "old key accepted": acc, "new (not exact key)": real[(real.w >= 0.5) & ~key],
              "old key > 365 d": real[key & (lag > 365)]}
    out["fold1_label_link"] = {}
    for name, g in groups.items():
        d = pm.directed(g.assign(w=1.0)[["id_l", "id_r", "w", "lag_signed"]])
        q = d.assign(ys=d.src.map(pool), yt=d.tgt.map(pool)).dropna(subset=["ys", "yt"])
        rows = []
        for b, lo, hi in bands:
            s = q[(q.lag >= lo) & (q.lag <= hi)]
            if len(s):
                rows.append({"band": b, "pairs": int(len(s)), "n_partner_y1": int((s.ys == 1).sum()),
                             "P(y=1|partner y=1)": round(float(s.yt[s.ys == 1].mean()), 4) if (s.ys == 1).any() else None,
                             "P(y=1|partner y=0)": round(float(s.yt[s.ys == 0].mean()), 4) if (s.ys == 0).any() else None})
        out["fold1_label_link"][name] = rows
    (PUSH / "pm" / "diagnostic.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
