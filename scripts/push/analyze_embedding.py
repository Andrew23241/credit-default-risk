"""Does any member representation see the hidden defaulters? (analysis only)

Within the safer half of st7 OOF scores (hidden defaulters vs safe non-defaulters), AUROC of each
member logit and of its residual after regressing it on the st7 logit (the part the stack does not
already use), overall and on test-like-2 rows. Writes results/push/analysis/embedding_residual.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push import stack_multi as sm  # noqa: E402
from scripts.push.analyze_gap import covariates  # noqa: E402
from scripts.push.analyze_hardness import TAGS  # noqa: E402

PUSH = ROOT / "results" / "push"


def main():
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(meta["y"])
    a = argparse.Namespace(tags=TAGS, nn=True, seeds=None, nn_dir=str(PUSH / "nn"), nn_col="nn_logit",
                           allow_partial=False)
    members, _, _ = sm.build_members(a, meta)
    p7 = np.load(PUSH / "stack" / "st7" / "oof.npy")
    s = np.log(p7 / (1 - p7))
    cov, _, _ = covariates(np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"]))
    tl = cov.cash.to_numpy() & cov.bb.to_numpy()
    safe = s < np.median(s)
    rows = [{"member": "st7", "auroc_all": roc_auc_score(y, s), "auroc_safe_half": roc_auc_score(y[safe], s[safe]),
             "n_safe": int(safe.sum()), "hidden_defaulters": int(y[safe].sum())}]
    for n, m in members.items():
        z = m["oof"]
        r = z - LinearRegression().fit(s[:, None], z).predict(s[:, None])
        rows.append({"member": n, "auroc_all": roc_auc_score(y, z), "auroc_safe_half": roc_auc_score(y[safe], z[safe]),
                     "resid_auroc_safe_half": roc_auc_score(y[safe], r[safe]),
                     "resid_auroc_safe_tl2": roc_auc_score(y[safe & tl], r[safe & tl]),
                     "resid_auroc_safe_rest": roc_auc_score(y[safe & ~tl], r[safe & ~tl])})
    df = pd.DataFrame(rows)
    df.to_csv(PUSH / "analysis" / "embedding_residual.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
