"""SELL Step 0: overdispersion test of seller / product node default counts (fold-1 outer-train).

For each node type: Pearson dispersion  sum_nodes (O - E)^2 / V  / n_nodes  where per node
O = defaults of distinct outer-train applicants touching it, E = sum of their inner-OOF
application-only p_hat, V = sum p(1-p).  A parametric null (y* ~ Bernoulli(p_hat), same graph)
calibrates the ratio for the applicant overlap.  Go if the ratio is >= 1.5 for at least one
type.  Because a global miscalibration of the inner-OOF p_hat inflates the ratio of very large
nodes (bias^2 / V grows with support), the ratio is also reported after a single global logit
shift that matches mean p_hat to mean y ("cal"); the go decision is reported for both.  Also: nodes with support >= 50 and the share of applicants touching them.

Usage: python -m scripts.push.sell_step0 [--n-jobs 2] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.push.build_sell import load_meta  # noqa: E402
from src.seller_graph import (KEY, NODE_TYPES, dispersion, inner_groups, load_app,  # noqa: E402
                              load_loans, oof_phat)

GO = 1.5


def logit_shift(p, y, iters=50):
    """Return p shifted by one global logit constant so that mean(p) == mean(y)."""
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    c = 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(z + c)))
        g = q.mean() - y.mean()
        if abs(g) < 1e-10:
            break
        c -= g / max((q * (1 - q)).mean(), 1e-9)
    return 1 / (1 + np.exp(-(z + c)))


def peak_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**30
    except Exception:  # pragma: no cover
        return float("nan")


def main(a):
    os.chdir(ROOT)
    t0 = time.perf_counter()
    out = ROOT / "results" / "push" / ("smoke_sell" if a.smoke else "sell")
    out.mkdir(parents=True, exist_ok=True)
    y, train_ids, test_ids, folds, keep = load_meta(a.smoke)
    k = 1
    tr_ids = train_ids[folds[k - 1]["train"]]
    y_tr = y[folds[k - 1]["train"]].astype(np.float64)
    loans = load_loans(keep)
    X_app, cats = load_app(keep)
    ids = loans[KEY].to_numpy()
    grp = inner_groups(ids, tr_ids, seed=42 + k)
    agrp = grp.reindex(tr_ids).fillna(-1).to_numpy(np.int64)
    X = X_app.reindex(tr_ids)[X_app.columns].to_numpy(np.float32)
    cat_idx = [X_app.columns.get_loc(c) for c in cats]
    del X_app
    t1 = time.perf_counter()
    p = oof_phat(X, y_tr.astype(np.float32), agrp, cat_idx, seed=42 + k, n_jobs=a.n_jobs)
    del X
    has = agrp >= 0
    auc = float(roc_auc_score(y_tr[has], p[has]))
    calib = float(y_tr[has].mean() / p[has].mean())
    print(f"inner-OOF app-only p_hat: AUC {auc:.4f}, mean y / mean p {calib:.3f}, "
          f"{time.perf_counter() - t1:.0f}s", flush=True)
    pc = p.copy()
    pc[has] = logit_shift(p[has], y_tr[has])
    in_tr = np.isin(ids, tr_ids)
    tl = loans[in_tr]
    pos = pd.Series(np.arange(len(tr_ids)), index=tr_ids)
    a_idx = tl[KEY].map(pos).to_numpy(np.int64)
    rng = np.random.default_rng(7)
    sims = [(rng.random(len(p)) < np.nan_to_num(p)).astype(np.float64) for _ in range(a.n_null)]
    res = {"fold": k, "smoke": bool(a.smoke), "n_applicants_with_loans": int(has.sum()),
           "phat_auc": auc, "phat_calibration_ratio": calib, "types": {}}
    for t in NODE_TYPES:
        node = tl[f"node_{t}"].to_numpy()
        pair = pd.DataFrame({"a": a_idx, "n": node}).drop_duplicates()
        sup = np.bincount(pair["n"].to_numpy())
        big = np.flatnonzero(sup >= 50)
        touch = pair.loc[pair["n"].isin(big), "a"].nunique()
        r = {}
        for ms in (1, 50):
            d, nn = dispersion(node, a_idx, y_tr, p, ms)
            dc, _ = dispersion(node, a_idx, y_tr, pc, ms)
            nulls = [dispersion(node, a_idx, ys, p, ms)[0] for ys in sims]
            r[f"support>={ms}"] = {"dispersion": d, "dispersion_cal": dc, "n_nodes": nn,
                                   "null_mean": float(np.mean(nulls)),
                                   "null_max": float(np.max(nulls)),
                                   "excess_over_null": d / float(np.mean(nulls))}
        r["n_nodes_total"] = int((sup > 0).sum())
        r["n_nodes_support50"] = int(len(big))
        r["share_applicants_touching_support50"] = float(touch / max(has.sum(), 1))
        r["go"] = bool(r["support>=50"]["dispersion"] >= GO or r["support>=1"]["dispersion"] >= GO)
        r["go_cal"] = bool(r["support>=50"]["dispersion_cal"] >= GO
                           or r["support>=1"]["dispersion_cal"] >= GO)
        res["types"][t] = r
        s1, s50 = r["support>=1"], r["support>=50"]
        print(f"{t:8s} nodes {r['n_nodes_total']:5d} (>=50: {r['n_nodes_support50']:4d}, "
              f"touching {r['share_applicants_touching_support50']:.3f}) | dispersion all "
              f"{s1['dispersion']:.2f} cal {s1['dispersion_cal']:.2f} (null {s1['null_mean']:.2f}) | "
              f">=50 {s50['dispersion']:.2f} cal {s50['dispersion_cal']:.2f} "
              f"(null {s50['null_mean']:.2f}) | go {r['go']} go_cal {r['go_cal']}", flush=True)
    res["go_any"] = any(v["go"] for v in res["types"].values())
    res["go_any_cal"] = any(v["go_cal"] for v in res["types"].values())
    res["seconds"] = round(time.perf_counter() - t0, 1)
    res["peak_ram_gb"] = peak_gb()
    (out / "step0_fold1.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"Step 0 {'GO' if res['go_any'] else 'NO-GO'} (calibrated: "
          f"{'GO' if res['go_any_cal'] else 'NO-GO'}; threshold {GO}); "
          f"{res['seconds']:.0f}s total, peak RAM {res['peak_ram_gb']:.2f} GB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--n-null", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args())
