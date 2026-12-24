"""Build the person-matching block `pm` (Kaggle-only track; src/person_match.py).

1. Candidate pairs from four channels (key / direct contract / shared previous applications /
   shared bureau credits) on all application rows (train + test); decoy candidates with every
   person-anchored duration moved by DELTAS days.
2. Fellegi-Sunter model: non-match side from the decoy, match side by EM; posterior w per pair.
3. Report (results/push/pm/report.json): FDR by threshold (target-decoy), recall vs the old exact
   key, coverage of test rows, m / u tables, fold-1 outer-train label diagnostic by posterior band.
4. Block per outer fold: results/push/pm/fold{k}_{fit,valid,test}.npy (+ names). Partner labels
   for fit and valid rows come from the fold's outer-train rows only; for test rows from all train
   rows (every label is known at test time in the Kaggle setting). Partner labels can postdate
   the application: Kaggle-only, never part of the deployable model.

Usage: python -m scripts.push.build_pm [--folds 1 2 3 4 5]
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
from src import person_match as pm  # noqa: E402

PUSH = ROOT / "results" / "push"
OUT = PUSH / "pm"
DELTAS = (2, 3)            # +-1 day is avoided: bureau DAYS_CREDIT of one credit can differ by a day


def log(*a):
    print(f"[pm {time.strftime('%H:%M:%S')}]", *a, flush=True)


def fdr_table(w_real, w_dec, n_dec, scale):
    rows = []
    for t in (0.1, 0.5, 0.9, 0.99, 0.999):
        n, fd = int((w_real >= t).sum()), float(n_dec[w_dec >= t].sum() * scale)
        rows.append({"threshold": t, "real": n, "expected_false": round(fd, 1), "fdr": round(fd / max(n, 1), 4)})
    return rows


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(meta["y"]); tid = np.asarray(meta["train_ids"]); teid = np.asarray(meta["test_ids"])
    t = pm.load(str(ROOT / "data" / "raw") + "/")
    a = t["a"]
    log("rows", len(a), "prev fingerprints", len(t["hp"]), "bureau fingerprints", len(t["hb"]), "contracts", len(t["con"]))
    cr, cd = OUT / "cand_real.parquet", OUT / "decoy_patterns.parquet"
    if args.reuse and cr.exists() and cd.exists():
        real, dec = pd.read_parquet(cr), pd.read_parquet(cd)
        log("reused cached candidates")
    else:
        real = pm.candidates(t, 0)
        dec = pm.decoy_patterns(t, DELTAS)      # pattern counts (column n), built in chunks
        real.to_parquet(cr); dec.to_parquet(cd)
    log("real candidates", len(real))
    scale = 1.0 / (2 * len(DELTAS))
    n_dec = int(dec.n.sum())
    log("decoy candidates", n_dec, "patterns", len(dec), "scaled", round(n_dec * scale))
    model = pm.fit_fs(real, dec, scale)
    log("EM iterations", model["iters"], "pi", round(model["pi"], 6), "pi_decoy", round(model["pi_decoy"], 6))
    real["w"] = pm.posterior(model, real)
    dec["w"] = pm.posterior(model, dec)
    ids = a.id.to_numpy()
    real["id_l"], real["id_r"] = ids[real.r_l], ids[real.r_r]
    rep = {"deltas": DELTAS, "decoy_scale": scale, "n_real": int(len(real)), "n_decoy": n_dec,
           "pi": model["pi"], "pi_decoy": model["pi_decoy"], "em_iters": model["iters"],
           "fdr": fdr_table(real.w.to_numpy(), dec.w.to_numpy(), dec.n.to_numpy(), scale)}
    rep["m"] = {k: [round(float(v), 5) for v in model["m"][k]] for k in pm.FIELDS}
    rep["u_other"] = {k: [round(float(v), 5) for v in model["u_marg"][k]] for k in pm.OTHER_FIELDS}
    ub = model["u_block"] / model["u_block"].sum()
    rep["u_block_top"] = {"|".join(map(str, i)): round(float(v), 5) for i, v in ub.sort_values(ascending=False).head(12).items()}
    acc = real[real.w >= 0.5]
    key = (real.k1 == 1) & (real.k2 == 1)
    lagabs = real.lag_signed.abs()
    rep["accepted_w05"] = int(len(acc))
    rep["accepted_by_key"] = {f"k1={i},k2={j}": int(v) for (i, j), v in acc.groupby(["k1", "k2"]).size().items()}
    rep["old_key_pairs_le365"] = int((key & (lagabs <= 365)).sum())
    rep["old_key_pairs_le365_rejected"] = int((key & (lagabs <= 365) & (real.w < 0.5)).sum())
    rep["old_key_pairs_gt365"] = int((key & (lagabs > 365)).sum())
    rep["old_key_pairs_gt365_accepted"] = int((key & (lagabs > 365) & (real.w >= 0.5)).sum())
    rep["accepted_lag_quantiles"] = acc.lag_signed.abs().quantile([0, .1, .5, .9, .99, 1]).tolist() if len(acc) else []
    is_test = pd.Series(np.isin(ids, teid), index=ids)
    d = pm.directed(real[real.w >= 0.01][["id_l", "id_r", "w", "lag_signed"]])
    dd = d[d.w >= 0.5]
    trs = set(tid)
    rep["test_rows_with_earlier_partner"] = int(dd[is_test.reindex(dd.tgt).to_numpy()].tgt.nunique())
    rep["test_rows_with_labelled_earlier_partner"] = int(dd[is_test.reindex(dd.tgt).to_numpy() & dd.src.isin(trs).to_numpy()].tgt.nunique())
    rep["train_rows_with_earlier_partner"] = int(dd[~is_test.reindex(dd.tgt).to_numpy()].tgt.nunique())
    dl = pm.directed(real[real.w >= 0.5][["id_l", "id_r", "w", "lag_signed"]].assign(lag_signed=lambda x: -x.lag_signed))
    rep["test_rows_with_later_partner (not used)"] = int(dl[is_test.reindex(dl.tgt).to_numpy() & (dl.lag > 0).to_numpy()].tgt.nunique())
    # fold-1 outer-train label diagnostic by posterior band (both rows labelled, fold 1 outer-train)
    tr1 = np.asarray(meta["folds"][0]["train"])
    pool1 = pd.Series(y[tr1], index=tid[tr1])
    q = d.assign(ys=d.src.map(pool1), yt=d.tgt.map(pool1)).dropna(subset=["ys", "yt"])
    diag = []
    for lo, hi in ((0.01, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01)):
        s = q[(q.w >= lo) & (q.w < hi)]
        if len(s):
            diag.append({"w": f"[{lo}, {min(hi, 1)})", "pairs": int(len(s)),
                         "P(y=1|partner y=1)": round(float(s.yt[s.ys == 1].mean()), 4) if (s.ys == 1).any() else None,
                         "P(y=1|partner y=0)": round(float(s.yt[s.ys == 0].mean()), 4) if (s.ys == 0).any() else None,
                         "n_partner_y1": int((s.ys == 1).sum())})
    rep["fold1_label_diagnostic"] = diag
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    log(json.dumps({k: rep[k] for k in ("n_real", "n_decoy", "pi", "fdr", "accepted_w05", "accepted_by_key",
                                        "old_key_pairs_le365", "old_key_pairs_le365_rejected", "old_key_pairs_gt365",
                                        "old_key_pairs_gt365_accepted", "test_rows_with_earlier_partner",
                                        "test_rows_with_labelled_earlier_partner", "fold1_label_diagnostic")}, default=str))
    keep = real[real.w >= 0.01]
    keep[["id_l", "id_r", "w", "lag_signed"] + pm.FIELDS].to_parquet(OUT / "pairs.parquet")
    full = pd.Series(y, index=tid)
    f_test = pm.features(d, full)
    for k in args.folds:
        tr = np.asarray(meta["folds"][k - 1]["train"]); va = np.asarray(meta["folds"][k - 1]["valid"])
        f = pm.features(d, pd.Series(y[tr], index=tid[tr]))
        for p, ix in zip(("fit", "valid"), (tid[tr], tid[va])):
            np.save(OUT / f"fold{k}_{p}.npy", f.reindex(ix).to_numpy(np.float32))
        np.save(OUT / f"fold{k}_test.npy", f_test.reindex(teid).to_numpy(np.float32))
        (OUT / f"fold{k}_names.json").write_text(json.dumps(pm.PM_NAMES), encoding="utf-8")
        cov = {p: int(f.reindex(ix).pm_yw.gt(0).sum()) for p, ix in (("fit", tid[tr]), ("valid", tid[va]))}
        cov["test"] = int(f_test.reindex(teid).pm_yw.gt(0).sum())
        log(f"fold {k}: rows with a labelled partner {cov}")
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--reuse", action="store_true", help="reuse cached candidates in results/push/pm/")
    main(ap.parse_args())
