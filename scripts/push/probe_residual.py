"""Residual-information probe: does a candidate feature family carry default signal that the final
stack (st7) does not already use? (diagnostic, hypothesis generation only; 2026-12-23)

For each family F, a level-2 logistic regression on [logit(st7 OOF), F] is cross-fitted over the five
outer folds (fit on four folds' OOF rows, predict the fifth) and compared with the same LR on
[logit(st7 OOF)] alone (paired DeLong, pooled and test-like-2 = cash loans with bureau_balance).

Families
- ext_te   : "external-data ceiling". Any external table can only be joined on keys that are already
             model inputs (occupation, organisation, region, region rating), so it is a function f(key).
             The best such f for correcting st7 is the per-key mean residual (y - p_st7); a smoothed,
             nested out-of-fold residual target encoding of the keys and their crosses is that f.
             If it adds nothing, no external table keyed on these columns can add anything at level 2.
- ext_ty   : same keys, plain smoothed target encoding of y (logit).
- peer     : label-free "peer-relative" position: log income, log credit/income, log annuity/income,
             log term, EXT_SOURCE_2/3 minus the median of the applicant's peer group (occupation,
             organisation, region, occupation x region, organisation x region, age band x gender);
             medians from the fold's outer-train rows only (the internal analogue of external wage
             tables, and an interaction a tree must otherwise build from dozens of splits).
- round    : amount "roundness": has cents, trailing zeros, divisible by 4,500 / 22,500 for income,
             credit, annuity, goods price; credit above goods price (fees / insurance).
- all      : union.
Nested target encoding: for outer fold k the rows of fold k are encoded from folds != k; the LR
training rows (fold j != k) are encoded from folds not in {j, k}. No Kaggle test rows are used.
Writes results/push/analysis/probe_residual.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push import stack_multi as sm  # noqa: E402

PUSH, RAW = ROOT / "results" / "push", ROOT / "data" / "raw"
ANA = PUSH / "analysis"
KEYS = ["OCC", "ORG", "REG", "RATE", "OCC_REG", "ORG_REG", "OCC_ORG"]
PEER_GROUPS = ["OCC", "ORG", "REG", "OCC_REG", "ORG_REG", "AGE_SEX"]
PEER_VARS = ["l_inc", "l_cred_inc", "l_ann_inc", "l_term", "EXT_SOURCE_2", "EXT_SOURCE_3"]
M_SMOOTH = 200.0


def tl2_mask(ids, test_ids):
    f = ANA / "tl2_mask.npz"
    if f.exists():
        z = np.load(f)
        if np.array_equal(z["ids"], ids):
            return z["tl2"]
    from scripts.push.analyze_gap import covariates
    cov, _, _ = covariates(ids, test_ids)
    tl = cov.cash.to_numpy() & cov.bb.to_numpy()
    np.savez_compressed(f, ids=ids, tl2=tl)
    return tl


APP_COLS = ["SK_ID_CURR", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "REGION_POPULATION_RELATIVE",
            "REGION_RATING_CLIENT_W_CITY", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
            "AMT_GOODS_PRICE", "EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_BIRTH", "CODE_GENDER"]


def load_app(ids, csv="application_train.csv"):
    a = pd.read_csv(RAW / csv, usecols=APP_COLS).set_index("SK_ID_CURR").loc[ids]
    return derive(a)


def derive(a):
    """Raw application columns (indexed by SK_ID_CURR) -> (peer keys, peer variables, roundness)."""
    k = pd.DataFrame(index=a.index)
    k["OCC"] = a.OCCUPATION_TYPE.fillna("NA").astype(str)
    k["ORG"] = a.ORGANIZATION_TYPE.fillna("NA").astype(str)
    k["REG"] = a.REGION_POPULATION_RELATIVE.round(6).astype(str)  # ~81 values: a region identifier
    k["RATE"] = a.REGION_RATING_CLIENT_W_CITY.astype(str)
    k["OCC_REG"] = k.OCC + "|" + k.REG
    k["ORG_REG"] = k.ORG + "|" + k.REG
    k["OCC_ORG"] = k.OCC + "|" + k.ORG
    age = (-a.DAYS_BIRTH / 365.25 // 10).astype(int).astype(str)  # age band (relative offset, no date)
    k["AGE_SEX"] = age + "|" + a.CODE_GENDER.astype(str)
    v = pd.DataFrame(index=a.index)
    v["l_inc"] = np.log(a.AMT_INCOME_TOTAL)
    v["l_cred_inc"] = np.log(a.AMT_CREDIT / a.AMT_INCOME_TOTAL)
    v["l_ann_inc"] = np.log(a.AMT_ANNUITY / a.AMT_INCOME_TOTAL)
    v["l_term"] = np.log(a.AMT_CREDIT / a.AMT_ANNUITY)
    v["EXT_SOURCE_2"], v["EXT_SOURCE_3"] = a.EXT_SOURCE_2, a.EXT_SOURCE_3
    r = pd.DataFrame(index=a.index)
    for c, s in (("inc", a.AMT_INCOME_TOTAL), ("cred", a.AMT_CREDIT), ("ann", a.AMT_ANNUITY),
                 ("goods", a.AMT_GOODS_PRICE)):
        x = s.to_numpy(float)
        ok = np.isfinite(x)
        xi = np.where(ok, np.round(x), 0).astype(np.int64)
        r[f"r_{c}_cents"] = np.where(ok, np.abs(x - np.round(x)) > 1e-6, np.nan)
        tz = np.zeros(len(x))
        for p in range(1, 7):
            tz += (xi % (10 ** p) == 0) & (xi > 0)
        r[f"r_{c}_tz"] = np.where(ok, tz, np.nan)
        r[f"r_{c}_m4500"] = np.where(ok, (xi % 4500 == 0) & (xi > 0), np.nan)
        r[f"r_{c}_m22500"] = np.where(ok, (xi % 22500 == 0) & (xi > 0), np.nan)
    r["r_cred_gt_goods"] = np.where(a.AMT_GOODS_PRICE.notna(), a.AMT_CREDIT > a.AMT_GOODS_PRICE + 1, np.nan)
    r["r_fee_share"] = (a.AMT_CREDIT - a.AMT_GOODS_PRICE) / a.AMT_CREDIT
    return k, v, r


def _te(key_fit, t_fit, key_apply, prior, m=M_SMOOTH):
    g = pd.DataFrame({"k": key_fit, "t": t_fit}).groupby("k").t.agg(["sum", "count"])
    enc = (g["sum"] + m * prior) / (g["count"] + m)
    return pd.Series(key_apply).map(enc).fillna(prior).to_numpy(float)


def te_features(keys, target, fold, k, resid):
    """Nested out-of-fold encoding for outer fold k: returns (train-rows matrix, fold-k matrix)."""
    tr, va = fold != k, fold == k
    prior = 0.0 if resid else float(target[tr].mean())
    out_tr = np.zeros((tr.sum(), len(KEYS)))
    out_va = np.zeros((va.sum(), len(KEYS)))
    idx_tr = np.flatnonzero(tr)
    for c, name in enumerate(KEYS):
        key = keys[name].to_numpy()
        out_va[:, c] = _te(key[tr], target[tr], key[va], prior)
        col = np.zeros(len(fold))
        for j in sorted(set(fold[tr])):
            fit = tr & (fold != j)
            ap = fold == j
            pj = 0.0 if resid else float(target[fit].mean())
            col[ap] = _te(key[fit], target[fit], key[ap], pj)
        out_tr[:, c] = col[idx_tr]
    if not resid:
        out_tr = sm.logit(np.clip(out_tr, 1e-4, 1 - 1e-4))
        out_va = sm.logit(np.clip(out_va, 1e-4, 1 - 1e-4))
    return out_tr, out_va


def peer_features(keys, vals, fold, k):
    tr = fold != k
    cols = []
    for g in PEER_GROUPS:
        key = keys[g]
        med = vals[tr].groupby(key[tr].to_numpy()).median()
        glob = vals[tr].median()
        m = med.reindex(key.to_numpy()).set_axis(vals.index)
        m = m.fillna(glob)
        d = (vals - m).add_prefix(f"{g}:")
        cols.append(d)
    x = pd.concat(cols, axis=1).fillna(0.0).to_numpy(float)
    return x[tr], x[~tr]


def fit_predict(xtr, ytr, xva):
    sc = StandardScaler().fit(xtr)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(xtr), ytr)
    return lr.decision_function(sc.transform(xva))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="st7")
    ap.add_argument("--families", nargs="+", default=["ext_te", "ext_ty", "peer", "round", "all"])
    a = ap.parse_args()
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y, ids = np.asarray(meta["y"]), np.asarray(meta["train_ids"])
    fold = pd.read_csv(ROOT / "data" / "processed" / "folds.csv").set_index("SK_ID_CURR").loc[ids, "fold"].to_numpy()
    tl = tl2_mask(ids, np.asarray(meta["test_ids"]))
    p = np.load(PUSH / "stack" / a.stack / "oof.npy").astype(float)
    z = sm.logit(np.clip(p, 1e-6, 1 - 1e-6))
    keys, vals, rnd = load_app(ids)
    resid = y - p
    rnd_x = rnd.copy()
    for c in rnd_x.columns:
        miss = rnd_x[c].isna()
        if miss.any():
            rnd_x[c + "_na"] = miss.astype(float)
    rnd_x = rnd_x.fillna(0.0).to_numpy(float)

    preds = {f: np.zeros(len(y)) for f in ["ref"] + a.families}
    for k in sorted(set(fold)):
        tr, va = fold != k, fold == k
        blocks_tr = {"ref": [z[tr, None]]}
        blocks_va = {"ref": [z[va, None]]}
        need = set(a.families)
        parts_tr, parts_va = {}, {}
        if need & {"ext_te", "all"}:
            parts_tr["ext_te"], parts_va["ext_te"] = te_features(keys, resid, fold, k, resid=True)
        if need & {"ext_ty", "all"}:
            parts_tr["ext_ty"], parts_va["ext_ty"] = te_features(keys, y.astype(float), fold, k, resid=False)
        if need & {"peer", "all"}:
            parts_tr["peer"], parts_va["peer"] = peer_features(keys, vals, fold, k)
        if need & {"round", "all"}:
            parts_tr["round"], parts_va["round"] = rnd_x[tr], rnd_x[va]
        for f in a.families:
            names = [n for n in ("ext_te", "ext_ty", "peer", "round")] if f == "all" else [f]
            xtr = np.column_stack([z[tr]] + [parts_tr[n] for n in names])
            xva = np.column_stack([z[va]] + [parts_va[n] for n in names])
            preds[f][va] = fit_predict(xtr, y[tr], xva)
        preds["ref"][va] = fit_predict(z[tr, None], y[tr], z[va, None])
        print(f"fold {k} done", flush=True)

    res = {"stack": a.stack, "n": int(len(y)), "n_tl2": int(tl.sum()), "pos_tl2": int(y[tl].sum()),
           "smoothing_m": M_SMOOTH, "keys": KEYS, "peer_groups": PEER_GROUPS, "peer_vars": PEER_VARS,
           "round_cols": list(rnd.columns), "families": {}}
    for f in a.families:
        res["families"][f] = {"pooled": sm._dl(y, preds[f], preds["ref"]),
                              "tl2": sm._dl(y[tl], preds[f][tl], preds["ref"][tl]),
                              "rest": sm._dl(y[~tl], preds[f][~tl], preds["ref"][~tl])}
        r = res["families"][f]
        print(f"{f:7s} pooled {r['pooled']['delta']:+.5f} (p {r['pooled']['p']:.3g})  "
              f"TL2 {r['tl2']['delta']:+.5f} (p {r['tl2']['p']:.3g})  "
              f"rest {r['rest']['delta']:+.5f} (p {r['rest']['p']:.3g})", flush=True)
    res["ref_auroc"] = {"pooled": res["families"][a.families[0]]["pooled"]["auc2"],
                        "tl2": res["families"][a.families[0]]["tl2"]["auc2"]}
    out =ANA / f"probe_residual{'' if a.stack == 'st7' else '_' + a.stack}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
