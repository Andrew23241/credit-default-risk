"""Why does OOF AUROC keep rising while Kaggle stays flat? (analysis only, no training)

Label-free view of the train / Kaggle-test population difference and of how every five-fold push
member and stack scores on the training rows that resemble the test population.

1. population: contract type, bureau_balance presence, term proxy (AMT_CREDIT / AMT_ANNUITY)
   in train vs test (no TARGET of test rows exists or is used);
2. cell density ratio: 20 cells = contract type x any-bureau_balance x term quintile (quintile
   edges from train); w_cell = test share / train share (label-free, transparent);
3. per member / stack (OOF on 307,511 rows): pooled AUROC, AUROC on cash loans, on applicants with
   bureau_balance, on cash & bureau_balance ("test-like-2"), cell-weighted AUROC;
4. fold-model instability on the test set: mean pairwise Pearson correlation of the five fold
   models' test logits (seed 42) and the std of single-fold vs fold-averaged test logits, vs the
   OOF logit std (the stack is fitted on single-model OOF logits but applied to fold-averaged test
   logits);
5. descriptive only: Spearman correlation, across our Kaggle submissions, between Kaggle private and
   each lens. The leaderboard is not used to select anything here.

Writes results/push/analysis/gap_members.csv, gap_population.json, gap_lens_vs_kaggle.json.
Usage: python -m scripts.push.analyze_gap
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PUSH = ROOT / "results" / "push"
OUT = PUSH / "analysis"
RAW = ROOT / "data" / "raw"
MEMBERS = ["f5_v2ll_lr02", "f5_v2lllpd_lr02", "f5_v3", "f5m_xgb", "f5m_cat", "f5m_tabm", "f5m_lin",
           "f5m_dae", "f5m_mlp", "f5v_noext", "f5v_hist"]
STACKS = {"st1": "st1_lgb_xgb_nn", "st2": "st2", "st3": "st3", "st4": "st4", "st5": "st5",
          "st5v3": "st5v3", "st6": "st6", "st7": "st7"}


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def covariates(train_ids, test_ids):
    cols = ["SK_ID_CURR", "NAME_CONTRACT_TYPE", "AMT_CREDIT", "AMT_ANNUITY"]
    tr = pd.read_csv(RAW / "application_train.csv", usecols=cols).set_index("SK_ID_CURR").loc[train_ids]
    te = pd.read_csv(RAW / "application_test.csv", usecols=cols).set_index("SK_ID_CURR").loc[test_ids]
    b = pd.read_csv(RAW / "bureau.csv", usecols=["SK_ID_CURR", "SK_ID_BUREAU"])
    has = set(pd.read_csv(RAW / "bureau_balance.csv", usecols=["SK_ID_BUREAU"]).SK_ID_BUREAU.unique())
    bb = b.assign(h=b.SK_ID_BUREAU.isin(has)).groupby("SK_ID_CURR").h.any()
    out = []
    for df in (tr, te):
        c = pd.DataFrame(index=df.index)
        c["cash"] = (df.NAME_CONTRACT_TYPE == "Cash loans").to_numpy()
        c["bb"] = bb.reindex(df.index).fillna(False).astype(bool).to_numpy()
        c["term"] = (df.AMT_CREDIT / df.AMT_ANNUITY).to_numpy()
        out.append(c)
    edges = np.nanquantile(out[0]["term"], [0.2, 0.4, 0.6, 0.8])
    for c in out:
        c["term_q"] = np.digitize(np.nan_to_num(c["term"], nan=np.nanmedian(out[0]["term"])), edges)
        c["cell"] = c["cash"].astype(int) * 10 + c["bb"].astype(int) * 5 + c["term_q"]
    ftr = out[0]["cell"].value_counts(normalize=True)
    fte = out[1]["cell"].value_counts(normalize=True)
    ratio = (fte / ftr).reindex(ftr.index).fillna(0.0)
    out[0]["w"] = out[0]["cell"].map(ratio).to_numpy()
    pop = {"edges_term": edges.tolist(),
           "train": {"cash": float(out[0].cash.mean()), "bb": float(out[0].bb.mean()),
                     "cash_bb": float((out[0].cash & out[0].bb).mean()),
                     "term_median_cash": float(out[0].term[out[0].cash].median()),
                     "term_median_cash_bb": float(out[0].term[out[0].cash & out[0].bb].median()),
                     "term_median_cash_nobb": float(out[0].term[out[0].cash & ~out[0].bb].median())},
           "test": {"cash": float(out[1].cash.mean()), "bb": float(out[1].bb.mean()),
                    "cash_bb": float((out[1].cash & out[1].bb).mean()),
                    "term_median_cash": float(out[1].term[out[1].cash].median())},
           "cell_weights": {int(k): float(v) for k, v in ratio.items()},
           "ess_share_cell_weights": float(out[0]["w"].sum() ** 2 / (out[0]["w"] ** 2).sum() / len(out[0]))}
    return out[0], out[1], pop


def lenses(y, s, cov):
    m_cash, m_bb = cov["cash"].to_numpy(), cov["bb"].to_numpy()
    tl = m_cash & m_bb
    return {"pooled": roc_auc_score(y, s), "cash": roc_auc_score(y[m_cash], s[m_cash]),
            "revolving": roc_auc_score(y[~m_cash], s[~m_cash]), "bb": roc_auc_score(y[m_bb], s[m_bb]),
            "nobb": roc_auc_score(y[~m_bb], s[~m_bb]), "cash_bb": roc_auc_score(y[tl], s[tl]),
            "cell_weighted": roc_auc_score(y, s, sample_weight=cov["w"].to_numpy())}


def member_oof(tag, meta, seeds=None):
    d = PUSH / "runs" / tag
    n = len(meta["y"])
    oof, used = np.full(n, np.nan), set()
    for k in range(1, 6):
        va = np.asarray(meta["folds"][k - 1]["valid"])
        fs = sorted(d.glob(f"fold{k}_seed*_valid.npy"))
        ss = [int(f.stem.split("seed")[1].split("_")[0]) for f in fs]
        pick = [f for f, s in zip(fs, ss) if seeds is None or s in seeds]
        if not pick:
            return None, None
        used |= {int(f.stem.split("seed")[1].split("_")[0]) for f in pick}
        oof[va] = np.mean([np.load(f) for f in pick], axis=0)
    return oof, sorted(used)


def fold_instability(tag):
    d = PUSH / "runs" / tag
    T = [np.load(d / f"fold{k}_seed42_test.npy") for k in range(1, 6) if (d / f"fold{k}_seed42_test.npy").exists()]
    if len(T) < 5:
        return {}
    L = np.array([logit(t) for t in T])
    C = np.corrcoef(L)
    iu = np.triu_indices(5, 1)
    return {"test_fold_corr": float(C[iu].mean()), "test_logit_std_single": float(L.std(1).mean()),
            "test_logit_std_avg": float(logit(np.mean(T, 0)).std())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(meta["y"])
    cov, cov_te, pop = covariates(np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"]))
    (OUT / "gap_population.json").write_text(json.dumps(pop, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in pop.items() if k != "cell_weights"}, indent=1))
    kag = pd.read_csv(ROOT / "tables" / "kaggle_submissions.csv")
    kag = kag[kag.iloc[:, 1].astype(str).str.contains("push")]
    rows = []
    for tag in MEMBERS:
        for seeds in ([42], None):
            oof, used = member_oof(tag, meta, seeds)
            if oof is None or (seeds is None and used == [42]):
                continue
            r = {"name": tag, "seeds": "+".join(map(str, used)), **lenses(y, oof, cov),
                 "oof_logit_std": float(logit(oof).std())}
            if seeds == [42]:
                r.update(fold_instability(tag))
            rows.append(r)
    for name, d in STACKS.items():
        f = PUSH / "stack" / d / "oof.npy"
        if f.exists():
            rows.append({"name": name, "seeds": "stack", **lenses(y, np.load(f), cov)})
    df = pd.DataFrame(rows)
    # attach Kaggle scores by matching the recorded OOF AUROC (column 3) to 5 decimals
    kk = kag.copy()
    kk["oof"] = pd.to_numeric(kk.iloc[:, 2], errors="coerce")
    pub, prv = [], []
    for _, r in df.iterrows():
        m = kk[(kk.oof - r.pooled).abs() < 5e-6]
        pub.append(float(m.iloc[-1, 3]) if len(m) else np.nan)
        prv.append(float(m.iloc[-1, 4]) if len(m) else np.nan)
    df["kaggle_public"], df["kaggle_private"] = pub, prv
    df["private_minus_pooled"] = df.kaggle_private - df.pooled
    df.to_csv(OUT / "gap_members.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(5).to_string(index=False))
    res = {}
    for subset, sel in (("all", df.kaggle_private.notna()),
                        ("strong (pooled >= 0.795)", df.kaggle_private.notna() & (df.pooled >= 0.795))):
        sub = df[sel]
        res[subset] = {"n": int(len(sub))}
        for lens in ("pooled", "cash", "bb", "cash_bb", "cell_weighted"):
            rho, p = spearmanr(sub[lens], sub.kaggle_private)
            res[subset][lens] = {"spearman_private": float(rho), "p": float(p)}
    (OUT / "gap_lens_vs_kaggle.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
