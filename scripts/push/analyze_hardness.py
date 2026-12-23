"""Where are the remaining errors, and can a confidence router or a richer combiner reach them?
(analysis only; reproduces the 2026-12-23 checks behind the obstacle map in docs/plan_beyond_u1.md)

1. direct-link label signal by time gap (results/push/link/direct_pairs.parquet): share of train /
   test applicants whose earlier Home Credit application is a labelled train row, and the default
   rate given the earlier label;
2. single-feature AUROC on test-like-2 rows (cash loans with bureau_balance) vs the rest;
3. st7 OOF error anatomy: defaulters / non-defaulters per score decile, within-decile AUROC, share
   of discordant pair mass within vs between deciles; member disagreement quintiles;
4. level-2 routing (cross-fitted over the 5 outer folds, st7 members): LR gated by st7 score band
   (5), LR gated by within-band disagreement (3), LightGBM meta-learner on member logits (+ meta
   features bb, cash, term, EXT_SOURCE_1 missing, pensioner); paired DeLong vs st7 pooled / TL2;
5. profile of hidden defaulters (y = 1 in the safer half of st7 scores).
Writes results/push/analysis/hardness.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push import stack_multi as sm  # noqa: E402
from scripts.push.analyze_gap import covariates  # noqa: E402

PUSH, RAW = ROOT / "results" / "push", ROOT / "data" / "raw"
TAGS = "f5_v3 f5_v2lllpd_lr02 f5m_xgb f5m_cat f5m_lin f5v_hist f5v_noext f5m_dae f5m_tabm f5m_mlp".split()


def auc1(y, s, m):
    s = np.asarray(s, float)
    ok = m & np.isfinite(s)
    v = roc_auc_score(y[ok], s[ok])
    return max(v, 1 - v)


def main():
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y, ids = np.asarray(meta["y"]), np.asarray(meta["train_ids"])
    cov, _, _ = covariates(ids, np.asarray(meta["test_ids"]))
    tl = cov.cash.to_numpy() & cov.bb.to_numpy()
    out = {}
    # 1. direct links by lag
    d = pd.read_parquet(PUSH / "link" / "direct_pairs.parquet")
    d = d[d.TARGET_j.notna()]
    ytr, te = pd.Series(y, index=ids), set(meta["test_ids"])
    out["direct_links"] = []
    for lo, hi in ((0, 180), (180, 365), (365, 730), (730, 10 ** 5)):
        gi = d[(d.lag >= lo) & (d.lag < hi)].groupby("SK_ID_CURR").TARGET_j.max()
        intr = gi[gi.index.isin(ytr.index)]
        yi = ytr.reindex(intr.index)
        out["direct_links"].append({"lag_days": [lo, hi], "train_share": float(len(intr) / len(ytr)),
                                    "test_share": float(gi.index.isin(list(te)).sum() / len(te)),
                                    "p_default_if_earlier_default": float(yi[intr == 1].mean()),
                                    "n_earlier_default": int((intr == 1).sum()),
                                    "p_default_if_earlier_ok": float(yi[intr == 0].mean())})
    # 2. single-feature AUROC by population
    app = pd.read_csv(RAW / "application_train.csv").set_index("SK_ID_CURR").loc[ids]
    app["term"] = app.AMT_CREDIT / app.AMT_ANNUITY
    out["feature_auroc"] = {c: {"tl2": auc1(y, app[c], tl), "rest": auc1(y, app[c], ~tl)}
                            for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "term", "AMT_GOODS_PRICE",
                                      "DAYS_EMPLOYED", "DAYS_BIRTH", "DAYS_ID_PUBLISH"]}
    out["default_rate"] = {"tl2": float(y[tl].mean()), "rest": float(y[~tl].mean())}
    # 3. error anatomy
    p7 = np.load(PUSH / "stack" / "st7" / "oof.npy")
    s = np.log(p7 / (1 - p7))
    dec = pd.qcut(s, 10, labels=False)
    P, N = np.bincount(dec[y == 1], minlength=10), np.bincount(dec[y == 0], minlength=10)
    within, dw = [], 0.0
    for i in range(10):
        m = dec == i
        a = roc_auc_score(y[m], s[m])
        within.append(float(a))
        dw += (1 - a) * P[i] * N[i]
    tot, err = P.sum() * N.sum(), 1 - roc_auc_score(y, s)
    out["error_anatomy"] = {"pos_per_decile": P.tolist(), "neg_per_decile": N.tolist(), "within_decile_auroc": within,
                            "discordant_share_within_deciles": float(dw / tot / err),
                            "discordant_share_between_deciles": float(1 - dw / tot / err)}
    a = argparse.Namespace(tags=TAGS, nn=True, seeds=None, nn_dir=str(PUSH / "nn"), nn_col="nn_logit",
                           allow_partial=False)
    members, _, _ = sm.build_members(a, meta)
    names = list(members)
    Z = np.column_stack([members[n]["oof"] for n in names])
    Zs = (Z - Z.mean(0)) / Z.std(0)
    core = [names.index(n) for n in ["f5_v3", "f5m_xgb", "f5m_cat", "f5m_tabm", "f5m_mlp", "f5m_dae", "f5m_lin"]]
    dis = Zs[:, core].std(1)
    dq = pd.qcut(dis, 5, labels=False)
    out["disagreement_quintiles"] = [{"q": q, "default_rate": float(y[dq == q].mean()),
                                      "st7_auroc": float(roc_auc_score(y[dq == q], s[dq == q])),
                                      "mean_score_decile": float(dec[dq == q].mean())} for q in range(5)]
    # 4. routing / meta-learners
    fold = np.zeros(len(y), int)
    for k in range(1, 6):
        fold[np.asarray(meta["folds"][k - 1]["valid"])] = k
    dr = pd.Series(dis).groupby(dec).rank(pct=True).to_numpy()
    appm = app.loc[:, ["EXT_SOURCE_1", "NAME_INCOME_TYPE"]]
    Mf = np.column_stack([cov.bb, cov.cash, cov.term, appm.EXT_SOURCE_1.isna(),
                          appm.NAME_INCOME_TYPE.eq("Pensioner")]).astype(float)
    P_l = dict(objective="binary", learning_rate=0.03, num_leaves=8, min_child_samples=500, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=4, seed=7)

    def gated(g):
        G = int(g.max()) + 1
        return np.hstack([Z] + [(g == b)[:, None] * Z for b in range(G)] + [np.eye(G)[g]])

    out["routing"] = {}
    for nm, X, kind in (("lr_score_band5", gated(pd.qcut(s, 5, labels=False)), "lr"),
                        ("lr_disagreement_within_band3", gated(np.digitize(dr, [1 / 3, 2 / 3])), "lr"),
                        ("gbdt_meta_Z", Z, "gbdt"), ("gbdt_meta_Z_plus_meta", np.hstack([Z, Mf]), "gbdt")):
        o = np.zeros(len(y))
        for k in range(1, 6):
            tr, tt = fold != k, fold == k
            if kind == "lr":
                sc = StandardScaler().fit(X[tr])
                o[tt] = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr]), y[tr]).decision_function(
                    sc.transform(X[tt]))
            else:
                o[tt] = lgb.train(P_l, lgb.Dataset(X[tr], y[tr]), num_boost_round=400).predict(X[tt], raw_score=True)
        out["routing"][nm] = {"pooled_vs_st7": sm._dl(y, o, s), "tl2_vs_st7": sm._dl(y[tl], o[tl], s[tl])}
        print(nm, {k: round(v["delta"], 5) for k, v in out["routing"][nm].items()}, flush=True)
    # 5. hidden defaulters
    med = np.median(s)

    def prof(m):
        return {"n": int(m.sum()), "ext2": float(app.EXT_SOURCE_2[m].mean()), "ext3": float(app.EXT_SOURCE_3[m].mean()),
                "pensioner": float((app.NAME_INCOME_TYPE == "Pensioner")[m].mean()), "bb": float(cov.bb.to_numpy()[m].mean())}
    out["hidden_defaulters"] = {"hidden": prof((y == 1) & (s < med)), "visible": prof((y == 1) & (s >= med)),
                                "safe_nondefaulters": prof((y == 0) & (s < med))}
    (PUSH / "analysis").mkdir(parents=True, exist_ok=True)
    (PUSH / "analysis" / "hardness.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written results/push/analysis/hardness.json")


if __name__ == "__main__":
    main()
