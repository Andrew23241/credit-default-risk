"""Level-2 stacking re-targeted to the Kaggle-test population (experiment T1, pre-registered).

The test set is 99 % cash loans and 87 % of its applicants have bureau_balance history, against
90 % / 30 % in train (scripts/push/analyze_gap.py). The st7 combiner is fitted on all OOF rows, so it
mostly reflects applicants without bureau_balance. Combiners (same members, same 5-fold outer
cross-fit as stack_multi):
  c_all   StandardScaler + L2 LogisticRegression(C=1) on member logits Z (= st7 c_lr);
  c_gate  the same on [Z, bb, Z x bb] (bb = applicant has bureau_balance history): one coherent
          model whose member weights may differ between the two populations;
  c_cw    c_all fitted with the 20-cell density-ratio weights of analyze_gap (contract type x bb x
          term quintile; label-free).
Lenses: pooled AUROC, test-like-2 AUROC (cash & bb rows), cell-weighted AUROC.
Rule (docs/plan_beyond_u1.md, fixed before running): a targeted combiner replaces c_all only if its
test-like-2 AUROC beats c_all's with paired DeLong p < 0.05.
Writes results/push/stack/<name>/{summary.json, oof_<combiner>.npy, submission_<name>.csv (the rule's
pick)}; the submission is descriptive on Kaggle.

Usage: python -m scripts.push.stack_target --name tg1 --tags <run tags...> --nn
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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

PUSH = ROOT / "results" / "push"


def design(Z, bb, kind):
    if kind == "c_gate":
        b = bb.astype(np.float64)[:, None]
        return np.hstack([Z, b, Z * b])
    return Z


def fit(X, y, w=None):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X), y, sample_weight=w)
    return sc, m


def main(a):
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(meta["y"])
    a.seeds, a.nn_dir, a.nn_col = None, str(PUSH / "nn"), "nn_logit"
    members, common, notes = sm.build_members(a, meta)
    assert common == [1, 2, 3, 4, 5], notes
    names = list(members)
    Z = np.column_stack([members[n]["oof"] for n in names])
    cov, cov_te, pop = covariates(np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"]))
    bb, cash, w = cov["bb"].to_numpy(), cov["cash"].to_numpy(), cov["w"].to_numpy()
    tl = bb & cash
    fold = np.zeros(len(y), int)
    for k in range(1, 6):
        fold[np.asarray(meta["folds"][k - 1]["valid"])] = k
    oof = {c: np.zeros(len(y)) for c in ("c_all", "c_gate", "c_cw")}
    for k in range(1, 6):
        tr, te = fold != k, fold == k
        for c in oof:
            X = design(Z, bb, c)
            sc, m = fit(X[tr], y[tr], w[tr] if c == "c_cw" else None)
            oof[c][te] = m.decision_function(sc.transform(X[te]))
    res = {"members": names, "n_test_like_2": int(tl.sum()), "pos_test_like_2": int(y[tl].sum()),
           "combiners": {}}
    for c, s in oof.items():
        r = {"auroc": float(roc_auc_score(y, s)), "test_like_2": float(roc_auc_score(y[tl], s[tl])),
             "bb": float(roc_auc_score(y[bb], s[bb])), "nobb": float(roc_auc_score(y[~bb], s[~bb])),
             "cell_weighted": float(roc_auc_score(y, s, sample_weight=w))}
        if c != "c_all":
            r["vs_c_all_test_like_2"] = sm._dl(y[tl], s[tl], oof["c_all"][tl])
            r["vs_c_all_pooled"] = sm._dl(y, s, oof["c_all"])
        res["combiners"][c] = r
        np.save(PUSH / "stack" / "_cache" / f"{a.name}_oof_{c}.npy", s)
    passing = [c for c in ("c_gate", "c_cw")
               if res["combiners"][c]["vs_c_all_test_like_2"]["delta"] > 0
               and res["combiners"][c]["vs_c_all_test_like_2"]["p"] < 0.05]
    pick = max(passing, key=lambda c: res["combiners"][c]["test_like_2"]) if passing else "c_all"
    res["rule_choice"] = pick
    # test predictions: member test logits as in stack_multi (mean prob over fold x seed, then logit)
    Zt = []
    for n in names:
        mem = members[n]
        arrs = [t for k in common for t in mem["tests"][k]]
        Zt.append(np.mean(arrs, axis=0) if mem["kind"] == "nn" else sm.logit(np.mean(arrs, axis=0)))
    Zt = np.column_stack(Zt)
    bb_te = cov_te["bb"].to_numpy()
    sub = pick if pick != "c_all" else "c_gate"  # c_all's test file = st7; upload the gated variant
    X, Xt = design(Z, bb, sub), design(Zt, bb_te, sub)
    sc, m = fit(X, y, w if sub == "c_cw" else None)
    pt = 1 / (1 + np.exp(-m.decision_function(sc.transform(Xt))))
    coef = m.coef_[0] / sc.scale_
    k = len(names)
    res["submitted"] = sub
    res["coef_submitted"] = {"main": dict(zip(names, map(float, coef[:k])))}
    if sub == "c_gate":
        res["coef_submitted"]["bb"] = float(coef[k])
        res["coef_submitted"]["x_bb"] = dict(zip(names, map(float, coef[k + 1:])))
    res["chosen"] = f"{sub} (submitted variant; pre-registered rule picks {pick})"
    res["chosen_auroc"] = res["combiners"][sub]["auroc"]
    out = PUSH / "stack" / a.name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"SK_ID_CURR": meta["test_ids"], "TARGET": pt}).to_csv(out / f"submission_{a.name}.csv", index=False)
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--nn", action="store_true")
    main(p.parse_args())
