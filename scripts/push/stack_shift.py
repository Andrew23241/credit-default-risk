"""Shift-aware level-2 stacking (importance weighting for covariate shift).

Motivation: the stacked OOF AUROC keeps rising (st4 0.80411 -> st5v3 0.80468) while the Kaggle
private score stays at 0.8023, and the train-vs-test adversarial AUROC is 0.876, so the remaining
gap looks like covariate shift. Classic remedy: weight training rows by the density ratio
w(x) = p(test | x) / p(train | x) (times a constant), estimated by the label-free adversarial
classifier already cached by stack_multi (cross-fitted OOF p_test for every train row).

Members and combiner as in stack_multi (c_lr: StandardScaler + L2 LogisticRegression C = 1.0 on
member logits), fitted (a) unweighted and (b) with sample_weight = clipped density ratio
(p / (1 - p), clipped to the [1st, 99th] percentile, normalised to mean 1). Both are evaluated with
the same honest outer cross-fit over the 5 folds.

Pre-registered decision (fixed before looking at Kaggle): the weighted stacker is preferred only if
its importance-weighted AUROC (roc_auc_score with sample_weight = w, an estimate of the AUROC on the
test distribution) beats the unweighted stacker's in >= 95 % of 500 paired bootstrap resamples.
Reported also: plain pooled AUROC and the top test-like quintile AUROC.
Outputs results/push/stack/<name>/ (summary.json, submission_<name>.csv for the weighted
stacker; the unweighted one equals stack_multi's c_lr).

Usage: python -m scripts.push.stack_shift --name sh1 --tags <run tags...> --nn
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

PUSH = ROOT / "results" / "push"


def fit_lr(Z, y, w=None):
    sc = StandardScaler().fit(Z)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Z), y, sample_weight=w)
    return sc, m


def score(sc, m, Z):
    return m.decision_function(sc.transform(Z))


def main(a):
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(meta["y"])
    tid = np.asarray(meta["train_ids"])
    a.seeds, a.nn_dir, a.nn_col = None, str(PUSH / "nn"), "nn_logit"
    members, common, notes = sm.build_members(a, meta)
    assert common == [1, 2, 3, 4, 5], notes
    names = list(members)
    Z = np.column_stack([members[n]["oof"] for n in names])
    fold = np.zeros(len(y), int)
    for k in range(1, 6):
        fold[np.asarray(meta["folds"][k - 1]["valid"])] = k
    p = pd.read_parquet(PUSH / "stack" / "_cache" / "test_like_frac1.parquet")["p_test"].reindex(tid).to_numpy()
    r = p / (1 - p)
    lo, hi = np.quantile(r, [0.01, 0.99])
    w = np.clip(r, lo, hi)
    w = w / w.mean()
    s_u, s_w = np.zeros(len(y)), np.zeros(len(y))
    for k in range(1, 6):
        tr, te = fold != k, fold == k
        sc, m = fit_lr(Z[tr], y[tr]); s_u[te] = score(sc, m, Z[te])
        sc, m = fit_lr(Z[tr], y[tr], w[tr]); s_w[te] = score(sc, m, Z[te])
    top = p >= np.quantile(p, 0.8)
    res = {"members": names, "weights_info": {"clip": [float(lo), float(hi)],
                                                "ess_share": float(w.sum() ** 2 / (w ** 2).sum() / len(w))}}
    for nm, s in (("unweighted", s_u), ("weighted", s_w)):
        res[nm] = {"auroc": float(roc_auc_score(y, s)),
                   "iw_auroc": float(roc_auc_score(y, s, sample_weight=w)),
                   "top_quintile_auroc": float(roc_auc_score(y[top], s[top]))}
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(500):
        i = rng.integers(0, len(y), len(y))
        diffs.append(roc_auc_score(y[i], s_w[i], sample_weight=w[i]) - roc_auc_score(y[i], s_u[i], sample_weight=w[i]))
    diffs = np.asarray(diffs)
    res["iw_delta"] = {"mean": float(diffs.mean()), "ci": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
                       "share_positive": float((diffs > 0).mean())}
    res["dl_plain"] = sm._dl(y, s_w, s_u)
    res["rule_choice"] = "weighted" if res["iw_delta"]["share_positive"] >= 0.95 else "unweighted"
    # the submission file always holds the weighted variant (the unweighted one is stack_multi's c_lr);
    # "chosen" / "chosen_auroc" describe that file for scripts/push/kaggle_watch.py
    res["chosen"] = f"weighted_c_lr (submitted variant; pre-registered rule picks {res['rule_choice']})"
    res["chosen_auroc"] = res["weighted"]["auroc"]
    # test predictions (same member test rule as stack_multi: mean prob over fold x seed, then logit; nn: mean logit)
    Zt = []
    for n in names:
        mem = members[n]
        arrs = [t for k in common for t in mem["tests"][k]]
        if mem["kind"] == "nn":
            Zt.append(np.mean(arrs, axis=0))
        else:
            Zt.append(sm.logit(np.mean(arrs, axis=0)))
    Zt = np.column_stack(Zt)
    sc, m = fit_lr(Z, y, w)
    pt = 1 / (1 + np.exp(-score(sc, m, Zt)))
    res["coef_weighted"] = dict(zip(names, map(float, m.coef_[0] / sc.scale_)))
    sc0, m0 = fit_lr(Z, y)
    res["coef_unweighted"] = dict(zip(names, map(float, m0.coef_[0] / sc0.scale_)))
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
