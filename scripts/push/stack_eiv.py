"""Errors-in-variables (EIV) corrected level-2 stacker (obstacle O6 in docs/plan_beyond_u1.md).

st7's combiner c_lr (StandardScaler + L2 logistic regression, C = 1, on member logits) is fitted on
OOF logits that each come from ONE fold model, but is applied to Kaggle test logits averaged over the
5 fold models (less model noise). Logistic weights fitted on noisy inputs are attenuated, most for
the noisiest members. Regression calibration (Rosner, Willett & Spiegelman 1989): if the fitting
inputs have covariance Sigma_Z and model-noise covariance Sigma, the weights for inputs whose noise
is r * Sigma are

    beta_r = (Sigma_Z - (1 - r) Sigma)^-1  Sigma_Z  beta_fit,

with the intercept re-centred so the score at the input mean is unchanged (AUROC does not depend on
the intercept).

1. Proxy test on OOF (pre-registered in docs/plan_beyond_u1.md): the four 3-seed members use seed 42
   alone as the fitting inputs, the 3-seed means as the application inputs (r = 1/3; Sigma from the
   per-row spread of the three seed logits, label-free, fitting rows only). Cross-fitted over the 5
   outer folds: uncorrected vs EIV weights, both fitted on single-seed inputs and scored on 3-seed
   inputs; the weights fitted directly on 3-seed inputs (= st7 c_lr) are the ceiling.
2. Test-time variant (descriptive Kaggle entry): st7 members and inputs; Sigma = covariance of the
   fold-model deviations from the 5-fold mean on the Kaggle test rows (label-free), r = 1/5.
   Its cross-fitted OOF AUROC (EIV weights applied to single-model OOF inputs) is reported as the
   model's OOF number; st7 stays the deployable final model.
Writes results/push/stack/<name>/{summary.json, submission_<name>.csv}.

Usage: python -m scripts.push.stack_eiv --name eiv1 --tags <st7 run tags> --nn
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


def fit_raw(Z, y):
    """c_lr fit -> (beta_raw, alpha_raw) in raw logit space."""
    sc = StandardScaler().fit(Z)
    lr = LogisticRegression(C=sm.C_FIXED, max_iter=2000).fit(sc.transform(Z), y)
    b = lr.coef_.ravel() / sc.scale_
    return b, float(lr.intercept_[0] - np.sum(b * sc.mean_))


def eiv_beta(Sz, S, beta, r):
    """Regression-calibration weights for inputs with noise r * S (fitting inputs: cov Sz, noise S)."""
    A = Sz - (1.0 - r) * S
    ev = np.linalg.eigvalsh((A + A.T) / 2)
    if ev.min() <= 1e-9 * np.trace(Sz):
        raise ValueError(f"Sigma_Z - (1-r) Sigma not positive definite (min eigenvalue {ev.min():.3g})")
    return np.linalg.solve(A, Sz @ beta), float(ev.min())


def noise_cov(units):
    """units: array [K, n, J] of K replicate logits per row -> per-replicate noise covariance (J x J)."""
    K, n, _ = units.shape
    D = units - units.mean(axis=0, keepdims=True)
    return np.einsum("kni,knj->ij", D, D) / ((K - 1) * n)


def score(Z, b, a0):
    return Z @ b + a0


def recentre(a0, b, b_new, mu):
    return a0 + float(mu @ b) - float(mu @ b_new)


def _seed_units(tag, meta, ridx):
    """Per-seed OOF logits [S, n_rows] of a run member on the stacked rows, seeds sorted."""
    d = PUSH / "runs" / tag
    y = np.asarray(meta["y"])
    seeds = sorted({int(p.name.split("_seed")[1].split("_")[0]) for p in d.glob("fold1_seed*_valid.npy")})
    out = np.full((len(seeds), len(y)), np.nan)
    for k in range(1, 6):
        va = np.asarray(meta["folds"][k - 1]["valid"])
        for i, s in enumerate(seeds):
            out[i, va] = np.load(d / f"fold{k}_seed{s}_valid.npy")
    return seeds, sm.logit(np.clip(out[:, ridx], 1e-7, 1 - 1e-7))


def _dl(y, a, b):
    return sm._dl(y, a, b)


def main(a):
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y_all = np.asarray(meta["y"], dtype=int)
    test_ids = np.asarray(meta["test_ids"])
    a.seeds, a.nn_dir, a.nn_col = None, str(PUSH / "nn"), "nn_logit"
    members, common, notes = sm.build_members(a, meta)
    assert common == [1, 2, 3, 4, 5], notes
    names = list(members)
    fold_all = np.zeros(len(y_all), int)
    for k in range(1, 6):
        fold_all[np.asarray(meta["folds"][k - 1]["valid"])] = k
    rows = np.ones(len(y_all), bool)
    for m in members.values():
        rows &= m["mask"]
    ridx = np.flatnonzero(rows)
    y, fold = y_all[ridx], fold_all[ridx]
    Z = np.column_stack([members[n]["oof"][ridx] for n in names])  # st7 inputs (seed means)
    from scripts.push.probe_residual import tl2_mask
    tl = tl2_mask(np.asarray(meta["train_ids"]), test_ids)[ridx]
    J = len(names)
    res = {"name": a.name, "members": names, "n_rows": int(len(y)), "notes": notes,
           "method": "regression calibration beta_r = (Sigma_Z - (1-r) Sigma)^-1 Sigma_Z beta_fit"}

    # ---- 1. proxy test: single-seed fitting inputs -> 3-seed application inputs (r = 1/3)
    multi = [j for j, n in enumerate(names) if members[n]["kind"] == "run"
             and len(next(iter(members[n]["folds"].values()))) > 1]
    Z1 = Z.copy()
    seed_units = {}
    for j in multi:
        seeds, U = _seed_units(names[j], meta, ridx)
        assert 42 in seeds, (names[j], seeds)
        Z1[:, j] = U[seeds.index(42)]
        seed_units[j] = U
    S_count = {len(seed_units[j]) for j in multi}
    assert len(S_count) == 1, S_count
    nS = S_count.pop()
    s_naive, s_eiv, s_ceil, s_naive_single, s_eiv_single = (np.zeros(len(y)) for _ in range(5))
    proxy_folds = {}
    for k in range(1, 6):
        h = fold == k
        b, a0 = fit_raw(Z1[~h], y[~h])
        Sz = np.cov(Z1[~h], rowvar=False)
        S = np.zeros((J, J))
        U = np.stack([seed_units[j][:, ~h] for j in multi], axis=-1)  # [S, n, |multi|]
        S[np.ix_(multi, multi)] = noise_cov(U)
        be, ev = eiv_beta(Sz, S, b, 1.0 / nS)
        a_e = recentre(a0, b, be, Z1[~h].mean(axis=0))
        s_naive[h], s_eiv[h] = score(Z[h], b, a0), score(Z[h], be, a_e)
        s_naive_single[h], s_eiv_single[h] = score(Z1[h], b, a0), score(Z1[h], be, a_e)
        bc, ac = fit_raw(Z[~h], y[~h])
        s_ceil[h] = score(Z[h], bc, ac)
        proxy_folds[k] = {"beta_fit": dict(zip(names, b.tolist())), "beta_eiv": dict(zip(names, be.tolist())),
                          "beta_ceiling": dict(zip(names, bc.tolist())), "min_eig": ev,
                          "seed_noise_sd": {names[j]: float(np.sqrt(S[j, j])) for j in multi}}
    res["proxy"] = {
        "multi_seed_members": [names[j] for j in multi], "n_seeds": nS, "r": 1.0 / nS,
        "auroc": {"naive_on_bag": sm.auc(y, s_naive), "eiv_on_bag": sm.auc(y, s_eiv),
                  "ceiling_fit_on_bag": sm.auc(y, s_ceil), "naive_on_single": sm.auc(y, s_naive_single),
                  "eiv_on_single": sm.auc(y, s_eiv_single)},
        "eiv_vs_naive_pooled": _dl(y, s_eiv, s_naive), "eiv_vs_naive_tl2": _dl(y[tl], s_eiv[tl], s_naive[tl]),
        "ceiling_vs_naive_pooled": _dl(y, s_ceil, s_naive), "eiv_vs_ceiling_pooled": _dl(y, s_eiv, s_ceil),
        "sanity_eiv_vs_naive_on_single_inputs": _dl(y, s_eiv_single, s_naive_single),
        "folds": proxy_folds}
    r = res["proxy"]["eiv_vs_naive_pooled"]
    res["proxy"]["validated"] = bool(r["delta"] > 0 and r["p"] < 0.05)
    print(f"proxy: naive {res['proxy']['auroc']['naive_on_bag']:.5f}  eiv {res['proxy']['auroc']['eiv_on_bag']:.5f}"
          f"  ceiling {res['proxy']['auroc']['ceiling_fit_on_bag']:.5f};  eiv - naive {r['delta']:+.5f} "
          f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] p={r['p']:.3g}  -> validated={res['proxy']['validated']}",
          flush=True)

    # ---- 2. test-time variant: fold-model noise from the Kaggle test rows, r = 1/5
    units, Zt = [], []
    for n in names:
        m = members[n]
        per_fold = []
        for k in range(1, 6):
            t = np.asarray(m["tests"][k], dtype=float)  # [seeds, n_te]
            per_fold.append(sm.logit(np.clip(t.mean(axis=0), 1e-7, 1 - 1e-7)) if m["kind"] == "run"
                            else t.mean(axis=0))
        units.append(np.stack(per_fold))
        v = np.mean([t for k in range(1, 6) for t in m["tests"][k]], axis=0)
        Zt.append(sm.logit(v) if m["kind"] == "run" else v)  # exactly stack_multi's test inputs
    units = np.stack(units, axis=-1)  # [5, n_te, J]
    Zt = np.column_stack(Zt)
    Sf = noise_cov(units)
    res["fold_noise_sd_test"] = dict(zip(names, np.sqrt(np.diag(Sf)).tolist()))
    res["oof_input_sd"] = dict(zip(names, Z.std(axis=0).tolist()))
    # cross-fitted OOF of the exact submitted rule (EIV weights on single-model OOF inputs)
    s_oof_eiv, s_oof_c = np.zeros(len(y)), np.zeros(len(y))
    for k in range(1, 6):
        h = fold == k
        b, a0 = fit_raw(Z[~h], y[~h])
        be, _ = eiv_beta(np.cov(Z[~h], rowvar=False), Sf, b, 0.2)
        s_oof_eiv[h] = score(Z[h], be, recentre(a0, b, be, Z[~h].mean(axis=0)))
        s_oof_c[h] = score(Z[h], b, a0)
    b, a0 = fit_raw(Z, y)
    be, ev = eiv_beta(np.cov(Z, rowvar=False), Sf, b, 0.2)
    ae = recentre(a0, b, be, Z.mean(axis=0))
    res["test_time"] = {"r": 0.2, "min_eig": ev, "beta_c_lr": dict(zip(names, b.tolist())),
                        "beta_eiv": dict(zip(names, be.tolist())),
                        "oof_auroc_eiv_weights_on_oof_inputs": sm.auc(y, s_oof_eiv),
                        "oof_auroc_c_lr": sm.auc(y, s_oof_c),
                        "oof_eiv_vs_c_lr": _dl(y, s_oof_eiv, s_oof_c),
                        "tl2_eiv_vs_c_lr": _dl(y[tl], s_oof_eiv[tl], s_oof_c[tl])}
    p_te = 1.0 / (1.0 + np.exp(-score(Zt, be, ae)))
    p_c = 1.0 / (1.0 + np.exp(-score(Zt, b, a0)))
    res["test_time"]["test_spearman_eiv_vs_c_lr"] = float(pd.Series(p_te).corr(pd.Series(p_c), method="spearman"))
    out = PUSH / "stack" / a.name
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"submission_{a.name}.csv"
    pd.DataFrame({"SK_ID_CURR": test_ids, "TARGET": p_te}).to_csv(f, index=False)
    res["chosen"] = "eiv_c_lr r=1/5 (test-time noise-matched; descriptive, st7 stays final)"
    res["chosen_auroc"] = res["test_time"]["oof_auroc_eiv_weights_on_oof_inputs"]
    res["submission"] = str(f)
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("test-time weights (c_lr -> eiv):", {n: f"{b[j]:+.3f}->{be[j]:+.3f}" for j, n in enumerate(names)})
    print("fold-model noise SD on test:", {n: round(v, 3) for n, v in res["fold_noise_sd_test"].items()})
    print(f"OOF of submitted rule {res['chosen_auroc']:.5f} vs c_lr {res['test_time']['oof_auroc_c_lr']:.5f}; "
          f"test Spearman {res['test_time']['test_spearman_eiv_vs_c_lr']:.4f}; wrote {out}")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="eiv1")
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--nn", action="store_true")
    main(p.parse_args())
