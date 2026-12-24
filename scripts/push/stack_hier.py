"""PILOT: hierarchical correlation clustering at the stack level (st7 members), vs st7's c_lr.

Question: does grouping st7's 11 members by the correlation dendrogram, instead of one flat
logistic regression over all 11 logits, rank better? Everything below is cross-fitted over the
fixed outer folds (each fold scored by a combiner fitted on the other four folds' OOF rows), the
same protocol as scripts/push/stack_multi.crossfit, so the arms are directly comparable.

Arms
  c_lr          st7's combiner (StandardScaler + LogisticRegression C=1 on member logits).
  hc_lr_t{t}    average-linkage dendrogram on d = 1 - Spearman(member logits, train rows), cut at
                distance t; each cluster -> mean of its members' standardised logits; c_lr on the
                cluster means (fewer, less collinear inputs).
  hrp           Hierarchical Risk Parity (Lopez de Prado 2016) on member ERRORS: each member is
                Platt-calibrated on the train rows (1-D logistic on its logit), e_j = y - p_j;
                single-linkage dendrogram on d = sqrt((1 - corr(e)) / 2), quasi-diagonal order,
                recursive bisection with inverse-variance allocation; score = sum_j w_j * Platt
                logit_j. Weights use no ranking objective, only error (co)variances.
  minvar        unconstrained minimum-variance weights Sigma_e^-1 1 / (1' Sigma_e^-1 1) on the same
                errors (Bates-Granger optimal linear combination; the non-hierarchical comparator).
  eq            equal-weight mean of the Platt logits.

Rule (stated before the run, pilot only): an arm would replace c_lr only if TL2 delta > 0 with
paired DeLong p < 0.05 AND pooled delta >= 0; otherwise st7 stays. The Kaggle leaderboard is not
used. Output: results/push/analysis/stack_hier.json.
Usage: python -m scripts.push.stack_hier [--base st7]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.push.analyze_gap import covariates  # noqa: E402
from scripts.push.stack_multi import PUSH, LogitLR, _dl, auc, build_members, crossfit  # noqa: E402

CUTS = (0.02, 0.05, 0.10, 0.20)


def _corr_dist(Z):
    rho = spearmanr(Z).correlation
    rho = np.atleast_2d(rho)
    d = np.clip(1.0 - rho, 0.0, None)
    np.fill_diagonal(d, 0.0)
    return d, rho


class HCLR:
    """Cluster members on the train rows, average standardised logits per cluster, then c_lr."""

    def __init__(self, cut):
        self.cut = cut

    def fit(self, Z, y, cell=None):
        self.mu_, self.sd_ = Z.mean(0), Z.std(0) + 1e-12
        d, _ = _corr_dist(Z)
        L = linkage(squareform(d, checks=False), "average")
        self.lab_ = fcluster(L, t=self.cut, criterion="distance")
        self.lr_ = LogitLR().fit(self._design(Z), y)
        return self

    def _design(self, Z):
        X = (Z - self.mu_) / self.sd_
        return np.column_stack([X[:, self.lab_ == c].mean(1) for c in np.unique(self.lab_)])

    def score(self, Z, cell=None):
        return self.lr_.score(self._design(Z))

    def info(self):
        return {"labels": self.lab_.tolist(), "n_clusters": int(len(np.unique(self.lab_)))}


def _platt(Z, y):
    ab = []
    for j in range(Z.shape[1]):
        m = LogisticRegression(C=1e6, max_iter=1000).fit(Z[:, [j]], y)
        ab.append((float(m.coef_[0, 0]), float(m.intercept_[0])))
    return np.array(ab)


def _cluster_var(cov, idx):
    c = cov[np.ix_(idx, idx)]
    ivp = 1.0 / np.diag(c)
    ivp /= ivp.sum()
    return float(ivp @ c @ ivp)


def hrp_weights(cov):
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    np.fill_diagonal(dist, 0.0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), "single")))
    w = np.ones(len(cov))
    stack = [order]
    while stack:
        nxt = []
        for c in stack:
            if len(c) < 2:
                continue
            h = len(c) // 2
            c1, c2 = c[:h], c[h:]
            v1, v2 = _cluster_var(cov, c1), _cluster_var(cov, c2)
            a = 1.0 - v1 / (v1 + v2)
            w[c1] *= a
            w[c2] *= 1.0 - a
            nxt += [c1, c2]
        stack = nxt
    return w, order


class Weighted:
    """Weighted sum of Platt-calibrated member logits; weights from the train-row error covariance."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, Z, y, cell=None):
        self.ab_ = _platt(Z, y)
        L = Z * self.ab_[:, 0] + self.ab_[:, 1]
        E = y[:, None] - 1.0 / (1.0 + np.exp(-L))
        cov = np.cov(E, rowvar=False)
        self.order_ = None
        if self.kind == "hrp":
            self.w_, self.order_ = hrp_weights(cov)
        elif self.kind == "minvar":
            inv = np.linalg.pinv(cov)
            self.w_ = inv @ np.ones(len(cov)) / (np.ones(len(cov)) @ inv @ np.ones(len(cov)))
        else:
            self.w_ = np.full(Z.shape[1], 1.0 / Z.shape[1])
        return self

    def score(self, Z, cell=None):
        return (Z * self.ab_[:, 0] + self.ab_[:, 1]) @ self.w_

    def info(self):
        return {"w": self.w_.tolist(), "order": None if self.order_ is None else [int(i) for i in self.order_]}


def main(a):
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    base = json.loads((PUSH / "stack" / a.base / "summary.json").read_text(encoding="utf-8"))
    ns = SimpleNamespace(tags=base["tags"], seeds=base.get("seeds_filter"), nn=base["nn"],
                         nn_dir=str(PUSH / "nn"), nn_col="nn_logit")
    members, common, notes = build_members(ns, meta)
    assert common == [1, 2, 3, 4, 5], common
    names = list(members)
    y_all = np.asarray(meta["y"], dtype=int)
    fold_all = np.zeros(len(y_all), int)
    for k in range(1, 6):
        fold_all[np.asarray(meta["folds"][k - 1]["valid"])] = k
    rows = np.ones(len(y_all), bool)
    for m in members.values():
        rows &= m["mask"]
    ridx = np.flatnonzero(rows)
    y, fold = y_all[ridx], fold_all[ridx]
    Z = np.column_stack([members[n]["oof"][ridx] for n in names])
    cell = np.zeros(len(y), int)
    cov, _, _ = covariates(np.asarray(meta["train_ids"]), np.asarray(meta["test_ids"]))
    tl = (cov["cash"].to_numpy() & cov["bb"].to_numpy())[ridx]

    arms = {"c_lr": LogitLR}
    for t in CUTS:
        arms[f"hc_lr_t{t:.2f}"] = (lambda t=t: HCLR(t))
    for kind in ("hrp", "minvar", "eq"):
        arms[kind] = (lambda kind=kind: Weighted(kind))

    scores, infos = {}, {}
    for name, cls in arms.items():
        scores[name], infos[name] = crossfit(cls, Z, y, cell, fold)
    ref = scores["c_lr"]
    d_full, rho_full = _corr_dist(Z)
    L_full = linkage(squareform(d_full, checks=False), "average")
    res = {"pilot": True, "base": a.base, "members": names, "n_rows": int(len(y)), "n_tl2": int(tl.sum()),
           "rule": "replace c_lr only if TL2 delta > 0, p < 0.05 and pooled delta >= 0",
           "spearman_full_oof": {r: {c: float(rho_full[i, j]) for j, c in enumerate(names)}
                                 for i, r in enumerate(names)},
           "dendrogram_full_oof_average": {"order": [names[i] for i in leaves_list(L_full)],
                                           "linkage": L_full.tolist()},
           "clusters_at_cut_full_oof": {f"{t:.2f}": dict(zip(names, fcluster(L_full, t, "distance").tolist()))
                                        for t in CUTS},
           "arms": {}}
    for name, s in scores.items():
        r = {"pooled_auroc": auc(y, s), "tl2_auroc": auc(y[tl], s[tl]), "fold_info": infos[name]}
        if name != "c_lr":
            r["vs_c_lr_pooled"] = _dl(y, s, ref)
            r["vs_c_lr_tl2"] = _dl(y[tl], s[tl], ref[tl])
            r["passes_rule"] = bool(r["vs_c_lr_tl2"]["delta"] > 0 and r["vs_c_lr_tl2"]["p"] < 0.05
                                    and r["vs_c_lr_pooled"]["delta"] >= 0)
        res["arms"][name] = r
        line = f"{name:14s} pooled {r['pooled_auroc']:.5f}  tl2 {r['tl2_auroc']:.5f}"
        if name != "c_lr":
            dp, dt = r["vs_c_lr_pooled"], r["vs_c_lr_tl2"]
            line += (f" | vs c_lr pooled {dp['delta']:+.5f} p={dp['p']:.3g}  tl2 {dt['delta']:+.5f} "
                     f"[{dt['ci_low']:+.5f}, {dt['ci_high']:+.5f}] p={dt['p']:.3g}")
        print(line, flush=True)
    res["c_lr_matches_base_summary"] = {"base_chosen_auroc": base.get("chosen_auroc"),
                                        "this_c_lr": res["arms"]["c_lr"]["pooled_auroc"]}
    out = PUSH / "analysis" / "stack_hier.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("dendrogram order:", res["dendrogram_full_oof_average"]["order"])
    for t, lab in res["clusters_at_cut_full_oof"].items():
        groups = {}
        for n, c in lab.items():
            groups.setdefault(c, []).append(n)
        print(f"cut {t}: {list(groups.values())}")
    print("wrote", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="st7")
    main(p.parse_args())
