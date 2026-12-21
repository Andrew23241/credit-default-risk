"""Level-2 combiner over several finished push runs (+ optional SEQ-MIL member), honest cross-fit.

Members
  run tag  results/push/runs/<tag>/fold{k}_seed{s}_{valid,test}.npy (probabilities).
           OOF  = per fold, mean over the seeds present (restricted to --seeds if given) of the
                  valid probabilities, then logit  -> one vector in meta order.
           test = mean over all fold x seed test probabilities of the folds used, then logit
                  (same "average probabilities, then logit" rule as the OOF vector; this is also
                  exactly what scripts/push/make_submission.py submits for a single run).
  --nn     results/push/nn/fold{k}_{valid,test}.npy column nn_logit (index from
           fold{k}_names.json); already a logit. Valid rows = train_ids[folds[k-1].valid] or the
           ids in fold{k}_valid_ids.npy (smoke blocks); test = mean over folds of nn_logit.
  Only folds complete for EVERY member are used (common folds); rows outside them are dropped and
  the summary says so ("notes").

Combiners (inputs Z = member logits, n x M). All are fitted with FIXED a-priori settings; there
is no tuning and no grid:
  a_best_single  member with the highest AUROC on the fitting rows.
  b_rank_avg     equal-weight mean of per-member empirical CDF positions; the ECDF is that of
                 the fitting rows (so held-out and test rows are mapped on the same scale).
  c_lr           StandardScaler + L2 LogisticRegression(C=1.0, lbfgs, max_iter=2000) on Z.
  d_nonneg       logistic model b + Z w with w >= 0 (unpenalised log-loss, scipy L-BFGS-B with
                 bounds, start w = 1/M on standardised Z); weights reported on the raw logit scale.
  e_seg_lr       StandardScaler + L2 LogisticRegression(C=1.0) on [Z, S, Z x S], S = one-hot of
                 12 label-free segment cells: has bureau record (bureau.csv) x EXT_SOURCE_3
                 missing (application_{train,test}.csv) x number of previous applications
                 (previous_application.csv rows) in {0, 1-3, 4+}. Raw files read with usecols
                 (ids / EXT_SOURCE_3 only); no labels involved.
Evaluation: outer cross-fit over the common outer folds - for fold k the combiner is fitted on the
OOF rows of the other folds and scores fold k; pooled AUROC over all rows. Paired DeLong
(src.metrics.delong_test) of every combiner vs
  * the best single member = member with the highest pooled OOF AUROC on the common rows (this
    is what a_best_single becomes when fitted on all rows, i.e. the alternative submission; it is
    picked in-sample, which makes the comparison conservative for the combiners),
  * the cross-fitted a_best_single scores,
  * U1 (results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv, u1_bag3).
Also: Spearman matrix of member OOF logits, (c) coefficients (all-row fit and per fold), (d)
weights, per-outer-fold AUROC.
Decision rule (fixed in advance): take the combiner with the highest cross-fitted pooled AUROC
only if it beats the best single member with DeLong p < 0.05 (and delta > 0); otherwise the best
single member. Test: the chosen combiner is fitted on ALL common OOF rows and applied to the test
member logits; submission TARGET = its probability (for b_rank_avg a [0,1] rank score, which is
fine for AUROC).

--test-like (evaluation lens only, never used to fit anything): label-free adversarial
LightGBM (is_test vs train) on the numeric columns of application_train/test (SK_ID_CURR and
TARGET dropped), cross-fitted over 5 stratified folds of the train+test pool (seed 0); fixed
params n_estimators 200, learning_rate 0.05, num_leaves 31, min_child_samples 100,
subsample 0.8 (freq 1), colsample_bytree 0.8. OOF p(test) scores train rows; every combiner's
AUROC is reported on the top quintile (>= 80th percentile among the stacked rows) of test-like
train rows. Scores are cached in results/push/stack/_cache/test_like_frac<f>.parquet.

Outputs results/push/stack/<name>/: summary.json, table.md, oof.npy (chosen combiner's
cross-fitted score, meta train order, NaN outside the common rows), oof_combiners.npz,
submission_<name>.csv (SK_ID_CURR, TARGET) when every member has test vectors for all 5 folds
(or with --allow-partial / --smoke).

--smoke: name prefixed smoke_, 3 % random rows of the common OOF rows, first 2000 test rows,
n_jobs <= 2, test-like on a 10 % sample of the pool (unless --test-like-frac is given).

Usage: python -m scripts.push.stack_multi --name <name> --tags tagA tagB ... [--nn]
                                          [--seeds 42 1 2] [--test-like] [--n-jobs 8] [--smoke]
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

from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.metrics import delong_test  # noqa: E402

PUSH = ROOT / "results" / "push"
RAW = ROOT / "data" / "raw"
U1_OOF = ROOT / "results" / "runs" / "20261205T174713Z_predict_kaggle_u1" / "kaggle_oof_predictions.csv"
C_FIXED = 1.0
N_CELLS = 12
PREV_EDGES = (0, 1, 4)  # lower edges: {0, 1-3, 4+}
ADV_PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
COMBINERS = ("a_best_single", "b_rank_avg", "c_lr", "d_nonneg", "e_seg_lr")


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def auc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


# ----------------------------------------------------------------------------- members

def _seeds_in(run_dir, k, kind, seeds=None):
    found = sorted(int(p.stem.split("seed")[1].split("_")[0])
                   for p in Path(run_dir).glob(f"fold{k}_seed*_{kind}.npy"))
    return [s for s in found if seeds is None or s in seeds]


def load_run_member(run_dir, meta, seeds=None):
    """-> (oof_prob[n] NaN outside its folds, {fold: test_prob_mean_over_seeds}, {fold: seeds})."""
    run_dir = Path(run_dir)
    oof = np.full(len(meta["y"]), np.nan)
    tests, used = {}, {}
    for k in range(1, 6):
        ss = _seeds_in(run_dir, k, "valid", seeds)
        if not ss:
            continue
        va = np.asarray(meta["folds"][k - 1]["valid"])
        oof[va] = np.mean([np.load(run_dir / f"fold{k}_seed{s}_valid.npy") for s in ss], axis=0)
        used[k] = ss
        ts = [s for s in ss if (run_dir / f"fold{k}_seed{s}_test.npy").exists()]
        if ts:
            tests[k] = [np.load(run_dir / f"fold{k}_seed{s}_test.npy") for s in ts]
    return oof, tests, used


def load_nn_member(nn_dir, meta, col="nn_logit"):
    """-> (oof_logit[n] NaN where missing, {fold: [test_logit]}, {fold: n_rows})."""
    nn_dir = Path(nn_dir)
    train_ids = np.asarray(meta["train_ids"], dtype=np.int64)
    test_ids = np.asarray(meta["test_ids"], dtype=np.int64)
    oof = np.full(len(train_ids), np.nan)
    pos = pd.Series(np.arange(len(train_ids)), index=train_ids)
    tests, used = {}, {}
    for k in range(1, 6):
        f = nn_dir / f"fold{k}_valid.npy"
        nf = nn_dir / f"fold{k}_names.json"
        if not f.exists() or not nf.exists():
            continue
        c = json.loads(nf.read_text(encoding="utf-8")).index(col)
        idf = nn_dir / f"fold{k}_valid_ids.npy"
        ids = np.load(idf) if idf.exists() else train_ids[np.asarray(meta["folds"][k - 1]["valid"])]
        oof[pos.reindex(ids).to_numpy()] = np.load(f)[:, c].astype(np.float64)
        used[k] = int(len(ids))
        tf = nn_dir / f"fold{k}_test.npy"
        if tf.exists():
            tidf = nn_dir / f"fold{k}_test_ids.npy"
            v = np.load(tf)[:, c].astype(np.float64)
            if tidf.exists():
                v = pd.Series(v, index=np.load(tidf)).reindex(test_ids).to_numpy()
            tests[k] = [v]
    return oof, tests, used


# ----------------------------------------------------------------------------- segments

def segment_cells(has_bureau, ext3_missing, n_prev):
    b = np.searchsorted(np.asarray(PREV_EDGES), np.asarray(n_prev), side="right") - 1
    return (6 * np.asarray(has_bureau, int) + 3 * np.asarray(ext3_missing, int) + b).astype(int)


def segments_from_raw(raw_dir, ids):
    """Label-free segment cell per SK_ID_CURR in ids (usecols reads only)."""
    raw_dir = Path(raw_dir)
    idx = pd.Index(np.asarray(ids, dtype=np.int64))
    bur = pd.read_csv(raw_dir / "bureau.csv", usecols=["SK_ID_CURR"])["SK_ID_CURR"].unique()
    prev = pd.read_csv(raw_dir / "previous_application.csv", usecols=["SK_ID_CURR"])["SK_ID_CURR"]
    n_prev = prev.value_counts().reindex(idx).fillna(0).to_numpy()
    app = pd.concat([pd.read_csv(raw_dir / f, usecols=["SK_ID_CURR", "EXT_SOURCE_3"])
                     for f in ("application_train.csv", "application_test.csv")])
    e3 = app.set_index("SK_ID_CURR")["EXT_SOURCE_3"].reindex(idx).isna().to_numpy()
    return segment_cells(idx.isin(bur), e3, n_prev)


def cached_segments(raw_dir, ids, cache):
    cache = Path(cache)
    if cache.exists():
        s = pd.read_parquet(cache)["cell"]
        if pd.Index(ids).isin(s.index).all():
            return s.reindex(ids).to_numpy().astype(int)
    meta_ids = np.asarray(ids, dtype=np.int64)
    cells = segments_from_raw(raw_dir, meta_ids)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"cell": cells}, index=pd.Index(meta_ids, name="SK_ID_CURR")).to_parquet(cache)
    return cells


# ----------------------------------------------------------------------------- combiners

class BestSingle:
    name = "a_best_single"

    def fit(self, Z, y, cell=None):
        self.aucs_ = [auc(y, Z[:, j]) for j in range(Z.shape[1])]
        self.j_ = int(np.nanargmax(self.aucs_))
        return self

    def score(self, Z, cell=None):
        return Z[:, self.j_].copy()

    def prob(self, Z, cell=None):
        return expit(self.score(Z, cell))

    def info(self):
        return {"member_index": self.j_}


class RankAvg:
    name = "b_rank_avg"

    def fit(self, Z, y=None, cell=None):
        self.sorted_ = [np.sort(Z[:, j]) for j in range(Z.shape[1])]
        return self

    def score(self, Z, cell=None):
        out = np.zeros(len(Z))
        for j, s in enumerate(self.sorted_):
            lo = np.searchsorted(s, Z[:, j], side="left")
            hi = np.searchsorted(s, Z[:, j], side="right")
            out += (lo + hi) / (2.0 * len(s))
        return out / len(self.sorted_)

    prob = score

    def info(self):
        return {}


class LogitLR:
    name = "c_lr"

    def design(self, Z, cell):
        return Z

    def fit(self, Z, y, cell=None):
        self.m_ = make_pipeline(StandardScaler(), LogisticRegression(C=C_FIXED, max_iter=2000))
        self.m_.fit(self.design(Z, cell), y)
        return self

    def score(self, Z, cell=None):
        return self.m_.decision_function(self.design(Z, cell))

    def prob(self, Z, cell=None):
        return expit(self.score(Z, cell))

    def info(self):
        sc, lr = self.m_[0], self.m_[1]
        std = lr.coef_.ravel()
        return {"coef_std": std.tolist(), "coef_raw": (std / sc.scale_).tolist(),
                "intercept_raw": float(lr.intercept_[0] - np.sum(std * sc.mean_ / sc.scale_))}


class SegLR(LogitLR):
    name = "e_seg_lr"

    def design(self, Z, cell):
        S = np.eye(N_CELLS)[np.asarray(cell, int)]
        ZS = (Z[:, :, None] * S[:, None, :]).reshape(len(Z), -1)
        return np.hstack([Z, S, ZS])

    def info(self):
        return {"n_design_cols": int(self.m_[1].coef_.shape[1])}


class NonNegLogit:
    name = "d_nonneg"

    def fit(self, Z, y, cell=None):
        y = np.asarray(y, float)
        mu, sd = Z.mean(0), Z.std(0) + 1e-12
        X = (Z - mu) / sd
        n, M = X.shape

        def f(t):
            s = t[0] + X @ t[1:]
            g = expit(s) - y
            return float(np.mean(np.logaddexp(0, s) - y * s)), np.r_[g.mean(), X.T @ g / n]

        p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        x0 = np.r_[np.log(p0 / (1 - p0)), np.full(M, 1.0 / M)]
        r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] + [(0, None)] * M)
        self.w_std_ = r.x[1:]
        self.w_ = self.w_std_ / sd
        self.b_ = float(r.x[0] - np.sum(self.w_std_ * mu / sd))
        self.converged_ = bool(r.success)
        return self

    def score(self, Z, cell=None):
        return self.b_ + Z @ self.w_

    def prob(self, Z, cell=None):
        return expit(self.score(Z, cell))

    def info(self):
        return {"w_raw": self.w_.tolist(), "w_std": self.w_std_.tolist(), "b_raw": self.b_,
                "converged": self.converged_}


FACTORY = {"a_best_single": BestSingle, "b_rank_avg": RankAvg, "c_lr": LogitLR,
           "d_nonneg": NonNegLogit, "e_seg_lr": SegLR}


def crossfit(cls, Z, y, cell, fold):
    """Score each outer fold with the combiner fitted on the other folds' rows."""
    out = np.full(len(y), np.nan)
    infos = {}
    for k in np.unique(fold):
        h = fold == k
        m = cls().fit(Z[~h], y[~h], cell[~h])
        out[h] = m.score(Z[h], cell[h])
        infos[int(k)] = m.info()
    return out, infos


def choose(aucs, best_member_test):
    """Fixed rule. aucs: {combiner: pooled AUROC}; best_member_test: {combiner: delong dict}."""
    top = max(aucs, key=lambda c: aucs[c])
    if top == "a_best_single":
        return top, "a_best_single has the highest cross-fitted pooled AUROC"
    r = best_member_test[top]
    if r["delta"] > 0 and r["p"] < 0.05:
        return top, f"{top} beats best single member: delta {r['delta']:+.5f}, p {r['p']:.3g}"
    return "a_best_single", (f"top combiner {top} does not beat best single member at p<0.05 "
                             f"(delta {r['delta']:+.5f}, p {r['p']:.3g})")


# ----------------------------------------------------------------------------- test-likeness

def adversarial_scores(tr_df, te_df, n_jobs=2, n_splits=5, params=None):
    """OOF p(test) for every pool row; returns (Series over train SK_ID_CURR, pooled AUROC)."""
    from lightgbm import LGBMClassifier
    cols = [c for c in tr_df.columns if c in te_df.columns and c not in ("SK_ID_CURR", "TARGET")
            and pd.api.types.is_numeric_dtype(tr_df[c]) and pd.api.types.is_numeric_dtype(te_df[c])]
    X = pd.concat([tr_df[cols], te_df[cols]], ignore_index=True).astype(np.float32).to_numpy()
    lab = np.r_[np.zeros(len(tr_df), int), np.ones(len(te_df), int)]
    oof = np.zeros(len(lab))
    for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=0).split(X, lab):
        m = LGBMClassifier(**{**ADV_PARAMS, **(params or {})}, n_jobs=n_jobs).fit(X[a], lab[a])
        oof[b] = m.predict_proba(X[b])[:, 1]
    s = pd.Series(oof[: len(tr_df)], index=tr_df["SK_ID_CURR"].to_numpy())
    return s, auc(lab, oof), len(cols)


def test_like_scores(raw_dir, n_jobs, frac, cache_dir):
    f = Path(cache_dir) / f"test_like_frac{frac:g}.parquet"
    if f.exists():
        d = pd.read_parquet(f)
        return d["p_test"], json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    tr = pd.read_csv(Path(raw_dir) / "application_train.csv")
    te = pd.read_csv(Path(raw_dir) / "application_test.csv")
    if frac < 1.0:
        tr, te = tr.sample(frac=frac, random_state=0), te.sample(frac=frac, random_state=0)
    s, a, ncol = adversarial_scores(tr, te, n_jobs=n_jobs)
    info = {"adv_auroc": a, "n_cols": ncol, "frac": frac, "n_train": len(tr), "n_test": len(te),
            "params": ADV_PARAMS, "seconds": time.perf_counter() - t0}
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"p_test": s}).rename_axis("SK_ID_CURR").to_parquet(f)
    f.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return s, info


# ----------------------------------------------------------------------------- main

def _dl(y, a, b):
    r = delong_test(y, a, b)
    return {k: float(r[k]) for k in ("auc1", "auc2", "delta", "se", "p", "ci_low", "ci_high")}


def build_members(a, meta):
    members, notes = {}, []
    for t in a.tags:
        oof, tests, used = load_run_member(PUSH / "runs" / t, meta, a.seeds)
        if not used:
            raise SystemExit(f"run {t}: no valid predictions found")
        members[t] = {"oof": logit(np.where(np.isnan(oof), 0.5, oof)), "mask": ~np.isnan(oof),
                      "tests": tests, "folds": used, "kind": "run"}
    if a.nn:
        oof, tests, used = load_nn_member(Path(a.nn_dir), meta, a.nn_col)
        if not used:
            raise SystemExit(f"--nn: no fold{{k}}_valid.npy + names in {a.nn_dir}")
        members["nn"] = {"oof": np.nan_to_num(oof), "mask": ~np.isnan(oof), "tests": tests,
                         "folds": used, "kind": "nn"}
    common = sorted(set.intersection(*[set(m["folds"]) for m in members.values()]))
    for name, m in members.items():
        miss = sorted(set(range(1, 6)) - set(m["folds"]))
        if miss:
            notes.append(f"member {name} lacks folds {miss}")
    if common != [1, 2, 3, 4, 5]:
        notes.append(f"restricted to common complete folds {common}")
    return members, common, notes


def main(a):
    t_start = time.perf_counter()
    if a.smoke:
        a.name = a.name if a.name.startswith("smoke_") else "smoke_" + a.name
        a.n_jobs = min(a.n_jobs, 2)
        if a.test_like_frac is None:
            a.test_like_frac = 0.1
    if a.test_like_frac is None:
        a.test_like_frac = 1.0
    meta = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y_all = np.asarray(meta["y"], dtype=int)
    train_ids = np.asarray(meta["train_ids"], dtype=np.int64)
    test_ids = np.asarray(meta["test_ids"], dtype=np.int64)
    out = PUSH / "stack" / a.name
    out.mkdir(parents=True, exist_ok=True)

    members, common, notes = build_members(a, meta)
    if not common:
        raise SystemExit("no fold common to all members")
    names = list(members)
    fold_all = np.zeros(len(y_all), int)
    for k in range(1, 6):
        fold_all[np.asarray(meta["folds"][k - 1]["valid"])] = k
    rows = np.isin(fold_all, common)
    for m in members.values():
        rows &= m["mask"]
    n_drop = int(np.isin(fold_all, common).sum() - rows.sum())
    if n_drop:
        notes.append(f"{n_drop} rows of the common folds dropped (missing in some member)")
    if a.smoke:
        rng = np.random.default_rng(0)
        keep = np.flatnonzero(rows)
        rows = np.zeros_like(rows)
        rows[rng.choice(keep, max(200, int(0.03 * len(keep))), replace=False)] = True
        notes.append(f"smoke: {int(rows.sum())} random rows (3 %) of the common rows")
    ridx = np.flatnonzero(rows)
    y, fold = y_all[ridx], fold_all[ridx]
    Z = np.column_stack([members[n]["oof"][ridx] for n in names])
    t0 = time.perf_counter()
    cells_all = cached_segments(RAW, np.r_[train_ids, test_ids], PUSH / "stack" / "_cache" / "segments.parquet")
    seg_s = time.perf_counter() - t0
    cell, cell_te = cells_all[: len(train_ids)][ridx], cells_all[len(train_ids):]

    res = {"name": a.name, "tags": a.tags, "nn": bool(a.nn), "seeds_filter": a.seeds,
           "members": names, "common_folds": common, "n_rows": int(len(y)), "n_pos": int(y.sum()),
           "notes": notes, "smoke": bool(a.smoke), "C": C_FIXED,
           "member_folds": {n: {str(k): v for k, v in members[n]["folds"].items()} for n in names},
           "member_auroc": {n: auc(y, Z[:, j]) for j, n in enumerate(names)},
           "segment_cell_counts": np.bincount(cell, minlength=N_CELLS).tolist()}
    sp = pd.DataFrame(Z, columns=names).corr(method="spearman")
    res["spearman"] = {r: {c: float(sp.loc[r, c]) for c in names} for r in names}
    bm = max(res["member_auroc"], key=res["member_auroc"].get)
    res["best_member"] = bm
    z_bm = Z[:, names.index(bm)]

    u1 = None
    if U1_OOF.exists():
        o = pd.read_csv(U1_OOF)
        u1 = pd.Series(o["u1_bag3"].to_numpy(), index=o["SK_ID_CURR"].to_numpy()).reindex(
            train_ids[ridx]).to_numpy()
        if np.isnan(u1).any():
            u1 = None
    res["u1_auroc_same_rows"] = auc(y, u1) if u1 is not None else None

    scores, comb = {}, {}
    t0 = time.perf_counter()
    for c in COMBINERS:
        t1 = time.perf_counter()
        s, infos = crossfit(FACTORY[c], Z, y, cell, fold)
        scores[c] = s
        comb[c] = {"auroc": auc(y, s), "vs_best_member": _dl(y, s, z_bm),
                   "per_fold_auroc": {int(k): auc(y[fold == k], s[fold == k]) for k in np.unique(fold)},
                   "fold_fits": infos, "seconds": time.perf_counter() - t1}
        if c == "a_best_single":
            comb[c]["fold_choice"] = {k: names[v["member_index"]] for k, v in infos.items()}
        if u1 is not None:
            comb[c]["vs_u1"] = _dl(y, s, u1)
    for c in COMBINERS:
        comb[c]["vs_a_crossfit"] = _dl(y, scores[c], scores["a_best_single"])
    comb_s = time.perf_counter() - t0
    res["combiners"] = comb
    aucs = {c: comb[c]["auroc"] for c in COMBINERS}
    chosen, why = choose(aucs, {c: comb[c]["vs_best_member"] for c in COMBINERS})
    res["rule"] = ("highest cross-fitted pooled AUROC only if it beats the best single member "
                   "(pooled-best member) with DeLong p<0.05, else the best single member")
    res["chosen"], res["chosen_reason"] = chosen, why

    full = {c: FACTORY[c]().fit(Z, y, cell) for c in COMBINERS}
    res["all_rows_fit"] = {c: full[c].info() for c in COMBINERS}
    res["all_rows_fit"]["a_best_single"]["member"] = names[full["a_best_single"].j_]
    res["c_lr_coefficients"] = dict(zip(names, full["c_lr"].info()["coef_raw"]))
    res["d_nonneg_weights"] = dict(zip(names, full["d_nonneg"].info()["w_raw"]))

    if a.test_like:
        t0 = time.perf_counter()
        tl, tinfo = test_like_scores(RAW, a.n_jobs, a.test_like_frac, PUSH / "stack" / "_cache")
        sc = tl.reindex(train_ids[ridx]).to_numpy()
        ok = ~np.isnan(sc)
        top = ok & (sc >= np.nanquantile(sc, 0.8)) if ok.any() else ok
        lens = {"adversarial": tinfo, "rows_scored": int(ok.sum()), "rows_top_quintile": int(top.sum()),
                "pos_top_quintile": int(y[top].sum()), "seconds": time.perf_counter() - t0,
                "member_auroc_top": {n: auc(y[top], Z[top, j]) for j, n in enumerate(names)},
                "u1_auroc_top": auc(y[top], u1[top]) if u1 is not None else None,
                "combiner_auroc_top": {c: auc(y[top], scores[c][top]) for c in COMBINERS},
                "combiner_auroc_rest": {c: auc(y[ok & ~top], scores[c][ok & ~top]) for c in COMBINERS}}
        if y[top].sum() > 0 and y[top].sum() < top.sum():
            lens["combiner_vs_best_member_top"] = {c: _dl(y[top], scores[c][top], z_bm[top])
                                                   for c in COMBINERS}
        res["test_like"] = lens

    oof_save = np.full(len(y_all), np.nan)
    oof_save[ridx] = scores[chosen] if chosen == "b_rank_avg" else expit(scores[chosen])
    np.save(out / "oof.npy", oof_save)
    np.savez(out / "oof_combiners.npz", rows=ridx, **scores)

    # test
    have_test = all(set(members[n]["tests"]) >= set(common) for n in names)
    complete = have_test and common == [1, 2, 3, 4, 5]
    res["test"] = {"written": False}
    if have_test and (complete or a.allow_partial or a.smoke):
        nte = 2000 if a.smoke else len(test_ids)
        Zt = []
        for n in names:
            v = np.mean([t for k in common for t in members[n]["tests"][k]], axis=0)[:nte]
            Zt.append(logit(v) if members[n]["kind"] == "run" else v)
        Zt = np.column_stack(Zt)
        if np.isnan(Zt).any():
            notes.append("test vectors contain NaN; submission not written")
        else:
            p = full[chosen].prob(Zt, cell_te[:nte])
            sub = pd.DataFrame({"SK_ID_CURR": test_ids[:nte], "TARGET": p})
            f = out / f"submission_{a.name}.csv"
            sub.to_csv(f, index=False)
            res["test"] = {"written": True, "path": str(f), "rows": int(nte), "folds": common,
                           "complete": complete, "combiner": chosen,
                           "test_member_spearman_vs_first": {
                               n: float(pd.Series(Zt[:, j]).corr(pd.Series(Zt[:, 0]), method="spearman"))
                               for j, n in enumerate(names)}}
    elif not have_test:
        notes.append("some member lacks test predictions on the common folds; no submission")
    else:
        notes.append("common folds != 1..5; submission skipped (use --allow-partial to force)")
    res["timing_s"] = {"segments": seg_s, "combiners_crossfit": comb_s,
                       "total": time.perf_counter() - t_start}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (out / "table.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    print("wrote", out)
    return res


def markdown(res):
    L = [f"# stack_multi `{res['name']}`", "",
         f"members: {', '.join(res['members'])}; common folds {res['common_folds']}; "
         f"rows {res['n_rows']} (pos {res['n_pos']}); best single member **{res['best_member']}**"]
    if res["notes"]:
        L += ["", "notes: " + "; ".join(res["notes"])]
    tl = res.get("test_like")
    L += ["", "| combiner | pooled AUROC (cross-fit) | Δ vs best member | p | Δ vs U1 | p | "
          "AUROC top-quintile test-like |", "|---|---|---|---|---|---|---|"]
    for c, v in res["combiners"].items():
        b, u = v["vs_best_member"], v.get("vs_u1")
        top = tl["combiner_auroc_top"][c] if tl else float("nan")
        L.append(f"| {c}{' (chosen)' if c == res['chosen'] else ''} | {v['auroc']:.5f} | "
                 f"{b['delta']:+.5f} | {b['p']:.3g} | "
                 + (f"{u['delta']:+.5f} | {u['p']:.3g}" if u else "- | -") + f" | {top:.5f} |")
    L += ["", f"best member pooled AUROC {res['member_auroc'][res['best_member']]:.5f}; "
          f"U1 same rows {res['u1_auroc_same_rows']}", "",
          f"chosen: **{res['chosen']}** ({res['chosen_reason']})", "",
          "member Spearman (OOF logits):", "", "| | " + " | ".join(res["members"]) + " |",
          "|---" * (len(res["members"]) + 1) + "|"]
    for r in res["members"]:
        L.append(f"| {r} | " + " | ".join(f"{res['spearman'][r][c]:.4f}" for c in res["members"]) + " |")
    L += ["", "c_lr coefficients (raw logit scale): "
          + ", ".join(f"{k} {v:+.4f}" for k, v in res["c_lr_coefficients"].items()),
          "d_nonneg weights (raw logit scale): "
          + ", ".join(f"{k} {v:.4f}" for k, v in res["d_nonneg_weights"].items())]
    if tl:
        L += ["", f"test-like lens: adversarial AUROC {tl['adversarial']['adv_auroc']:.4f} "
              f"(frac {tl['adversarial']['frac']}), top-quintile rows {tl['rows_top_quintile']} "
              f"(pos {tl['pos_top_quintile']}); member AUROC top: "
              + ", ".join(f"{k} {v:.5f}" for k, v in tl["member_auroc_top"].items())]
    return "\n".join(L) + "\n"


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--nn", action="store_true")
    p.add_argument("--nn-dir", default=str(PUSH / "nn"))
    p.add_argument("--nn-col", default="nn_logit")
    p.add_argument("--test-like", action="store_true")
    p.add_argument("--test-like-frac", type=float, default=None)
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse())
