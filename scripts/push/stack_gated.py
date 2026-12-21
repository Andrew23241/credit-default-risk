"""Segment-gated level-2 logistic stacker over [GBDT logit, SEQ-MIL logit] (pooled OOF only).

Inputs (outer-valid rows only, i.e. pooled out-of-fold predictions):
  GBDT: results/push/runs/<tag>/fold{k}_seed{s}_valid.npy (probabilities; seeds averaged on the
        logit scale), rows = train_ids[folds[k-1].valid].
  NN:   <nn-dir>/fold{k}_valid.npy, column nn_logit (rows = train_ids[valid], or the ids in
        fold{k}_valid_ids.npy for smoke blocks).
Segment cells (label-free): history count (previous_application + bureau rows) binned
{0, 1-2, 3-5, 6-20, 21+} x EXT_SOURCE_3 missing -> 10 one-hot cells s.
  plain (control): z = [g, n]
  gated:           z = [g, n, s, g*s, n*s]
L2 logistic regression (standardised z), C in {0.01, 0.1, 1} chosen by inner stratified 4-fold
CV AUROC inside the training part only.
Cross-fit inside the pooled OOF: --cv half (default) = 2-way stratified split (seed 0), fit on
one half and score the other, then swap; --cv fold = leave-one-outer-fold-out (E9 protocol).
Report: paired DeLong (src.metrics.delong_test) of plain / gated vs the GBDT alone and gated vs
plain, pooled and per cross-fit part; Spearman(GBDT, NN); per outer fold deltas (folds 2-5 only
too). --test also fits on all OOF rows and scores fold-averaged test predictions.

Usage: python -m scripts.push.stack_gated --tag <gbdt run tag> [--nn-dir results/push/nn]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.metrics import delong_test  # noqa: E402

PUSH = ROOT / "results" / "push"
RAW = ROOT / "data" / "raw"
CS = (0.01, 0.1, 1.0)
BINS = (0, 1, 3, 6, 21)  # lower edges: {0, 1-2, 3-5, 6-20, 21+}
N_CELLS = 2 * len(BINS)


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def segment_cells(hist_count, ext3_missing):
    b = np.searchsorted(np.asarray(BINS), np.asarray(hist_count), side="right") - 1
    return (2 * b + np.asarray(ext3_missing, dtype=int)).astype(int)


def design(g, n, cell, gated):
    g, n = np.asarray(g, float)[:, None], np.asarray(n, float)[:, None]
    if not gated:
        return np.hstack([g, n])
    S = np.eye(N_CELLS)[np.asarray(cell)]
    return np.hstack([g, n, S, g * S, n * S])


def fit_lr(X, y, seed=0, Cs=CS):
    """L2 LR with C chosen by inner stratified 4-fold CV AUROC on (X, y) only."""
    skf = StratifiedKFold(4, shuffle=True, random_state=seed)
    scores = {}
    for C in Cs:
        aucs = []
        for a, b in skf.split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            m.fit(X[a], y[a])
            aucs.append(roc_auc_score(y[b], m.decision_function(X[b])))
        scores[C] = float(np.mean(aucs))
    best = max(scores, key=scores.get)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best, max_iter=2000)).fit(X, y)
    return m, best, scores


def crossfit(g, n, cell, y, part, gated, seed=0):
    """Score every row with a stacker fitted on the other parts only."""
    X = design(g, n, cell, gated)
    out = np.full(len(y), np.nan)
    chosen = {}
    for p in np.unique(part):
        held = part == p
        m, C, _ = fit_lr(X[~held], y[~held], seed=seed + int(p))
        out[held] = m.decision_function(X[held])
        chosen[int(p)] = C
    return out, chosen


def _dl(y, a, b):
    r = delong_test(y, a, b)
    return {k: r[k] for k in ("auc1", "auc2", "delta", "se", "p")}


def history_cells(ids):
    n = pd.Series(0, index=pd.Index(ids))
    for f in ("previous_application.csv", "bureau.csv"):
        c = pd.read_csv(RAW / f, usecols=["SK_ID_CURR"])["SK_ID_CURR"].value_counts()
        n = n.add(c.reindex(n.index).fillna(0), fill_value=0)
    app = pd.concat([pd.read_csv(RAW / f, usecols=["SK_ID_CURR", "EXT_SOURCE_3"])
                     for f in ("application_train.csv", "application_test.csv")])
    e3 = app.set_index("SK_ID_CURR")["EXT_SOURCE_3"].reindex(n.index).isna().to_numpy()
    return segment_cells(n.to_numpy(), e3)


def load_oof(a, m):
    train_ids = np.asarray(m["train_ids"], dtype=np.int64)
    y_all = pd.Series(np.asarray(m["y"]), index=train_ids)
    run, nn_dir = PUSH / "runs" / a.tag, Path(a.nn_dir)
    names = json.loads(next(nn_dir.glob("fold*_names.json")).read_text(encoding="utf-8"))
    col = names.index(a.nn_col)
    rows = []
    for k in a.folds:
        seeds = a.seeds or sorted(int(p.stem.split("seed")[1].split("_")[0])
                                  for p in run.glob(f"fold{k}_seed*_valid.npy"))
        nn_f = nn_dir / f"fold{k}_valid.npy"
        if not seeds or not nn_f.exists():
            continue
        va_ids = train_ids[np.asarray(m["folds"][k - 1]["valid"])]
        g = np.mean([logit(np.load(run / f"fold{k}_seed{s}_valid.npy")) for s in seeds], 0)
        ids_f = nn_dir / f"fold{k}_valid_ids.npy"
        nn_ids = np.load(ids_f) if ids_f.exists() else va_ids
        nn = pd.Series(np.load(nn_f)[:, col].astype(np.float64), index=nn_ids)
        df = pd.DataFrame({"g": g, "fold": k}, index=va_ids).join(nn.rename("n"), how="inner")
        rows.append(df)
    if not rows:
        raise SystemExit("no fold with both GBDT and NN valid predictions")
    df = pd.concat(rows)
    df["y"] = y_all.reindex(df.index).to_numpy()
    return df


def main(a):
    m = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    df = load_oof(a, m)
    df["cell"] = history_cells(df.index.to_numpy())
    y = df["y"].to_numpy().astype(int)
    g, n, cell = df["g"].to_numpy(), df["n"].to_numpy(), df["cell"].to_numpy()
    if a.cv == "fold" and df["fold"].nunique() > 1:
        part = df["fold"].to_numpy()
    else:
        skf = StratifiedKFold(2, shuffle=True, random_state=a.seed)
        part = np.zeros(len(y), int)
        part[next(skf.split(g, y))[1]] = 1
    res = {"tag": a.tag, "nn_dir": str(a.nn_dir), "folds": sorted(df["fold"].unique().tolist()),
           "cv": a.cv if a.cv == "fold" and df["fold"].nunique() > 1 else "half",
           "n": int(len(y)), "pos": int(y.sum()),
           "auc_gbdt": float(roc_auc_score(y, g)), "auc_nn": float(roc_auc_score(y, n)),
           "spearman_gbdt_nn": float(spearmanr(g, n).statistic),
           "cell_counts": np.bincount(cell, minlength=N_CELLS).tolist()}
    s_plain, c_plain = crossfit(g, n, cell, y, part, gated=False, seed=a.seed)
    s_gate, c_gate = crossfit(g, n, cell, y, part, gated=True, seed=a.seed)
    res["C_plain"], res["C_gated"] = c_plain, c_gate
    res["pooled"] = {"plain_vs_gbdt": _dl(y, s_plain, g), "gated_vs_gbdt": _dl(y, s_gate, g),
                     "gated_vs_plain": _dl(y, s_gate, s_plain)}
    per = {}
    for p in np.unique(part):
        h = part == p
        per[int(p)] = {"plain_vs_gbdt": _dl(y[h], s_plain[h], g[h]),
                       "gated_vs_gbdt": _dl(y[h], s_gate[h], g[h]),
                       "gated_vs_plain": _dl(y[h], s_gate[h], s_plain[h])}
    res["per_part"] = per
    res["per_part_mean_delta"] = {k: float(np.mean([v[k]["delta"] for v in per.values()]))
                                  for k in ("plain_vs_gbdt", "gated_vs_gbdt", "gated_vs_plain")}
    fold = df["fold"].to_numpy()
    res["per_outer_fold"] = {int(k): {"plain_vs_gbdt": _dl(y[fold == k], s_plain[fold == k], g[fold == k])["delta"],
                                      "gated_vs_gbdt": _dl(y[fold == k], s_gate[fold == k], g[fold == k])["delta"]}
                             for k in np.unique(fold)}
    late = fold >= 2
    if late.any() and (~late).any():
        res["folds_2_5"] = {"plain_vs_gbdt": _dl(y[late], s_plain[late], g[late]),
                            "gated_vs_gbdt": _dl(y[late], s_gate[late], g[late])}
    if a.test:
        res["test"] = write_test(a, m, df, g, n, cell, y)
    out = Path(a.out) if a.out else PUSH / "stack" / f"{a.tag}__{Path(a.nn_dir).name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    pl, gt = res["pooled"]["plain_vs_gbdt"], res["pooled"]["gated_vs_gbdt"]
    print(f"n {res['n']} pos {res['pos']} | AUROC gbdt {res['auc_gbdt']:.5f} nn {res['auc_nn']:.5f} "
          f"spearman {res['spearman_gbdt_nn']:.3f}", flush=True)
    print(f"plain - gbdt {pl['delta']:+.5f} (p {pl['p']:.3f}) | gated - gbdt {gt['delta']:+.5f} "
          f"(p {gt['p']:.3f}) | gated - plain {res['pooled']['gated_vs_plain']['delta']:+.5f} "
          f"(p {res['pooled']['gated_vs_plain']['p']:.3f}) | per-part mean deltas "
          f"{res['per_part_mean_delta']} -> {out}", flush=True)


def write_test(a, m, df, g, n, cell, y):
    """Fit on all pooled OOF rows; apply to fold-averaged test predictions."""
    test_ids = np.asarray(m["test_ids"], dtype=np.int64)
    run, nn_dir = PUSH / "runs" / a.tag, Path(a.nn_dir)
    names = json.loads(next(nn_dir.glob("fold*_names.json")).read_text(encoding="utf-8"))
    col = names.index(a.nn_col)
    gt, nt = [], []
    for k in sorted(df["fold"].unique()):
        files = sorted(run.glob(f"fold{k}_seed*_test.npy"))
        if not files or not (nn_dir / f"fold{k}_test.npy").exists():
            continue
        gt.append(np.mean([logit(np.load(f)) for f in files], 0))
        nt.append(np.load(nn_dir / f"fold{k}_test.npy")[:, col])
    if not gt or len(gt[0]) != len(test_ids) or len(nt[0]) != len(test_ids):
        return {"written": False}
    gt, nt = np.mean(gt, 0), np.mean(nt, 0)
    ct = history_cells(test_ids)
    info = {"written": True}
    for name, gated in (("plain", False), ("gated", True)):
        mdl, C, _ = fit_lr(design(g, n, cell, gated), y, seed=a.seed)
        p = 1 / (1 + np.exp(-mdl.decision_function(design(gt, nt, ct, gated))))
        path = PUSH / "stack" / f"{a.tag}__{nn_dir.name}_test_{name}.npy"
        np.save(path, p)
        info[name] = {"C": C, "path": str(path)}
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, help="GBDT run tag under results/push/runs")
    p.add_argument("--nn-dir", default=str(PUSH / "nn"))
    p.add_argument("--nn-col", default="nn_logit")
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--seeds", type=int, nargs="*", default=[])
    p.add_argument("--cv", choices=["half", "fold"], default="half")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test", action="store_true")
    p.add_argument("--out", default="")
    main(p.parse_args())
