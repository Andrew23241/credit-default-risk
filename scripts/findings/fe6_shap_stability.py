"""FE6: stability of SHAP explanations across folds and seeds (U1 3-seed bag, inference only).

Question: are the top features named by SHAP for the final model a property of the data, or
do they move when the training fold or the LightGBM seed changes?

Protocol (analysis only, no training):
  * pipelines: results/runs/20261205T174713Z_predict_kaggle_u1/pipelines/
    u1_seed{42,1,2}_fold{1..5}.joblib (FoldPipeline; ``features_`` fitted on the outer-train
    rows of that fold). Loaded with src.posthoc_full.load_pipeline (handles the ``__main__``
    pickling shim).
  * rows: the engineered training frame exactly as predict_kaggle builds it
    (load_application -> add_external_features -> _features). For each outer fold k, up to
    ``--n-rows`` (2,000) validation rows of fold k (folds.csv) are drawn once with
    ``--seed`` (42); the SAME rows are explained by all three seed pipelines of that fold, so
    the across-seed comparison holds the rows fixed. The fold's FoldFeatures transform is
    checked to be identical across the three seed pipelines (``transform_identical``).
  * parity: pipeline probabilities on those rows vs the saved OOF column u1_seed{s}
    (kaggle_oof_predictions.csv); max |diff| stored in ``fe6_runs.csv``.
  * SHAP: shap.TreeExplainer on the LightGBM booster inside TunedLightGBMClassifier.model_
    (log-odds); additivity max |sum(SHAP)+base-raw_score| stored. Exact-duplicate column
    names are merged by summing signed SHAP per row before |.| (as src/posthoc_full.py).
  * importance per (fold, seed) = mean |SHAP| over the explained rows.
  * stability: top-20 sets per (fold, seed); pairwise Jaccard; Spearman and Kendall (tau-b)
    rank correlation of mean |SHAP| over (a) all features and (b) the union of the pair's
    top-20. Pairs are classed ``across_folds`` (same seed, different fold: training rows AND
    explained rows differ), ``across_seeds`` (same fold, different seed: same training and
    explained rows) and ``across_both``.
  * consensus: features in the top-10 (and top-20) of all 15 (fold, seed) cells.

Outputs (results/findings/fe6_shap_stability_full/<UTC stamp>/):
  fe6_importance.csv   feature x (fold, seed) mean |SHAP|, plus rank columns and summary.
  fe6_topk.csv         per (fold, seed) top-20 list with rank.
  fe6_pairs.csv        one row per pair of cells: Jaccard@10/20, Spearman/Kendall (all, union).
  fe6_pair_summary.csv mean/min/max of every pair metric by pair class.
  fe6_consensus.csv    per feature: n cells in top-10 / top-20, mean and worst rank.
  fe6_runs.csv         per (fold, seed): n rows, parity, additivity, timings.
  summary.json         headline numbers.
No calendar dates are derived; no Kaggle leaderboard is used.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

U1_RUN = ROOT / "results/runs/20261205T174713Z_predict_kaggle_u1"
OUT_ROOT = ROOT / "results/findings/fe6_shap_stability_full"
SEEDS = (42, 1, 2)
FOLDS = (1, 2, 3, 4, 5)
TOP = 20
CORE = 10


# ----- pure helpers (unit-tested) -----------------------------------------------------------

def merge_duplicates(values: np.ndarray, names):
    """Sum signed SHAP over columns sharing an exact name; returns (merged, unique names)."""
    groups = {}
    for i, name in enumerate(names):
        groups.setdefault(name, []).append(i)
    merged = np.column_stack([values[:, idx].sum(axis=1) for idx in groups.values()])
    return merged, list(groups), [len(i) for i in groups.values()]


def top_k(importance: pd.Series, k: int):
    """Top-k feature names by importance (ties broken by name for determinism)."""
    frame = importance.rename("v").reset_index()
    frame.columns = ["feature", "v"]
    frame = frame.sort_values(["v", "feature"], ascending=[False, True])
    return frame["feature"].head(k).tolist()


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else float("nan")


def _corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan")
    return float(spearmanr(x, y).statistic), float(kendalltau(x, y).statistic)


def pair_class(a, b) -> str:
    (fa, sa), (fb, sb) = a, b
    if fa == fb and sa != sb:
        return "across_seeds"
    if sa == sb and fa != fb:
        return "across_folds"
    return "across_both"


def pairwise(importance: pd.DataFrame, top=TOP, core=CORE) -> pd.DataFrame:
    """importance: index feature, columns MultiIndex/tuples (fold, seed) -> mean |SHAP|."""
    cells = list(importance.columns)
    tops = {c: top_k(importance[c], top) for c in cells}
    cores = {c: top_k(importance[c], core) for c in cells}
    rows = []
    for a, b in itertools.combinations(cells, 2):
        rho_all, tau_all = _corr(importance[a], importance[b])
        union = sorted(set(tops[a]) | set(tops[b]))
        rho_u, tau_u = _corr(importance.loc[union, a], importance.loc[union, b])
        rows.append({"fold_a": a[0], "seed_a": a[1], "fold_b": b[0], "seed_b": b[1],
                     "pair_class": pair_class(a, b),
                     f"jaccard_top{top}": jaccard(tops[a], tops[b]),
                     f"jaccard_top{core}": jaccard(cores[a], cores[b]),
                     f"overlap_top{top}": len(set(tops[a]) & set(tops[b])),
                     "spearman_all": rho_all, "kendall_all": tau_all,
                     f"n_union_top{top}": len(union),
                     f"spearman_union_top{top}": rho_u, f"kendall_union_top{top}": tau_u})
    return pd.DataFrame(rows)


def summarise_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in pairs.columns if c.startswith(("jaccard", "spearman", "kendall", "overlap"))]
    out = []
    for cls, part in [("all_pairs", pairs), *pairs.groupby("pair_class")]:
        for m in metrics:
            v = part[m].astype(float)
            out.append({"pair_class": cls, "metric": m, "n_pairs": int(v.notna().sum()),
                        "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())})
    return pd.DataFrame(out)


def consensus(importance: pd.DataFrame, top=TOP, core=CORE) -> pd.DataFrame:
    ranks = importance.rank(axis=0, ascending=False, method="min")
    n_cells = importance.shape[1]
    out = pd.DataFrame({
        "feature": importance.index,
        f"n_cells_top{core}": (ranks <= core).sum(axis=1).to_numpy(),
        f"n_cells_top{top}": (ranks <= top).sum(axis=1).to_numpy(),
        "mean_rank": ranks.mean(axis=1).to_numpy(),
        "worst_rank": ranks.max(axis=1).to_numpy(),
        "best_rank": ranks.min(axis=1).to_numpy(),
        "mean_abs_shap_all_cells": importance.mean(axis=1).to_numpy(),
        "cv_mean_abs_shap": (importance.std(axis=1, ddof=1) / importance.mean(axis=1)).to_numpy(),
    })
    out[f"always_top{core}"] = out[f"n_cells_top{core}"] == n_cells
    out[f"always_top{top}"] = out[f"n_cells_top{top}"] == n_cells
    return out.sort_values(["mean_rank", "feature"]).reset_index(drop=True)


# ----- SHAP on one pipeline -------------------------------------------------------------------

def lgbm_booster(pipeline):
    """LightGBM Booster inside FoldPipeline.model (TunedLightGBMClassifier.model_)."""
    model = pipeline.model
    inner = getattr(model, "model_", model)
    return getattr(inner, "booster_", inner)


def tree_shap(booster, X):
    import shap
    explainer = shap.TreeExplainer(booster)
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 3:
        values = values[:, :, -1]
    base = float(np.asarray(explainer.expected_value, dtype=np.float64).ravel()[-1])
    raw = np.asarray(booster.predict(X, raw_score=True), dtype=np.float64).ravel()
    additivity = float(np.max(np.abs(values.sum(axis=1) + base - raw)))
    return values, base, additivity, f"shap.TreeExplainer {shap.__version__}"


def explain_cells(load_fn, frame, oof=None, folds=FOLDS, seeds=SEEDS, n_rows=2000, seed=42,
                  log=print):
    """Explain every (fold, seed) pipeline on the same sampled validation rows of its fold.

    load_fn(seed, fold) -> FoldPipeline-like object (features_.transform, _model_input,
    predict_proba_matrix, features_.selected_feature_names_, model.model_.booster_).
    frame: model-input frame (``_features`` output) with extra columns SK_ID_CURR and fold.
    oof: optional DataFrame indexed by SK_ID_CURR with columns u1_seed{s} for parity.
    """
    rng = np.random.default_rng(seed)
    importance, runs = {}, []
    dup_info = None
    for k in folds:
        rows = np.flatnonzero(frame["fold"].to_numpy() == k)
        if len(rows) > n_rows:
            rows = np.sort(rng.choice(rows, size=n_rows, replace=False))
        part = frame.iloc[rows]
        ids = part["SK_ID_CURR"].to_numpy()
        X_frame = part.drop(columns=["SK_ID_CURR", "fold"])
        X_ref = None
        for s in seeds:
            t0 = time.perf_counter()
            pipe = load_fn(s, k)
            t_load = time.perf_counter() - t0
            X0, mask = pipe.features_.transform(X_frame)
            X = pipe._model_input(X0, mask)
            identical = True if X_ref is None else bool(
                np.array_equal(np.nan_to_num(X, nan=-9e9), np.nan_to_num(X_ref, nan=-9e9)))
            X_ref = X if X_ref is None else X_ref
            prob = np.asarray(pipe.predict_proba_matrix(X0, mask))[:, 1]
            parity = float("nan")
            col = f"u1_seed{s}"
            if oof is not None and col in oof.columns:
                parity = float(np.nanmax(np.abs(oof[col].reindex(ids).to_numpy() - prob)))
            t1 = time.perf_counter()
            values, base, additivity, method = tree_shap(lgbm_booster(pipe), X)
            t_shap = time.perf_counter() - t1
            # folds may select different columns: cells are aligned by name after merging
            names = list(pipe.features_.selected_feature_names_)
            merged, uniq, sizes = merge_duplicates(values, names)
            if dup_info is None:
                dup_info = {"n_columns": len(names), "n_unique_names": len(uniq),
                            "n_merged_groups": int(sum(n > 1 for n in sizes))}
            importance[(k, s)] = pd.Series(np.abs(merged).mean(axis=0), index=uniq)
            runs.append({"fold": k, "seed": s, "n_rows": int(len(rows)),
                         "n_model_columns": len(names), "n_unique_features": len(uniq),
                         "transform_identical_to_first_seed": identical,
                         "oof_parity_max_abs_diff": parity, "base_value_logodds": base,
                         "additivity_max_abs_err": additivity, "method": method,
                         "load_seconds": round(t_load, 2), "shap_seconds": round(t_shap, 2)})
            log(f"fold={k} seed={s} rows={len(rows)} parity={parity:.2e} "
                f"additivity={additivity:.2e} shap={t_shap:.1f}s")
            del pipe
    imp = pd.DataFrame(importance).fillna(0.0)  # feature absent from a fold's selection -> 0
    imp.columns = pd.MultiIndex.from_tuples(imp.columns, names=["fold", "seed"])
    return imp, pd.DataFrame(runs), dup_info or {}


def analyse(imp: pd.DataFrame, top=TOP, core=CORE):
    pairs = pairwise(imp, top, core)
    summary_pairs = summarise_pairs(pairs)
    cons = consensus(imp, top, core)
    topk_rows = []
    for c in imp.columns:
        for r, f in enumerate(top_k(imp[c], top), start=1):
            topk_rows.append({"fold": c[0], "seed": c[1], "rank": r, "feature": f,
                              "mean_abs_shap": float(imp.loc[f, c])})
    return pairs, summary_pairs, cons, pd.DataFrame(topk_rows)


def importance_table(imp: pd.DataFrame) -> pd.DataFrame:
    wide = imp.copy()
    wide.columns = [f"mean_abs_shap_fold{f}_seed{s}" for f, s in imp.columns]
    ranks = imp.rank(axis=0, ascending=False, method="min")
    for (f, s) in imp.columns:
        wide[f"rank_fold{f}_seed{s}"] = ranks[(f, s)].astype(int).to_numpy()
    wide.insert(0, "mean_abs_shap_all_cells", imp.mean(axis=1))
    wide = wide.sort_values("mean_abs_shap_all_cells", ascending=False)
    wide.insert(0, "rank_pooled", np.arange(1, len(wide) + 1))
    return wide.rename_axis("feature").reset_index()


def headline(summary_pairs, cons, top=TOP, core=CORE):
    def get(cls, metric):
        row = summary_pairs[(summary_pairs.pair_class == cls) & (summary_pairs.metric == metric)]
        return None if row.empty else {k: float(row.iloc[0][k]) for k in ("mean", "min", "max")}
    out = {}
    for cls in ("across_seeds", "across_folds", "across_both", "all_pairs"):
        out[cls] = {m: get(cls, m) for m in (f"jaccard_top{top}", f"jaccard_top{core}",
                                             "spearman_all", "kendall_all",
                                             f"spearman_union_top{top}", f"kendall_union_top{top}")}
    out[f"always_top{core}"] = cons.loc[cons[f"always_top{core}"], "feature"].tolist()
    out[f"always_top{top}"] = cons.loc[cons[f"always_top{top}"], "feature"].tolist()
    return out


# ----- full-data driver ---------------------------------------------------------------------

def load_frame(sample_frac=1.0):
    from src.data_loader import load_application
    from src.external_data import add_external_features
    from src.folds import fold_assignment
    from src.predict_kaggle import _features
    train = add_external_features(load_application(sample_frac=sample_frac))
    X = _features(train)
    X["SK_ID_CURR"] = train["SK_ID_CURR"].to_numpy()
    X["fold"] = fold_assignment(train[["SK_ID_CURR"]])
    return X


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", default=str(U1_RUN))
    ap.add_argument("--n-rows", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample-frac", type=float, default=1.0,
                    help="<1 only for a quick check (rows are then a subset)")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    args = ap.parse_args(argv)

    from src.posthoc_full import load_pipeline
    started = time.perf_counter()
    run_dir = Path(args.run_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out_root) / stamp
    if args.sample_frac < 1.0:
        out = Path(args.out_root).parent / "smoke" / f"fe6_shap_stability_{stamp}"
    out.mkdir(parents=True, exist_ok=True)

    frame = load_frame(args.sample_frac)
    oof = pd.read_csv(run_dir / "kaggle_oof_predictions.csv").set_index("SK_ID_CURR")
    if "fold" in oof.columns:
        f_oof = oof["fold"].reindex(frame["SK_ID_CURR"]).to_numpy()
        if not np.array_equal(f_oof, frame["fold"].to_numpy()):
            raise ValueError("OOF fold column differs from folds.csv")

    def load_fn(s, k):
        return load_pipeline(run_dir / "pipelines" / f"u1_seed{s}_fold{k}.joblib", n_jobs=args.n_jobs)

    imp, runs, dup = explain_cells(load_fn, frame, oof, folds=args.folds, seeds=args.seeds,
                                   n_rows=args.n_rows, seed=args.seed)
    pairs, summary_pairs, cons, topk = analyse(imp)
    importance_table(imp).to_csv(out / "fe6_importance.csv", index=False)
    topk.to_csv(out / "fe6_topk.csv", index=False)
    pairs.to_csv(out / "fe6_pairs.csv", index=False)
    summary_pairs.to_csv(out / "fe6_pair_summary.csv", index=False)
    cons.to_csv(out / "fe6_consensus.csv", index=False)
    runs.to_csv(out / "fe6_runs.csv", index=False)
    summary = {"run_dir": run_dir.as_posix(), "out_dir": out.as_posix(),
               "args": vars(args), "n_cells": int(imp.shape[1]), "n_features": int(imp.shape[0]),
               "duplicate_names": dup,
               "max_oof_parity_abs_diff": float(runs["oof_parity_max_abs_diff"].max()),
               "max_additivity_abs_err": float(runs["additivity_max_abs_err"].max()),
               "all_transforms_identical_across_seeds": bool(runs["transform_identical_to_first_seed"].all()),
               "headline": headline(summary_pairs, cons),
               "seconds": round(time.perf_counter() - started, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary["headline"], indent=2))
    print(f"fe6 output: {out}")
    return out


if __name__ == "__main__":
    main()
