"""P2: per-class clustering prototypes - objective x outlier rule x feature space x per-class K.

For every outer fold (same folds/features as the R2 prototypes; top-k importance-weighted,
missing kept as NaN):
  1. split the outer-training rows into A (75%) / B (25%), stratified;
  2. fit each feature space on A (PCA / NCA / LightGBM-leaf projections see only A);
  3. per class, sample <= fit_rows A rows and <= n_candidates candidate centres and run
     every objective (kmedian / kcenter / msr) x K x outlier rule;
  4. for every (space, objective) pick the (class-0 config, class-1 config) pair - the two
     classes may differ in K, rule and cost - with the best B AUROC of a 4-feature logistic
     on [log s0, flag0, soft0, log s1, flag1, soft1] (also fitted on B; soft = log-sum-exp
     RBF support over the class centres); also record the best symmetric
     pair (same K and rule for both classes) and the best one-class (class-0 only) model;
  5. LightGBM-only references for the leaf spaces: lgbm_<top|all>_A (the leaf-defining
     100-tree model, fitted on A), lgbm_<..>_A_recal (same, logistic-recalibrated on B),
     lgbm_<..>_AB (same params refitted on all outer-training rows), and
     leaf_<..>|kmedian+gbm (GBM logit + chosen cluster features, logistic on B);
  6. score the outer fold once with the chosen models. Scored-fold AUROCs of non-chosen
     configurations are written as diagnostics only.
"cluster_selected" = the (space, objective, pair) with the best B AUROC over everything.

Usage:
  python -m scripts.findings.p2_cluster_methods --sample-frac 0.2 --folds 1 2 3 4 5 \
      --baseline-oof results/smoke/<p1 run>/oof_predictions.csv.gz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cluster_methods import (ALGORITHMS, FeatureSpace, auc, class_score,  # noqa: E402
                                 fit_logistic, pair_features, set_tau)
from src.data_loader import load_application  # noqa: E402
from src.external_data import add_external_features  # noqa: E402
from src.folds import ensure_folds_sha256, get_folds  # noqa: E402
from src.metrics import calculate_metrics, delong_test  # noqa: E402
from src.preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor  # noqa: E402
from src.results_log import make_run_dir  # noqa: E402
from src.run_experiments import numeric_features  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402

SEED = 42
PENALTIES = {"kmedian": (1.5, 2.5), "kcenter": (1.0, 3.0), "msr": (1.0, 3.0)}


def rules_for(alg, counts):
    return [("none", 0.0)] + [("count", float(r)) for r in counts] + \
           [("penalty", float(t)) for t in PENALTIES[alg]]


def rule_str(rule):
    return f"{rule[0]}:{rule[1]:g}"


def run_fold(fold, X, y, train, valid, a):
    t_fold = time.perf_counter()
    enc = FoldCategoricalEncoder().fit(X.iloc[train], y[train])
    tr = enc.transform_training(X.iloc[train])
    va = enc.transform(X.iloc[valid])
    pre = LeakFreePreprocessor(scaling="robust", feature_selection="top_k", top_k=a.top_k,
                               feature_names=enc.feature_names_out_).fit(tr, y[train])
    Xt, mt = pre.transform_with_mask(tr)
    Xv, mv = pre.transform_with_mask(va)
    Xt, Xv = Xt.astype(np.float32), Xv.astype(np.float32)
    Xt[mt == 0] = np.nan
    Xv[mv == 0] = np.nan
    w = pre.weights_.astype(np.float32)
    Tall = np.asarray(tr, np.float32)
    Vall = np.asarray(va, np.float32)
    yt, yv = y[train], y[valid]
    A, B = train_test_split(np.arange(len(yt)), test_size=0.25, stratify=yt, random_state=SEED)
    yB = yt[B]
    rng = np.random.default_rng(SEED + fold)

    preds, picks, grid, sol_rows, space_secs = {}, [], [], [], {}
    best_all = best_sym = best_one = None
    for space_name in a.spaces:
        t_sp = time.perf_counter()
        sp = FeatureSpace(space_name, feature_weights=w, n_components=a.n_components,
                          random_state=SEED).fit(Xt[A], Tall[A], yt[A])
        ZA = sp.transform(Xt[A], Tall[A])
        ZB = sp.transform(Xt[B], Tall[B])
        ZV = sp.transform(Xv, Vall)
        gbm_logit = None
        if space_name.startswith("leaf_"):
            tag = space_name.split("_")[1]
            src_t, src_v = (Xt, Xv) if tag == "top" else (Tall, Vall)
            # (a) the exact leaf-defining model (fitted on A only)
            preds[f"lgbm_{tag}_A"] = sp.gbm_.predict_proba(src_v)[:, 1]
            gbm_logit = (sp.gbm_.predict(src_t[B], raw_score=True),
                         sp.gbm_.predict(src_v, raw_score=True))
            # (b) same LightGBM on all outer-training rows (A+B): fair GBDT-alone reference
            gbm_ab = LGBMClassifier(**sp.gbm_.get_params()).fit(src_t, yt)
            preds[f"lgbm_{tag}_AB"] = gbm_ab.predict_proba(src_v)[:, 1]
        configs = {alg: {0: [], 1: []} for alg in a.algorithms}
        for c in (0, 1):
            rows = np.flatnonzero(yt[A] == c)
            if len(rows) > a.fit_rows:
                rows = np.sort(rng.choice(rows, a.fit_rows, replace=False))
            cands = rows if len(rows) <= a.n_candidates else np.sort(
                rng.choice(rows, a.n_candidates, replace=False))
            D = sp.dist(ZA[rows], ZA[cands])
            DB = sp.dist(ZB, ZA[cands])
            DV = sp.dist(ZV, ZA[cands])
            for alg in a.algorithms:
                for K in a.ks:
                    for rule in rules_for(alg, a.counts):
                        t0 = time.perf_counter()
                        sol = set_tau(D, ALGORITHMS[alg](D, K, rule))
                        sB, fB, gB = class_score(DB, sol)
                        sV, fV, gV = class_score(DV, sol)
                        configs[alg][c].append({"K": K, "rule": rule, "B": (sB, fB, gB),
                                                "V": (sV, fV, gV)})
                        sol_rows.append({"fold": fold, "space": space_name, "alg": alg,
                                         "class": c, "K": K, "rule": rule_str(rule),
                                         "n_centres": int(len(sol["centres"])),
                                         "cut": sol["cut"],
                                         "train_outlier_share": sol["train_outlier_share"],
                                         "holdout_flag_share": float(fB.mean()), "tau": sol["tau"],
                                         "seconds": time.perf_counter() - t0})
        for alg in a.algorithms:
            best = None
            for c0 in configs[alg][0]:
                F0B = pair_features(*c0["B"])
                lr0 = fit_logistic(F0B, yB)
                one_auc = auc(yB, lr0.decision_function(F0B))
                cand = (one_auc, space_name, alg, c0, None, lr0)
                if best_one is None or one_auc > best_one[0]:
                    best_one = cand
                for c1 in configs[alg][1]:
                    FB = pair_features(*c0["B"], *c1["B"])
                    lr = fit_logistic(FB, yB)
                    aB = auc(yB, lr.decision_function(FB))
                    item = (aB, space_name, alg, c0, c1, lr)
                    sym = c0["K"] == c1["K"] and c0["rule"] == c1["rule"]
                    if a.diagnostics:
                        FV = pair_features(*c0["V"], *c1["V"])
                        grid.append({"fold": fold, "space": space_name, "alg": alg,
                                     "K0": c0["K"], "rule0": rule_str(c0["rule"]),
                                     "K1": c1["K"], "rule1": rule_str(c1["rule"]),
                                     "symmetric": sym, "inner_auc": aB,
                                     "valid_auc_diagnostic": auc(yv, lr.decision_function(FV))})
                    if best is None or aB > best[0]:
                        best = item
                    if best_all is None or aB > best_all[0]:
                        best_all = item
                    if sym and (best_sym is None or aB > best_sym[0]):
                        best_sym = item
            preds[f"{space_name}|{alg}"] = _predict(best)
            if gbm_logit is not None and alg == "kmedian":
                # hybrid: GBM logit + the chosen cluster features, logistic fitted on B
                _, _, _, c0, c1, _ = best
                HB = np.column_stack([gbm_logit[0], pair_features(*c0["B"], *c1["B"])])
                HV = np.column_stack([gbm_logit[1], pair_features(*c0["V"], *c1["V"])])
                hyb = fit_logistic(HB, yB)
                preds[f"{space_name}|kmedian+gbm"] = hyb.predict_proba(HV)[:, 1]
                g = fit_logistic(gbm_logit[0][:, None], yB)  # GBM-only, same B recalibration
                preds[f"lgbm_{space_name.split('_')[1]}_A_recal"] = \
                    g.predict_proba(gbm_logit[1][:, None])[:, 1]
            picks.append(_pick_row(fold, f"{space_name}|{alg}", best, yv))
        space_secs[space_name] = time.perf_counter() - t_sp
        print(f"  fold {fold} space {space_name}: {space_secs[space_name]:.0f}s", flush=True)
    for name, item in (("cluster_selected", best_all), ("cluster_selected_symmetric", best_sym),
                       ("cluster_oneclass_selected", best_one)):
        preds[name] = _predict(item)
        picks.append(_pick_row(fold, name, item, yv))
    msg = " ".join(f"{k}={auc(yv, v):.4f}" for k, v in preds.items())
    print(f"fold {fold}: {msg} | {time.perf_counter() - t_fold:.0f}s", flush=True)
    return {"fold": fold, "valid": valid, "preds": preds, "picks": picks, "grid": grid,
            "solutions": sol_rows, "space_seconds": space_secs}


def _predict(item):
    _, _, _, c0, c1, lr = item
    F = pair_features(*c0["V"]) if c1 is None else pair_features(*c0["V"], *c1["V"])
    return lr.predict_proba(F)[:, 1]


def _pick_row(fold, name, item, yv):
    aB, space, alg, c0, c1, lr = item
    return {"fold": fold, "model": name, "space": space, "alg": alg,
            "K0": c0["K"], "rule0": rule_str(c0["rule"]),
            "K1": None if c1 is None else c1["K"],
            "rule1": None if c1 is None else rule_str(c1["rule"]),
            "inner_auc": aB, "coef": [float(v) for v in lr.coef_[0]]}


def main(a):
    t_all = time.perf_counter()
    frame = add_external_features(load_application(sample_frac=a.sample_frac))
    X, y = numeric_features(frame)
    for column in X.select_dtypes(include=[np.number]).columns:
        X[column] = X[column].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    folds = get_folds(frame, y)
    folds_hash = ensure_folds_sha256()
    run_dir = make_run_dir("p2_cluster_methods", sample_frac=a.sample_frac,
                           smoke=a.sample_frac < 1, args=a, folds_sha256=folds_hash, seed=SEED)
    print(f"run dir: {run_dir}", flush=True)
    outs = Parallel(n_jobs=a.n_jobs, backend="loky")(
        delayed(run_fold)(f, X, y, *folds[f - 1], a) for f in a.folds)

    ids = frame["SK_ID_CURR"].to_numpy()
    scored = np.zeros(len(y), bool)
    oof = {}
    fold_rows = []
    for o in outs:
        v = o["valid"]
        scored[v] = True
        for name, p in o["preds"].items():
            oof.setdefault(name, np.full(len(y), np.nan))[v] = p
            fold_rows.append({"fold": o["fold"], "model": name,
                              **calculate_metrics(y[v], p), "n_valid": len(v)})
    idx = np.flatnonzero(scored)
    oof_df = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y})
    for name, p in oof.items():
        oof_df[name] = p
    oof_df = oof_df[scored].reset_index(drop=True)
    refs = []
    if a.baseline_oof:
        base = pd.read_csv(a.baseline_oof)
        keep = [c for c in base.columns if c not in ("TARGET",)]
        oof_df = oof_df.merge(base[keep], on="SK_ID_CURR", how="left", suffixes=("", "_p1"))
        refs = [c for c in ("kmedians_K30", "dual_manifold", "fl_tuned", "lp_margin")
                if c in oof_df.columns and oof_df[c].notna().all()]
        if len(refs) == 0:
            print("WARNING: baseline OOF did not cover all scored rows; no DeLong vs p1")
    yy = oof_df["TARGET"].to_numpy()
    models = list(oof) + refs
    pooled = [{"model": m, **calculate_metrics(yy, oof_df[m].to_numpy()), "n": len(yy),
               "source": "p1" if m in refs else "p2"} for m in models]
    tests = []
    for ref in refs + ["cluster_selected_symmetric", "overlap|kmedian", "lgbm_top_AB",
                       "lgbm_all_AB", "lgbm_top_A_recal", "lgbm_all_A_recal"]:
        if ref not in oof_df.columns:
            continue
        for m in models:
            if m != ref:
                tests.append({"model": m, "reference": ref,
                              **delong_test(yy, oof_df[m].to_numpy(), oof_df[ref].to_numpy())})

    pd.DataFrame(fold_rows).to_csv(run_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(pooled).sort_values("AUROC", ascending=False).to_csv(
        run_dir / "pooled_metrics.csv", index=False)
    pd.DataFrame(tests).to_csv(run_dir / "delong.csv", index=False)
    pd.DataFrame([r for o in outs for r in o["picks"]]).to_csv(run_dir / "selected.csv", index=False)
    pd.DataFrame([r for o in outs for r in o["solutions"]]).to_csv(run_dir / "solutions.csv",
                                                                   index=False)
    if a.diagnostics:
        pd.DataFrame([r for o in outs for r in o["grid"]]).to_csv(
            run_dir / "pair_grid_diagnostic.csv.gz", index=False)
    oof_df.to_csv(run_dir / "oof_predictions.csv.gz", index=False)
    summary = {"finding": "P2 per-class clustering prototypes (objective x outlier rule x "
                          "feature space x per-class K)",
               "pilot": a.sample_frac < 1, "sample_frac": a.sample_frac, "folds": a.folds,
               "n_scored": int(len(yy)), "folds_sha256": folds_hash,
               "selection": "all choices (space, objective, K per class, outlier rule per "
                            "class, logistic) on an inner 25% holdout of outer-training rows",
               "pooled_auroc": {r["model"]: r["AUROC"] for r in pooled},
               "space_seconds": {o["fold"]: o["space_seconds"] for o in outs},
               "seconds": time.perf_counter() - t_all}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float),
                                          encoding="utf-8")
    print(pd.DataFrame(pooled).sort_values("AUROC", ascending=False)[
        ["model", "source", "AUROC", "PR-AUC", "Brier", "ECE"]].to_string(index=False))
    print(f"done in {summary['seconds']:.0f}s -> {run_dir}")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample-frac", type=float, default=0.2)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--spaces", nargs="+",
                   default=["overlap", "pca", "nca", "leaf_top", "leaf_all"])
    p.add_argument("--algorithms", nargs="+", default=["kmedian", "kcenter", "msr"])
    p.add_argument("--ks", type=int, nargs="+", default=[3, 10, 30, 60])
    p.add_argument("--counts", type=float, nargs="+", default=[0.05, 0.1, 0.2],
                   help="fixed outlier shares (cut lines)")
    p.add_argument("--fit-rows", type=int, default=3000)
    p.add_argument("--n-candidates", type=int, default=300)
    p.add_argument("--n-components", type=int, default=10)
    p.add_argument("--n-jobs", type=int, default=3)
    p.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--baseline-oof", default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse())
