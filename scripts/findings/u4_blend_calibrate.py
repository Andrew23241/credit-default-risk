"""U4 (ideas 2+4): cross-fitted OOF blend + cross-fitted recalibration.

Inputs are existing OOF files (SK_ID_CURR, fold, TARGET or y, one or more score columns;
a single ``PREDICTION`` column is renamed to the file stem). Columns ending in
``__oof_ecdf`` are ignored. Files are inner-joined on SK_ID_CURR; TARGET and fold must agree.

Blend (per outer fold k): non-negative weights summing to 1 over rank-normalised (default)
or logit scores, chosen by maximising pooled AUROC on the OTHER folds' OOF rows only
(random simplex search + vertices + equal weights, deterministic seed). Fold-k rows are
then scored with those weights, so the blend OOF AUROC is honest. An equal-weight blend
(no fitting) and DeLong tests vs the best single model are reported.

Recalibration: Platt (logistic on logit(score)) and isotonic, each fitted on the other
folds' blended OOF and applied to fold k. Reports AUROC, Brier, ECE10, mean prediction.

Final test weights/calibrator are fitted on all folds' OOF; blended test predictions are
written only when --test files are given. Nothing is uploaded; the Kaggle leaderboard is
never used here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import delong_test, expected_calibration_error  # noqa: E402
from src.results_log import make_run_dir  # noqa: E402

SEED = 42
EPS = 1e-6


def _score_columns(df):
    skip = {"SK_ID_CURR", "fold", "TARGET", "y"}
    return [c for c in df.columns if c not in skip and not c.endswith("__oof_ecdf")]


def load_oof(paths):
    merged = None
    for path in paths:
        path = Path(path)
        df = pd.read_csv(path)
        if "y" in df.columns and "TARGET" not in df.columns:
            df = df.rename(columns={"y": "TARGET"})
        if "PREDICTION" in df.columns:
            df = df.rename(columns={"PREDICTION": path.stem})
        cols = _score_columns(df)
        df = df[["SK_ID_CURR", "fold", "TARGET", *cols]]
        if merged is None:
            merged = df
            continue
        dup = set(cols) & set(merged.columns)
        if dup:
            df = df.rename(columns={c: f"{path.stem}__{c}" for c in dup})
        m = merged.merge(df, on="SK_ID_CURR", suffixes=("", "_r"), how="inner")
        if not (m["TARGET"].astype(int) == m["TARGET_r"].astype(int)).all():
            raise ValueError(f"TARGET mismatch with {path}")
        if not (m["fold"].astype(int) == m["fold_r"].astype(int)).all():
            raise ValueError(f"fold mismatch with {path} (different folds?)")
        merged = m.drop(columns=["TARGET_r", "fold_r"])
    merged["TARGET"] = merged["TARGET"].astype(int)
    merged["fold"] = merged["fold"].astype(int)
    return merged.sort_values("SK_ID_CURR").reset_index(drop=True)


def load_test(paths, models):
    merged = None
    for path in paths:
        path = Path(path)
        df = pd.read_csv(path)
        if "PREDICTION" in df.columns:
            df = df.rename(columns={"PREDICTION": path.stem})
        df = df[["SK_ID_CURR", *[c for c in _score_columns(df)]]]
        if merged is not None:
            dup = set(df.columns) & set(merged.columns) - {"SK_ID_CURR"}
            df = df.rename(columns={c: f"{path.stem}__{c}" for c in dup})
            merged = merged.merge(df, on="SK_ID_CURR", how="inner")
        else:
            merged = df
    missing = [m for m in models if m not in merged.columns]
    if missing:
        raise ValueError(f"test files lack model columns {missing}")
    return merged


def transform(P, space):
    """Column-wise score transform (label-free)."""
    if space == "rank":
        return np.column_stack([rankdata(c) / len(c) for c in P.T])
    q = np.clip(P, EPS, 1 - EPS)
    return np.log(q / (1 - q))


def candidate_weights(m, n_random, rng):
    cands = [np.eye(m)[i] for i in range(m)] + [np.full(m, 1.0 / m)]
    if m > 1:
        cands += list(rng.dirichlet(np.ones(m), size=n_random))
        cands += list(rng.dirichlet(np.full(m, 0.3), size=n_random))  # sparse corners
    return np.asarray(cands)


def fit_weights(S, y, cands):
    best, best_auc = None, -1.0
    for w in cands:
        auc = roc_auc_score(y, S @ w)
        if auc > best_auc:
            best, best_auc = w, auc
    # local refinement around the best candidate
    rng = np.random.default_rng(SEED)
    for scale in (0.1, 0.03, 0.01):
        for _ in range(100):
            w = np.clip(best + rng.normal(0, scale, size=best.size), 0, None)
            if w.sum() == 0:
                continue
            w = w / w.sum()
            auc = roc_auc_score(y, S @ w)
            if auc > best_auc:
                best, best_auc = w, auc
    return best, best_auc


def _logit(p):
    q = np.clip(p, EPS, 1 - EPS)
    return np.log(q / (1 - q))


def to_unit(score, space):
    """Map a blended score into (0,1) so it can be calibrated / scored by Brier."""
    if space == "rank":
        return np.clip(score, EPS, 1 - EPS)
    return 1.0 / (1.0 + np.exp(-score))


def fit_calibrator(kind, s, y):
    if kind == "platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(s)[:, None], y)
        return lambda x: lr.predict_proba(_logit(x)[:, None])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(s, y)
    return iso.predict


def metrics(y, p, folds):
    per_fold = [roc_auc_score(y[folds == k], p[folds == k]) for k in np.unique(folds)]
    return {"auroc_pooled": float(roc_auc_score(y, p)),
            "auroc_fold_mean": float(np.mean(per_fold)),
            "auroc_fold_std": float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else 0.0,
            "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
            "ece10": expected_calibration_error(y, np.clip(p, 0, 1), 10),
            "mean_pred": float(np.mean(p)), "default_rate": float(np.mean(y))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--models", nargs="*", default=None, help="subset of score columns")
    ap.add_argument("--space", choices=["rank", "logit"], default="rank")
    ap.add_argument("--n-random", type=int, default=1000)
    ap.add_argument("--sample-frac", type=float, default=0.2,
                    help="only labels the run dir (smoke vs official)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    df = load_oof(args.oof)
    models = args.models or _score_columns(df)
    y = df["TARGET"].to_numpy()
    folds = df["fold"].to_numpy()
    P = df[models].to_numpy(dtype=np.float64)
    S = transform(P, args.space)
    rng = np.random.default_rng(SEED)
    cands = candidate_weights(len(models), args.n_random, rng)

    run_dir = make_run_dir("u4_blend_calibrate", sample_frac=args.sample_frac,
                           smoke=args.smoke, args=vars(args), seed=SEED)

    single = {m: metrics(y, to_unit(S[:, i], args.space) if args.space == "logit" else P[:, i],
                         folds) for i, m in enumerate(models)}
    best_model = max(single, key=lambda m: single[m]["auroc_pooled"])

    blend = np.zeros(len(y))
    weight_rows = []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        w, inner_auc = fit_weights(S[tr], y[tr], cands)
        blend[te] = S[te] @ w
        weight_rows.append({"fold": int(k), "inner_auroc": inner_auc,
                            **{m: float(v) for m, v in zip(models, w)}})
    equal = S @ np.full(len(models), 1.0 / len(models))

    blend_u = to_unit(blend, args.space)
    equal_u = to_unit(equal, args.space)
    best_p = P[:, models.index(best_model)]

    calibrated = {}
    for kind in ("platt", "isotonic"):
        out = np.zeros(len(y))
        for k in np.unique(folds):
            tr, te = folds != k, folds == k
            out[te] = fit_calibrator(kind, blend_u[tr], y[tr])(blend_u[te])
        calibrated[kind] = out
    best_platt = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        best_platt[te] = fit_calibrator("platt", best_p[tr], y[tr])(best_p[te])

    w_all, auc_all = fit_weights(S, y, cands)
    weights = pd.DataFrame(weight_rows + [{"fold": "all", "inner_auroc": auc_all,
                                           **{m: float(v) for m, v in zip(models, w_all)}}])
    weights.to_csv(run_dir / "blend_weights.csv", index=False)

    summary = {
        "inputs": args.oof, "space": args.space, "n_rows": int(len(y)), "models": models,
        "best_single_model": best_model,
        "single_models": single,
        "blend_crossfit": metrics(y, blend_u, folds),
        "blend_equal": metrics(y, equal_u, folds),
        "delong_blend_vs_best": delong_test(y, blend_u, best_p),
        "delong_equal_vs_best": delong_test(y, equal_u, best_p),
        "calibration": {"best_single_raw": metrics(y, best_p, folds),
                        "best_single_platt": metrics(y, best_platt, folds),
                        "blend_platt": metrics(y, calibrated["platt"], folds),
                        "blend_isotonic": metrics(y, calibrated["isotonic"], folds)},
        "notes": ["Blend weights per fold fitted on other folds only; 'all' row = test weights.",
                  "Best single model chosen on pooled OOF (favours the single model).",
                  "Rank-space blend is not a probability; Brier/ECE of blend_crossfit raw "
                  "is not meaningful, use the Platt/isotonic rows.",
                  "Pooled AUROC mixes per-fold weight vectors; auroc_fold_mean is the cleaner number."],
    }
    pd.DataFrame({"SK_ID_CURR": df["SK_ID_CURR"], "fold": folds, "TARGET": y,
                  "blend_crossfit": blend_u, "blend_equal": equal_u,
                  "blend_platt": calibrated["platt"], "blend_isotonic": calibrated["isotonic"],
                  f"{best_model}_platt": best_platt}).to_csv(run_dir / "blend_oof.csv", index=False)

    if args.test:
        T = load_test(args.test, models)
        St = transform(T[models].to_numpy(dtype=np.float64), args.space)
        bt = to_unit(St @ w_all, args.space)
        b_all = to_unit(S @ w_all, args.space)
        platt = fit_calibrator("platt", b_all, y)
        pd.DataFrame({"SK_ID_CURR": T["SK_ID_CURR"], "blend": bt,
                      "TARGET": platt(bt)}).to_csv(run_dir / "blend_test_predictions.csv",
                                                   index=False)
        summary["test_rows"] = int(len(T))
        summary["notes"].append("Test TARGET = Platt fitted on all-fold OOF blend; "
                                "rank space ranks test within itself. Not uploaded.")

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                          encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("best_single_model", "blend_crossfit",
                                               "blend_equal", "delong_blend_vs_best",
                                               "calibration")}, indent=2, default=float))
    print("run_dir", run_dir)
    return summary


if __name__ == "__main__":
    main()
