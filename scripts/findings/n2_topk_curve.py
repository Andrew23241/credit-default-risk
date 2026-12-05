"""N2: top-k feature curve -- how many of the ~700 encoded columns does LightGBM need?

Protocol (pilot, non-official, results/smoke/):
  * stratified ``--sample-frac`` (default 0.2) of application_train with external features,
    fixed folds (data/processed/folds.csv), outer fold ``--fold`` (default 1);
  * E2 encoder matrices from scripts/pilots/common.encoded_fold (cached, fitted on outer-train);
  * RANKING uses outer-train rows only, and only an inner split of them: a stratified
    ``1 - inner_holdout`` part of outer-train ("inner-fit") trains the baseline LightGBM whose
    gain importance ranks the columns (stable sort; zero-gain columns keep column order).
    The validation rows never touch the ranking;
  * for k in --ks (default 5,10,20,30,50,100,200,all): baseline LightGBM refit on ALL outer-train
    rows restricted to the top-k columns, scored on the fold's validation rows; paired DeLong of
    each k vs k=all (src/metrics.delong_test);
  * honest k choice: the same top-k LightGBM is also fit on inner-fit and scored on the inner
    holdout; ``k_star_inner`` = smallest k whose inner-holdout AUROC is within --tolerance of the
    best inner AUROC. Its validation AUROC is then reported (k never chosen on validation);
  * WoE-logistic scorecard on the top-30 (F4 pilot code imported read-only: Binner, woe_map,
    raw_source; string categoricals binned on raw categories, inner 5-fold OOF WoE on outer-
    train) vs LightGBM top-30 and vs LightGBM all (``--no-woe`` to skip).

Single-fold sample numbers are noisy: a pilot, not a result. DeLong CIs ignore training
variance and the ranking's own sampling noise.

Pilot:  .venv/Scripts/python.exe scripts/findings/n2_topk_curve.py --sample-frac 0.2 --fold 1 --n-jobs 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold,  # noqa: E402
                                   load_sample, pilot_run_dir, write_summary)
from scripts.pilots import f4_interpretability_cost as f4  # noqa: E402  (read-only reuse)
from src.metrics import calculate_metrics, delong_test  # noqa: E402
from src.predict_kaggle import _features  # noqa: E402

DEFAULT_KS = "5,10,20,30,50,100,200,all"
INNER_HOLDOUT = 0.2
WOE_K = 30


def parse_ks(spec, n_features):
    """'5,10,all' -> sorted unique ints clipped to n_features; 'all' = n_features."""
    ks = set()
    for tok in str(spec).split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        ks.add(n_features if tok == "all" else min(int(tok), n_features))
    ks = sorted(k for k in ks if k >= 1)
    if n_features not in ks:
        ks.append(n_features)
    return ks


def inner_split(ytr, holdout=INNER_HOLDOUT, seed=SEED):
    """Stratified positions (into outer-train) for inner-fit / inner-holdout."""
    pos = np.arange(len(ytr))
    fit_i, hold_i = train_test_split(pos, test_size=holdout, stratify=ytr, random_state=seed)
    return np.sort(fit_i), np.sort(hold_i)


def rank_features(X, y, n_jobs=2, **lgbm_overrides):
    """Gain-importance order (desc, stable) of a baseline LightGBM fit on (X, y)."""
    model = baseline_lgbm(n_jobs=n_jobs, **lgbm_overrides)
    model.fit(X, y)
    gain = model.booster_.feature_importance(importance_type="gain").astype(np.float64)
    return np.argsort(-gain, kind="stable"), gain


def fit_predict(Xtr, ytr, Xev, n_jobs=2, **lgbm_overrides):
    start = time.perf_counter()
    model = baseline_lgbm(n_jobs=n_jobs, **lgbm_overrides)
    model.fit(Xtr, ytr)
    return model.predict_proba(Xev)[:, 1], time.perf_counter() - start


def topk_curve(Xtr, ytr, Xva, yva, order, ks, fit_i=None, hold_i=None, n_jobs=2,
               **lgbm_overrides):
    """Per k: validation preds (fit on all outer-train) and optional inner-holdout AUROC."""
    preds, rows = {}, []
    for k in ks:
        cols = np.sort(order[:k])
        p, sec = fit_predict(Xtr[:, cols], ytr, Xva[:, cols], n_jobs=n_jobs, **lgbm_overrides)
        preds[k] = p
        row = {"k": int(k), "fit_seconds": sec}
        if fit_i is not None:
            ph, _ = fit_predict(Xtr[fit_i][:, cols], ytr[fit_i], Xtr[hold_i][:, cols],
                                n_jobs=n_jobs, **lgbm_overrides)
            row["auroc_inner_holdout"] = float(roc_auc_score(ytr[hold_i], ph))
        rows.append(row)
    k_all = max(ks)
    for row in rows:
        k = row["k"]
        m = calculate_metrics(yva, preds[k])
        row.update({"auroc_valid": m["AUROC"], "pr_auc_valid": m["PR-AUC"]})
        d = delong_test(yva, preds[k], preds[k_all])
        row.update({"delta_vs_all": d["delta"], "se": d["se"], "ci95_low": d["ci_low"],
                    "ci95_high": d["ci_high"], "p_vs_all": d["p"]})
    return pd.DataFrame(rows), preds


def pick_k_inner(curve, tolerance):
    """Smallest k whose inner-holdout AUROC >= best inner AUROC - tolerance."""
    if "auroc_inner_holdout" not in curve:
        return None
    best = curve["auroc_inner_holdout"].max()
    ok = curve.loc[curve["auroc_inner_holdout"] >= best - tolerance, "k"]
    return int(ok.min())


def woe_topk(Xtr, ytr, Xva, names, top_cols, raw_tr=None, raw_va=None, seed=SEED):
    """F4-style WoE logistic scorecard on the given columns (OOF WoE on outer-train)."""
    specs, seen_raw = [], set()
    raw_cols = raw_tr if raw_tr is not None else pd.DataFrame()
    for j in top_cols:
        n = names[j]
        base = f4.raw_source(n, raw_cols) if raw_tr is not None else None
        if base is not None:
            if base in seen_raw:
                continue
            seen_raw.add(base)
            specs.append((f"raw:{base}", raw_tr[base].to_numpy(), raw_va[base].to_numpy(), True))
        else:
            specs.append((f"encoded:{n}", Xtr[:, j], Xva[:, j], False))
    start = time.perf_counter()
    binners = [f4.Binner(tr, cat) for _, tr, _, cat in specs]
    Btr = np.column_stack([b.transform(s[1]) for b, s in zip(binners, specs)])
    Bva = np.column_stack([b.transform(s[2]) for b, s in zip(binners, specs)])
    nb = [b.n_bins for b in binners]
    W_va = np.empty(Bva.shape)
    W_oof = np.empty(Btr.shape)
    for c, n_b in enumerate(nb):
        W_va[:, c] = f4.woe_map(Btr[:, c], ytr, n_b)[Bva[:, c]]
    inner = StratifiedKFold(n_splits=f4.INNER_FOLDS, shuffle=True, random_state=seed)
    for fi, hi in inner.split(Btr, ytr):
        for c, n_b in enumerate(nb):
            W_oof[hi, c] = f4.woe_map(Btr[fi, c], ytr[fi], n_b)[Btr[hi, c]]
    lr = LogisticRegression(C=f4.LR_C, penalty="l2", max_iter=2000, solver="lbfgs")
    lr.fit(W_oof, ytr)
    return lr.predict_proba(W_va)[:, 1], [s[0] for s in specs], time.perf_counter() - start


def main(argv=None):
    ap = argparse.ArgumentParser(description="N2 top-k feature curve")
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--ks", default=DEFAULT_KS)
    ap.add_argument("--inner-holdout", type=float, default=INNER_HOLDOUT)
    ap.add_argument("--tolerance", type=float, default=0.002,
                    help="inner-holdout AUROC tolerance for k_star_inner")
    ap.add_argument("--no-inner-curve", action="store_true",
                    help="skip the inner-holdout refits (halves runtime; no k_star_inner)")
    ap.add_argument("--no-woe", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    run_dir = Path(pilot_run_dir("n2_topk_curve", sample_frac=args.sample_frac, args=vars(args)))
    frame, y, splits = load_sample(args.sample_frac)
    enc = encoded_fold(frame, y, splits, fold=args.fold, sample_frac=args.sample_frac,
                       use_cache=args.sample_frac < 1.0)
    Xtr, Xva, names = enc["train"], enc["valid"], enc["names"]
    ytr, yva = y[enc["train_idx"]], y[enc["valid_idx"]]
    print(f"fold {args.fold}: train {Xtr.shape}, valid {Xva.shape}")

    fit_i, hold_i = inner_split(ytr, args.inner_holdout)
    t_rank = time.perf_counter()
    order, gain = rank_features(Xtr[fit_i], ytr[fit_i], n_jobs=args.n_jobs)
    t_rank = time.perf_counter() - t_rank
    n_pos_gain = int((gain > 0).sum())
    pd.DataFrame({"rank": np.arange(1, len(order) + 1), "feature": [names[j] for j in order],
                  "column_index": order, "gain_inner_fit": gain[order]}).to_csv(
        run_dir / "ranking_inner_fit.csv", index=False)

    ks = parse_ks(args.ks, Xtr.shape[1])
    inner = (None, None) if args.no_inner_curve else (fit_i, hold_i)
    curve, preds = topk_curve(Xtr, ytr, Xva, yva, order, ks, *inner, n_jobs=args.n_jobs)
    curve.insert(1, "k_exceeds_positive_gain", curve["k"] > n_pos_gain)
    curve.to_csv(run_dir / "topk_curve.csv", index=False)
    k_star = pick_k_inner(curve, args.tolerance)

    oof = pd.DataFrame({"SK_ID_CURR": frame["SK_ID_CURR"].to_numpy()[enc["valid_idx"]],
                        "TARGET": yva})
    for k, p in preds.items():
        oof[f"lgbm_top{k}"] = p

    woe = None
    if not args.no_woe:
        k_w = min(WOE_K, Xtr.shape[1])
        top = [int(j) for j in order[:k_w]]
        raw_X = _features(frame)
        p_woe, variables, woe_sec = woe_topk(Xtr, ytr, Xva, names, top,
                                             raw_X.iloc[enc["train_idx"]],
                                             raw_X.iloc[enc["valid_idx"]])
        oof[f"woe_oof_top{k_w}"] = p_woe
        p_l = preds[k_w] if k_w in preds else fit_predict(
            Xtr[:, np.sort(order[:k_w])], ytr, Xva[:, np.sort(order[:k_w])], n_jobs=args.n_jobs)[0]
        woe = {"k": k_w, "n_variables": len(variables), "variables": variables,
               "fit_seconds": woe_sec,
               "metrics": calculate_metrics(yva, p_woe),
               "delong_vs_lgbm_same_k": delong_test(yva, p_woe, p_l),
               "delong_vs_lgbm_all": delong_test(yva, p_woe, preds[max(ks)])}
    oof.to_csv(run_dir / "valid_predictions.csv", index=False)

    with pd.option_context("display.width", 200):
        print(curve.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    summary = {
        "finding": "N2 top-k feature curve (single fold pilot)",
        "sample_frac": args.sample_frac, "fold": args.fold, "seed": SEED,
        "n_train": int(len(ytr)), "n_valid": int(len(yva)), "n_valid_pos": int(yva.sum()),
        "n_features_all": int(Xtr.shape[1]),
        "n_inner_fit": int(len(fit_i)), "n_inner_holdout": int(len(hold_i)),
        "n_features_positive_gain_inner_fit": n_pos_gain,
        "rank_seconds": t_rank, "ks": ks, "curve": curve.to_dict(orient="records"),
        "k_star_inner": k_star, "tolerance": args.tolerance,
        "k_star_inner_valid": (curve.set_index("k").loc[k_star].to_dict()
                               if k_star is not None else None),
        "woe": woe, "top10_features": [names[j] for j in order[:10]],
        "total_seconds": time.perf_counter() - t0,
        "notes": [
            "Ranking: gain of baseline LightGBM fit on the inner-fit part of outer-train only.",
            "Each k: baseline LightGBM refit on all outer-train rows, top-k columns; DeLong vs k=all "
            "on the fold's validation rows (CIs ignore training/ranking variance).",
            "k_star_inner chosen on the inner holdout (outer-train rows), never on validation.",
            "LightGBM uses class_weight='balanced'; compare AUROC/PR-AUC with the WoE LR, not Brier.",
        ],
    }
    write_summary(run_dir, summary)
    return summary


if __name__ == "__main__":
    main()
