"""C3: model multiplicity (Rashomon effect) in approve/reject decisions.

Part A (``--part full``, analysis only, no training): official full-data R1 OOF files
(results/runs/20261205T113854Z_run_experiments_baselines/oof/*.csv; SK_ID_CURR, TARGET,
PREDICTION, fold). The Rashomon set = models whose pooled OOF AUROC is within ``--epsilon``
of the best one. Each model approves ~``--approve`` (default 80%) of applicants: the
threshold for the rows of fold k is the ``approve`` quantile of that model's predictions on
the OTHER folds (cross-fitted, label-free); rows with p <= threshold are approved.
Writes to results/findings/c3_rashomon_full/<stamp>/ (never into results/runs/).

Part B (``--part pilot``): 20% stratified sample, fold 1, cached E2 encoder matrices
(scripts/pilots/common.py). Trains the baseline LightGBM and the U1 tuned config with
``--seeds`` (default 10) seeds each, n_jobs <= 2. Only one outer fold is scored, so the
approval threshold is cross-fitted over ``--threshold-splits`` random partitions of the
validation rows (threshold for a part = quantile of the other parts' scores; label-free).
Per-seed validation predictions are saved (c3_pilot_predictions.csv).

Metrics for a set of models (decision matrix D, n x m, True = approve):
  * pairwise disagreement share for every pair; discrepancy = max pairwise share;
  * ambiguity = share of applicants whose decision is not identical across the set;
  * per-applicant SD of the percentile rank (and of the raw score) across models;
  * the same broken down by subgroup: CODE_GENDER, age band (DAYS_BIRTH as a duration ->
    years), NAME_CONTRACT_TYPE, thin file (>= 2 of EXT_SOURCE_1..3 missing, as in
    src/eda_shift.py); ``ambiguity_ratio`` = group ambiguity / overall ambiguity.

No DAYS_*-derived calendar dates. data/raw is read only (usecols). No Kaggle leaderboard.

Run:
  .venv/Scripts/python.exe scripts/findings/c3_rashomon.py --part full
  .venv/Scripts/python.exe scripts/findings/c3_rashomon.py --part pilot \
      --sample-frac 0.2 --fold 1 --n-jobs 2 --seeds 42 1 2 3 4 5 6 7 8 9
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
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

R1_OOF_DIR = ROOT / "results/runs/20261205T113854Z_run_experiments_baselines/oof"
GBM_MODELS = ("lightgbm_tuned_u1_all_features", "lightgbm_all_features",
              "xgboost_all_features", "catboost_all_features")
# Review fix: logistic regression (pooled AUROC 0.77672) is within the default epsilon of the
# best model (U1 0.78988, gap 0.01316 <= 0.015), so by definition it belongs to the epsilon
# Rashomon set. It is now a candidate; the 4-GBM set is kept as the separate "gbm_only" set.
FULL_MODELS = GBM_MODELS + ("logistic_regression_all_features",)
RAW = ROOT / "data" / "raw" / "application_train.csv"
EXT = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
GROUP_RAW_COLS = ["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH", "NAME_CONTRACT_TYPE", *EXT]
GROUP_COLUMNS = ("CODE_GENDER", "age_band", "NAME_CONTRACT_TYPE", "thin_file")
AGE_EDGES = [0, 25, 35, 45, 55, 65, 200]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]
SEED = 42


# ----------------------------------------------------------------------------- core metrics
def subgroups(df):
    """Subgroup labels from raw columns (no calendar dates; DAYS_BIRTH used as a duration)."""
    years = -pd.to_numeric(df["DAYS_BIRTH"], errors="coerce").to_numpy(dtype=float) / 365.25
    out = pd.DataFrame(index=df.index)
    out["CODE_GENDER"] = df["CODE_GENDER"].fillna("<missing>").astype(str)
    out["age_band"] = pd.cut(years, AGE_EDGES, right=False, labels=AGE_LABELS).astype(str)
    out["NAME_CONTRACT_TYPE"] = df["NAME_CONTRACT_TYPE"].fillna("<missing>").astype(str)
    miss = df[list(EXT)].isna().sum(axis=1)
    out["thin_file"] = np.where(miss >= 2, "thin", "thick")
    return out


def crossfit_approve(p, parts, approve):
    """Approve p <= quantile(approve) of the predictions in the OTHER parts (label-free)."""
    p = np.asarray(p, dtype=float)
    parts = np.asarray(parts)
    out = np.zeros(len(p), dtype=bool)
    thresholds = {}
    for k in np.unique(parts):
        m = parts == k
        other = p[~m] if (~m).any() else p
        t = float(np.quantile(other, approve))
        thresholds[k.item() if hasattr(k, "item") else k] = t
        out[m] = p[m] <= t
    return out, thresholds


def pct_rank(p):
    """Percentile rank in (0, 1], ties averaged."""
    return pd.Series(np.asarray(p, dtype=float)).rank(method="average").to_numpy() / len(p)


def pairwise_disagreement(D, names):
    rows = []
    for i, j in itertools.combinations(range(D.shape[1]), 2):
        diff = D[:, i] != D[:, j]
        rows.append({"model_a": names[i], "model_b": names[j],
                     "disagreement": float(diff.mean()), "n_disagree": int(diff.sum()),
                     "a_approves_b_rejects": int((D[:, i] & ~D[:, j]).sum()),
                     "b_approves_a_rejects": int((~D[:, i] & D[:, j]).sum())})
    return pd.DataFrame(rows, columns=["model_a", "model_b", "disagreement", "n_disagree",
                                       "a_approves_b_rejects", "b_approves_a_rejects"])


def multiplicity(D, P, y=None):
    """Set-level metrics for decisions D (n x m bool) and scores P (n x m)."""
    D = np.asarray(D, dtype=bool)
    P = np.asarray(P, dtype=float)
    n, m = D.shape
    n_approve = D.sum(axis=1)
    ambiguous = (n_approve > 0) & (n_approve < m)
    ranks = np.column_stack([pct_rank(P[:, k]) for k in range(m)])
    rank_sd = ranks.std(axis=1, ddof=1) if m > 1 else np.zeros(n)
    score_sd = P.std(axis=1, ddof=1) if m > 1 else np.zeros(n)
    pair = [float((D[:, i] != D[:, j]).mean()) for i, j in itertools.combinations(range(m), 2)]
    out = {"n": int(n), "n_models": int(m),
           "ambiguity": float(ambiguous.mean()), "n_ambiguous": int(ambiguous.sum()),
           "discrepancy": float(max(pair)) if pair else 0.0,
           "mean_pairwise_disagreement": float(np.mean(pair)) if pair else 0.0,
           "always_approved": float((n_approve == m).mean()),
           "always_rejected": float((n_approve == 0).mean()),
           "approval_rate_mean": float(D.mean()),
           "rank_sd_mean": float(rank_sd.mean()), "rank_sd_median": float(np.median(rank_sd)),
           "rank_sd_p90": float(np.quantile(rank_sd, 0.9)),
           "rank_sd_max": float(rank_sd.max()),
           "score_sd_mean": float(score_sd.mean())}
    if y is not None:
        y = np.asarray(y).astype(int)
        out["default_rate_ambiguous"] = float(y[ambiguous].mean()) if ambiguous.any() else np.nan
        out["default_rate_unambiguous"] = (float(y[~ambiguous].mean())
                                           if (~ambiguous).any() else np.nan)
    return out, ambiguous, rank_sd


def rashomon_set(aucs, epsilon):
    """Model names whose AUROC is within epsilon of the best (dict name -> auc)."""
    best = max(aucs.values())
    return [k for k, v in sorted(aucs.items(), key=lambda kv: -kv[1]) if best - v <= epsilon]


def subgroup_table(D, P, y, groups):
    """Per-subgroup multiplicity; ranks come from the whole population, then are sliced."""
    _, amb, rsd = multiplicity(D, P, y)
    overall_amb = float(amb.mean())
    rows = []
    for col in groups.columns:
        vals = groups[col].to_numpy()
        for g in sorted(set(vals)):
            msk = vals == g
            pair = [float((D[msk, i] != D[msk, j]).mean())
                    for i, j in itertools.combinations(range(D.shape[1]), 2)]
            yg = np.asarray(y)[msk].astype(int)
            rows.append({"attribute": col, "group": str(g), "n": int(msk.sum()),
                         "default_rate": float(yg.mean()),
                         "approval_rate_mean": float(D[msk].mean()),
                         "ambiguity": float(amb[msk].mean()),
                         "n_ambiguous": int(amb[msk].sum()),
                         "ambiguity_ratio": (float(amb[msk].mean() / overall_amb)
                                             if overall_amb > 0 else np.nan),
                         "discrepancy": float(max(pair)) if pair else 0.0,
                         "mean_pairwise_disagreement": float(np.mean(pair)) if pair else 0.0,
                         "rank_sd_mean": float(rsd[msk].mean()),
                         "rank_sd_p90": float(np.quantile(rsd[msk], 0.9))})
    return pd.DataFrame(rows)



def analyse_set(label, D, P, y, names, groups, aucs=None):
    """Return (summary dict, pairwise df, subgroup df) for one model set."""
    summ, amb, rsd = multiplicity(D, P, y)
    summ = {"set": label, "models": list(names), **summ}
    if aucs is not None:
        a = np.array([aucs[n] for n in names], dtype=float)
        summ.update({"auroc_mean": float(a.mean()),
                     "auroc_sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                     "auroc_range": float(a.max() - a.min())})
    pw = pairwise_disagreement(D, names)
    pw.insert(0, "set", label)
    sg = subgroup_table(D, P, y, groups)
    sg.insert(0, "set", label)
    return summ, pw, sg, amb, rsd


# ----------------------------------------------------------------------------- IO helpers
def findings_dir(key, root=ROOT / "results" / "findings"):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = Path(root) / key / stamp
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def load_full_oofs(oof_dir, models):
    merged = None
    for name in models:
        df = pd.read_csv(Path(oof_dir) / f"{name}.csv")
        df = df[["SK_ID_CURR", "TARGET", "fold", "PREDICTION"]].rename(
            columns={"PREDICTION": name, "TARGET": f"TARGET_{name}", "fold": f"fold_{name}"})
        merged = df if merged is None else merged.merge(df, on="SK_ID_CURR", how="inner",
                                                        validate="one_to_one")
    first = models[0]
    for name in models[1:]:
        if not (merged[f"TARGET_{name}"] == merged[f"TARGET_{first}"]).all():
            raise ValueError(f"TARGET mismatch between {first} and {name}")
        if not (merged[f"fold_{name}"] == merged[f"fold_{first}"]).all():
            raise ValueError(f"fold mismatch between {first} and {name}")
    out = merged[["SK_ID_CURR"] + list(models)].copy()
    out["TARGET"] = merged[f"TARGET_{first}"].astype(int).to_numpy()
    out["fold"] = merged[f"fold_{first}"].astype(int).to_numpy()
    return out


def run_sets(sets, P_all, names_all, parts, y, groups, approve, aucs):
    D_all = np.column_stack([crossfit_approve(P_all[:, k], parts, approve)[0]
                             for k in range(P_all.shape[1])])
    idx = {n: k for k, n in enumerate(names_all)}
    summaries, pws, sgs, per_row = [], [], [], {}
    for label, names in sets.items():
        if len(names) < 2:
            continue
        cols = [idx[n] for n in names]
        s, pw, sg, amb, rsd = analyse_set(label, D_all[:, cols], P_all[:, cols], y, names,
                                          groups, aucs)
        summaries.append(s)
        pws.append(pw)
        sgs.append(sg)
        per_row[f"ambiguous__{label}"] = amb
        per_row[f"rank_sd__{label}"] = rsd
    return (D_all, summaries, pd.concat(pws, ignore_index=True),
            pd.concat(sgs, ignore_index=True), per_row)


# ----------------------------------------------------------------------------- part A
def part_full(args):
    t0 = time.perf_counter()
    models = list(args.models)
    oof = load_full_oofs(args.oof_dir, models)
    raw = pd.read_csv(args.raw, usecols=GROUP_RAW_COLS)
    oof = oof.merge(raw, on="SK_ID_CURR", how="left", validate="one_to_one")
    if oof["DAYS_BIRTH"].isna().any():
        raise ValueError("OOF ids missing from application_train")
    y = oof["TARGET"].to_numpy()
    groups = subgroups(oof)
    aucs = {m: float(roc_auc_score(y, oof[m])) for m in models}
    rset = rashomon_set(aucs, args.epsilon)
    rset_tight = rashomon_set(aucs, args.epsilon_tight)
    sets = {"rashomon_eps": rset, "rashomon_eps_tight": rset_tight, "all_given": models}
    if all(m in models for m in GBM_MODELS):
        sets["gbm_only"] = list(GBM_MODELS)
    for a, b in itertools.combinations(models, 2):
        sets[f"pair__{a}__vs__{b}"] = [a, b]
    P = oof[models].to_numpy(dtype=float)
    out = findings_dir("c3_rashomon_full", args.out_root)
    D, summ, pw, sg, per_row = run_sets(sets, P, models, oof["fold"].to_numpy(), y, groups,
                                        args.approve, aucs)
    pd.DataFrame(summ).to_csv(out / "c3_full_sets.csv", index=False)
    pw.to_csv(out / "c3_full_pairwise.csv", index=False)
    sg.to_csv(out / "c3_full_subgroups.csv", index=False)
    rows = pd.DataFrame({"SK_ID_CURR": oof["SK_ID_CURR"], "TARGET": y, "fold": oof["fold"],
                         **{f"approve__{m}": D[:, k] for k, m in enumerate(models)},
                         **{k: v for k, v in per_row.items()
                            if "__pair__" not in k}})
    rows.to_csv(out / "c3_full_per_applicant.csv", index=False)
    write_json(out / "summary.json", {
        "part": "full", "oof_dir": str(args.oof_dir), "approve": args.approve,
        "epsilon": args.epsilon, "pooled_auroc": aucs, "rashomon_set": rset,
        "epsilon_tight": args.epsilon_tight, "rashomon_set_tight": rset_tight,
        "mean_prediction": {m: float(oof[m].mean()) for m in models},
        "caveats": [
            "score_sd_* mixes probability scales: lightgbm_all_features and "
            "logistic_regression_all_features are not calibrated to the base rate (see "
            "mean_prediction), so score_sd is not comparable across sets; use rank_sd and the "
            "decision metrics (thresholds are per-model quantiles, scale-invariant).",
            "Rashomon membership is decided on pooled OOF AUROC of the same rows that are "
            "analysed, and the candidate list is limited to the R1 models; epsilon values are "
            "analyst choices, so report the tight/default/gbm_only sets side by side.",
            "Ambiguity grows with the number of models in a set; compare sets of equal size."],
        "threshold": "cross-fitted per outer fold: quantile of the other 4 folds' predictions",
        "sets": summ, "total_seconds": time.perf_counter() - t0, "out": str(out)})
    print(pd.DataFrame(summ)[["set", "n_models", "ambiguity", "discrepancy",
                              "mean_pairwise_disagreement", "rank_sd_mean"]].to_string())
    print("out:", out)
    return out


# ----------------------------------------------------------------------------- part B
def part_pilot(args):
    from scripts.pilots.common import (baseline_lgbm, encoded_fold, load_sample,
                                       pilot_run_dir, write_summary)
    from src.traditional_models import tuned_lightgbm

    if args.n_jobs > 2:
        raise SystemExit("--n-jobs must be <= 2 while other jobs are running")
    t0 = time.perf_counter()
    run_dir = Path(pilot_run_dir("c3_rashomon", sample_frac=args.sample_frac, args=vars(args)))
    frame, y, splits = load_sample(args.sample_frac)
    data = encoded_fold(frame, y, splits, fold=args.fold, sample_frac=args.sample_frac)
    tr, va = data["train_idx"], data["valid_idx"]
    ytr, yva = y[tr], y[va]
    vframe = frame.iloc[va].reset_index(drop=True)
    groups = subgroups(vframe)
    families = [f for f in ("baseline_lgbm", "u1_tuned_lgbm") if f in args.families]
    preds = pd.DataFrame({"SK_ID_CURR": vframe["SK_ID_CURR"].to_numpy(), "TARGET": yva})
    info_rows = []
    for seed in args.seeds:
        for fam in families:
            t = time.perf_counter()
            if fam == "baseline_lgbm":
                model = baseline_lgbm(n_jobs=args.n_jobs, random_state=seed)
            else:
                model = tuned_lightgbm(random_state=seed, fold=args.fold, n_jobs=args.n_jobs)
                if args.max_estimators:
                    model.set_params(max_estimators=args.max_estimators)
            model.fit(data["train"], ytr)
            p = model.predict_proba(data["valid"])[:, 1]
            name = f"{fam}__seed{seed}"
            preds[name] = p
            fi = getattr(model, "fit_info_", {}) or {}
            info_rows.append({"model": name, "family": fam, "seed": seed,
                              "auroc": float(roc_auc_score(yva, p)),
                              "refit_n_estimators": fi.get("refit_n_estimators"),
                              "fit_seconds": time.perf_counter() - t})
            print(info_rows[-1], flush=True)
            preds.to_csv(run_dir / "c3_pilot_predictions.csv", index=False)  # incremental
    per_seed = pd.DataFrame(info_rows)
    per_seed.to_csv(run_dir / "c3_pilot_per_seed.csv", index=False)
    aucs = dict(zip(per_seed["model"], per_seed["auroc"]))
    names_all = list(per_seed["model"])
    sets = {fam: [n for n in names_all if n.startswith(fam + "__")] for fam in families}
    if len(families) == 2:
        sets["both_families"] = names_all
    rng = np.random.default_rng(SEED)
    parts = rng.integers(0, args.threshold_splits, size=len(va))
    P = preds[names_all].to_numpy(dtype=float)
    D, summ, pw, sg, per_row = run_sets(sets, P, names_all, parts, yva, groups,
                                        args.approve, aucs)
    pd.DataFrame(summ).to_csv(run_dir / "c3_pilot_sets.csv", index=False)
    pw.to_csv(run_dir / "c3_pilot_pairwise.csv", index=False)
    sg.to_csv(run_dir / "c3_pilot_subgroups.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": preds["SK_ID_CURR"], "TARGET": yva, "threshold_part": parts,
                  **{f"approve__{n}": D[:, k] for k, n in enumerate(names_all)},
                  **per_row}).to_csv(run_dir / "c3_pilot_per_applicant.csv", index=False)
    write_summary(run_dir, {
        "part": "pilot", "sample_frac": args.sample_frac, "fold": args.fold,
        "seeds": args.seeds, "approve": args.approve, "n_valid": int(len(va)),
        "threshold": f"cross-fitted over {args.threshold_splits} random parts of the "
                     "validation rows (quantile of the other parts' scores, label-free)",
        "sets": summ, "total_seconds": time.perf_counter() - t0, "run_dir": str(run_dir),
        "caveat": "pilot (20% sample, fold 1, app+external features only), not a final result"})
    return run_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("full", "pilot"), required=True)
    ap.add_argument("--approve", type=float, default=0.8)
    # part A
    ap.add_argument("--oof-dir", default=str(R1_OOF_DIR))
    ap.add_argument("--models", nargs="+", default=list(FULL_MODELS))
    ap.add_argument("--epsilon", type=float, default=0.015,
                    help="Rashomon tolerance on pooled OOF AUROC (0.015 covers U1..LR)")
    ap.add_argument("--epsilon-tight", type=float, default=0.006,
                    help="second, tighter Rashomon tolerance (sensitivity)")
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out-root", default=str(ROOT / "results" / "findings"))
    # part B
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    ap.add_argument("--families", nargs="+", default=["baseline_lgbm", "u1_tuned_lgbm"])
    ap.add_argument("--threshold-splits", type=int, default=5)
    ap.add_argument("--max-estimators", type=int, default=0,
                    help="smoke only: cap U1 max_estimators (0 = U1 default)")
    args = ap.parse_args(argv)
    return part_full(args) if args.part == "full" else part_pilot(args)


if __name__ == "__main__":
    main()
