"""H7 fairness check on OOF predictions (+ optional pilot: LightGBM without CODE_GENDER).

Part A (any OOF file): per subgroup of CODE_GENDER, age band (DAYS_BIRTH -> years only),
NAME_CONTRACT_TYPE and NAME_EDUCATION_TYPE report n, default rate, AUROC with a stratified
bootstrap 95% CI, and, at ONE global threshold approving ``--approve`` (default 80%) of all
OOF rows (lowest predicted risk approved): approval rate, default rate among approved,
TPR (defaulters rejected) and FPR (non-defaulters rejected). Gaps vs the best/worst group
are given as max-min across groups (equal-opportunity gap = TPR range).

Part B (``--pilot-gender``): retrain baseline LightGBM on the 20% sample, fold 1, with and
without gender information, DeLong test. "Without" sets CODE_GENDER to a constant before
the fold encoder is refitted, which removes it from every derived feature (gender cohort
target mean, group mean/diff keys) while keeping education/income cohort features.

application_train.csv is read only (usecols). No calendar dates are derived.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "pilots"))

GROUP_COLUMNS = ("CODE_GENDER", "age_band", "NAME_CONTRACT_TYPE", "NAME_EDUCATION_TYPE")
AGE_EDGES = [0, 25, 35, 45, 55, 65, 200]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]


def age_band(days_birth):
    years = -np.asarray(days_birth, dtype=float) / 365.25
    return pd.cut(years, AGE_EDGES, right=False, labels=AGE_LABELS).astype(str)


def global_threshold(p, approve):
    """Score threshold: rows with p <= t are approved; ~``approve`` share of rows."""
    return float(np.quantile(np.asarray(p, dtype=float), approve))


def bootstrap_auc_ci(y, p, n_boot=200, seed=42):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def group_table(y, p, groups, threshold, n_boot=200, seed=42):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    approved = p <= threshold
    rows = []
    for column, values in groups.items():
        values = pd.Series(values).fillna("<missing>").astype(str).to_numpy()
        for g in sorted(set(values)):
            m = values == g
            yg, pg, ag = y[m], p[m], approved[m]
            two = 0 < yg.sum() < len(yg)
            lo, hi = bootstrap_auc_ci(yg, pg, n_boot, seed) if two else (np.nan, np.nan)
            pos, neg = yg == 1, yg == 0
            rows.append({
                "attribute": column, "group": g, "n": int(m.sum()),
                "n_default": int(yg.sum()), "default_rate": float(yg.mean()),
                "auroc": float(roc_auc_score(yg, pg)) if two else np.nan,
                "auroc_ci_low": lo, "auroc_ci_high": hi,
                "approval_rate": float(ag.mean()),
                "default_rate_approved": float(yg[ag].mean()) if ag.any() else np.nan,
                "tpr_reject_defaulters": float((~ag[pos]).mean()) if pos.any() else np.nan,
                "fpr_reject_nondefaulters": float((~ag[neg]).mean()) if neg.any() else np.nan,
            })
    return pd.DataFrame(rows)


def gap_table(table, min_n=100):
    rows = []
    for column, sub in table[table["n"] >= min_n].groupby("attribute", sort=False):
        row = {"attribute": column, "groups_used": len(sub), "min_n": min_n}
        for metric in ("auroc", "approval_rate", "default_rate_approved",
                       "tpr_reject_defaulters", "fpr_reject_nondefaulters"):
            row[f"{metric}_gap"] = float(sub[metric].max() - sub[metric].min())
        rows.append(row)
    return pd.DataFrame(rows)


def load_oof(path, id_col, y_col, p_col):
    oof = pd.read_csv(path)
    return pd.DataFrame({"SK_ID_CURR": oof[id_col].astype(np.int64),
                         "y": oof[y_col].astype(int), "p": oof[p_col].astype(float)})


def attach_groups(oof, raw_path):
    raw = pd.read_csv(raw_path, usecols=["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH",
                                         "NAME_CONTRACT_TYPE", "NAME_EDUCATION_TYPE"])
    merged = oof.merge(raw, on="SK_ID_CURR", how="left", validate="one_to_one")
    if merged["DAYS_BIRTH"].isna().any():
        raise ValueError("OOF ids missing from application_train")
    merged["age_band"] = age_band(merged["DAYS_BIRTH"])
    return merged


def pilot_gender(n_jobs, sample_frac=0.2, fold=1):
    import common  # scripts/pilots/common.py
    from src.metrics import delong_test

    frame, y, splits = common.load_sample(sample_frac)
    with_g = common.encoded_fold(frame, y, splits, fold, sample_frac)
    no_gender = frame.copy()
    no_gender["CODE_GENDER"] = "NA"
    without = common.encoded_fold(no_gender, y, splits, fold, sample_frac, use_cache=False)
    ytr, yva = y[with_g["train_idx"]], y[with_g["valid_idx"]]
    preds = {}
    for name, d in (("with_gender", with_g), ("without_gender", without)):
        model = common.baseline_lgbm(n_jobs=n_jobs).fit(d["train"], ytr)
        preds[name] = model.predict_proba(d["valid"])[:, 1]
    test = delong_test(yva, preds["with_gender"], preds["without_gender"])
    return {"sample_frac": sample_frac, "fold": fold, "n_valid": int(len(yva)),
            "n_features_with": len(with_g["names"]), "n_features_without": len(without["names"]),
            "auc_with_gender": test["auc1"], "auc_without_gender": test["auc2"],
            "delta_with_minus_without": test["delta"], "delong_se": test["se"],
            "delong_p": test["p"], "delta_ci_low": test["ci_low"], "delta_ci_high": test["ci_high"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--id-col", default="SK_ID_CURR")
    ap.add_argument("--y-col", default="TARGET")
    ap.add_argument("--p-col", default="PREDICTION")
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "application_train.csv"))
    ap.add_argument("--approve", type=float, default=0.8)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--pilot-gender", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--full", action="store_true", help="write to results/runs (official)")
    args = ap.parse_args(argv)

    import common
    if args.full:
        from src.results_log import make_run_dir
        from src.folds import ensure_folds_sha256
        run_dir = make_run_dir("findings_h7_fairness", sample_frac=1.0, smoke=False,
                               args=vars(args), folds_sha256=ensure_folds_sha256(), seed=common.SEED)
    else:
        run_dir = common.pilot_run_dir("h7_fairness", args=vars(args))
    run_dir = Path(run_dir)

    data = attach_groups(load_oof(args.oof, args.id_col, args.y_col, args.p_col), args.raw)
    t = global_threshold(data["p"], args.approve)
    groups = {c: data[c] for c in GROUP_COLUMNS}
    table = group_table(data["y"], data["p"], groups, t, args.n_boot)
    table.to_csv(run_dir / "h7_subgroups.csv", index=False)
    gaps = gap_table(table)
    gaps.to_csv(run_dir / "h7_gaps.csv", index=False)
    approved = data["p"] <= t
    summary = {"oof": args.oof, "n": int(len(data)), "threshold": t,
               "overall_auroc": float(roc_auc_score(data["y"], data["p"])),
               "approval_rate": float(approved.mean()),
               "default_rate_approved": float(data["y"][approved].mean()),
               "gaps": gaps.to_dict(orient="records")}
    if args.pilot_gender:
        summary["pilot_no_gender"] = pilot_gender(args.n_jobs)
    common.write_summary(run_dir, summary)
    print(table.to_string(index=False))
    print("run_dir:", run_dir)


if __name__ == "__main__":
    main()
