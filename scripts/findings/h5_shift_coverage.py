"""H5: does the test set look different? Relational-table coverage shift + reweighted AUROC.

Given an OOF prediction file (columns SK_ID_CURR, fold, y/TARGET, oof/PREDICTION or a named
model column), this script
  1. computes per-applicant coverage flags (has >=1 row) for bureau, bureau_balance (via
     bureau.SK_ID_BUREAU), previous_application, installments, POS_CASH, credit_card, for
     train and test (label-free; ID columns only; data/raw is read-only);
  2. reports AUROC and default rate of the OOF predictions in train subgroups with/without
     each table;
  3. estimates a test-reweighted AUROC: train OOF rows are importance-weighted so that the
     joint coverage-pattern mix (2^6 cells) matches test, then a weighted AUROC is computed.
     This is an ESTIMATE under the assumption that within a coverage cell P(x, y) is the same
     in train and test; it is not a test-set score.

Outputs (in the run dir): coverage.csv, subgroups.csv, patterns.csv, summary.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "smoke" / "_pilot_cache" / "h5_coverage_flags.parquet"
TABLES = {
    "bureau": "bureau.csv",
    "previous_application": "previous_application.csv",
    "installments": "installments_payments.csv",
    "pos_cash": "POS_CASH_balance.csv",
    "credit_card": "credit_card_balance.csv",
}


def coverage_flags(raw=RAW, cache=CACHE):
    """DataFrame indexed by SK_ID_CURR with split ('train'/'test') and has_<table> flags."""
    if cache is not None and Path(cache).exists():
        return pd.read_parquet(cache)
    tr = pd.read_csv(raw / "application_train.csv", usecols=["SK_ID_CURR"])
    te = pd.read_csv(raw / "application_test.csv", usecols=["SK_ID_CURR"])
    flags = pd.concat([tr.assign(split="train"), te.assign(split="test")]).set_index("SK_ID_CURR")
    for name, fname in TABLES.items():
        ids = pd.read_csv(raw / fname, usecols=["SK_ID_CURR"])["SK_ID_CURR"].unique()
        flags[f"has_{name}"] = flags.index.isin(ids)
    bur = pd.read_csv(raw / "bureau.csv", usecols=["SK_ID_CURR", "SK_ID_BUREAU"])
    bb = pd.read_csv(raw / "bureau_balance.csv", usecols=["SK_ID_BUREAU"])["SK_ID_BUREAU"].unique()
    ids = bur.loc[bur["SK_ID_BUREAU"].isin(bb), "SK_ID_CURR"].unique()
    flags["has_bureau_balance"] = flags.index.isin(ids)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(cache).with_suffix(".tmp.parquet")
        flags.to_parquet(tmp)
        tmp.replace(cache)
    return flags


def load_oof(path, model=None):
    df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_parquet(path)
    ycol = next(c for c in ("y", "TARGET", "target") if c in df.columns)
    if model:
        pcol = model
    else:
        pcol = next((c for c in ("oof", "PREDICTION", "prediction", "pred") if c in df.columns), None)
        if pcol is None:
            raise ValueError(f"pass --model; columns: {list(df.columns)}")
    out = pd.DataFrame({"SK_ID_CURR": df["SK_ID_CURR"].astype(np.int64),
                        "y": df[ycol].astype(int), "oof": df[pcol].astype(float)})
    if "fold" in df.columns:
        out["fold"] = df["fold"].to_numpy()
    return out, pcol


def _auc(y, p, w=None):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p, sample_weight=w))


def coverage_weights(train_flags, test_flags, cols):
    """Importance weights w(cell) = P_test(cell)/P_train(cell) over joint coverage patterns.

    Train rows in cells unseen in test get weight 0; test cells unseen in the train sample are
    reported as uncovered mass (their weight cannot be redistributed)."""
    key_tr = train_flags[cols].astype(int).astype(str).agg("".join, axis=1)
    key_te = test_flags[cols].astype(int).astype(str).agg("".join, axis=1)
    p_tr = key_tr.value_counts(normalize=True)
    p_te = key_te.value_counts(normalize=True)
    ratio = (p_te.reindex(p_tr.index).fillna(0.0) / p_tr)
    w = key_tr.map(ratio).to_numpy(dtype=float)
    uncovered = float(p_te[~p_te.index.isin(p_tr.index)].sum())
    patterns = pd.DataFrame({"train_share": p_tr, "test_share": p_te}).fillna(0.0)
    patterns.index.name = "pattern(" + ",".join(c.replace("has_", "") for c in cols) + ")"
    return w, uncovered, patterns


def analyse(oof, flags):
    cols = [c for c in flags.columns if c.startswith("has_")]
    test = flags[flags["split"] == "test"]
    train_all = flags[flags["split"] == "train"]
    m = oof.merge(flags[cols], left_on="SK_ID_CURR", right_index=True, how="left")
    if m[cols].isna().any().any():
        raise ValueError("OOF contains SK_ID_CURR not in application_train")
    cov = pd.DataFrame({"train_all": train_all[cols].mean(), "train_oof_sample": m[cols].mean(),
                        "test": test[cols].mean()})
    cov.index = [c.replace("has_", "") for c in cov.index]
    rows = []
    for c in cols:
        for v in (True, False):
            s = m[m[c] == v]
            rows.append({"table": c.replace("has_", ""), "has_table": v, "n": len(s),
                         "share_train_oof": len(s) / len(m),
                         "share_test": float((test[c] == v).mean()),
                         "default_rate": float(s["y"].mean()) if len(s) else np.nan,
                         "auroc": _auc(s["y"], s["oof"])})
    sub = pd.DataFrame(rows)
    overall = _auc(m["y"], m["oof"])
    res = {"n_oof": len(m), "overall_auroc": overall, "default_rate": float(m["y"].mean())}
    # single-table reweighting (marginal) and joint-pattern reweighting
    single = {}
    for c in cols:
        w, unc, _ = coverage_weights(m, test, [c])
        single[c.replace("has_", "")] = {"reweighted_auroc": _auc(m["y"], m["oof"], w),
                                         "gap_vs_overall": _auc(m["y"], m["oof"], w) - overall}
    w, unc, patterns = coverage_weights(m, test, cols)
    joint = _auc(m["y"], m["oof"], w)
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    res.update({"joint_reweighted_auroc": joint, "joint_gap_vs_overall": joint - overall,
                "joint_reweighted_default_rate": float(np.average(m["y"], weights=w)),
                "joint_effective_sample_size": ess, "test_mass_in_unseen_patterns": float(unc),
                "single_table_reweighting": single})
    if "fold" in m.columns:
        per = []
        for f, g in m.groupby("fold"):
            wf, _, _ = coverage_weights(g, test, cols)
            per.append({"fold": int(f), "auroc": _auc(g["y"], g["oof"]),
                        "joint_reweighted_auroc": _auc(g["y"], g["oof"], wf)})
        res["per_fold"] = per
    return res, cov, sub, patterns


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--model", default=None, help="prediction column if not oof/PREDICTION")
    ap.add_argument("--out", default=None, help="output dir (default: pilot_run_dir)")
    ap.add_argument("--full", action="store_true", help="mark as full-data run (output under --out)")
    a = ap.parse_args(argv)
    flags = coverage_flags()
    oof, pcol = load_oof(a.oof, a.model)
    if a.out:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    else:
        from scripts.pilots.common import pilot_run_dir
        out = Path(pilot_run_dir("findings_h5_shift_coverage", sample_frac=0.05,
                                 args={"oof": str(a.oof), "model": pcol}))
    res, cov, sub, pat = analyse(oof, flags)
    res.update({"oof_file": str(a.oof), "prediction_column": pcol,
                "note": "reweighted AUROC is an importance-weighted ESTIMATE of test AUROC under "
                        "covariate shift in coverage patterns only; not a test-set score."})
    cov.to_csv(out / "coverage.csv", index_label="table")
    sub.to_csv(out / "subgroups.csv", index=False)
    pat.to_csv(out / "patterns.csv")
    from scripts.pilots.common import write_summary
    write_summary(out, res)
    print(cov.round(4).to_string()); print(sub.round(4).to_string())
    print("output:", out)


if __name__ == "__main__":
    main()
