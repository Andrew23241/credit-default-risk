"""Finding C4: confident learning, i.e. likely label errors (Northcutt et al., 2021).

Two parts:

pilot (default): 20% stratified sample, outer fold 1 (fixed folds). Inside the outer-TRAIN rows
  only, a 5-fold inner CV with the project's baseline LightGBM gives out-of-fold probabilities.
  Per-class thresholds t_j = mean self-confidence P(class j) over rows labelled j. A row is
  counted in the confident joint at (given label i, confident class j) where j is the
  argmax over classes whose probability reaches their threshold. Off-diagonal entries are
  likely label issues: y=1 rows whose confident class is 0 (very low p) and y=0 rows whose
  confident class is 1 (very high p).
  Method "prune_by_noise_rate" instead keeps, per (i, j), the top round(C_cal[i, j]) rows of
  label i ranked by margin P_j - P_i (calibrated confident joint).
  Then the model is retrained on outer-train rows with flagged rows dropped / relabelled /
  down-weighted (plus a random-drop control of the same size) and scored on the untouched
  validation fold with its real labels; paired DeLong vs the baseline trained on all rows.
  The validation fold is never seen by the flagging step.

full: descriptive only. The same flagging rule is applied to an official full-data OOF file
  (default: U1 tuned LightGBM, R1 run) to report the share of rows that would be flagged, with
  profiles. No training. Output: results/findings/c4_confident_learning_full/<stamp>/.

cleanlab is not a dependency: if it is installed, its find_label_issues count is reported
alongside as a cross-check; the decisions use the direct implementation below.

Caveats: baseline LightGBM uses class_weight="balanced", so probabilities are not calibrated;
the per-class thresholds adapt to that (they are relative), but flagged rows are "label
disagrees with model", not proven errors. Defaults in credit data are partly random, so a
y=1 row with low p may be bad luck rather than a wrong label.

Run:
  .venv/Scripts/python.exe scripts/findings/c4_confident_learning.py --mode pilot \
      --sample-frac 0.2 --fold 1 --n-jobs 2
  .venv/Scripts/python.exe scripts/findings/c4_confident_learning.py --mode full
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.pilots.common import ROOT, SEED  # noqa: E402
from src.metrics import delong_test  # noqa: E402

DEFAULT_OOF = ROOT / "results/runs/20261205T113854Z_run_experiments_baselines/oof/lightgbm_tuned_u1_all_features.csv"
RAW_TRAIN = ROOT / "data" / "raw" / "application_train.csv"
FULL_OUT = ROOT / "results" / "findings" / "c4_confident_learning_full"

NUM_PROFILE = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
               "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_BIRTH", "DAYS_EMPLOYED"]
CAT_PROFILE = ["CODE_GENDER", "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
               "FLAG_OWN_CAR", "FLAG_OWN_REALTY"]
DAYS_EMPLOYED_SENTINEL = 365243
GROUPS = ["flag_y1_lowp", "flag_y0_highp", "clean_y1", "clean_y0"]


# ---------------------------------------------------------------- confident learning core
def prob_matrix(p1):
    p1 = np.clip(np.asarray(p1, dtype=np.float64), 0.0, 1.0)
    return np.column_stack([1.0 - p1, p1])


def per_class_thresholds(y, probs):
    """t_j = mean P(class j) over rows whose given label is j."""
    y = np.asarray(y).astype(int)
    return np.array([probs[y == j, j].mean() for j in range(probs.shape[1])])


def confident_joint(y, p1):
    """Return (C, thresholds, j_hat). j_hat = -1 when no class reaches its threshold."""
    y = np.asarray(y).astype(int)
    probs = prob_matrix(p1)
    t = per_class_thresholds(y, probs)
    above = probs >= t[None, :]
    masked = np.where(above, probs, -np.inf)
    j_hat = np.where(above.any(axis=1), masked.argmax(axis=1), -1)
    k = probs.shape[1]
    C = np.zeros((k, k), dtype=np.int64)
    ok = j_hat >= 0
    np.add.at(C, (y[ok], j_hat[ok]), 1)
    return C, t, j_hat


def calibrate_joint(C, y):
    """Row-normalise C to the observed class counts (Northcutt et al., eq. 2)."""
    y = np.asarray(y).astype(int)
    n_i = np.bincount(y, minlength=C.shape[0]).astype(float)
    row = C.sum(axis=1, keepdims=True).astype(float)
    row[row == 0] = 1.0
    return C / row * n_i[:, None]


def find_label_issues(y, p1, method="confident_joint"):
    """Boolean mask of likely label issues plus diagnostics.

    method="confident_joint": off-diagonal rows of the confident joint.
    method="prune_by_noise_rate": per (i, j != i) keep the round(C_cal[i, j]) rows with
    given label i and largest margin P_j - P_i.
    """
    y = np.asarray(y).astype(int)
    probs = prob_matrix(p1)
    C, t, j_hat = confident_joint(y, p1)
    if method == "confident_joint":
        mask = (j_hat >= 0) & (j_hat != y)
    elif method == "prune_by_noise_rate":
        C_cal = calibrate_joint(C, y)
        mask = np.zeros(len(y), dtype=bool)
        for i in range(C.shape[0]):
            for j in range(C.shape[0]):
                if i == j:
                    continue
                n_ij = int(round(C_cal[i, j]))
                idx = np.flatnonzero(y == i)
                if n_ij <= 0 or len(idx) == 0:
                    continue
                margin = probs[idx, j] - probs[idx, i]
                mask[idx[np.argsort(-margin, kind="stable")[:n_ij]]] = True
    else:
        raise ValueError(f"unknown method {method!r}")
    margin = probs[np.arange(len(y)), 1 - y] - probs[np.arange(len(y)), y]
    info = {"method": method, "thresholds": {"t0_mean_p0_given_y0": float(t[0]),
                                             "t1_mean_p1_given_y1": float(t[1])},
            "confident_joint": C.tolist(),
            "calibrated_joint": calibrate_joint(C, y).round(2).tolist(),
            "rows_no_confident_class": int((j_hat < 0).sum())}
    return mask, margin, info


def flag_groups(y, mask):
    y = np.asarray(y).astype(int)
    return np.where(mask, np.where(y == 1, "flag_y1_lowp", "flag_y0_highp"),
                    np.where(y == 1, "clean_y1", "clean_y0"))


def flag_counts(y, mask):
    y = np.asarray(y).astype(int)
    n = len(y)
    out = {"n_rows": int(n), "n_flagged": int(mask.sum()), "share_flagged": float(mask.mean()) if n else 0.0}
    for cls in (0, 1):
        sel = y == cls
        out[f"n_y{cls}"] = int(sel.sum())
        out[f"n_flagged_y{cls}"] = int((mask & sel).sum())
        out[f"share_flagged_within_y{cls}"] = float((mask & sel).sum() / max(sel.sum(), 1))
    return out


def cleanlab_crosscheck(y, p1):
    try:
        from cleanlab.filter import find_label_issues as cl_find
    except Exception:  # noqa: BLE001
        return {"cleanlab_installed": False}
    issues = cl_find(np.asarray(y).astype(int), prob_matrix(p1), filter_by="confident_learning")
    return {"cleanlab_installed": True, "cleanlab_confident_learning_n_flagged": int(np.sum(issues))}


# ---------------------------------------------------------------- profiles
def profile(raw, groups):
    """Per-group numeric medians/means, sentinel share and top categorical shares."""
    raw = raw.reset_index(drop=True).copy()
    groups = pd.Series(np.asarray(groups), name="group")
    if "DAYS_BIRTH" in raw:
        raw["AGE_YEARS"] = -raw["DAYS_BIRTH"] / 365.25  # duration, not a calendar date
    if "is_unemployed_pensioner" in raw:
        # src.data_loader already replaced 365243 by NaN and kept this indicator (pilot frames)
        raw["DAYS_EMPLOYED_IS_SENTINEL"] = raw["is_unemployed_pensioner"].astype(float)
    elif "DAYS_EMPLOYED" in raw:
        raw["DAYS_EMPLOYED_IS_SENTINEL"] = (raw["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).astype(float)
    if "DAYS_EMPLOYED" in raw:
        raw["DAYS_EMPLOYED"] = raw["DAYS_EMPLOYED"].where(raw["DAYS_EMPLOYED"] != DAYS_EMPLOYED_SENTINEL)
    rows = []
    for g in GROUPS:
        sel = (groups == g).to_numpy()
        sub = raw.loc[sel]
        rows.append({"group": g, "stat": "n", "column": "", "value": float(sel.sum())})
        for c in [c for c in NUM_PROFILE + ["AGE_YEARS"] if c in raw and c != "DAYS_BIRTH"]:
            rows.append({"group": g, "stat": "median", "column": c, "value": float(sub[c].median()) if len(sub) else np.nan})
            rows.append({"group": g, "stat": "missing_share", "column": c, "value": float(sub[c].isna().mean()) if len(sub) else np.nan})
        if "DAYS_EMPLOYED_IS_SENTINEL" in raw:
            rows.append({"group": g, "stat": "mean", "column": "DAYS_EMPLOYED_IS_SENTINEL",
                         "value": float(sub["DAYS_EMPLOYED_IS_SENTINEL"].mean()) if len(sub) else np.nan})
        for c in [c for c in CAT_PROFILE if c in raw]:
            shares = sub[c].astype(str).value_counts(normalize=True)
            for level, v in shares.head(5).items():
                rows.append({"group": g, "stat": "share", "column": f"{c}={level}", "value": float(v)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- pilot training
def make_model(n_jobs, model_factory=None):
    if model_factory is not None:
        return model_factory()
    from scripts.pilots.common import baseline_lgbm
    return baseline_lgbm(n_jobs=n_jobs)


def inner_oof(X, y, n_splits=5, n_jobs=2, model_factory=None, seed=SEED):
    """Out-of-fold P(y=1) inside the given (outer-train) rows only."""
    oof = np.zeros(len(y), dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, y):
        m = make_model(n_jobs, model_factory)
        m.fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    return oof


def variant_training_sets(y, mask, downweight, seed=SEED):
    """Yield (name, row_index, labels, sample_weight)."""
    n = len(y)
    all_idx = np.arange(n)
    yield "baseline_all_rows", all_idx, y, None
    yield "drop_flagged", all_idx[~mask], y[~mask], None
    yield "relabel_flagged", all_idx, np.where(mask, 1 - y, y), None
    w = np.where(mask, downweight, 1.0)
    yield f"downweight_flagged_w{downweight:g}", all_idx, y, w
    # control: drop the same number of rows per class at random
    rng = np.random.default_rng(seed)
    drop = np.zeros(n, dtype=bool)
    for cls in (0, 1):
        k = int((mask & (y == cls)).sum())
        if k:
            drop[rng.choice(np.flatnonzero(y == cls), k, replace=False)] = True
    yield "random_drop_control", all_idx[~drop], y[~drop], None


def evaluate_variants(X_tr, y_tr, X_va, y_va, mask, downweight=0.5, n_jobs=2, model_factory=None):
    preds, rows = {}, []
    for name, idx, labels, w in variant_training_sets(y_tr, mask, downweight):
        start = time.perf_counter()
        m = make_model(n_jobs, model_factory)
        m.fit(X_tr[idx], labels, sample_weight=w)
        preds[name] = m.predict_proba(X_va)[:, 1]
        rows.append({"variant": name, "n_train_rows": int(len(idx)),
                     "train_pos_rate": float(np.mean(labels)),
                     "valid_auroc": float(roc_auc_score(y_va, preds[name])),
                     "fit_seconds": time.perf_counter() - start})
    base = preds["baseline_all_rows"]
    for r in rows:
        if r["variant"] == "baseline_all_rows":
            continue
        d = delong_test(y_va, preds[r["variant"]], base)
        r.update({"delta_vs_baseline": d["delta"], "delong_se": d["se"], "delong_p": d["p"],
                  "delta_ci95_low": d["ci_low"], "delta_ci95_high": d["ci_high"]})
    return pd.DataFrame(rows), preds


def run_pilot(args):
    from scripts.pilots.common import encoded_fold, load_sample, pilot_run_dir, write_summary
    run_dir = Path(pilot_run_dir("findings_c4_confident_learning", sample_frac=args.sample_frac, args=vars(args)))
    t0 = time.perf_counter()
    frame, y, splits = load_sample(args.sample_frac)
    enc = encoded_fold(frame, y, splits, fold=args.fold, sample_frac=args.sample_frac,
                       use_cache=not args.no_cache)
    tr_idx, va_idx = enc["train_idx"], enc["valid_idx"]
    X_tr, X_va, y_tr, y_va = enc["train"], enc["valid"], y[tr_idx], y[va_idx]

    p_inner = inner_oof(X_tr, y_tr, n_splits=args.inner_folds, n_jobs=args.n_jobs)
    mask, margin, info = find_label_issues(y_tr, p_inner, args.method)
    counts = flag_counts(y_tr, mask)
    alt_method = "prune_by_noise_rate" if args.method == "confident_joint" else "confident_joint"
    alt_mask, _, _ = find_label_issues(y_tr, p_inner, alt_method)

    raw_tr = frame.iloc[tr_idx]
    groups = flag_groups(y_tr, mask)
    pd.DataFrame({"SK_ID_CURR": raw_tr["SK_ID_CURR"].to_numpy(), "TARGET": y_tr, "p_inner_oof": p_inner,
                  "margin_other_minus_given": margin, "flagged": mask, "group": groups}
                 ).to_csv(run_dir / "c4_inner_oof_flags.csv", index=False)
    prof = profile(raw_tr, groups)
    prof.to_csv(run_dir / "c4_profiles.csv", index=False)

    table, _ = evaluate_variants(X_tr, y_tr, X_va, y_va, mask, args.downweight, args.n_jobs)
    table.to_csv(run_dir / "c4_variants.csv", index=False)
    summary = {
        "finding": "C4 confident learning: likely label errors (pilot, outer-train only)",
        "sample_frac": args.sample_frac, "fold": args.fold, "inner_folds": args.inner_folds,
        "n_outer_train": int(len(tr_idx)), "n_valid": int(len(va_idx)),
        "inner_oof_auroc": float(roc_auc_score(y_tr, p_inner)),
        "flagging": {**info, **counts},
        "alt_method": {"method": alt_method, **flag_counts(y_tr, alt_mask),
                       "overlap_with_main": int((alt_mask & mask).sum())},
        "cleanlab": cleanlab_crosscheck(y_tr, p_inner),
        "variants_file": "c4_variants.csv", "profiles_file": "c4_profiles.csv",
        "variants": table.to_dict(orient="records"),
        "seconds_total": time.perf_counter() - t0,
        "note": "validation fold untouched by flagging; scored with real labels; DeLong is paired vs baseline_all_rows",
    }
    write_summary(run_dir, summary)
    return run_dir


# ---------------------------------------------------------------- full OOF (descriptive)
def analyse_oof(df, method="confident_joint"):
    y = df["TARGET"].to_numpy().astype(int)
    p = df["PREDICTION"].to_numpy(dtype=float)
    mask, margin, info = find_label_issues(y, p, method)
    per_fold = []
    if "fold" in df:
        for f, sub in df.assign(_m=mask).groupby("fold"):
            per_fold.append({"fold": int(f), **flag_counts(sub["TARGET"].to_numpy().astype(int), sub["_m"].to_numpy())})
    return mask, margin, info, per_fold


def run_full(args):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = FULL_OUT / stamp
    out.mkdir(parents=True, exist_ok=False)
    oof_path = Path(args.oof) if Path(args.oof).is_absolute() else ROOT / args.oof
    df = pd.read_csv(oof_path)
    mask, margin, info, per_fold = analyse_oof(df, args.method)
    y = df["TARGET"].to_numpy().astype(int)
    alt_method = "prune_by_noise_rate" if args.method == "confident_joint" else "confident_joint"
    alt_mask, _, _ = find_label_issues(y, df["PREDICTION"].to_numpy(dtype=float), alt_method)
    groups = flag_groups(y, mask)
    pd.DataFrame({"SK_ID_CURR": df["SK_ID_CURR"], "TARGET": y, "PREDICTION": df["PREDICTION"],
                  "margin_other_minus_given": margin, "flagged": mask, "group": groups}
                 ).to_csv(out / "c4_full_flags.csv", index=False)
    raw_path = Path(args.raw)
    if raw_path.exists():
        cols = pd.read_csv(raw_path, nrows=0).columns
        use = ["SK_ID_CURR"] + [c for c in NUM_PROFILE + CAT_PROFILE if c in cols]
        raw = pd.read_csv(raw_path, usecols=use)
        raw = df[["SK_ID_CURR"]].merge(raw, on="SK_ID_CURR", how="left")
        profile(raw.drop(columns="SK_ID_CURR"), groups).to_csv(out / "c4_full_profiles.csv", index=False)
    summary = {"finding": "C4 confident learning on official full OOF (descriptive only, no retraining)",
               "oof_file": oof_path.relative_to(ROOT).as_posix() if oof_path.is_relative_to(ROOT) else str(oof_path),
               "oof_auroc": float(roc_auc_score(y, df["PREDICTION"])),
               "flagging": {**info, **flag_counts(y, mask)}, "per_fold": per_fold,
               "alt_method": {"method": alt_method, **flag_counts(y, alt_mask),
                              "overlap_with_main": int((alt_mask & mask).sum())},
               "cleanlab": cleanlab_crosscheck(y, df["PREDICTION"].to_numpy(dtype=float)),
               "note": "pooled OOF across 5 outer folds; thresholds computed on the pooled file"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["pilot", "full", "both"], default="pilot")
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--method", choices=["confident_joint", "prune_by_noise_rate"], default="confident_joint")
    ap.add_argument("--downweight", type=float, default=0.5, help="sample weight for flagged rows")
    ap.add_argument("--no-cache", action="store_true", help="do not read/write the pilot encoder cache")
    ap.add_argument("--oof", default=str(DEFAULT_OOF), help="full-mode OOF csv (SK_ID_CURR, fold, TARGET, PREDICTION)")
    ap.add_argument("--raw", default=str(RAW_TRAIN), help="raw application_train for full-mode profiles (read-only)")
    args = ap.parse_args(argv)
    if args.n_jobs > 2:
        ap.error("--n-jobs must be <= 2 while other jobs are running")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.mode in ("full", "both"):
        run_full(args)
    if args.mode in ("pilot", "both"):
        run_pilot(args)


if __name__ == "__main__":
    main()
