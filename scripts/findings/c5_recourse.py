"""C5 recourse: how much smaller would a rejected applicant's loan have to be to be approved?

Pilot protocol (scripts/pilots/common.py): 20% stratified sample, fixed outer fold 1, a
FoldCategoricalEncoder fitted on outer-train rows only, baseline LightGBM trained on the
encoded outer-train matrix. Decision rule: approve the ``--approve`` share (default 80%) of
the outer-validation applicants with the lowest predicted risk, i.e. threshold t = the
``--approve`` quantile of the validation scores; rejected = p > t.

Single actionable lever: reduce the requested credit by x% (grid ``--grid``, default 5..90
step 5). AMT_CREDIT and AMT_ANNUITY are both scaled by (1 - x), so the implied term
(credit/annuity) stays fixed; AMT_GOODS_PRICE is scaled too (``--goods-mode scale``,
default) or kept (``keep``: the applicant pays the difference as a larger down payment).
Every application-level column the loader derives from those amounts is updated
consistently (see ``CHANGED_COLUMNS``); the modified raw rows are then re-encoded with the
SAME fitted fold encoder (``FoldCategoricalEncoder.transform``), so its log1p columns,
group mean/diff features and neighbour features are recomputed, and re-scored by the same
model. Recourse for an applicant = the smallest grid x at which p(x) <= t. Nothing else
(income, family, employment, co-applicant, term) is changed.

Reports: share of rejected applicants with feasible recourse within the grid, the median
required reduction (in % and in currency units of AMT_CREDIT), the approval-vs-reduction
curve, non-monotone cases, and recourse gaps (max-min across groups with n >= --min-n) by
CODE_GENDER, age band (DAYS_BIRTH as a duration in years only) and NAME_CONTRACT_TYPE.

CAVEAT: this is MODEL recourse (what changes the model's score), not causal recourse. A
smaller loan changing the score says nothing about whether the applicant would then repay,
and the model never saw applicants who were offered a reduced amount.

Outputs (results/smoke/<stamp>_pilot_c5_recourse/): c5_applicants.csv, c5_curve.csv,
c5_groups.csv, c5_gaps.csv, summary.json. data/raw is read only. No calendar dates.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "pilots") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "pilots"))

GROUP_COLUMNS = ("CODE_GENDER", "age_band", "NAME_CONTRACT_TYPE")
AGE_EDGES = [0, 25, 35, 45, 55, 65, 200]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]
DEFAULT_GRID = tuple(range(5, 95, 5))

# Columns of the loaded frame (src/data_loader.load_application + src/external_data) that
# depend on the current application's AMT_CREDIT / AMT_ANNUITY / AMT_GOODS_PRICE, and how
# they move when credit and annuity are both multiplied by s = 1 - x.
CHANGED_COLUMNS = {
    "AMT_CREDIT": "x s",
    "AMT_ANNUITY": "x s",
    "AMT_GOODS_PRICE": "x s (goods-mode scale) / unchanged (keep)",
    "annuity_to_income": "x s",
    "credit_to_income": "x s",
    "downpayment_gap": "goods - credit, recomputed",
    "annuity_to_max_installment": "x s (denominator is previous-instalment history)",
    "net_disposable_income_after_col": "income - annuity - OECD benchmark, recomputed",
    "annuity_to_net_disposable_income": "annuity / net disposable income, recomputed",
}
UNCHANGED_DERIVED = ("CREDIT_ANNUITY_RATIO", "implicit_interest_growth_*m",
                     "implicit_interest_rate_*m", "implicit_interest_rate_min/max_60m")


def age_band(days_birth):
    years = -np.asarray(days_birth, dtype=float) / 365.25
    return pd.cut(years, AGE_EDGES, right=False, labels=AGE_LABELS).astype(str)


def apply_credit_reduction(frame, x, goods_mode="scale"):
    """Return a copy of ``frame`` with the requested credit reduced by fraction ``x``.

    Updates are written as deltas on the stored values so that x = 0 is an exact identity.
    """
    if not 0 <= x < 1:
        raise ValueError("x must be in [0, 1)")
    if goods_mode not in ("scale", "keep"):
        raise ValueError("goods_mode must be 'scale' or 'keep'")
    s = 1.0 - float(x)
    out = frame.copy()
    if x == 0:
        return out
    credit_old = frame["AMT_CREDIT"].astype(np.float64)
    annuity_old = frame["AMT_ANNUITY"].astype(np.float64)

    def put(column, values):
        out[column] = np.asarray(values, dtype=np.float64).astype(frame[column].dtype)

    put("AMT_CREDIT", credit_old * s)
    put("AMT_ANNUITY", annuity_old * s)
    for column in ("annuity_to_income", "credit_to_income", "annuity_to_max_installment"):
        if column in frame:
            put(column, frame[column].astype(np.float64) * s)
    if "AMT_GOODS_PRICE" in frame and goods_mode == "scale":
        put("AMT_GOODS_PRICE", frame["AMT_GOODS_PRICE"].astype(np.float64) * s)
    if "downpayment_gap" in frame:
        goods = out["AMT_GOODS_PRICE"].astype(np.float64) if "AMT_GOODS_PRICE" in out else np.nan
        put("downpayment_gap", goods - credit_old * s)
    if "net_disposable_income_after_col" in frame:
        ndi_old = frame["net_disposable_income_after_col"].astype(np.float64)
        ndi_new = ndi_old + annuity_old.fillna(0.0) * (1.0 - s)
        put("net_disposable_income_after_col", ndi_new)
        if "annuity_to_net_disposable_income" in frame:
            ratio = (annuity_old * s) / ndi_new.replace(0, np.nan)
            put("annuity_to_net_disposable_income", ratio.replace([np.inf, -np.inf], np.nan))
    return out


def recourse_search(score_fn, frame, threshold, grid, goods_mode="scale"):
    """Score every grid reduction for every row of ``frame``.

    Returns (P, min_x, nonmonotone): P[i, j] = score of row i at grid[j]; min_x = smallest
    grid x with score <= threshold (NaN if none); nonmonotone = approved at some x but
    rejected again at a larger grid x.
    """
    grid = np.asarray(grid, dtype=float)
    P = np.column_stack([score_fn(apply_credit_reduction(frame, x, goods_mode)) for x in grid])
    ok = P <= threshold
    first = np.where(ok.any(axis=1), ok.argmax(axis=1), -1)
    min_x = np.where(first >= 0, grid[np.clip(first, 0, None)], np.nan)
    nonmono = np.array([f >= 0 and not ok[i, f:].all() for i, f in enumerate(first)])
    return P, min_x, nonmono


def stable_min_x(P, threshold, grid):
    """Smallest grid x from which the row stays approved at EVERY larger grid x (NaN if the
    largest grid point is rejected). Robust to the model's non-monotonicity in the amount."""
    grid = np.asarray(grid, dtype=float)
    ok = np.asarray(P) <= threshold
    tail_ok = np.flip(np.logical_and.accumulate(np.flip(ok, axis=1), axis=1), axis=1)
    has = tail_ok.any(axis=1)
    first = tail_ok.argmax(axis=1)
    return np.where(has, grid[first], np.nan)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def group_table(applicants):
    """Per group: n scored, rejection rate, feasible-recourse share, median reduction."""
    rows = []
    for column in GROUP_COLUMNS:
        values = applicants[column].fillna("<missing>").astype(str)
        for g in sorted(values.unique()):
            sub = applicants[values == g]
            rej = sub[sub["rejected"]]
            feas = rej[rej["feasible"]]
            lo, hi = wilson(len(feas), len(rej))
            rows.append({
                "attribute": column, "group": g, "n_valid": int(len(sub)),
                "rejection_rate": float(sub["rejected"].mean()) if len(sub) else np.nan,
                "n_rejected": int(len(rej)),
                "feasible_share": float(len(feas) / len(rej)) if len(rej) else np.nan,
                "feasible_ci_low": lo, "feasible_ci_high": hi,
                "median_reduction_pct": float(feas["min_reduction_pct"].median()) if len(feas) else np.nan,
                "mean_reduction_pct": float(feas["min_reduction_pct"].mean()) if len(feas) else np.nan,
                "median_reduction_amt": float(feas["reduction_amt"].median()) if len(feas) else np.nan,
                "median_amt_credit_rejected": float(rej["AMT_CREDIT"].median()) if len(rej) else np.nan,
            })
    return pd.DataFrame(rows)


def gap_table(table, min_n=30):
    """max - min across groups that have at least ``min_n`` rejected applicants."""
    rows = []
    for column, sub in table[table["n_rejected"] >= min_n].groupby("attribute", sort=False):
        row = {"attribute": column, "groups_used": int(len(sub)), "min_n_rejected": min_n}
        for metric in GAP_METRICS:
            vals = sub[metric].dropna()
            row[f"{metric}_gap"] = float(vals.max() - vals.min()) if len(vals) else np.nan
            row[f"{metric}_max_group"] = str(sub.loc[vals.idxmax(), "group"]) if len(vals) else ""
            row[f"{metric}_min_group"] = str(sub.loc[vals.idxmin(), "group"]) if len(vals) else ""
        rows.append(row)
    return pd.DataFrame(rows)


GAP_METRICS = ("rejection_rate", "feasible_share", "median_reduction_pct",
               "mean_reduction_pct", "median_reduction_amt")


def _group_metric(sub, metric):
    rej = sub[sub["rejected"]]
    feas = rej[rej["feasible"]]
    if metric == "rejection_rate":
        return float(sub["rejected"].mean()) if len(sub) else np.nan
    if metric == "feasible_share":
        return float(rej["feasible"].mean()) if len(rej) else np.nan
    if not len(feas):
        return np.nan
    if metric == "median_reduction_pct":
        return float(feas["min_reduction_pct"].median())
    if metric == "mean_reduction_pct":
        return float(feas["min_reduction_pct"].mean())
    return float(feas["reduction_amt"].median())


def gap_bootstrap(applicants, gaps, n_boot=1000, seed=42):
    """Bootstrap CI (model fixed, applicants resampled) of the gap between the two groups the
    point estimate names as max and min. Max-min over all groups is biased upward in small
    samples, so the CI is for that fixed pair; a CI covering 0 means no evidence of a gap."""
    rng = np.random.default_rng(seed)
    n = len(applicants)
    keys = {c: applicants[c].fillna("<missing>").astype(str).to_numpy() for c in GROUP_COLUMNS}
    rows = []
    idx_boot = [rng.integers(0, n, n) for _ in range(n_boot)]
    for _, g in gaps.iterrows():
        col = g["attribute"]
        for metric in GAP_METRICS:
            hi_g, lo_g = g.get(f"{metric}_max_group", ""), g.get(f"{metric}_min_group", "")
            if not hi_g or not lo_g or hi_g == lo_g:
                continue
            point = (_group_metric(applicants[keys[col] == hi_g], metric)
                     - _group_metric(applicants[keys[col] == lo_g], metric))
            draws = []
            for idx in idx_boot:
                b = applicants.iloc[idx]
                k = keys[col][idx]
                draws.append(_group_metric(b[k == hi_g], metric) - _group_metric(b[k == lo_g], metric))
            draws = np.asarray(draws, dtype=float)
            draws = draws[np.isfinite(draws)]
            lo, hi = (np.quantile(draws, [0.025, 0.975]) if len(draws) else (np.nan, np.nan))
            rows.append({"attribute": col, "metric": metric, "group_high": hi_g, "group_low": lo_g,
                         "gap": point, "ci_low": float(lo), "ci_high": float(hi),
                         "ci_excludes_0": bool(lo > 0 or hi < 0), "n_boot_finite": int(len(draws))})
    return pd.DataFrame(rows)


def build_applicants(valid_frame, p0, threshold, min_x_rejected, nonmono_rejected, rejected):
    d = pd.DataFrame({
        "SK_ID_CURR": valid_frame["SK_ID_CURR"].to_numpy(),
        "TARGET": valid_frame["TARGET"].to_numpy(),
        "CODE_GENDER": valid_frame["CODE_GENDER"].astype(str).to_numpy(),
        "age_band": age_band(valid_frame["DAYS_BIRTH"]),
        "NAME_CONTRACT_TYPE": valid_frame["NAME_CONTRACT_TYPE"].astype(str).to_numpy(),
        "AMT_CREDIT": valid_frame["AMT_CREDIT"].astype(np.float64).to_numpy(),
        "p0": p0, "rejected": rejected,
    })
    d["min_reduction_pct"] = np.nan
    d.loc[rejected, "min_reduction_pct"] = min_x_rejected
    d["feasible"] = d["min_reduction_pct"].notna()
    d["nonmonotone"] = False
    d.loc[rejected, "nonmonotone"] = nonmono_rejected
    d["reduction_amt"] = d["AMT_CREDIT"] * d["min_reduction_pct"] / 100.0
    d["threshold"] = threshold
    return d


def run_pilot(args):
    import common  # scripts/pilots/common.py
    from src.preprocessing import FoldCategoricalEncoder
    from src.predict_kaggle import _features

    t0 = time.perf_counter()
    frame, y, splits = common.load_sample(args.sample_frac)
    train_idx, valid_idx = splits[args.fold - 1]
    X = _features(frame)
    enc = FoldCategoricalEncoder(n_splits=5, random_state=common.SEED).fit(X.iloc[train_idx], y[train_idx])
    names = list(enc.feature_names_out_)

    def clean(a):
        a = np.asarray(a, dtype=np.float32)
        a[~np.isfinite(a)] = np.nan
        return a

    train = clean(enc.transform_training(X.iloc[train_idx]))
    model = common.baseline_lgbm(n_jobs=args.n_jobs).fit(train, y[train_idx])
    del train

    def score(raw_rows):
        return model.predict_proba(clean(enc.transform(_features(raw_rows))))[:, 1]

    valid_frame = frame.iloc[valid_idx].reset_index(drop=True)
    p0 = score(valid_frame)
    threshold = float(np.quantile(p0, args.approve))
    rejected = p0 > threshold
    rej_frame = valid_frame[rejected].reset_index(drop=True)
    # identity check: re-encoding the unmodified rows through the reduction path reproduces p0
    p_identity = score(apply_credit_reduction(rej_frame, 0.0, args.goods_mode))
    identity_max_abs = float(np.max(np.abs(p_identity - p0[rejected]))) if rejected.any() else 0.0
    grid = [g / 100.0 for g in args.grid]
    P, min_x, nonmono = recourse_search(score, rej_frame, threshold, grid, args.goods_mode)
    min_x_pct = min_x * 100.0
    return dict(valid_frame=valid_frame, p0=p0, threshold=threshold, rejected=rejected,
                P=P, min_x_pct=min_x_pct, nonmono=nonmono, n_features=len(names),
                identity_max_abs=identity_max_abs, y_valid=y[valid_idx],
                seconds=time.perf_counter() - t0)


def summarise(res, args):
    from sklearn.metrics import roc_auc_score

    app = build_applicants(res["valid_frame"], res["p0"], res["threshold"],
                           res["min_x_pct"], res["nonmono"], res["rejected"])
    grid_pct = np.asarray(args.grid, dtype=float)
    app["min_reduction_pct_stable"] = np.nan
    app.loc[app["rejected"], "min_reduction_pct_stable"] = stable_min_x(
        res["P"], res["threshold"], grid_pct)
    rej = app[app["rejected"]]
    feas = rej[rej["feasible"]]
    feas_st = rej[rej["min_reduction_pct_stable"].notna()]
    approved_at = (res["P"] <= res["threshold"])
    curve = pd.DataFrame({
        "reduction_pct": grid_pct,
        "share_rejected_approved_at_x": approved_at.mean(axis=0) if len(rej) else np.nan,
        "share_rejected_with_recourse_le_x": [(rej["min_reduction_pct"] <= g).mean() for g in grid_pct],
        "share_rejected_with_stable_recourse_le_x": [(rej["min_reduction_pct_stable"] <= g).mean()
                                                     for g in grid_pct],
        "median_score_rejected": np.median(res["P"], axis=0) if len(rej) else np.nan,
    })
    table = group_table(app)
    gaps = gap_table(table, args.min_n)
    summary = {
        "idea": "c5_recourse (model recourse, NOT causal)",
        "sample_frac": args.sample_frac, "fold": args.fold, "approve": args.approve,
        "goods_mode": args.goods_mode, "grid_pct": list(args.grid),
        "n_valid": int(len(app)), "n_features": res["n_features"],
        "valid_auroc": float(roc_auc_score(res["y_valid"], res["p0"])),
        "threshold": res["threshold"], "n_rejected": int(len(rej)),
        "identity_check_max_abs_diff": res["identity_max_abs"],
        "feasible_share": float(rej["feasible"].mean()) if len(rej) else None,
        "median_reduction_pct": float(feas["min_reduction_pct"].median()) if len(feas) else None,
        "median_reduction_amt": float(feas["reduction_amt"].median()) if len(feas) else None,
        "nonmonotone_share_of_feasible": float(feas["nonmonotone"].mean()) if len(feas) else None,
        "stable_feasible_share": float(len(feas_st) / len(rej)) if len(rej) else None,
        "stable_median_reduction_pct": (float(feas_st["min_reduction_pct_stable"].median())
                                        if len(feas_st) else None),
        "stable_definition": "smallest grid x with approval at x and at every larger grid x",
        "default_rate_rejected_feasible": float(feas["TARGET"].mean()) if len(feas) else None,
        "default_rate_rejected_infeasible": (float(rej.loc[~rej["feasible"], "TARGET"].mean())
                                             if (~rej["feasible"]).any() else None),
        "changed_columns": CHANGED_COLUMNS, "unchanged_derived": list(UNCHANGED_DERIVED),
        "encoder_retransform": "modified raw rows re-encoded with the fitted fold encoder",
        "gaps": gaps.to_dict(orient="records"),
        "seconds": res["seconds"],
        "caveat": "Model recourse only: a lower score after a smaller loan is not evidence the "
                  "applicant would repay; no causal claim.",
        "caveat_threshold": "t is the --approve quantile of the scored validation batch itself "
                            "(label-free approval budget, not a threshold fixed in advance).",
        "caveat_amounts": "median_reduction_amt gaps mostly track loan size (AMT_CREDIT x pct); "
                          "use the pct gaps and their bootstrap CIs for group comparisons.",
    }
    return app, curve, table, gaps, summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--approve", type=float, default=0.8)
    ap.add_argument("--grid", type=int, nargs="+", default=list(DEFAULT_GRID),
                    help="credit reductions in percent (each in 1..99)")
    ap.add_argument("--goods-mode", choices=("scale", "keep"), default="scale")
    ap.add_argument("--min-n", type=int, default=30, help="min rejected per group for gaps")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap draws for gap CIs")
    ap.add_argument("--resummarise", default=None,
                    help="existing c5 run dir: add c5_gaps_boot.csv from its c5_applicants.csv "
                         "(no model training)")
    args = ap.parse_args(argv)
    if args.n_jobs > 2:
        ap.error("--n-jobs must be <= 2 (other jobs are running)")
    if any(not 0 < g < 100 for g in args.grid):
        ap.error("--grid values must be in 1..99")
    args.grid = sorted(set(args.grid))
    return args


def resummarise(run_dir, args):
    import json
    run_dir = Path(run_dir)
    app = pd.read_csv(run_dir / "c5_applicants.csv")
    gaps = gap_table(group_table(app), args.min_n)
    boot = gap_bootstrap(app, gaps, args.n_boot)
    boot.to_csv(run_dir / "c5_gaps_boot.csv", index=False)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["gaps_bootstrap"] = boot.to_dict(orient="records")
    summary["gaps_bootstrap_n_boot"] = args.n_boot
    summary_path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return boot


def main(argv=None):
    args = parse_args(argv)
    if args.resummarise:
        resummarise(args.resummarise, args)
        return
    import common
    run_dir = Path(common.pilot_run_dir("c5_recourse", args.sample_frac, vars(args)))
    res = run_pilot(args)
    app, curve, table, gaps, summary = summarise(res, args)
    app.to_csv(run_dir / "c5_applicants.csv", index=False)
    curve.to_csv(run_dir / "c5_curve.csv", index=False)
    table.to_csv(run_dir / "c5_groups.csv", index=False)
    gaps.to_csv(run_dir / "c5_gaps.csv", index=False)
    boot = gap_bootstrap(app, gaps, args.n_boot)
    boot.to_csv(run_dir / "c5_gaps_boot.csv", index=False)
    summary["gaps_bootstrap"] = boot.to_dict(orient="records")
    summary["run_dir"] = str(run_dir)
    common.write_summary(run_dir, summary)


if __name__ == "__main__":
    main()
