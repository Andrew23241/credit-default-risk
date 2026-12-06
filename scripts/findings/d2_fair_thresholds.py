"""D2: group-specific thresholds on the final model (u1_bag3) -- POST-PROCESSING ANALYSIS ONLY.

This is a descriptive what-if on saved OOF predictions. It is NOT a legal or policy
recommendation: using a protected attribute (sex, age) at decision time can itself be unlawful
or restricted in many jurisdictions, and equalising one group metric generally worsens another.

Input: results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv (u1_bag3,
TARGET, fold) + CODE_GENDER, DAYS_BIRTH (duration -> years -> age band), AMT_CREDIT read
(usecols, read-only) from data/raw/application_train.csv.

Policies (all cross-fitted: thresholds for the rows of outer fold k are chosen on the other 4
folds only; approve if score <= threshold; overall target approval ``--approve`` = 80%):
  * single           -- one threshold: approve-quantile of all other-fold scores (as C3 / D1);
  * equal_approval   -- per group g: approve-quantile of group g's other-fold scores
                        (demographic parity of approval rates);
  * equal_opportunity-- per group g: the q-quantile of group g's other-fold NON-defaulter scores,
                        with one common q chosen (bisection) so that overall approval on the other
                        folds equals ``approve``. Equalises the approval rate of applicants who
                        repay ("good" applicants), i.e. 1 - FPR in H7's notation; uses labels of
                        the other folds only.
Groups with fewer than ``--min-group`` other-fold rows (e.g. CODE_GENDER=XNA, n=4) fall back to
the single threshold and are excluded from the gap statistics.

Reported per attribute x policy: overall approval rate, default rate among approved, U8-style
profit (functions imported read-only from scripts/findings/u8_profit_curve.py: approved
non-defaulter +margin*AMT_CREDIT, approved defaulter -LGD*AMT_CREDIT, rejected 0; margins
{0.05, 0.15} x LGD {0.45, 0.75}; illustrative assumptions, not facts), and per group: approval
rate, good-applicant approval rate, defaulter rejection rate (TPR in H7), default rate among
approved. Gaps = max - min over groups. Differences vs ``single`` get a paired row bootstrap
95% CI with the decisions held fixed (``--n-boot``). Per-fold gaps show stability.

No calendar dates. data/raw read only. No Kaggle leaderboard.
Output: results/findings/d2_fair_thresholds/<UTC stamp>/ (new dir, never results/runs).

Run:
  .venv/Scripts/python.exe scripts/findings/d2_fair_thresholds.py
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

from scripts.findings import c3_rashomon as c3  # noqa: E402  (read-only reuse)
from scripts.findings import u8_profit_curve as u8  # noqa: E402  (read-only reuse)
from scripts.findings.d1_seed_rashomon_full import U1_OOF, check_folds, peak_mb  # noqa: E402

RAW = ROOT / "data" / "raw" / "application_train.csv"
POLICIES = ("single", "equal_approval", "equal_opportunity")
ATTRIBUTES = ("CODE_GENDER", "age_band")
DISCLAIMER = ("Post-processing analysis on OOF predictions, not a legal or policy "
              "recommendation. Group-specific thresholds use the protected attribute at decision "
              "time, which may itself be prohibited or restricted; fairness criteria conflict.")


# ----------------------------------------------------------------------------- thresholds
def _q(x, q):
    return float(np.quantile(x, min(max(q, 0.0), 1.0))) if len(x) else np.inf


def thresholds_single(s, approve):
    return {"__all__": _q(s, approve)}


def thresholds_equal_approval(s, g, approve, min_group):
    out = {"__all__": _q(s, approve)}
    for k in np.unique(g):
        m = g == k
        if m.sum() >= min_group:
            out[k] = _q(s[m], approve)
    return out


def apply_thresholds(s, g, thr):
    t = np.array([thr.get(k, thr["__all__"]) for k in g], dtype=float) if len(thr) > 1 else \
        np.full(len(s), thr["__all__"])
    return s <= t


def _vector_thresholds(g, thr):
    keys = pd.Series(g)
    return keys.map(lambda k: thr.get(k, thr["__all__"])).to_numpy(dtype=float)


def thresholds_equal_opportunity(s, y, g, approve, min_group, tol=1e-6, max_iter=60):
    """Common good-applicant approval quantile q so that overall approval == approve."""
    big = [k for k in np.unique(g) if (g == k).sum() >= min_group and ((g == k) & (y == 0)).any()]
    goods = {k: np.sort(s[(g == k) & (y == 0)]) for k in big}
    t_all = _q(s, approve)

    def thr_for(q):
        out = {"__all__": t_all}
        for k in big:
            out[k] = _q(goods[k], q)
        return out

    def rate(q):
        return float((s <= _vector_thresholds(g, thr_for(q))).mean())

    lo, hi = 0.0, 1.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if rate(mid) < approve:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    q = 0.5 * (lo + hi)
    out = thr_for(q)
    out["__q__"] = q
    return out


def crossfit_policy(policy, s, y, g, fold, approve, min_group):
    """Approve flags + per-fold thresholds, each fold's thresholds chosen on the other folds."""
    approve_flags = np.zeros(len(s), dtype=bool)
    chosen = {}
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        if policy == "single":
            thr = thresholds_single(s[tr], approve)
        elif policy == "equal_approval":
            thr = thresholds_equal_approval(s[tr], g[tr], approve, min_group)
        elif policy == "equal_opportunity":
            thr = thresholds_equal_opportunity(s[tr], y[tr], g[tr], approve, min_group)
        else:
            raise ValueError(policy)
        approve_flags[te] = s[te] <= _vector_thresholds(g[te], thr)
        chosen[int(f)] = {str(k): float(v) for k, v in thr.items()}
    return approve_flags, chosen


# ----------------------------------------------------------------------------- metrics
def group_rates(a, y, g, w=None, groups=None):
    """Per-group approval / good-approval / defaulter-rejection / default-among-approved."""
    w = np.ones(len(a)) if w is None else np.asarray(w, dtype=float)
    groups = np.unique(g) if groups is None else groups
    rows = {}
    for k in groups:
        m = g == k
        wm = w[m]
        am, ym = a[m], y[m]
        n = wm.sum()
        good = wm[ym == 0].sum()
        bad = wm[ym == 1].sum()
        appr = wm[am].sum()
        rows[k] = {"n": float(n),
                   "approval_rate": wm[am].sum() / n if n else np.nan,
                   "good_approval_rate": wm[am & (ym == 0)].sum() / good if good else np.nan,
                   "defaulter_rejection_rate": wm[~am & (ym == 1)].sum() / bad if bad else np.nan,
                   "default_rate_among_approved": (wm[am & (ym == 1)].sum() / appr
                                                   if appr else np.nan)}
    return rows


def gaps(rates, eligible):
    out = {}
    for key in ("approval_rate", "good_approval_rate", "defaulter_rejection_rate",
                "default_rate_among_approved"):
        v = np.array([rates[k][key] for k in eligible], dtype=float)
        out[f"gap_{key}"] = float(np.nanmax(v) - np.nanmin(v))
        mn = np.nanmin(v)
        out[f"ratio_{key}"] = float(np.nanmax(v) / mn) if mn > 0 else np.nan
    return out


def policy_metrics(a, y, g, credit, scenarios, eligible, w=None):
    w = np.ones(len(a)) if w is None else np.asarray(w, dtype=float)
    appr = w[a].sum()
    out = {"approval_rate": appr / w.sum(),
           "default_rate_among_approved": w[a & (y == 1)].sum() / appr if appr else np.nan}
    for margin, lgd in scenarios:
        gain = u8.profit_vector(y, credit, margin, lgd)
        out[f"profit_m{margin}_lgd{lgd}"] = float((w * gain)[a].sum())
    out.update(gaps(group_rates(a, y, g, w, eligible), eligible))
    return out


def eligible_groups(g, fold, min_group):
    """Groups large enough in every fold's training part (others use the single threshold)."""
    out = []
    for k in np.unique(g):
        if all(((g == k) & (fold != f)).sum() >= min_group for f in np.unique(fold)):
            out.append(k)
    return out


# ----------------------------------------------------------------------------- driver
def analyse_attribute(attr, s, y, g, fold, credit, scenarios, approve, min_group, n_boot, seed):
    elig = eligible_groups(g, fold, min_group)
    flags, chosen, rows, grp_rows, fold_rows = {}, {}, [], [], []
    for pol in POLICIES:
        a, thr = crossfit_policy(pol, s, y, g, fold, approve, min_group)
        flags[pol], chosen[pol] = a, thr
        rows.append({"attribute": attr, "policy": pol,
                     **policy_metrics(a, y, g, credit, scenarios, elig)})
        for k, r in group_rates(a, y, g).items():
            grp_rows.append({"attribute": attr, "policy": pol, "group": str(k),
                             "eligible": k in elig, **r})
        for f in np.unique(fold):
            m = fold == f
            gp = gaps(group_rates(a[m], y[m], g[m], None, elig), elig)
            fold_rows.append({"attribute": attr, "policy": pol, "fold": int(f),
                              "approval_rate": float(a[m].mean()), **gp})
    # paired bootstrap of differences vs single (decisions fixed)
    rng = np.random.default_rng(seed)
    n = len(s)
    boot = {pol: [] for pol in POLICIES if pol != "single"}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        base = policy_metrics(flags["single"], y, g, credit, scenarios, elig, w)
        for pol in boot:
            m = policy_metrics(flags[pol], y, g, credit, scenarios, elig, w)
            boot[pol].append({k: m[k] - base[k] for k in m})
    point = {r["policy"]: r for r in rows}
    diffs = []
    for pol, lst in boot.items():
        bdf = pd.DataFrame(lst)
        for k in bdf.columns:
            diffs.append({"attribute": attr, "policy": pol, "metric": k, "reference": "single",
                          "diff": float(point[pol][k] - point["single"][k]),
                          "ci_low": float(np.nanpercentile(bdf[k], 2.5)),
                          "ci_high": float(np.nanpercentile(bdf[k], 97.5)), "n_boot": n_boot})
    return (pd.DataFrame(rows), pd.DataFrame(grp_rows), pd.DataFrame(fold_rows),
            pd.DataFrame(diffs), flags, chosen, elig)


def load_inputs(oof_path, raw_path, score, check=True):
    oof = pd.read_csv(oof_path, usecols=["SK_ID_CURR", "TARGET", "fold", score])
    if check:
        check_folds(oof)
    raw = pd.read_csv(raw_path, usecols=["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH", "AMT_CREDIT"])
    df = oof.merge(raw, on="SK_ID_CURR", how="left", validate="one_to_one")
    if df["AMT_CREDIT"].isna().any() or df["DAYS_BIRTH"].isna().any():
        raise ValueError("OOF ids missing from application_train")
    years = -df["DAYS_BIRTH"].to_numpy(dtype=float) / 365.25
    df["age_band"] = pd.cut(years, c3.AGE_EDGES, right=False, labels=c3.AGE_LABELS).astype(str)
    df["CODE_GENDER"] = df["CODE_GENDER"].fillna("<missing>").astype(str)
    return df


def run(args):
    t0 = time.perf_counter()
    df = load_inputs(args.oof, args.raw, args.score, check=not args.skip_fold_check)
    s = df[args.score].to_numpy(dtype=float)
    y = df["TARGET"].to_numpy().astype(int)
    fold = df["fold"].to_numpy()
    credit = df["AMT_CREDIT"].to_numpy(dtype=float)
    scenarios = [(m, l) for m in args.margins for l in args.lgds]
    out = Path(args.out)
    all_pol, all_grp, all_fold, all_diff, per_row, thr_json, elig_json = [], [], [], [], {}, {}, {}
    for attr in args.attributes:
        g = df[attr].to_numpy().astype(str)
        pol, grp, fr, dif, flags, chosen, elig = analyse_attribute(
            attr, s, y, g, fold, credit, scenarios, args.approve, args.min_group, args.n_boot,
            args.seed)
        all_pol.append(pol), all_grp.append(grp), all_fold.append(fr), all_diff.append(dif)
        thr_json[attr], elig_json[attr] = chosen, [str(e) for e in elig]
        for p, a in flags.items():
            per_row[f"approve__{attr}__{p}"] = a
        print(pol.drop(columns=[c for c in pol.columns if c.startswith("ratio_")]).round(4)
              .to_string())
    pol_df = pd.concat(all_pol, ignore_index=True)
    grp_df = pd.concat(all_grp, ignore_index=True)
    fold_df = pd.concat(all_fold, ignore_index=True)
    diff_df = pd.concat(all_diff, ignore_index=True)
    pol_df.to_csv(out / "d2_policies.csv", index=False)
    grp_df.to_csv(out / "d2_groups.csv", index=False)
    fold_df.to_csv(out / "d2_fold_gaps.csv", index=False)
    diff_df.to_csv(out / "d2_diffs_vs_single.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": df["SK_ID_CURR"], "TARGET": y, "fold": fold,
                  **per_row}).to_csv(out / "d2_per_applicant.csv", index=False)
    summary = {
        "experiment": "D2 group-specific thresholds (post-processing analysis, analysis only)",
        "disclaimer": DISCLAIMER, "oof_file": str(args.oof), "score": args.score,
        "approve": args.approve, "min_group": args.min_group, "n": int(len(y)),
        "eligible_groups": elig_json, "scenarios": scenarios,
        "profit_assumptions": "U8 assumptions (illustrative, not facts): approved non-defaulter "
                              "+margin*AMT_CREDIT, approved defaulter -LGD*AMT_CREDIT, rejected "
                              "0; single period, no funding cost.",
        "policies": pol_df.to_dict(orient="records"),
        "thresholds_by_fold": thr_json, "n_boot": args.n_boot,
        "caveats": [
            DISCLAIMER,
            "Bootstrap CIs hold the cross-fitted decisions fixed (threshold-selection noise not "
            "included); per-fold gaps in d2_fold_gaps.csv show it.",
            "equal_opportunity uses other-fold labels to set thresholds; equal_approval and "
            "single are label-free.",
            "Overall approval differs slightly between policies (see approval_rate); profit and "
            "default-rate costs are at approximately, not exactly, equal approval.",
            "Equalising good-applicant approval (equal opportunity) is one of several "
            "incompatible criteria; calibration within groups is not preserved by group "
            "thresholds."],
        "total_seconds": time.perf_counter() - t0, "peak_memory_mb": peak_mb(),
        "out": str(out)}
    c3.write_json(out / "summary.json", summary)
    print(diff_df[diff_df["metric"].isin(["default_rate_among_approved",
                                          "gap_approval_rate", "gap_good_approval_rate",
                                          "profit_m0.05_lgd0.45", "profit_m0.15_lgd0.75"])]
          .round(5).to_string())
    print("out:", out)
    return out, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", default=str(U1_OOF))
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--score", default="u1_bag3")
    ap.add_argument("--attributes", nargs="+", default=list(ATTRIBUTES))
    ap.add_argument("--approve", type=float, default=0.8)
    ap.add_argument("--min-group", type=int, default=500)
    ap.add_argument("--margins", nargs="+", type=float, default=[0.05, 0.15])
    ap.add_argument("--lgds", nargs="+", type=float, default=[0.45, 0.75])
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "findings"))
    ap.add_argument("--skip-fold-check", action="store_true", help="tests only")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = str(c3.findings_dir("d2_fair_thresholds", args.out_root))
    else:
        Path(args.out).mkdir(parents=True, exist_ok=True)
    return run(args)


if __name__ == "__main__":
    main()
