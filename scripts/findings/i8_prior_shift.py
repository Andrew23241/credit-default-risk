"""I8: prevalence (prior) shift analysis for the final model (u1_bag3 OOF). Analysis only.

No training, no Kaggle leaderboard, no calendar dates.

Simulated prior shift
---------------------
Target default rates pi' in {2%, 4%, base, 12%, 16%} (base = observed OOF rate, 8.07%). Pure prior
shift (P(x | y) unchanged) is simulated exactly by importance re-weighting the classes:
    w(y=1) = pi'/pi,   w(y=0) = (1-pi')/(1-pi)       (normalised to mean 1 over the rows).
For each pi' we report on the u1_bag3 OOF predictions:
  * calibration of the UNCHANGED model: weighted mean PD vs weighted default rate (= pi'),
    ECE (10 equal-width bins, src.metrics definition extended to weights; and 20 equal-mass bins),
    Brier, calibration intercept/slope (weighted logistic of y on logit p);
  * the same after the Saerens/Elkan prior correction (a logit shift by
    log(pi'/(1-pi')) - log(pi/(1-pi)), i.e. p' = r1 p / (r1 p + r0 (1-p)) with r1 = pi'/pi,
    r0 = (1-pi')/(1-pi)); the correction assumes the true pi' is known;
  * weighted AUROC as a sanity check (must not change under class re-weighting);
  * per-fold ECE (raw vs corrected) for spread;
  * cost-optimal threshold under the U8 loan economics (imported read-only from
    scripts/findings/u8_profit_curve.py: approved non-defaulter earns margin*AMT_CREDIT,
    approved defaulter loses LGD*AMT_CREDIT, rejected = 0; grid margin {0.05, 0.15} x
    LGD {0.45, 0.75}). Bayes rule with a calibrated PD: approve if PD < margin/(margin+LGD)
    (credit-amount factor cancels). Compared per pi': (a) break-even rule on the raw score,
    (b) break-even rule on the prior-corrected score, (c) in-sample oracle cutoff on the raw score
    (weighted profit maximised; optimistic), (d) cross-fitted cutoff (chosen on 4 folds, applied
    to the 5th). Profit is per applicant (weights have mean 1).

Real case: contract type
------------------------
NAME_CONTRACT_TYPE (Cash loans / Revolving loans) read from data/raw/application_train.csv
(read-only). Per type: n, default rate, mean PD, ECE, Brier, calibration intercept/slope, AUROC,
and ECE after a (counterfactual) prior correction from the global rate to the group rate -- the
model already sees contract type, so this shows whether a group-level prior correction would be
needed (it should not be if the model is calibrated within groups). U8 break-even approval and
profit per type.

Output: results/findings/i8_prior_shift_full/<UTC stamp>/
Run:
  .venv/Scripts/python.exe scripts/findings/i8_prior_shift.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.findings import c3_rashomon as c3  # noqa: E402  (read-only reuse)
from scripts.findings.d1_seed_rashomon_full import U1_OOF, check_folds, peak_mb  # noqa: E402
from scripts.findings.d3_calibration_shift import calib_metrics, ece_uniform  # noqa: E402
from scripts.findings.u8_profit_curve import profit_vector  # noqa: E402

BAG = "u1_bag3"
EPS = 1e-6
DEFAULT_PRIORS = (0.02, 0.04, None, 0.12, 0.16)   # None -> observed base rate
MARGINS = (0.05, 0.15)                            # U8 defaults
LGDS = (0.45, 0.75)                               # U8 defaults


# ----------------------------------------------------------------------------- core helpers
def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def prior_weights(y, pi_new, pi_base=None):
    """Class weights simulating a default rate pi_new; normalised to mean 1."""
    y = np.asarray(y)
    pi = float(y.mean()) if pi_base is None else float(pi_base)
    w = np.where(y == 1, pi_new / pi, (1 - pi_new) / (1 - pi)).astype(float)
    return w / w.mean()


def logit_shift(pi_new, pi_base):
    return float(np.log(pi_new / (1 - pi_new)) - np.log(pi_base / (1 - pi_base)))


def prior_correct(p, pi_new, pi_base):
    """Saerens/Elkan prior correction of calibrated PDs from pi_base to pi_new."""
    shift = logit_shift(pi_new, pi_base)
    if shift == 0.0:   # exact identity (avoid clip/float round-trip creating spurious ECE 'wins')
        return np.asarray(p, dtype=float).copy()
    return sigmoid(logit(p) + shift)


def best_cutoff(score, gain_w):
    """Approve the lowest-score rows; return (threshold, n_approved) maximising sum(gain_w).

    Ties in score are kept together (a cutoff can only fall between distinct scores)."""
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    cum = np.concatenate([[0.0], np.cumsum(gain_w[order])])
    # valid cut positions: 0, n, or k where s[k-1] < s[k]
    k_ok = np.concatenate([[0], np.nonzero(np.diff(s) > 0)[0] + 1, [len(s)]])
    k = int(k_ok[np.argmax(cum[k_ok])])
    thr = -np.inf if k == 0 else float(s[k - 1])
    return thr, k


def rule_stats(approve, gain_w, w):
    return {"approval_rate": float(w[approve].sum() / w.sum()),
            "profit_per_applicant": float(gain_w[approve].sum() / w.sum())}


def threshold_rows(p, y, credit, fold, w, pi_new, pi_base):
    rows = []
    p_corr = prior_correct(p, pi_new, pi_base)
    shift = logit_shift(pi_new, pi_base)
    for margin in MARGINS:
        for lgd in LGDS:
            gain_w = profit_vector(y, credit, margin, lgd) * w
            be = margin / (margin + lgd)
            thr_or, _ = best_cutoff(p, gain_w)
            cf = np.zeros(len(p), bool)
            cf_thr = {}
            for f in np.unique(fold):
                tr, te = fold != f, fold == f
                t, _ = best_cutoff(p[tr], gain_w[tr])
                cf[te] = p[te] <= t
                cf_thr[int(f)] = t
            r = {"margin": margin, "lgd": lgd, "breakeven_pd": be,
                 "raw_threshold_implied_by_correction": float(sigmoid(logit(be) - shift)),
                 "oracle_raw_threshold": thr_or,
                 "crossfit_raw_threshold_mean": float(np.mean(list(cf_thr.values())))}
            for name, appr in (("approve_all", np.ones(len(p), bool)),
                               ("breakeven_raw", p < be),
                               ("breakeven_corrected", p_corr < be),
                               ("oracle_insample", p <= thr_or),
                               ("crossfit", cf)):
                st = rule_stats(appr, gain_w, w)
                r[f"{name}_approval"] = st["approval_rate"]
                r[f"{name}_profit_pa"] = st["profit_per_applicant"]
            rows.append(r)
    return rows


def prior_shift_tables(df, priors, with_profit=True):
    y = df["TARGET"].to_numpy(int)
    p = df[BAG].to_numpy(float)
    fold = df["fold"].to_numpy()
    pi = float(y.mean())
    credit = df["AMT_CREDIT"].to_numpy(float) if with_profit else None
    calib, folds, thr = [], [], []
    for pr in priors:
        pi_new = pi if pr is None else float(pr)
        w = prior_weights(y, pi_new, pi)
        pc = prior_correct(p, pi_new, pi)
        for variant, q in (("raw", p), ("prior_corrected", pc)):
            m = calib_metrics(y, q, w, slope=True)
            m.update({"target_rate": pi_new, "is_base": pr is None, "variant": variant,
                      "logit_shift": logit_shift(pi_new, pi),
                      "auroc_weighted": float(roc_auc_score(y, q, sample_weight=w))})
            calib.append(m)
        for f in np.unique(fold):
            k = fold == f
            folds.append({"target_rate": pi_new, "fold": int(f),
                          "ece_raw": ece_uniform(y[k], p[k], w[k]),
                          "ece_corrected": ece_uniform(y[k], pc[k], w[k]),
                          "mean_pd_raw": float(np.average(p[k], weights=w[k])),
                          "mean_pd_corrected": float(np.average(pc[k], weights=w[k])),
                          "default_rate_w": float(np.average(y[k], weights=w[k]))})
        if with_profit:
            for r in threshold_rows(p, y, credit, fold, w, pi_new, pi):
                r["target_rate"] = pi_new
                thr.append(r)
    cal = pd.DataFrame(calib)
    lead = ["target_rate", "variant", "mean_pd", "default_rate", "pd_over_dr", "ece_uniform10",
            "ece_quantile20", "brier", "calib_intercept", "calib_slope", "auroc_weighted"]
    cal = cal[lead + [c for c in cal.columns if c not in lead]]
    tt = pd.DataFrame(thr)
    if len(tt):
        tt = tt[["target_rate"] + [c for c in tt.columns if c != "target_rate"]]
    return cal, pd.DataFrame(folds), tt


def contract_tables(df):
    y = df["TARGET"].to_numpy(int)
    p = df[BAG].to_numpy(float)
    pi = float(y.mean())
    rows, prof = [], []
    for g, sub in [("ALL", df)] + list(df.groupby("NAME_CONTRACT_TYPE", sort=True)):
        k = df.index.isin(sub.index)
        yg, pg = y[k], p[k]
        rate = float(yg.mean())
        m = calib_metrics(yg, pg, None, slope=True)
        pc = prior_correct(pg, rate, pi)
        m.update({"contract_type": g, "n": int(k.sum()), "share": float(k.mean()),
                  "auroc": float(roc_auc_score(yg, pg)) if 0 < yg.sum() < len(yg) else np.nan,
                  "ece_after_global_to_group_correction": ece_uniform(yg, pc),
                  "mean_pd_after_correction": float(pc.mean())})
        rows.append(m)
        if "AMT_CREDIT" in df.columns:
            cr = df["AMT_CREDIT"].to_numpy(float)[k]
            for margin in MARGINS:
                for lgd in LGDS:
                    gain = profit_vector(yg, cr, margin, lgd)
                    be = margin / (margin + lgd)
                    thr, _ = best_cutoff(pg, gain)
                    prof.append({"contract_type": g, "margin": margin, "lgd": lgd,
                                 "breakeven_pd": be,
                                 "breakeven_approval": float((pg < be).mean()),
                                 "breakeven_profit_pa": float(gain[pg < be].sum() / len(yg)),
                                 "oracle_threshold": thr,
                                 "oracle_approval": float((pg <= thr).mean()),
                                 "oracle_profit_pa": float(gain[pg <= thr].sum() / len(yg))})
    t = pd.DataFrame(rows)
    lead = ["contract_type", "n", "share", "default_rate", "mean_pd", "pd_over_dr",
            "ece_uniform10", "ece_quantile20", "brier", "calib_intercept", "calib_slope", "auroc"]
    return t[lead + [c for c in t.columns if c not in lead]], pd.DataFrame(prof)


# ----------------------------------------------------------------------------- driver
def load(oof, raw, skip_fold_check=False):
    df = pd.read_csv(oof, usecols=["SK_ID_CURR", "TARGET", "fold", BAG])
    if not skip_fold_check:
        check_folds(df)
    meta = pd.read_csv(raw, usecols=["SK_ID_CURR", "NAME_CONTRACT_TYPE", "AMT_CREDIT"])
    df = df.merge(meta, on="SK_ID_CURR", how="left", validate="1:1")
    assert df["AMT_CREDIT"].notna().all() and df["NAME_CONTRACT_TYPE"].notna().all()
    return df.reset_index(drop=True)


def run(args):
    t0 = time.time()
    out = Path(args.out)
    df = load(args.oof, args.raw, args.skip_fold_check)
    priors = [None if x.lower() == "base" else float(x) for x in args.priors]
    cal, folds, thr = prior_shift_tables(df, priors)
    ct, ctp = contract_tables(df)
    cal.to_csv(out / "prior_shift_calibration.csv", index=False)
    folds.to_csv(out / "prior_shift_by_fold.csv", index=False)
    thr.to_csv(out / "prior_shift_thresholds.csv", index=False)
    ct.to_csv(out / "contract_type_calibration.csv", index=False)
    ctp.to_csv(out / "contract_type_profit.csv", index=False)
    fc = folds.assign(corr_better=folds["ece_corrected"] < folds["ece_raw"])
    summary = {
        "oof": str(args.oof), "model": BAG, "n_rows": int(len(df)),
        "base_default_rate": float(df["TARGET"].mean()),
        "target_rates": sorted(cal["target_rate"].unique().tolist()),
        "folds_where_correction_lowers_ece": {
            str(k): int(v) for k, v in fc.groupby("target_rate")["corr_better"].sum().items()},
        "profit_assumptions": "U8 (scripts/findings/u8_profit_curve.py, read-only): approved "
                              "non-defaulter +margin*AMT_CREDIT, approved defaulter -LGD*AMT_CREDIT, "
                              "rejected 0; illustrative, NOT facts.",
        "caveats": [
            "pure prior shift assumed (P(x|y) fixed); real portfolio shifts also move P(x|y)",
            "the correction uses the TRUE simulated rate; in practice pi' must be estimated",
            "oracle threshold is in-sample (optimistic); crossfit chooses on 4 folds",
            "base-rate row: correction is the identity",
            "contract-type 'global->group correction' is counterfactual: the model already uses "
            "NAME_CONTRACT_TYPE as a feature"],
        "runtime_s": round(time.time() - t0, 1), "peak_mb": peak_mb()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(out)
    print(cal[["target_rate", "variant", "mean_pd", "default_rate", "ece_uniform10",
               "ece_quantile20", "brier", "calib_intercept", "calib_slope",
               "auroc_weighted"]].to_string())
    print(thr.to_string())
    print(ct.to_string())
    print(ctp.to_string())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", default=str(U1_OOF))
    ap.add_argument("--raw", default=str(c3.RAW))
    ap.add_argument("--priors", nargs="+", default=["0.02", "0.04", "base", "0.12", "0.16"])
    ap.add_argument("--out", default=None, help="output dir (default: new findings dir)")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "findings"))
    ap.add_argument("--skip-fold-check", action="store_true", help="tests only")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = str(c3.findings_dir("i8_prior_shift_full", args.out_root))
    else:
        Path(args.out).mkdir(parents=True, exist_ok=True)
    return run(args)


if __name__ == "__main__":
    main()
