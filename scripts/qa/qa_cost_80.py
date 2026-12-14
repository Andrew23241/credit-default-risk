"""QA Q7: defaulters caught at 80% approval, credit exposure, and asymmetric-cost thresholds.

Analysis only (no training). Inputs are saved pooled out-of-fold (OOF) predictions on all
307,511 application_train rows (fixed 5 folds, data/processed/folds.csv):

* U1 bag (final)    results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv:u1_bag3
* U1 seed 42        same file:u1_seed42
* Default LightGBM  results/runs/20261205T065127Z_predict_kaggle/kaggle_oof_predictions.csv:lightgbm
                    (300 trees, lr 0.05, 31 leaves, class_weight="balanced"; identical to
                    R1 oof/lightgbm_all_features.csv, checked at run time)
* XGBoost           results/runs/20261205T113854Z_run_experiments_baselines/oof/xgboost_all_features.csv
                    (the "XGBoost" row of tables/main_metrics_full.csv)
AMT_CREDIT is read (usecols, read-only) from data/raw/application_train.csv.

Part A, 80% approval (each model at its own cut-off):
  * crossfit80: the report's definition (scripts/make_metrics_table.py, imported read-only):
    for fold k the cut-off is the 0.80 quantile of the other four folds' OOF scores; a row is
    rejected if score >= cut-off (src.metrics.threshold_metrics convention).
  * global80: reject the round(0.2 n) highest pooled OOF scores (simple version; uses the
    scored rows' own score distribution, no labels).
  Reported: defaulters rejected ("caught"), defaulters approved ("missed"), good applicants
  rejected, AMT_CREDIT of approved defaulters (EXPOSURE, not loss), illustrative loss =
  LGD x exposure and U8-style net profit (margin x credit of approved goods - LGD x exposure)
  with U8's assumed margin {0.05, 0.15} x LGD {0.45, 0.75}.
Part B, asymmetric costs: c = cost(approve a defaulter) / cost(reject a good applicant);
  expected cost per applicant = (c * missed + rejected goods) / n, in units of "one wrongly
  rejected good applicant". For c in {1,3,5,10,20}: at crossfit80; at a cross-fitted
  cost-minimising approval rate (for fold k, the rate on the U8 grid 0.01..1.00 minimising
  cost on the other four folds; that quantile of the other folds' scores applied to fold k,
  approve if score <= cut-off, as in scripts/findings/u8_profit_curve.py); at the in-sample
  oracle minimum (optimistic, descriptive); and with the Bayes rule approve if PD < 1/(1+c)
  on raw scores and after cross-fitted Platt scaling (u8_profit_curve.platt_crossfit).
Uncertainty: paired bootstrap over rows (n_boot reps, seed 42). Decisions of crossfit80 and
cross-fitted cost rules are held fixed (as in U8/D2); for global80 the top-20% cut is
recomputed inside each resample.
The Kaggle leaderboard is not used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.findings.u8_profit_curve import RATES, platt_crossfit  # noqa: E402  (read-only)
from scripts.make_metrics_table import crossfit_approval_thresholds  # noqa: E402  (read-only)

U1 = ROOT / "results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv"
R6 = ROOT / "results/runs/20261205T065127Z_predict_kaggle/kaggle_oof_predictions.csv"
R1 = ROOT / "results/runs/20261205T113854Z_run_experiments_baselines/oof"
APP = ROOT / "data/raw/application_train.csv"
FOLDS = ROOT / "data/processed/folds.csv"
OUT = ROOT / "results/findings/qa_cost_80/20261214T000000Z"
FIG = ROOT / "docs/qa/figs/qa_cost_80_cost_curves.png"

SEED = 42
COSTS = [1, 3, 5, 10, 20]
MARGINS = [0.05, 0.15]
LGDS = [0.45, 0.75]
MODELS = {"u1_bag3": "U1 bag (final)", "u1_seed42": "U1 seed 42",
          "lgb_default": "Default LightGBM", "xgb": "XGBoost"}
REF = "lgb_default"
COST_MODELS = ["u1_bag3", "lgb_default"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load():
    u = pd.read_csv(U1, usecols=["SK_ID_CURR", "TARGET", "fold", "u1_seed42", "u1_bag3"])
    r6 = pd.read_csv(R6, usecols=["SK_ID_CURR", "fold", "lightgbm"]).rename(
        columns={"lightgbm": "lgb_default", "fold": "fold_r6"})
    xg = pd.read_csv(R1 / "xgboost_all_features.csv", usecols=["SK_ID_CURR", "fold", "PREDICTION"]
                     ).rename(columns={"PREDICTION": "xgb", "fold": "fold_xgb"})
    r1l = pd.read_csv(R1 / "lightgbm_all_features.csv", usecols=["SK_ID_CURR", "PREDICTION"]
                      ).rename(columns={"PREDICTION": "lgb_r1"})
    folds = pd.read_csv(FOLDS).rename(columns={"fold": "fold_file"})
    credit = pd.read_csv(APP, usecols=["SK_ID_CURR", "AMT_CREDIT"])
    df = u
    for other in (r6, xg, r1l, folds, credit):
        df = df.merge(other, on="SK_ID_CURR", how="inner", validate="1:1")
    assert len(df) == len(u) == 307511, len(df)
    for col in ("fold_r6", "fold_xgb", "fold_file"):
        assert (df[col] == df["fold"]).all(), col
    checks = {"max_abs_diff_r6_lightgbm_vs_r1_lightgbm_all_features":
              float(np.abs(df["lgb_default"] - df["lgb_r1"]).max())}
    df["TARGET"] = df["TARGET"].astype(int)
    assert df["AMT_CREDIT"].notna().all()
    return df.drop(columns=["fold_r6", "fold_xgb", "fold_file", "lgb_r1"]), checks


def decide_crossfit80(p, fold):
    th = crossfit_approval_thresholds(p, fold, approve=0.80)
    cut = np.array([th[int(k)] for k in fold])
    return p < cut, th  # rejected iff p >= cut-off (threshold_metrics convention)


def decide_global80(p, reject_share=0.20):
    n = len(p)
    k = int(round(reject_share * n))
    order = np.argsort(-p, kind="mergesort")
    approve = np.ones(n, bool)
    approve[order[:k]] = False
    return approve


def cost_curve(p, y, c, rates=RATES):
    """Cost (c * approved defaulters + rejected goods) when approving the ceil(r n) lowest scores."""
    order = np.argsort(p, kind="mergesort")
    ys = y[order]
    cum_bad = np.concatenate([[0], np.cumsum(ys)])
    cum_good = np.concatenate([[0], np.cumsum(1 - ys)])
    k = np.ceil(rates * len(p)).astype(int)
    n_good = int((1 - y).sum())
    return c * cum_bad[k] + (n_good - cum_good[k]), cum_bad[k]


def decide_crossfit_cost(p, y, fold, c):
    approve = np.zeros(len(p), bool)
    chosen = {}
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        cost, _ = cost_curve(p[tr], y[tr], c)
        r = float(RATES[int(np.argmin(cost))])
        thr = np.quantile(p[tr], r) if r < 1 else np.inf
        approve[te] = p[te] <= thr
        chosen[int(k)] = r
    return approve, chosen


def counts(y, approve, credit):
    bad, good = y == 1, y == 0
    return {"n": int(len(y)), "approval_rate": float(approve.mean()),
            "defaulters_total": int(bad.sum()),
            "caught_defaulters_rejected": int((bad & ~approve).sum()),
            "missed_defaulters_approved": int((bad & approve).sum()),
            "good_rejected": int((good & ~approve).sum()),
            "good_approved": int((good & approve).sum()),
            "default_rate_among_approved": float(bad[approve].mean()),
            "exposure_approved_defaulters": float(credit[bad & approve].sum()),
            "credit_approved_goods": float(credit[good & approve].sum())}


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return float(np.mean(a)), float(lo), float(hi)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--sample", type=int, default=0, help="smoke test: random row subsample")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--fig", default=str(FIG))
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, checks = load()
    if a.sample:
        df = df.sample(n=a.sample, random_state=SEED).reset_index(drop=True)
    y = df["TARGET"].to_numpy(int)
    fold = df["fold"].to_numpy(int)
    credit = df["AMT_CREDIT"].to_numpy(float)
    n = len(df)
    scores = {m: df[m].to_numpy(float) for m in MODELS}

    # ---------------- Part A: 80% approval ----------------
    dec = {}  # key -> approve bool array (fixed decisions for the bootstrap)
    rows, thresholds, fold_rows = [], {}, []
    for m, label in MODELS.items():
        app_cf, th = decide_crossfit80(scores[m], fold)
        thresholds[m] = th
        dec[("crossfit80", m)] = app_cf
        app_gl = decide_global80(scores[m])
        dec[("global80", m)] = app_gl
        for rule, app in (("crossfit80", app_cf), ("global80", app_gl)):
            rows.append({"rule": rule, "model_key": m, "model": label, **counts(y, app, credit)})
        for k in np.unique(fold):
            te = fold == k
            fold_rows.append({"model_key": m, "fold": int(k), "rule": "crossfit80",
                              **counts(y[te], app_cf[te], credit[te])})
    part_a = pd.DataFrame(rows)
    part_a["caught_per_100k_applicants"] = part_a["caught_defaulters_rejected"] / n * 1e5
    part_a["sensitivity"] = part_a["caught_defaulters_rejected"] / part_a["defaulters_total"]
    part_a.to_csv(out / "approve80_counts.csv", index=False)
    pf = pd.DataFrame(fold_rows)
    ref_f = pf[pf.model_key == REF].set_index("fold")["caught_defaulters_rejected"]
    pf["caught_minus_default_lgbm"] = pf.apply(
        lambda r: r["caught_defaulters_rejected"] - ref_f[r["fold"]], axis=1)
    pf.to_csv(out / "approve80_counts_by_fold.csv", index=False)

    # ---------------- Part B: asymmetric costs ----------------
    platt = {m: platt_crossfit(scores[m], y, fold) for m in COST_MODELS}
    cost_rows, curve_rows = [], []
    for c in COSTS:
        for m in COST_MODELS:
            p = scores[m]
            curve, bad_app = cost_curve(p, y, c)
            for r, v, b in zip(RATES, curve, bad_app):
                curve_rows.append({"c": c, "model_key": m, "approval_rate": float(r),
                                   "cost_per_applicant": float(v / n),
                                   "approved_defaulters": int(b)})
            app_opt, chosen = decide_crossfit_cost(p, y, fold, c)
            dec[(f"crossfit_opt_c{c}", m)] = app_opt
            dec[(f"bayes_raw_c{c}", m)] = p < 1.0 / (1.0 + c)
            dec[(f"bayes_platt_c{c}", m)] = platt[m] < 1.0 / (1.0 + c)
            base = {"c": c, "model_key": m, "model": MODELS[m]}
            i_min = int(np.argmin(curve))
            cost_rows.append({**base, "rule": "oracle_insample_min",
                              "approval_rate": float(RATES[i_min]),
                              "cost_per_applicant": float(curve[i_min] / n),
                              "note": "in-sample optimum, optimistic"})
            for rule in ("crossfit80", f"crossfit_opt_c{c}", f"bayes_raw_c{c}", f"bayes_platt_c{c}"):
                app = dec[(rule, m)]
                cn = counts(y, app, credit)
                cost_rows.append({**base, "rule": rule.replace(f"_c{c}", ""),
                                  "approval_rate": cn["approval_rate"],
                                  "cost_per_applicant": (c * cn["missed_defaulters_approved"]
                                                         + cn["good_rejected"]) / n,
                                  "missed_defaulters_approved": cn["missed_defaulters_approved"],
                                  "good_rejected": cn["good_rejected"],
                                  "chosen_rates_by_fold": json.dumps(chosen)
                                  if rule.startswith("crossfit_opt") else ""})
    part_b = pd.DataFrame(cost_rows)
    curves = pd.DataFrame(curve_rows)
    curves.to_csv(out / "cost_curves_insample.csv", index=False)
    # model ranking at every grid approval rate (cost = (c+1) * missed + const at fixed rate)
    piv = curves[curves.c == COSTS[0]].pivot(index="approval_rate", columns="model_key",
                                             values="approved_defaulters")
    grid_cmp = {"grid_rates": int(len(piv)),
                "rates_u1_fewer_missed": int((piv["u1_bag3"] < piv[REF]).sum()),
                "rates_equal": int((piv["u1_bag3"] == piv[REF]).sum()),
                "rates_u1_more_missed": int((piv["u1_bag3"] > piv[REF]).sum()),
                "rates_u1_more_missed_list": [float(r) for r in piv.index[piv["u1_bag3"] > piv[REF]]]}

    # ---------------- paired bootstrap ----------------
    keys = list(dec)
    good = (y == 0).astype(np.float32)
    bad = (y == 1).astype(np.float32)
    M_cnt = np.empty((n, 2 * len(keys)), np.float32)  # missed defaulters, rejected goods
    for j, key in enumerate(keys):
        M_cnt[:, 2 * j] = bad * dec[key]
        M_cnt[:, 2 * j + 1] = good * (~dec[key])
    a80 = [k for k in keys if k[0] in ("crossfit80", "global80")]
    M_cr = np.empty((n, 2 * len(a80)), np.float64)  # exposure of approved bad, credit approved good
    for j, key in enumerate(a80):
        M_cr[:, 2 * j] = credit * (y == 1) * dec[key]
        M_cr[:, 2 * j + 1] = credit * (y == 0) * dec[key]
    order_desc = {m: np.argsort(-scores[m], kind="mergesort") for m in MODELS}
    rng = np.random.default_rng(SEED)
    B = a.n_boot
    S_cnt = np.empty((B, M_cnt.shape[1]), np.float64)
    S_cr = np.empty((B, M_cr.shape[1]), np.float64)
    S_glob = {m: np.empty((B, 2)) for m in MODELS}  # recomputed top-20%: caught, exposure missed
    ybad_credit = credit * (y == 1)
    for b0 in range(0, B, a.batch):
        bs = range(b0, min(B, b0 + a.batch))
        W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in bs]).astype(np.float32)
        S_cnt[b0:b0 + len(bs)] = W @ M_cnt
        S_cr[b0:b0 + len(bs)] = W.astype(np.float64) @ M_cr
        for i, b in enumerate(bs):
            w = W[i].astype(np.float64)
            tot_bad_credit = w @ ybad_credit
            for m, o in order_desc.items():
                wo = w[o]
                cw = np.cumsum(wo)
                cut = int(np.searchsorted(cw, 0.2 * cw[-1], side="right"))
                caught = (wo[:cut] * y[o][:cut]).sum()
                exp_missed = tot_bad_credit - (wo[:cut] * ybad_credit[o][:cut]).sum()
                S_glob[m][b] = (caught, exp_missed)
    col = {key: j for j, key in enumerate(keys)}
    colc = {key: j for j, key in enumerate(a80)}

    def missed(key):
        return S_cnt[:, 2 * col[key]]

    def rejgood(key):
        return S_cnt[:, 2 * col[key] + 1]

    def exposure(key):
        return S_cr[:, 2 * colc[key]]

    def cred_good(key):
        return S_cr[:, 2 * colc[key] + 1]

    diffs = []
    for m in MODELS:
        if m == REF:
            continue
        for rule in ("crossfit80", "global80"):
            km, kr = (rule, m), (rule, REF)
            if rule == "crossfit80":
                d_caught = -(missed(km) - missed(kr))  # same resample -> same total defaulters
                d_exp = exposure(km) - exposure(kr)
                boot_kind = "decisions fixed"
            else:
                d_caught = S_glob[m][:, 0] - S_glob[REF][:, 0]
                d_exp = S_glob[m][:, 1] - S_glob[REF][:, 1]
                boot_kind = "top-20% recomputed per resample"
            pt_m = part_a[(part_a.rule == rule) & (part_a.model_key == m)].iloc[0]
            pt_r = part_a[(part_a.rule == rule) & (part_a.model_key == REF)].iloc[0]
            point_c = int(pt_m.caught_defaulters_rejected - pt_r.caught_defaulters_rejected)
            point_e = float(pt_m.exposure_approved_defaulters - pt_r.exposure_approved_defaulters)
            for metric, point, arr in (
                    ("caught_defaulters", point_c, d_caught),
                    ("caught_per_100k_applicants", point_c / n * 1e5, d_caught / n * 1e5),
                    ("exposure_approved_defaulters", point_e, d_exp)):
                mean, lo, hi = ci(arr)
                diffs.append({"rule": rule, "model_key": m, "reference": REF, "metric": metric,
                              "point": point, "boot_mean": mean, "ci_low": lo, "ci_high": hi,
                              "share_boot_gt0": float((arr > 0).mean()), "bootstrap": boot_kind})
            if rule == "crossfit80":
                for lgd in LGDS:
                    mean, lo, hi = ci(lgd * d_exp)
                    diffs.append({"rule": rule, "model_key": m, "reference": REF,
                                  "metric": f"illustrative_loss_lgd{lgd}", "point": lgd * point_e,
                                  "boot_mean": mean, "ci_low": lo, "ci_high": hi,
                                  "share_boot_gt0": float((lgd * d_exp > 0).mean()),
                                  "bootstrap": boot_kind})
                    for mg in MARGINS:
                        prof = (mg * (cred_good(km) - cred_good(kr)) - lgd * d_exp)
                        pt = (mg * float(pt_m.credit_approved_goods - pt_r.credit_approved_goods)
                              - lgd * point_e)
                        mean, lo, hi = ci(prof)
                        diffs.append({"rule": rule, "model_key": m, "reference": REF,
                                      "metric": f"net_profit_margin{mg}_lgd{lgd}", "point": pt,
                                      "boot_mean": mean, "ci_low": lo, "ci_high": hi,
                                      "share_boot_gt0": float((prof > 0).mean()),
                                      "bootstrap": boot_kind})
    for c in COSTS:
        for rule in ("crossfit80", f"crossfit_opt_c{c}", f"bayes_raw_c{c}", f"bayes_platt_c{c}"):
            km, kr = (rule, "u1_bag3"), (rule, REF)
            arr = (c * (missed(km) - missed(kr)) + (rejgood(km) - rejgood(kr))) / n
            pt_m = part_b[(part_b.c == c) & (part_b.model_key == "u1_bag3")
                          & (part_b.rule == rule.replace(f"_c{c}", ""))].iloc[0]
            pt_r = part_b[(part_b.c == c) & (part_b.model_key == REF)
                          & (part_b.rule == rule.replace(f"_c{c}", ""))].iloc[0]
            mean, lo, hi = ci(arr)
            diffs.append({"rule": rule, "model_key": "u1_bag3", "reference": REF,
                          "metric": f"cost_per_applicant_c{c}",
                          "point": float(pt_m.cost_per_applicant - pt_r.cost_per_applicant),
                          "boot_mean": mean, "ci_low": lo, "ci_high": hi,
                          "share_boot_gt0": float((arr > 0).mean()), "bootstrap": "decisions fixed"})
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / "diffs_vs_default_lgbm_bootstrap.csv", index=False)
    part_b.to_csv(out / "asymmetric_cost.csv", index=False)

    # ---------------- figure ----------------
    if not a.sample:
        make_figure(curves, part_b, Path(a.fig))

    summary = {
        "question": "Q7: at 80% approval, how many more defaulters does the final model catch than "
                    "default LightGBM; asymmetric misclassification costs",
        "inputs": {"u1": str(U1.relative_to(ROOT).as_posix()) + ":u1_bag3,u1_seed42",
                   "default_lightgbm": str(R6.relative_to(ROOT).as_posix()) + ":lightgbm",
                   "xgboost": str((R1 / "xgboost_all_features.csv").relative_to(ROOT).as_posix())
                   + ":PREDICTION",
                   "amt_credit": "data/raw/application_train.csv:AMT_CREDIT (read-only)",
                   "folds": "data/processed/folds.csv (read-only; fold column checked equal)"},
        "method": __doc__,
        "n": n, "smoke_sample": a.sample or None,
        "defaulters": int(y.sum()),
        "folds_sha256": sha256(FOLDS),
        "checks": checks,
        "crossfit80_thresholds_by_fold": thresholds,
        "grid_comparison_u1bag_vs_default_lgbm_missed_defaulters": grid_cmp,
        "n_boot": B, "seed": SEED,
        "assumptions": "c is a free cost ratio (not estimated). Exposure = sum of AMT_CREDIT of "
                       "approved defaulters, not a loss. Illustrative loss/profit use U8's assumed "
                       "margin {0.05,0.15} and LGD {0.45,0.75} (scripts/findings/u8_profit_curve.py), "
                       "not facts about Home Credit.",
        "kaggle_leaderboard_used": False,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(part_a.drop(columns=["credit_approved_goods"]).to_string())
    print(pf[["model_key", "fold", "caught_defaulters_rejected", "caught_minus_default_lgbm"]].to_string())
    print(part_b.drop(columns=["chosen_rates_by_fold", "note"]).to_string())
    print(diffs.to_string())
    print(json.dumps(grid_cmp))
    print("seconds", summary["seconds"])
    return out


def make_figure(curves, part_b, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"u1_bag3": "#257de0", "lgb_default": "#f47230"}  # validated default slots 1, 2
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for j, c in enumerate((5, 10)):
        ax, axd = axes[0, j], axes[1, j]
        sub = curves[curves.c == c]
        for m in COST_MODELS:
            s = sub[sub.model_key == m]
            ax.plot(s.approval_rate * 100, s.cost_per_applicant, color=colours[m], lw=2,
                    label=MODELS[m])
            i = int(s.cost_per_applicant.to_numpy().argmin())
            if m == "u1_bag3":  # hollow, larger ring so it stays visible when optima coincide
                ax.plot(s.approval_rate.iloc[i] * 100, s.cost_per_applicant.iloc[i], "o",
                        mfc="none", mec=colours[m], ms=13, mew=2.2, zorder=5)
            else:
                ax.plot(s.approval_rate.iloc[i] * 100, s.cost_per_applicant.iloc[i], "o",
                        color=colours[m], ms=7, mec="white", mew=1.5, zorder=4)
            ax.annotate(f"{s.approval_rate.iloc[i] * 100:.0f}%",
                        (s.approval_rate.iloc[i] * 100, s.cost_per_applicant.iloc[i]),
                        textcoords="offset points", xytext=(-10, -16 if m == "u1_bag3" else 10),
                        fontsize=8, color=colours[m])
        ax.axvline(80, color="#666666", lw=1, ls="--")
        ax.text(80.5, ax.get_ylim()[1] * 0.97, "80% approval", va="top", fontsize=8,
                color="#666666")
        ax.set_title(f"c = {c}: approved defaulter costs {c}x a rejected good applicant",
                     fontsize=9)
        ax.set_ylabel("Expected cost per applicant\n(units: one wrongly rejected good)")
        ax.grid(alpha=0.25)
        if j == 0:
            ax.legend(frameon=False, fontsize=9)
        a = sub[sub.model_key == "u1_bag3"].set_index("approval_rate").cost_per_applicant
        r = sub[sub.model_key == "lgb_default"].set_index("approval_rate").cost_per_applicant
        d = (a - r) * 1e5
        axd.plot(d.index * 100, d.values, color="#191919", lw=1.5)
        axd.axhline(0, color="#666666", lw=1)
        axd.axvline(80, color="#666666", lw=1, ls="--")
        axd.set_ylabel("U1 - default\nper 100k applicants")
        axd.set_xlabel("Approval rate (%), lowest predicted risk approved first")
        axd.grid(alpha=0.25)
    fig.suptitle("Higher c lowers the best approval rate; U1 costs less at every approval rate "
                 "from 7% to 99%\n(pooled OOF, 307,511 applicants; in-sample pooled cut-offs on a "
                 "1% grid; equal at 100%; rings/dots = in-sample optima)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
