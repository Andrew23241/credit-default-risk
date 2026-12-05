"""Idea 7 / U8: expected profit vs approval rate on saved OOF predictions (analysis only).

Loan-economics model (ASSUMPTIONS, not facts; stated in summary.json):
  approved non-defaulter earns  margin * AMT_CREDIT
  approved defaulter loses      LGD    * AMT_CREDIT
  rejected applicant            0
Default grid: LGD in {0.45, 0.75}, margin in {0.05, 0.15}. AMT_CREDIT is read (read-only)
from data/raw/application_train.csv by SK_ID_CURR. Profit is reported in currency units and
per applicant (total / n rows).

Per model and scenario:
  * in-sample curve: profit vs approval rate (approve lowest-PD first) -> max profit, the
    approval rate reaching it (oracle, optimistic), profit at 80% approval;
  * cross-fitted cutoff: for each fold k, the approval rate maximising profit on the other
    folds is chosen and the corresponding score quantile applied to fold k (never chooses on k);
  * break-even PD rule: approve if PD < margin/(margin+LGD), using raw scores (needs calibrated PD);
  * same rule after cross-fitted Platt scaling (logistic on logit(p) fitted on other folds).
Model differences vs a reference model: paired bootstrap (rows resampled) 95% CI for
max profit, profit@80% and cross-fitted profit (cut-offs held fixed from the full-sample fit).
The Kaggle leaderboard is not used anywhere.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEED = 42
RATES = np.round(np.arange(0.01, 1.0001, 0.01), 2)


def load_oofs(paths):
    """Return frame SK_ID_CURR, TARGET, fold, <model columns>."""
    out = None
    for p in paths:
        p = Path(p)
        df = pd.read_csv(p)
        if "PREDICTION" in df.columns:
            df = df[["SK_ID_CURR", "TARGET", "fold", "PREDICTION"]].rename(columns={"PREDICTION": p.stem})
        else:
            keep = [c for c in df.columns if c not in ("SK_ID_CURR", "TARGET", "fold")]
            df = df.rename(columns={c: f"{p.parent.name.split('_', 1)[-1]}:{c}" for c in keep})
        if out is None:
            out = df
        else:
            df = df.drop(columns=["TARGET"])
            out = out.merge(df, on=["SK_ID_CURR", "fold"], how="inner", validate="1:1")
    out["TARGET"] = out["TARGET"].astype(int)
    return out


def profit_vector(y, credit, margin, lgd):
    return np.where(y == 1, -lgd * credit, margin * credit)


def curve(score, gain, rates=RATES):
    """Total profit when approving the ceil(rate*n) lowest-score rows."""
    order = np.argsort(score, kind="mergesort")
    cum = np.concatenate([[0.0], np.cumsum(gain[order])])
    k = np.ceil(rates * len(score)).astype(int)
    return cum[k]


def crossfit_profit(score, gain, fold):
    total, chosen = 0.0, {}
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        r = RATES[int(np.argmax(curve(score[tr], gain[tr])))]
        thr = np.quantile(score[tr], r) if r < 1 else np.inf
        total += gain[te][score[te] <= thr].sum()
        chosen[int(f)] = float(r)
    return total, chosen


def platt_crossfit(score, y, fold):
    eps = 1e-6
    z = np.log(np.clip(score, eps, 1 - eps) / (1 - np.clip(score, eps, 1 - eps))).reshape(-1, 1)
    out = np.empty_like(score, dtype=float)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(z[tr], y[tr])
        out[te] = lr.predict_proba(z[te])[:, 1]
    return out


def analyse(df, models, scenarios, n_boot, reference):
    y = df["TARGET"].to_numpy()
    credit = df["AMT_CREDIT"].to_numpy(dtype=float)
    fold = df["fold"].to_numpy()
    n = len(df)
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, n, n) for _ in range(n_boot)]
    i80 = int(np.where(RATES == 0.80)[0][0])
    rows, curves, diffs = [], [], []
    platt = {m: platt_crossfit(df[m].to_numpy(float), y, fold) for m in models}
    for margin, lgd in scenarios:
        gain = profit_vector(y, credit, margin, lgd)
        be = margin / (margin + lgd)
        per = {}
        for m in models:
            s = df[m].to_numpy(float)
            c = curve(s, gain)
            cf, chosen = crossfit_profit(s, gain, fold)
            raw_be = gain[s < be].sum()
            cal_be = gain[platt[m] < be].sum()
            rows.append({"model": m, "margin": margin, "lgd": lgd, "breakeven_pd": be,
                         "approve_all_profit": float(gain.sum()),
                         "max_profit_insample": float(c.max()),
                         "opt_approval_rate_insample": float(RATES[int(np.argmax(c))]),
                         "profit_at_80": float(c[i80]),
                         "crossfit_profit": float(cf),
                         "crossfit_rates_by_fold": json.dumps(chosen),
                         "breakeven_raw_profit": float(raw_be),
                         "breakeven_raw_approval": float((s < be).mean()),
                         "breakeven_platt_profit": float(cal_be),
                         "breakeven_platt_approval": float((platt[m] < be).mean()),
                         "mean_pd_raw": float(s.mean()), "mean_pd_platt": float(platt[m].mean()),
                         "default_rate": float(y.mean()), "n": n})
            for r, v in zip(RATES, c):
                curves.append({"model": m, "margin": margin, "lgd": lgd, "approval_rate": float(r),
                               "profit": float(v), "profit_per_applicant": float(v / n)})
            # fixed decisions for bootstrap of cross-fitted profit
            approve_cf = np.zeros(n, bool)
            for f, r in chosen.items():
                tr, te = fold != f, fold == f
                thr = np.quantile(s[tr], r) if r < 1 else np.inf
                approve_cf[te] = s[te] <= thr
            per[m] = (s, approve_cf)
        if reference not in per:
            continue
        for m in models:
            if m == reference:
                continue
            stats = []
            for b in boots:
                g = gain[b]
                vals = []
                for mm in (m, reference):
                    s, acf = per[mm]
                    c = curve(s[b], g)
                    vals.append((c.max(), c[i80], g[acf[b]].sum()))
                stats.append(np.subtract(vals[0], vals[1]))
            stats = np.asarray(stats)
            for j, name in enumerate(["max_profit", "profit_at_80", "crossfit_profit"]):
                lo, hi = np.percentile(stats[:, j], [2.5, 97.5])
                diffs.append({"model": m, "reference": reference, "margin": margin, "lgd": lgd,
                              "metric": name, "boot_mean_diff": float(stats[:, j].mean()),
                              "ci_low": float(lo), "ci_high": float(hi), "n_boot": len(boots)})
    return pd.DataFrame(rows), pd.DataFrame(curves), pd.DataFrame(diffs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", nargs="+", required=True)
    ap.add_argument("--models", nargs="*", default=None, help="subset of model columns")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--margins", nargs="+", type=float, default=[0.05, 0.15])
    ap.add_argument("--lgds", nargs="+", type=float, default=[0.45, 0.75])
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sample-frac", type=float, default=0.05, help="label for the smoke run dir only (pilot OOFs are a 5% sample)")
    a = ap.parse_args(argv)
    df = load_oofs(a.oof)
    credit = pd.read_csv(ROOT / "data" / "raw" / "application_train.csv", usecols=["SK_ID_CURR", "AMT_CREDIT"])
    df = df.merge(credit, on="SK_ID_CURR", how="left", validate="1:1")
    assert df["AMT_CREDIT"].notna().all()
    models = a.models or [c for c in df.columns if c not in ("SK_ID_CURR", "TARGET", "fold", "AMT_CREDIT")]
    ref = a.reference or models[0]
    scenarios = [(m, l) for m in a.margins for l in a.lgds]
    if a.out:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    else:
        from scripts.pilots.common import pilot_run_dir
        out = Path(pilot_run_dir("u8_profit_curve", sample_frac=a.sample_frac, args=vars(a)))
    summ, curves, diffs = analyse(df, models, scenarios, a.n_boot, ref)
    summ.to_csv(out / "profit_summary.csv", index=False)
    curves.to_csv(out / "profit_curves.csv", index=False)
    diffs.to_csv(out / "profit_diffs_bootstrap.csv", index=False)
    (out / "summary.json").write_text(json.dumps({
        "oof": a.oof, "models": models, "reference": ref, "n_rows": len(df),
        "assumptions": "Illustrative loan economics, NOT facts: profit = margin*AMT_CREDIT for approved "
                       "non-defaulters, -LGD*AMT_CREDIT for approved defaulters; single period, no "
                       "funding cost, no recoveries timing, no rejected-applicant value.",
        "scenarios": scenarios, "n_boot": a.n_boot,
        "caveats": ["in-sample max profit/optimal rate are optimistic (oracle cut-off)",
                    "bootstrap CI holds the cross-fitted cut-offs fixed",
                    "OOF rows are a smoke sample when pilot inputs are used"]}, indent=2), encoding="utf-8")
    print(out)
    print(summ.drop(columns=["crossfit_rates_by_fold"]).to_string())
    print(diffs.to_string())
    return out


if __name__ == "__main__":
    main()
