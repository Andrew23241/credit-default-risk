"""R1 follow-up checks: exploratory and post hoc (not pre-registered). Saved predictions only, no model refit.

Written after the R1 verification review (audit/R1_code_review.md), so that the numbers quoted from that review
cite a committed script and output. Nothing here changes a pre-registered R1 result
(tables/external_per_source.csv, tables/external_tost.csv, results/external_v2/summary.json).

  [1]  the vectorised paired DeLong used below, checked against src.metrics.delong_test
  [2]  seed-bag effect: AUROC of the 10-seed mean prediction minus the mean single-seed AUROC, per arm
  [3]  single-seed DeLong (arm|s vs I|s), and a combined SE for the seed-averaged delta:
       sqrt(DeLong SE of the 10-seed bags ** 2 + seed SD of the paired deltas ** 2 / n_seeds); 90 % CI and TOST
  [4]  TL2 rows (descriptive): DeLong 90 % CI and TOST for the arms and the R1.4 learners
  [5]  per-fold AUROC deltas (arms: 10-seed bags; R1.4 learners: single runs)
  [6]  U1 single-run delta with the seed SD of the default-LightGBM arm deltas added to its DeLong SE
  [7]  member level (seed-42 push members): f5_v3x2, f5_v3haz and f5_v3aff vs f5_v3, all rows and TL2
  [8]  stacks (cross-fitted c_lr OOF): null-block swap control st7hazswap (st7 with f5_v3 replaced by f5_v3haz)
       vs st7, and st7x2rep vs st7hazswap; st7x2rep vs st7 repeated as a consistency check
  [9]  WoE scorecard (b) gain: a second-stage proxy, NOT a refit of the scorecard. Cross-fitted over the five
       outer folds: logistic regression of y on logit(saved scorecard OOF prediction) plus WoE-binned extra
       variables (<= 10 quantile bins on fit rows, missing in its own bin; categoricals top-9 + other + missing as
       in f4, or all levels; Laplace 0.5; fit-row WoE from 5 inner folds; LR C=1, lbfgs). Facts about the six
       forced external columns, occupation default rates, 13 proxy fits, 11 contrasts, and 20 placebo fits in
       which the occupation -> value lookup of the external columns is permuted (seed 20261225)
  [10] TL2 and per-fold deltas of five proxy contrasts; REGION_RATING_CLIENT level counts and default rates

Run (about 3-4 min):
  .venv/Scripts/python.exe -W ignore scripts/revision/r1_followup_checks.py > results/revision/r1_followup/checks.log 2>&1
Output: results/revision/r1_followup/checks.json (the log is the captured stdout).
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.revision.r1_external_ablation import (DEP_LEARNERS, _stack_info, _stack_scores,  # noqa: E402
                                                   _tl2_mask, load_cfg)
from src.metrics import delong_test  # noqa: E402

EXT_V2 = ROOT / "results" / "external_v2"
OUT_DIR = ROOT / "results" / "revision" / "r1_followup"
LABEL = ("exploratory, post hoc, not pre-registered; saved predictions only (no model refit); sections 9-10 are a "
         "second-stage proxy, not a refit of the WoE scorecard")
SHORT = {"woe_a|All_rebuilt": "woe_a", "woe_b|All_rebuilt": "woe_b", "logistic|All_rebuilt": "logistic",
         "u1|All_rebuilt": "u1"}
MAX_BINS, LAPLACE = 10, 0.5
E6 = ["ext2_occ_wage_rel_cze", "ext2_occ_wage_rel_logchange_cze", "ext2_occ_emp_share_cze", "ext2_occ_wage_rel_us",
      "ext2_log_income_minus_log_occ_wage_rel_cze", "ext2_scn_region_disp_income_rel"]


# ----------------------------------------------------------------------------- statistics

def delong(y, p1, p2):
    """Paired DeLong in the midrank form (Sun & Xu 2014): auc1, auc2, delta = auc1 - auc2, SE, two-sided p."""
    y = np.asarray(y).astype(bool)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    m, n = len(pos), len(neg)
    aucs, v10, v01 = [], [], []
    for p in (np.asarray(p1, float), np.asarray(p2, float)):
        x, z = p[pos], p[neg]
        tx, tz, tall = rankdata(x), rankdata(z), rankdata(np.r_[x, z])
        aucs.append((tall[:m].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((tall[:m] - tx) / n)
        v01.append(1.0 - (tall[m:] - tz) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    S = s10 / m + s01 / n
    d = aucs[0] - aucs[1]
    se = float(np.sqrt(max(S[0, 0] + S[1, 1] - 2 * S[0, 1], 0.0)))
    p = float(2 * norm.sf(abs(d / se))) if se > 0 else float("nan")
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "delta": float(d), "se": se, "p": p}


def tost(d, se, delta_m):
    return float(max(norm.sf((d + delta_m) / se), norm.cdf((d - delta_m) / se)))


def ci90(d, se):
    z = float(norm.ppf(0.95))
    return float(d - z * se), float(d + z * se)


def per_fold(y, pa, pr, fo):
    return [float(roc_auc_score(y[fo == k], pa[fo == k]) - roc_auc_score(y[fo == k], pr[fo == k]))
            for k in range(1, 6)]


# ----------------------------------------------------------------------------- data

def load_preds():
    ids, y = np.load(EXT_V2 / "ids.npy"), np.load(EXT_V2 / "y.npy")
    preds, fold_of = {}, np.zeros(len(y), np.int64)
    for k in range(1, 6):
        dd = np.load(EXT_V2 / f"fold{k}_preds.npz")
        va = dd["valid_idx"]
        fold_of[va] = k
        for key in dd.files:
            if key != "valid_idx":
                preds.setdefault(key, np.full(len(y), np.nan))[va] = dd[key]
    assert (fold_of > 0).all(), "fold predictions do not cover every row"
    return ids, y, preds, fold_of


def push_member(tag, meta, n):
    """Seed-42 OOF prediction of a push member (results/push/runs/<tag>), in meta train_ids order."""
    o = np.full(n, np.nan)
    for k in range(1, 6):
        va = np.asarray(meta["folds"][k - 1]["valid"])
        o[va] = np.load(ROOT / "results" / "push" / "runs" / tag / f"fold{k}_seed42_valid.npy")
    assert np.isfinite(o).all(), tag
    return o


# ----------------------------------------------------------------------------- second-stage WoE proxy

def bins_fit(v_tr, kind):
    if kind == "num":
        v = np.asarray(v_tr, float)
        v = v[np.isfinite(v)]
        return ("num", np.unique(np.quantile(v, np.linspace(0, 1, MAX_BINS + 1)[1:-1])))
    cnt = pd.Series(v_tr, dtype="string").dropna().value_counts()
    return ("cat", list(cnt.index[:MAX_BINS - 1]) if kind == "cat9" else list(cnt.index))


def bins_tf(spec, v):
    """Bin index per row and the number of bins (numeric: quantile bins + missing; categorical: levels + other +
    missing)."""
    if spec[0] == "num":
        edges = spec[1]
        v = np.asarray(v, float)
        out = np.searchsorted(edges, v, side="right")
        out[~np.isfinite(v)] = len(edges) + 1
        return out, len(edges) + 2
    lv = spec[1]
    s = pd.Series(v, dtype="string")
    out = s.map({l: i for i, l in enumerate(lv)}).astype("float64").to_numpy()
    out = np.where(np.isnan(out), len(lv), out)
    out[s.isna().to_numpy()] = len(lv) + 1
    return out.astype(np.int64), len(lv) + 2


def woe_map(b, yy, n):
    bad = np.bincount(b, weights=yy, minlength=n)
    good = np.bincount(b, minlength=n).astype(float) - bad
    return np.log(((good + LAPLACE) / (good.sum() + LAPLACE * n)) / ((bad + LAPLACE) / (bad.sum() + LAPLACE * n)))


def second_stage(y, fo, base_p, variables):
    """Pooled OOF probability of the cross-fitted second stage. variables: list of (values over all rows, or a
    callable (fit_idx, eval_idx) -> (fit values, eval values); kind in num | cat9 | catall)."""
    pc = np.clip(base_p, 1e-7, 1 - 1e-7)
    z = np.log(pc / (1 - pc))
    out = np.full(len(y), np.nan)
    for k in range(1, 6):
        tr, te = np.where(fo != k)[0], np.where(fo == k)[0]
        cols_tr, cols_te = [z[tr]], [z[te]]
        for v, kind in variables:
            v_tr, v_te = v(tr, te) if callable(v) else (v[tr], v[te])
            spec = bins_fit(v_tr, kind)
            btr, n = bins_tf(spec, v_tr)
            bte, _ = bins_tf(spec, v_te)
            w_tr = np.empty(len(tr))
            for fi, hi in StratifiedKFold(5, shuffle=True, random_state=42).split(btr, y[tr]):
                w_tr[hi] = woe_map(btr[fi], y[tr][fi], n)[btr[hi]]
            cols_tr.append(w_tr)
            cols_te.append(woe_map(btr, y[tr], n)[bte])
        lr = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(np.column_stack(cols_tr), y[tr])
        out[te] = lr.predict_proba(np.column_stack(cols_te))[:, 1]
    return out


# ----------------------------------------------------------------------------- main

def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def main():
    t0 = time.perf_counter()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cfg, arms_cfg = load_cfg()
    seeds = list(cfg["learner_main"]["seeds"])
    arms = [a for a in arms_cfg if a != "I"]
    delta_m = float(cfg["margin"]["delta_auroc"])
    ids, y, P, fo = load_preds()
    tl = _tl2_mask(ids)
    z = np.load(ROOT / "results" / "push" / "analysis" / "tl2_mask.npz")
    assert np.array_equal(pd.Series(z["tl2"], index=z["ids"]).reindex(ids).to_numpy(), tl), "TL2 masks differ"
    print(f"{LABEL}\nrows {len(y)}, TL2 rows {int(tl.sum())}, seeds {seeds}, arms {arms}, margin {delta_m}")
    res = {"label": LABEL, "git_head": _git_head(), "python": platform.python_version(), "numpy": np.__version__,
           "pandas": pd.__version__, "sklearn": sklearn.__version__, "n_rows": int(len(y)), "n_tl2": int(tl.sum()),
           "seeds": seeds, "arms": arms, "delta_m": delta_m}
    pbar = {a: np.mean([P[f"{a}|{s}"] for s in seeds], axis=0) for a in ["I"] + arms}

    print("\n[1] DeLong check against src.metrics.delong_test (All_rebuilt bag vs I bag)")
    ref, new = delong_test(y, pbar["All_rebuilt"], pbar["I"]), delong(y, pbar["All_rebuilt"], pbar["I"])
    res["delong_check"] = {"src_delta": float(ref["delta"]), "src_se": float(ref["se"]), "fast_delta": new["delta"],
                           "fast_se": new["se"], "abs_diff_delta": abs(float(ref["delta"]) - new["delta"]),
                           "abs_diff_se": abs(float(ref["se"]) - new["se"])}
    print("  src delta %.10f se %.10f | fast delta %.10f se %.10f" % (ref["delta"], ref["se"], new["delta"],
                                                                       new["se"]))

    print("\n[2] seed-bag effect (AUROC of the seed-averaged prediction minus the mean per-seed AUROC)")
    bag_rows = []
    for a in ["I"] + arms:
        single = float(np.mean([roc_auc_score(y, P[f"{a}|{s}"]) for s in seeds]))
        bag = float(roc_auc_score(y, pbar[a]))
        bag_rows.append({"arm": a, "mean_single_auroc": single, "bag_auroc": bag, "bag_minus_single": bag - single})
        print(f"  {a:12s} mean single {single:.6f}  bag {bag:.6f}  bag-single {bag - single:+.6f}")
    res["seed_bag"] = bag_rows

    print("\n[3] single-seed DeLong (arm|s vs I|s), and a combined SE for the seed-averaged delta")
    rows = []
    for a in arms:
        r = [delong(y, P[f"{a}|{s}"], P[f"I|{s}"]) for s in seeds]
        ds, ses, ps = (np.array([x[f] for x in r]) for f in ("delta", "se", "p"))
        bag = delong(y, pbar[a], pbar["I"])
        sd_seed = float(ds.std(ddof=1))
        se_comb = float(np.sqrt(bag["se"] ** 2 + sd_seed ** 2 / len(seeds)))
        lo, hi = ci90(bag["delta"], se_comb)
        se_single_total = float(np.sqrt(np.mean(ses ** 2) + sd_seed ** 2))
        rows.append({"arm": a, "seed_delta_min": float(ds.min()), "seed_delta_max": float(ds.max()),
                     "seed_delta_sd": sd_seed, "single_se_mean": float(ses.mean()),
                     "n_single_p_lt_05": int((ps < 0.05).sum()), "single_p_min": float(ps.min()),
                     "bag_delta": bag["delta"], "bag_se": bag["se"], "comb_se": se_comb, "comb_ci90_lo": lo,
                     "comb_ci90_hi": hi, "comb_tost": tost(bag["delta"], se_comb, delta_m),
                     "ratio_seed_sd_to_single_se": sd_seed / float(ses.mean()),
                     "single_total_se": se_single_total,
                     "single_total_over_delong": se_single_total / float(ses.mean())})
    df = pd.DataFrame(rows)
    print(df.to_string(float_format=lambda v: f"{v:.6g}"))
    print("  combined-SE 90 %% CIs span [%+.6f, %+.6f]; max comb TOST p %.3g" % (
        df["comb_ci90_lo"].min(), df["comb_ci90_hi"].max(), df["comb_tost"].max()))
    res["seed_combined"] = rows

    pairs = [(f"arm {a}", pbar[a], pbar["I"]) for a in arms]
    pairs += [(SHORT[k_arm], P[k_arm], P[k_ref]) for _, k_arm, k_ref in DEP_LEARNERS]
    print("\n[4] TL2 rows (n=%d): delta, SE, 90%% CI, p, TOST p (descriptive; TL2 was not pre-registered for TOST)"
          % tl.sum())
    tl_rows = []
    for name, pa, pr in pairs:
        r = delong(y[tl], pa[tl], pr[tl])
        lo, hi = ci90(r["delta"], r["se"])
        tl_rows.append({"row": name, "auroc": r["auc1"], "auroc_ref": r["auc2"], "delta": r["delta"], "se": r["se"],
                        "ci90_lo": lo, "ci90_hi": hi, "p": r["p"], "tost": tost(r["delta"], r["se"], delta_m)})
    print(pd.DataFrame(tl_rows).to_string(float_format=lambda v: f"{v:.6g}"))
    res["tl2"] = tl_rows

    print("\n[5] per-fold AUROC deltas")
    pf = pd.DataFrame({name: per_fold(y, pa, pr, fo) for name, pa, pr in pairs},
                      index=[f"fold{k}" for k in range(1, 6)]).T
    pf["n_pos_folds"] = (pf[[f"fold{k}" for k in range(1, 6)]] > 0).sum(axis=1)
    print(pf.to_string(float_format=lambda v: f"{v:+.6f}"))
    res["per_fold"] = pf.reset_index().rename(columns={"index": "row"}).to_dict(orient="records")

    print("\n[6] U1 single-run delta with the seed SD of the default-LightGBM arm deltas added")
    u = delong(y, P["u1|All_rebuilt"], P["u1|I"])
    res["u1_seed_sensitivity"] = []
    sd_ar = float(df.set_index("arm").loc["All_rebuilt", "seed_delta_sd"])
    for sd_name, sd in [("All_rebuilt seed SD", sd_ar), ("max arm seed SD", float(df["seed_delta_sd"].max()))]:
        se_t = float(np.sqrt(u["se"] ** 2 + sd ** 2))
        lo, hi = ci90(u["delta"], se_t)
        res["u1_seed_sensitivity"].append({"added": sd_name, "seed_sd": sd, "delta": u["delta"],
                                           "delong_se": u["se"], "total_se": se_t, "ci90_lo": lo, "ci90_hi": hi,
                                           "tost": tost(u["delta"], se_t, delta_m)})
        print(f"  U1 delta {u['delta']:+.6f} DeLong SE {u['se']:.6f}; + {sd_name} {sd:.6f} -> total SE "
              f"{se_t:.6f}, 90% CI [{lo:+.6f}, {hi:+.6f}], TOST {tost(u['delta'], se_t, delta_m):.3g}")

    print("\n[7] member level vs f5_v3 (seed-42 push members; all rows and TL2)")
    meta = json.loads((ROOT / "results" / "push" / "cache" / "meta.json").read_text(encoding="utf-8"))
    assert np.array_equal(np.asarray(meta["train_ids"]), ids) and np.array_equal(np.asarray(meta["y"]), y)
    base = push_member("f5_v3", meta, len(y))
    mem_rows = []
    for tag in ["f5_v3x2", "f5_v3haz", "f5_v3aff"]:
        m = push_member(tag, meta, len(y))
        r, rt = delong(y, m, base), delong(y[tl], m[tl], base[tl])
        mem_rows.append({"member": tag, "auroc": r["auc1"], "auroc_ref": r["auc2"], "delta": r["delta"],
                         "se": r["se"], "p": r["p"], "tl2_delta": rt["delta"], "tl2_p": rt["p"],
                         "corr_with_f5_v3": float(np.corrcoef(m, base)[0, 1])})
    print(pd.DataFrame(mem_rows).to_string(float_format=lambda v: f"{v:.6g}"))
    res["members"] = mem_rows

    print("\n[8] stacks (cross-fitted c_lr OOF): null-block swap control")
    names = ["st7", "st7hazswap", "st7x2rep"]
    st = {n: _stack_scores(n, ids) for n in names}
    for n in names:
        assert st[n] is not None and np.isfinite(st[n]).all(), f"stack {n} missing or incomplete"
        info = _stack_info(n)
        print(f"  {n}: chosen {info['chosen']}; members {', '.join(info['members'])}")
    res["stacks"] = {"members": {n: _stack_info(n)["members"] for n in names}, "contrasts": []}
    for a, b in [("st7hazswap", "st7"), ("st7x2rep", "st7hazswap"), ("st7x2rep", "st7")]:
        r, rt = delong(y, st[a], st[b]), delong(y[tl], st[a][tl], st[b][tl])
        lo, hi = ci90(r["delta"], r["se"])
        res["stacks"]["contrasts"].append({"a": a, "b": b, **r, "ci90_lo": lo, "ci90_hi": hi,
                                           "tost": tost(r["delta"], r["se"], delta_m), "tl2_auc1": rt["auc1"],
                                           "tl2_auc2": rt["auc2"], "tl2_delta": rt["delta"], "tl2_se": rt["se"],
                                           "tl2_p": rt["p"]})
        print(f"  {a:10s} vs {b:10s}: AUROC {r['auc1']:.6f} vs {r['auc2']:.6f}, delta {r['delta']:+.6f} "
              f"SE {r['se']:.6f} 90% [{lo:+.6f}, {hi:+.6f}] p {r['p']:.3g} TOST {tost(r['delta'], r['se'], delta_m):.3g}"
              f" | TL2 {rt['delta']:+.6f} p {rt['p']:.3g}")

    print("\n[9] WoE scorecard (b): second-stage proxy (exploratory; NOT a refit of the scorecard)")
    app = pd.read_csv(ROOT / "data" / "raw" / "application_train.csv",
                      usecols=["SK_ID_CURR", "TARGET", "OCCUPATION_TYPE", "AMT_INCOME_TOTAL", "REGION_RATING_CLIENT"])
    app = app.set_index("SK_ID_CURR").loc[ids]
    assert np.array_equal(app["TARGET"].to_numpy(), y)
    ext = pd.read_parquet(ROOT / "data" / "external" / "features" / "external_features_train.parquet")
    ext = ext.set_index("SK_ID_CURR").loc[ids]
    occ = app["OCCUPATION_TYPE"].astype("string")
    facts = {"occupation_missing_share": float(occ.isna().mean()), "columns": {}}
    print("  rows with occupation missing: %.4f" % facts["occupation_missing_share"])
    for c in E6[:4]:
        g = pd.DataFrame({"o": occ.fillna("<NA>"), "v": ext[c]}).groupby("o")["v"].nunique(dropna=False)
        na_miss = float(ext[c][occ.isna()].isna().mean())
        na_pres = float(ext[c][occ.notna()].isna().mean())
        facts["columns"][c] = {"max_distinct_per_occupation": int(g.max()), "distinct_overall": int(ext[c].nunique()),
                               "nan_share_occ_missing": na_miss, "nan_share_occ_present": na_pres}
        print(f"  {c}: distinct values per occupation max {g.max()}, distinct overall {ext[c].nunique()}; NaN share "
              f"occupation missing {na_miss:.4f}, present {na_pres:.4f}")
    inc = app["AMT_INCOME_TOTAL"].to_numpy(float)
    gap = ext[E6[4]].to_numpy(float) - (np.log(inc) - np.log(ext[E6[0]].to_numpy(float)))
    fin = np.isfinite(gap)
    facts["columns"][E6[4]] = {"minus_log_income_plus_log_wage_rel_min": float(gap[fin].min()),
                               "minus_log_income_plus_log_wage_rel_max": float(gap[fin].max()),
                               "rows_finite": int(fin.sum()), "nan_share": float(np.isnan(ext[E6[4]]).mean())}
    print(f"  {E6[4]} - (log income - log {E6[0]}): min {gap[fin].min():+.3e} max {gap[fin].max():+.3e} on "
          f"{int(fin.sum())} rows (constant -> the placebo rebuild of this column is exact up to a shift)")
    g = pd.DataFrame({"r": app["REGION_RATING_CLIENT"], "v": ext[E6[5]]})
    per_rating, per_value = g.groupby("r")["v"].nunique().to_dict(), g.groupby("v")["r"].nunique().to_dict()
    facts["region_column"] = {"distinct_values_per_rating": {int(k): int(v) for k, v in per_rating.items()},
                              "ratings_per_value": {repr(float(k)): int(v) for k, v in per_value.items()}}
    print("  region column: distinct per rating", per_rating, "ratings per value", per_value)
    vc = occ.value_counts()
    top9 = list(vc.index[:9])
    dr = pd.DataFrame({"n": vc, "default_rate": pd.Series(y, index=occ.index).groupby(occ).mean()})
    dr = dr.sort_values("n", ascending=False)
    dr["in_top9"] = dr.index.isin(top9)
    print(dr.to_string(float_format=lambda v: f"{v:.4f}"))
    other = occ.isin([o for o in vc.index if o not in top9]).fillna(False).to_numpy()
    facts["occupation_default_rates"] = [{"occupation": str(k), "n": int(v["n"]), "default_rate": float(v["default_rate"]),
                                          "in_top9": bool(v["in_top9"])} for k, v in dr.iterrows()]
    facts["other_default_rate"] = float(y[other].mean())
    facts["missing_occupation_default_rate"] = float(y[occ.isna().to_numpy()].mean())
    print("  pooled 'other' default rate %.4f, missing-occupation default rate %.4f" % (
        facts["other_default_rate"], facts["missing_occupation_default_rate"]))
    res["woe_b_proxy"] = {"facts": facts}

    E = {c: ext[c].to_numpy(float) for c in E6}
    reg = app["REGION_RATING_CLIENT"].to_numpy(float)
    occ_arr = occ.to_numpy(dtype=object)

    def int_inc_rel(tr, te):
        """Internal analogue of ext2_log_income_minus_log_occ_wage_rel_cze: log income minus the fit-row mean log
        income of the applicant's occupation (missing occupation -> NaN)."""
        li = np.log(inc)
        s = pd.Series(li[tr]).groupby(pd.Series(occ_arr[tr]).fillna("<NA>").to_numpy()).mean()
        v = li - pd.Series(occ_arr).fillna("<NA>").map(s).to_numpy(float)
        v[pd.isna(occ_arr)] = np.nan
        return v[tr], v[te]

    ext_vars = [(E[c], "num") for c in E6]
    int_vars = [(occ_arr, "catall"), (reg, "num"), (inc, "num"), (int_inc_rel, "num")]
    base_I, base_b = P["woe|I"], P["woe_b|All_rebuilt"]
    runs = {
        "S0 base(woe|I)": (base_I, []),
        "S1 +ext6": (base_I, ext_vars),
        "S1r +ext5 (B_rebuilt only)": (base_I, ext_vars[:5]),
        "S1g +region ext column only": (base_I, ext_vars[5:]),
        "S7 +REGION_RATING_CLIENT": (base_I, [(reg, "num")]),
        "S8 +AMT_INCOME_TOTAL": (base_I, [(inc, "num")]),
        "S5 +OCCUPATION_TYPE top9": (base_I, [(occ_arr, "cat9")]),
        "S6 +OCCUPATION_TYPE all levels": (base_I, [(occ_arr, "catall")]),
        "S2 +int4 (occ all, region, income, income-vs-occ mean)": (base_I, int_vars),
        "S3 +int4 +ext6": (base_I, int_vars + ext_vars),
        "S9 +occ all +ext4 occ lookups": (base_I, [(occ_arr, "catall")] + ext_vars[:4]),
        "T0 base(woe_b)": (base_b, []),
        "T2 woe_b +int4": (base_b, int_vars),
    }
    pred = {}
    for name, (b, vs) in runs.items():
        pred[name] = second_stage(y, fo, b, vs)
        print(f"  {name:58s} pooled AUROC {roc_auc_score(y, pred[name]):.6f}  ({time.perf_counter() - t0:.0f}s)",
              flush=True)
    saved = {"woe_I": float(roc_auc_score(y, base_I)), "woe_b": float(roc_auc_score(y, base_b))}
    saved["delta"] = saved["woe_b"] - saved["woe_I"]
    print("  reference: saved woe|I %.6f, saved woe_b %.6f, saved delta %+.6f" % (saved["woe_I"], saved["woe_b"],
                                                                                  saved["delta"]))
    S0, S2 = "S0 base(woe|I)", "S2 +int4 (occ all, region, income, income-vs-occ mean)"
    contr = [("S1 +ext6", S0), ("S1r +ext5 (B_rebuilt only)", S0), ("S1g +region ext column only", S0),
             ("S7 +REGION_RATING_CLIENT", S0), ("S8 +AMT_INCOME_TOTAL", S0), ("S5 +OCCUPATION_TYPE top9", S0),
             ("S6 +OCCUPATION_TYPE all levels", S0), (S2, S0), ("S3 +int4 +ext6", S2),
             ("S9 +occ all +ext4 occ lookups", "S6 +OCCUPATION_TYPE all levels"), ("T2 woe_b +int4", "T0 base(woe_b)")]
    res["woe_b_proxy"].update({"saved": saved, "auroc": {k: float(roc_auc_score(y, v)) for k, v in pred.items()},
                               "contrasts": []})
    for a, b in contr:
        r = delong(y, pred[a], pred[b])
        res["woe_b_proxy"]["contrasts"].append({"a": a, "b": b, **r})
        print(f"  {a[:46]:46s} - {b[:30]:30s}: delta {r['delta']:+.6f} SE {r['se']:.6f} p {r['p']:.3g}")
    real = delong(y, pred["S1 +ext6"], pred[S0])["delta"]
    res["woe_b_proxy"]["share_of_saved_delta_S1_minus_S0"] = real / saved["delta"]
    print(f"  S1 - S0 reproduces {real / saved['delta']:.1%} of the saved woe_b - woe|I delta")
    # placebo: permute the occupation -> value lookup (one permutation shared by the four occupation columns; the
    # income column rebuilt from the permuted CZE wage); the region column is kept (any relabelling of its three
    # levels bins identically)
    rng = np.random.default_rng(20261225)
    occs = sorted(o for o in pd.unique(occ.dropna()))
    lk = {c: pd.Series(E[c]).groupby(pd.Series(occ_arr).fillna("<NA>").to_numpy()).first() for c in E6[:4]}
    plac = []
    for _ in range(20):
        perm = dict(zip(occs, rng.permutation(occs)))
        src = pd.Series(occ_arr).map(perm).to_numpy(dtype=object)   # occupation whose values this row now gets
        vals = {c: pd.Series(src).map(lk[c]).to_numpy(float) for c in E6[:4]}
        vals[E6[4]] = np.log(inc) - np.log(vals[E6[0]])
        pj = second_stage(y, fo, base_I, [(vals[c], "num") for c in E6[:5]] + [ext_vars[5]])
        plac.append(delong(y, pj, pred[S0])["delta"])
    plac = np.array(plac)
    rank = int((plac >= real).sum()) + 1
    res["woe_b_proxy"]["placebo"] = {"n": len(plac), "seed": 20261225, "deltas": plac.tolist(),
                                     "mean": float(plac.mean()), "sd": float(plac.std(ddof=1)),
                                     "min": float(plac.min()), "max": float(plac.max()),
                                     "real_S1_minus_S0": real, "rank_of_real_from_top_of_21": rank}
    print(f"  placebo (20 occupation permutations) S4 - S0: mean {plac.mean():+.6f} sd {plac.std(ddof=1):.6f} min "
          f"{plac.min():+.6f} max {plac.max():+.6f}; real S1 - S0 {real:+.6f}; rank of real among 21 = {rank} from top")

    print("\n[10] TL2 and per-fold deltas of the proxy contrasts (exploratory)")
    res["woe_b_proxy"]["tl2_per_fold"] = []
    for a, b in [("S1 +ext6", S0), ("S1g +region ext column only", S0), ("S1r +ext5 (B_rebuilt only)", S0),
                 (S2, S0), ("S3 +int4 +ext6", S2)]:
        r = delong(y[tl], pred[a][tl], pred[b][tl])
        f = per_fold(y, pred[a], pred[b], fo)
        res["woe_b_proxy"]["tl2_per_fold"].append({"a": a, "b": b, "tl2_delta": r["delta"], "tl2_se": r["se"],
                                                   "tl2_p": r["p"], "per_fold": f})
        print(f"  {a[:30]:30s} - {b[:14]:14s} TL2 delta {r['delta']:+.6f} SE {r['se']:.6f} p {r['p']:.3g} | per fold "
              + " ".join(f"{v:+.6f}" for v in f))
    r = delong(y[tl], base_b[tl], base_I[tl])
    res["woe_b_proxy"]["saved_tl2"] = {"delta": r["delta"], "se": r["se"], "p": r["p"]}
    print(f"  saved woe_b - woe|I on TL2: {r['delta']:+.6f} (p {r['p']:.3g})")
    res["region_levels"] = {}
    for nm, msk in [("all", np.ones(len(y), bool)), ("TL2", tl), ("not TL2", ~tl)]:
        d = pd.DataFrame({"r": reg[msk], "y": y[msk]}).groupby("r")["y"].agg(["size", "mean"])
        res["region_levels"][nm] = {int(k): {"n": int(v["size"]), "default_rate": float(v["mean"])}
                                    for k, v in d.iterrows()}
        print(" ", nm, {int(k): (int(v["size"]), round(float(v["mean"]), 4)) for k, v in d.iterrows()})

    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "checks.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'checks.json'} ({res['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
