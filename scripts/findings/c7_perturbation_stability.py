"""C7: decision stability under small changes to self-reported / declared inputs (pilot).

Question: if an applicant shifts a declared field slightly (income +-5/10%, loan amount +-5%,
employment +-30 days, one child more/less), how many accept/reject decisions flip, how large
is the PD change, and is lying "upward" on income rewarded (PD goes down)? Default vs U1-tuned
LightGBM.

Protocol (pilot, non-official, outputs under results/smoke/ via pilot_run_dir):
  * stratified ``--sample-frac`` (default 0.2) of application_train with external features
    (scripts/pilots/common.load_sample), fixed folds (folds.csv), outer fold ``--fold`` (1);
  * a FoldCategoricalEncoder is fitted on the outer-train rows (same seed/settings as
    common.encoded_fold); the training matrix comes from encoded_fold (cache) and the
    encoder's ``transform`` of the unperturbed validation rows is checked against the cached
    validation matrix (``valid_matrix_max_abs_diff`` in summary.json);
  * models fitted on outer-train rows only: ``default`` = common.baseline_lgbm,
    ``tuned_u1`` = src.traditional_models.tuned_lightgbm (cfgB, inner early stopping);
  * perturbation (one field at a time) is applied to the RAW validation rows; every
    application-level derived column that depends on the field is recomputed with the same
    formulas as src/data_loader.load_application (lines "derived = {}") and
    src/external_data.add_external_features (mirrored in ``recompute_derived``; a check that
    the recompute reproduces the loaded unperturbed values is stored as
    ``recompute_identity_max_abs_diff``), and the perturbed frame is re-encoded through the
    SAME fitted fold encoder (target/frequency/group maps and advanced features re-derived),
    so no encoded column is edited by hand. Relational aggregates (bureau, previous, ...) are
    not touched because they do not depend on the declared fields;
  * decision rule: approve the ``--approval-rate`` (0.8) share of validation rows with the
    lowest UNPERTURBED PD; the cut-off is fixed per model and re-used for perturbed scores;
  * per model x perturbation (eligible rows only): flip share (+ approve->reject and
    reject->approve), mean |dPD|, mean signed dPD (95% normal CI), share with lower PD;
    paired tuned-minus-default flip-share difference (95% normal CI on the paired indicator).

Perturbations (``PERTURBATIONS``):
  income_{+,-}{5,10}pct : AMT_INCOME_TOTAL * (1 +- p); all rows eligible.
  credit_{+,-}5pct      : AMT_CREDIT * (1 +- 0.05); AMT_ANNUITY and AMT_GOODS_PRICE unchanged.
  loan_{+,-}5pct        : AMT_CREDIT, AMT_ANNUITY and AMT_GOODS_PRICE all * (1 +- 0.05), i.e. a
                          proportionally smaller/larger loan with the same term and implied rate
                          (review addition: separates the amount effect from the credit/annuity
                          term-structure effect of credit_*). Eligibility follows AMT_CREDIT.
  employed_{+,-}30d     : employment length +-30 days, i.e. DAYS_EMPLOYED -30 / +30 (capped at
                          0); rows with the 365243 placeholder (NaN after loading) excluded.
  children_{+,-}1       : CNT_CHILDREN +-1 (the -1 variant only for rows with >=1 child);
                          CNT_FAM_MEMBERS moves by the same amount unless --no-family-comove.
Days are used as durations only; no calendar dates are derived. Kaggle leaderboard not used.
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
sys.path.insert(0, str(ROOT / "scripts" / "pilots"))

SEED = 42

# name -> (column, kind, amount); kind "mult": x*(1+amount); "add": x+amount
PERTURBATIONS = {
    "income_+5pct": ("AMT_INCOME_TOTAL", "mult", 0.05),
    "income_-5pct": ("AMT_INCOME_TOTAL", "mult", -0.05),
    "income_+10pct": ("AMT_INCOME_TOTAL", "mult", 0.10),
    "income_-10pct": ("AMT_INCOME_TOTAL", "mult", -0.10),
    "credit_+5pct": ("AMT_CREDIT", "mult", 0.05),
    "credit_-5pct": ("AMT_CREDIT", "mult", -0.05),
    # proportional loan rescale (same term / implied rate): credit, annuity, goods price together
    "loan_+5pct": ("AMT_CREDIT+AMT_ANNUITY+AMT_GOODS_PRICE", "mult", 0.05),
    "loan_-5pct": ("AMT_CREDIT+AMT_ANNUITY+AMT_GOODS_PRICE", "mult", -0.05),
    # employment length +30 days == DAYS_EMPLOYED - 30 (DAYS_EMPLOYED is negative)
    "employed_+30d": ("DAYS_EMPLOYED", "add", -30.0),
    "employed_-30d": ("DAYS_EMPLOYED", "add", 30.0),
    "children_+1": ("CNT_CHILDREN", "add", 1.0),
    "children_-1": ("CNT_CHILDREN", "add", -1.0),
}


# ----------------------------------------------------------------------------- derived columns
def recompute_derived(frame):
    """Recompute application-level derived columns from raw fields (in place copy returned).

    Mirrors src/data_loader.load_application (``derived`` block) and
    src/external_data.add_external_features for every column that depends on
    AMT_INCOME_TOTAL, AMT_CREDIT, AMT_ANNUITY, DAYS_EMPLOYED. Only columns already present in
    ``frame`` are overwritten (so the function never adds features the model did not see).
    """
    f = frame.copy()
    d = {}
    if {"AMT_INCOME_TOTAL", "AMT_ANNUITY", "AMT_CREDIT"}.issubset(f):
        inc, ann, cred = f["AMT_INCOME_TOTAL"], f["AMT_ANNUITY"], f["AMT_CREDIT"]
        d["annuity_to_income"] = ann / inc.replace(0, np.nan)
        d["credit_to_income"] = cred / inc.replace(0, np.nan)
        d["CREDIT_ANNUITY_RATIO"] = cred / ann.replace(0, np.nan)
        rates = []
        for n in range(6, 61, 6):
            growth = (ann * n) / cred.replace(0, np.nan)
            d[f"implicit_interest_growth_{n}m"] = growth
            d[f"implicit_interest_rate_{n}m"] = np.power(growth.clip(lower=0), 12.0 / n) - 1.0
            rates.append(d[f"implicit_interest_rate_{n}m"])
        d["implicit_interest_rate_min_60m"] = pd.concat(rates, axis=1).min(axis=1)
        d["implicit_interest_rate_max_60m"] = pd.concat(rates, axis=1).max(axis=1)
    if {"AMT_GOODS_PRICE", "AMT_CREDIT"}.issubset(f):
        d["downpayment_gap"] = f["AMT_GOODS_PRICE"] - f["AMT_CREDIT"]
    if {"DAYS_EMPLOYED", "DAYS_BIRTH"}.issubset(f):
        d["days_employed_to_birth"] = f["DAYS_EMPLOYED"] / f["DAYS_BIRTH"].replace(0, np.nan)
    for k, v in d.items():
        if k in f:
            f[k] = v.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    # external_data (sources B, C and the cross features), same order as add_external_features
    if {"applicant_income_to_ext_occ_ratio", "ext_occ_wage_index"}.issubset(f):
        f["applicant_income_to_ext_occ_ratio"] = (
            pd.to_numeric(f["AMT_INCOME_TOTAL"], errors="coerce")
            / f["ext_occ_wage_index"].replace(0, np.nan)).astype(np.float32)
    if {"net_disposable_income_after_col", "ext_oecd_annual_wage_benchmark"}.issubset(f):
        f["net_disposable_income_after_col"] = (
            pd.to_numeric(f["AMT_INCOME_TOTAL"], errors="coerce")
            - pd.to_numeric(f["AMT_ANNUITY"], errors="coerce").fillna(0)
            - f["ext_oecd_annual_wage_benchmark"]).astype(np.float32)
    if {"ext_source_mean_x_occ_wage_ratio", "ext_source_mean",
            "applicant_income_to_ext_occ_ratio"}.issubset(f):
        f["ext_source_mean_x_occ_wage_ratio"] = (
            f["ext_source_mean"] * f["applicant_income_to_ext_occ_ratio"]
        ).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    if {"annuity_to_net_disposable_income", "net_disposable_income_after_col"}.issubset(f):
        f["annuity_to_net_disposable_income"] = (
            f["AMT_ANNUITY"] / f["net_disposable_income_after_col"].replace(0, np.nan)
        ).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    for col in f.columns:
        if pd.api.types.is_float_dtype(f[col]):
            f[col] = f[col].replace([np.inf, -np.inf], np.nan)
    return f


DERIVED_COLUMNS = (
    ["annuity_to_income", "credit_to_income", "CREDIT_ANNUITY_RATIO", "downpayment_gap",
     "days_employed_to_birth", "implicit_interest_rate_min_60m", "implicit_interest_rate_max_60m",
     "applicant_income_to_ext_occ_ratio", "net_disposable_income_after_col",
     "ext_source_mean_x_occ_wage_ratio", "annuity_to_net_disposable_income"]
    + [f"implicit_interest_{k}_{n}m" for k in ("growth", "rate") for n in range(6, 61, 6)])


def recompute_identity_diff(frame):
    """Max relative abs difference between loaded and recomputed derived columns (NaN-aware)."""
    re = recompute_derived(frame)
    worst = 0.0
    for c in DERIVED_COLUMNS:
        if c not in frame:
            continue
        a = frame[c].to_numpy(dtype=np.float64)
        b = re[c].to_numpy(dtype=np.float64)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            return float("inf")
        m = ~np.isnan(a)
        if m.any():
            worst = max(worst, float(np.max(np.abs(a[m] - b[m]) / np.maximum(1.0, np.abs(a[m])))))
    return worst


def perturb(frame, name, family_comove=True):
    """Return (perturbed frame with derived columns recomputed, eligible boolean mask)."""
    col, kind, amount = PERTURBATIONS[name]
    f = frame.copy()
    if "+" in col:  # proportional multi-column rescale (loan_*)
        cols = col.split("+")
        eligible = f[cols[0]].notna().to_numpy()
        for c in cols:
            if c in f:
                v = f[c].astype(np.float64)
                f[c] = v.where(~eligible, v * (1.0 + amount)).astype(np.float32)
        return recompute_derived(f), eligible
    x = f[col].astype(np.float64)
    eligible = x.notna().to_numpy()
    if kind == "mult":
        new = x * (1.0 + amount)
    else:
        new = x + amount
    if col == "DAYS_EMPLOYED":
        new = new.clip(upper=0.0)
    if col == "CNT_CHILDREN":
        eligible &= (new >= 0).to_numpy()
        new = new.where(new >= 0, x)
        if family_comove and "CNT_FAM_MEMBERS" in f:
            fam = f["CNT_FAM_MEMBERS"].astype(np.float64)
            f["CNT_FAM_MEMBERS"] = (fam + np.where(eligible, amount, 0.0)).astype(
                f["CNT_FAM_MEMBERS"].dtype)
    new = new.where(eligible, x)
    f[col] = new.astype(f[col].dtype) if pd.api.types.is_integer_dtype(f[col]) else new.astype(np.float32)
    return recompute_derived(f), eligible


# ----------------------------------------------------------------------------- metrics
def approval_cutoff(p, approval_rate=0.8):
    """PD cut-off: rows with p <= cutoff are approved (``approval_rate`` share of rows)."""
    return float(np.quantile(np.asarray(p, dtype=float), approval_rate))


def stability_stats(p0, p1, cutoff, eligible=None):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    m = np.ones(len(p0), bool) if eligible is None else np.asarray(eligible, bool)
    p0, p1 = p0[m], p1[m]
    n = int(len(p0))
    if n == 0:
        return {"n_eligible": 0}
    a0, a1 = p0 <= cutoff, p1 <= cutoff
    flip = a0 != a1
    d = p1 - p0
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    fs = float(flip.mean())
    fse = float(np.sqrt(fs * (1 - fs) / n))
    return {
        "n_eligible": n,
        "flip_share": fs, "flip_ci_low": max(0.0, fs - 1.96 * fse),
        "flip_ci_high": min(1.0, fs + 1.96 * fse), "n_flips": int(flip.sum()),
        "approve_to_reject_share": float((a0 & ~a1).mean()),
        "reject_to_approve_share": float((~a0 & a1).mean()),
        "mean_abs_dpd": float(np.abs(d).mean()), "median_abs_dpd": float(np.median(np.abs(d))),
        "p95_abs_dpd": float(np.quantile(np.abs(d), 0.95)),
        "mean_dpd": float(d.mean()), "mean_dpd_ci_low": float(d.mean() - 1.96 * se),
        "mean_dpd_ci_high": float(d.mean() + 1.96 * se),
        "share_pd_lower": float((d < 0).mean()), "share_pd_higher": float((d > 0).mean()),
        "mean_rel_dpd": float(np.mean(d / np.maximum(p0, 1e-12))),
    }


def paired_flip_diff(flip_a, flip_b):
    """Mean of (flip_b - flip_a) per row with a 95% normal CI (paired indicators)."""
    diff = np.asarray(flip_b, float) - np.asarray(flip_a, float)
    n = len(diff)
    se = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"diff": float(diff.mean()), "ci_low": float(diff.mean() - 1.96 * se),
            "ci_high": float(diff.mean() + 1.96 * se), "n": int(n)}


def evaluate(models, base_valid_X, perturbed_X, eligible_masks, approval_rate=0.8):
    """models: {name: fitted estimator}; perturbed_X/eligible_masks: {pert: matrix/mask}.

    Returns (summary table, paired tuned-vs-default table, base predictions dict).
    """
    rows, base, flips = [], {}, {}
    for mname, model in models.items():
        p0 = model.predict_proba(base_valid_X)[:, 1]
        cut = approval_cutoff(p0, approval_rate)
        base[mname] = (p0, cut)
        for pname, Xp in perturbed_X.items():
            p1 = model.predict_proba(Xp)[:, 1]
            st = stability_stats(p0, p1, cut, eligible_masks[pname])
            col, kind, amount = PERTURBATIONS[pname]
            rows.append({"model": mname, "perturbation": pname, "column": col, "kind": kind,
                         "amount": amount, "approval_rate": approval_rate, "cutoff_pd": cut,
                         **st})
            flips[(mname, pname)] = ((p0 <= cut) != (p1 <= cut))[eligible_masks[pname]]
    table = pd.DataFrame(rows)
    paired = []
    names = list(models)
    if len(names) >= 2:
        a, b = names[0], names[1]
        for pname in perturbed_X:
            paired.append({"perturbation": pname, "model_a": a, "model_b": b,
                           **paired_flip_diff(flips[(a, pname)], flips[(b, pname)])})
    return table, pd.DataFrame(paired), base


def direction_summary(table):
    """Is upward income misreporting rewarded? (mean dPD < 0 with CI below 0)."""
    out = {}
    for mname, g in table.groupby("model"):
        for pname in ("income_+5pct", "income_+10pct"):
            r = g[g.perturbation == pname]
            if r.empty:
                continue
            r = r.iloc[0]
            out[f"{mname}:{pname}"] = {
                "mean_dpd": r["mean_dpd"], "ci": [r["mean_dpd_ci_low"], r["mean_dpd_ci_high"]],
                "share_pd_lower": r["share_pd_lower"],
                "reject_to_approve_share": r["reject_to_approve_share"],
                "rewarded": bool(r["mean_dpd_ci_high"] < 0)}
    return out


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--approval-rate", type=float, default=0.8)
    ap.add_argument("--perturbations", nargs="+", default=list(PERTURBATIONS),
                    choices=list(PERTURBATIONS))
    ap.add_argument("--models", nargs="+", default=["default", "tuned_u1"],
                    choices=["default", "tuned_u1"])
    ap.add_argument("--no-family-comove", action="store_true",
                    help="do not move CNT_FAM_MEMBERS together with CNT_CHILDREN")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args(argv)
    if a.n_jobs > 2:
        raise SystemExit("--n-jobs must be <= 2 (other jobs are running)")

    from common import baseline_lgbm, encoded_fold, load_sample, pilot_run_dir, write_summary
    from src.predict_kaggle import _features
    from src.preprocessing import FoldCategoricalEncoder
    from src.traditional_models import tuned_lightgbm
    from sklearn.metrics import roc_auc_score

    t0 = time.perf_counter()
    run_dir = Path(pilot_run_dir("c7_perturbation_stability", a.sample_frac, vars(a)))
    frame, y, splits = load_sample(a.sample_frac)
    enc_data = encoded_fold(frame, y, splits, fold=a.fold, sample_frac=a.sample_frac,
                            use_cache=not a.no_cache)
    tr, va = enc_data["train_idx"], enc_data["valid_idx"]
    t_load = time.perf_counter() - t0

    X = _features(frame)
    enc = FoldCategoricalEncoder(n_splits=5, random_state=SEED).fit(X.iloc[tr], y[tr])
    if list(enc.feature_names_out_) != list(enc_data["names"]):
        raise RuntimeError("Encoder feature names differ from encoded_fold")

    def encode(raw_valid):
        m = enc.transform(_features(raw_valid)).astype(np.float32)
        m[~np.isfinite(m)] = np.nan
        return m

    raw_valid = frame.iloc[va].reset_index(drop=True)
    base_X = encode(raw_valid)
    diff = np.abs(base_X - enc_data["valid"])
    both_nan = np.isnan(base_X) & np.isnan(enc_data["valid"])
    valid_diff = float(np.nanmax(np.where(both_nan, 0.0, diff))) if diff.size else 0.0
    identity_diff = recompute_identity_diff(raw_valid)

    perturbed_X, masks, changed = {}, {}, {}
    for pname in a.perturbations:
        pf, elig = perturb(raw_valid, pname, family_comove=not a.no_family_comove)
        Xp = encode(pf)
        perturbed_X[pname], masks[pname] = Xp, elig
        dif = ~((Xp == base_X) | (np.isnan(Xp) & np.isnan(base_X)))
        changed[pname] = sorted({enc_data["names"][j] for j in np.flatnonzero(dif.any(axis=0))})
    t_encode = time.perf_counter() - t0 - t_load

    models, fit_info = {}, {}
    for mname in a.models:
        t = time.perf_counter()
        if mname == "default":
            m = baseline_lgbm(n_jobs=a.n_jobs)
        else:
            m = tuned_lightgbm(random_state=SEED, fold=a.fold, n_jobs=a.n_jobs)
        m.fit(enc_data["train"], y[tr])
        models[mname] = m
        fit_info[mname] = {"fit_seconds": time.perf_counter() - t,
                           **{k: v for k, v in dict(getattr(m, "fit_info_", {})).items()}}

    table, paired, base = evaluate(models, base_X, perturbed_X, masks, a.approval_rate)
    for mname, (p0, cut) in base.items():
        fit_info[mname]["valid_auroc_unperturbed"] = float(roc_auc_score(y[va], p0))
        fit_info[mname]["cutoff_pd"] = cut
    table.to_csv(run_dir / "c7_stability_by_perturbation.csv", index=False)
    paired.to_csv(run_dir / "c7_paired_flip_diff.csv", index=False)
    pd.DataFrame([{"perturbation": k, "n_changed_encoded_columns": len(v),
                   "changed_encoded_columns": ";".join(v)} for k, v in changed.items()]
                 ).to_csv(run_dir / "c7_changed_columns.csv", index=False)

    write_summary(run_dir, {
        "idea": "c7_perturbation_stability", "pilot": True,
        "sample_frac": a.sample_frac, "fold": a.fold, "n_train": int(len(tr)),
        "n_valid": int(len(va)), "approval_rate": a.approval_rate,
        "family_comove": not a.no_family_comove,
        "valid_matrix_max_abs_diff_vs_cache": valid_diff,
        "recompute_identity_max_rel_diff": identity_diff,
        "models": fit_info,
        "direction_income_up": direction_summary(table),
        "flip_share": {f"{r.model}:{r.perturbation}": r.flip_share for r in table.itertuples()},
        "mean_abs_dpd": {f"{r.model}:{r.perturbation}": r.mean_abs_dpd
                         for r in table.itertuples()},
        "seconds": {"load": t_load, "encode": t_encode, "total": time.perf_counter() - t0},
        "run_dir": str(run_dir),
    })
    return run_dir


if __name__ == "__main__":
    main()
