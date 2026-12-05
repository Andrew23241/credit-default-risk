"""Idea S1: reject inference from refused previous applications (pilot, NOT a final result).

Question: does adding refused (hence unlabelled) loan applications to the training set help
a LightGBM scorer ranking *accepted* applicants? Home Credit's TARGET exists only for
accepted loans, so the classic "reject inference" bias can only be probed indirectly: the
refused rows in previous_application.csv are the closest thing to rejects we have.

Protocol (one outer fold, pilot E2 encoder matrices from scripts/pilots/common.encoded_fold):
  * Pseudo rows are built ONLY from refused previous applications
    (NAME_CONTRACT_STATUS == "Refused") whose SK_ID_CURR is in the outer-TRAIN fold.
    Validation applicants never contribute pseudo rows and validation is scored on real
    rows with real labels only.
  * Schema mapping: a pseudo row is a copy of the owner's encoded current-application row in
    which the loan-terms fields that previous_application shares with the current schema
    (AMT_CREDIT, AMT_ANNUITY, AMT_GOODS_PRICE) are overwritten, and every encoder column that
    is a closed-form function of them is recomputed (log1p, missing flags, *_to_income,
    CREDIT_ANNUITY_RATIO, implicit_interest_*, downpayment_gap, annuity_to_max_installment,
    net_disposable_income_after_col, annuity_to_net_disposable_income, *__group_diff).
    Everything else (bureau, EXT_SOURCE, behavioural aggregates, refusal history) is the
    applicant's state at the CURRENT application, i.e. not the state at refusal time; the
    columns that depend on loan terms but cannot be recomputed (e.g. the 500-NN target mean
    over CREDIT_ANNUITY_RATIO) are listed as "stale" in mapping_report.json. This is the
    honest limit of the mapping and is reported, not hidden. DAYS_DECISION is used only to
    pick the most recent refusals (ordering), never as a feature or calendar date.
  * Pseudo outcome: PD of a *cross-fitted* scorer (LightGBM, project config but
    class_weight=None): the pseudo rows of an applicant are scored by a model that did not
    see that applicant's row. The 2% smoke showed these raw PDs are badly under-dispersed
    (cross-fitted mean on real outer-train rows 0.020 vs default rate 0.081), so by default
    they are Platt-recalibrated on (cross-fitted real-row PD, real label) pairs of the
    outer-train fold (--pd-calibration platt; "none" keeps the raw PDs).
  * Variants (all trained on the same real outer-train rows, evaluated on the same
    validation rows):
      baseline        real rows only (project LightGBM config)
      no_refusal_hist real rows, refusal-history features dropped (ablation: how much of the
                      refusal signal is already captured as features?)
      ri_fuzzy        + each pseudo row twice: label 1 weight lam*p, label 0 weight lam*(1-p)
                      (fuzzy augmentation)
      ri_parcel       same with p -> min(1, k*p) (refused assumed k times riskier)
      ri_hard_bad     + pseudo rows labelled 1 with weight lam ("refused = bad")
    Each variant vs baseline: paired DeLong on validation AUROC, plus AUROC within the
    validation applicants with / without any previous refusal.

Run (pilot):  .venv/Scripts/python.exe scripts/findings/s1_reject_inference.py
Smoke:        ... --sample-frac 0.02
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold,  # noqa: E402
                                   load_sample, pilot_run_dir, write_summary)
from src.metrics import delong_test  # noqa: E402

PREV_COLUMNS = ["SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS", "NAME_CONTRACT_TYPE",
                "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "DAYS_DECISION"]
REFUSAL_PATTERN = re.compile(r"refus", re.I)
# Encoder columns whose value depends on the loan terms but cannot be recomputed from the
# previous application (fold-fitted neighbour/target statistics); reported as stale.
STALE_CANDIDATES = re.compile(r"neighbors_target_mean|CREDIT_ANNUITY|AMT_CREDIT|AMT_ANNUITY|"
                              r"AMT_GOODS|annuity|credit_to|implicit_interest|downpayment", re.I)
IMPLICIT_MONTHS = tuple(range(6, 61, 6))


# ----- pseudo-row construction ----------------------------------------------------------

def _positions(names):
    pos = {}
    for i, n in enumerate(names):
        pos.setdefault(n, []).append(i)
    return pos


def _safe_div(a, b):
    b = np.where(b == 0, np.nan, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return np.where(np.isfinite(out), out, np.nan)


def recompute_loan_terms(base, names, credit, annuity, goods):
    """Copy ``base`` (n, d) rows and overwrite loan-term columns. Returns (rows, set_names)."""
    rows = np.array(base, dtype=np.float64, copy=True)
    pos = _positions(names)
    written = set()

    def col(name):
        return rows[:, pos[name][0]] if name in pos else None

    def put(name, values, flag=True):
        if name in pos:
            for j in pos[name]:
                rows[:, j] = values
            written.add(name)
        miss = f"is_missing_{name}"
        if flag and miss in pos:
            for j in pos[miss]:
                rows[:, j] = np.isnan(values).astype(np.float64)
            written.add(miss)

    income = col("AMT_INCOME_TOTAL")
    income = np.full(len(rows), np.nan) if income is None else income
    for name, values in (("AMT_CREDIT", credit), ("AMT_ANNUITY", annuity),
                         ("AMT_GOODS_PRICE", goods)):
        put(name, values)
        log_name = f"{name}__log1p"
        if log_name in pos:
            put(log_name, np.log1p(np.clip(values, 0, None)), flag=False)
    put("annuity_to_income", _safe_div(annuity, income))
    put("credit_to_income", _safe_div(credit, income))
    put("CREDIT_ANNUITY_RATIO", _safe_div(credit, annuity))
    rates = []
    for n in IMPLICIT_MONTHS:
        growth = _safe_div(annuity * n, credit)
        with np.errstate(invalid="ignore"):
            rate = np.power(np.clip(growth, 0, None), 12.0 / n) - 1.0
        put(f"implicit_interest_growth_{n}m", growth)
        put(f"implicit_interest_rate_{n}m", rate)
        rates.append(rate)
    if rates:
        stack = np.vstack(rates)
        all_nan = np.isnan(stack).all(axis=0)
        with np.errstate(invalid="ignore"):
            put("implicit_interest_rate_min_60m",
                np.where(all_nan, np.nan, np.nanmin(np.where(all_nan, 0, stack), axis=0)))
            put("implicit_interest_rate_max_60m",
                np.where(all_nan, np.nan, np.nanmax(np.where(all_nan, 0, stack), axis=0)))
    put("downpayment_gap", goods - credit)
    max_due = col("installment_max_due")
    if max_due is not None:
        put("annuity_to_max_installment", _safe_div(annuity, max_due))
    wage = col("ext_oecd_annual_wage_benchmark")
    if wage is not None:
        nd = income - np.nan_to_num(annuity, nan=0.0) - wage
        put("net_disposable_income_after_col", nd)
        put("annuity_to_net_disposable_income", _safe_div(annuity, nd))
    for source in ("AMT_CREDIT", "annuity_to_income"):
        gm, gd = f"{source}__group_mean", f"{source}__group_diff"
        if gm in pos and gd in pos and source in pos:
            put(gd, col(source) - col(gm), flag=False)
    return rows.astype(np.float32), written


def select_refusals(previous, train_ids, max_per_applicant=3):
    """Refused previous applications of outer-train applicants, most recent first, capped."""
    p = previous.loc[previous["NAME_CONTRACT_STATUS"].eq("Refused")
                     & previous["SK_ID_CURR"].isin(set(np.asarray(train_ids).tolist()))]
    p = p.loc[pd.to_numeric(p["AMT_CREDIT"], errors="coerce").gt(0)]
    p = p.sort_values(["SK_ID_CURR", "DAYS_DECISION", "SK_ID_PREV"],
                      ascending=[True, False, True], kind="mergesort")
    if max_per_applicant and max_per_applicant > 0:
        p = p.groupby("SK_ID_CURR", sort=False).head(max_per_applicant)
    return p.reset_index(drop=True)


def build_pseudo_rows(train_matrix, names, train_ids, refusals):
    """Return (X_pseudo, owner_pos, report). owner_pos indexes rows of ``train_matrix``."""
    id_to_pos = pd.Series(np.arange(len(train_ids)), index=np.asarray(train_ids))
    if id_to_pos.index.duplicated().any():
        raise ValueError("duplicate SK_ID_CURR in train rows")
    owner = id_to_pos.reindex(refusals["SK_ID_CURR"].to_numpy()).to_numpy()
    if np.isnan(owner.astype(float)).any():
        raise ValueError("refusal rows whose owner is not an outer-train applicant")
    owner = owner.astype(np.int64)
    num = lambda c: pd.to_numeric(refusals[c], errors="coerce").to_numpy(dtype=np.float64)  # noqa: E731
    X, written = recompute_loan_terms(train_matrix[owner], names, num("AMT_CREDIT"),
                                      num("AMT_ANNUITY"), num("AMT_GOODS_PRICE"))
    stale = sorted({n for n in names if STALE_CANDIDATES.search(n) and n not in written
                    and not n.endswith("__group_mean")
                    and not n.startswith(("previous_", "is_missing_previous_", "bureau_",
                                          "is_missing_bureau_", "cc_", "pos_", "installment_",
                                          "is_missing_installment_", "AMT_REQ_", "AMT_INCOME",
                                          "is_missing_AMT_REQ_", "is_missing_AMT_INCOME"))})
    report = {"n_pseudo_rows": int(len(X)), "n_owner_applicants": int(len(np.unique(owner))),
              "n_columns": len(names), "n_columns_recomputed": len(written),
              "columns_recomputed": sorted(written), "columns_stale_loan_dependent": stale,
              "contract_type_counts": refusals["NAME_CONTRACT_TYPE"].value_counts().to_dict()
              if "NAME_CONTRACT_TYPE" in refusals else {},
              # not mapped: the owner's current NAME_CONTRACT_TYPE encoding is kept even when
              # the refused application was a different contract type
              "share_missing_annuity": float(np.isnan(num("AMT_ANNUITY")).mean()) if len(X) else 0.0,
              "share_missing_goods_price": float(np.isnan(num("AMT_GOODS_PRICE")).mean())
              if len(X) else 0.0}
    return X, owner, report


# ----- pseudo labels and augmentation ---------------------------------------------------

def crossfit_pseudo_pd(Xtr, ytr, X_pseudo, owner, n_splits=5, n_jobs=2, model_factory=None,
                       seed=SEED, return_real=False):
    """PD for each pseudo row from a model that never saw the owner's real row.

    With ``return_real`` also returns the cross-fitted PD of every real outer-train row
    (same models), so the pseudo-row PD can be compared with the PD of the owners' own real
    rows: the difference isolates the effect of swapping in the refused loan terms.
    """
    factory = model_factory or (lambda: baseline_lgbm(n_jobs=n_jobs, class_weight=None))
    pd_hat = np.full(len(X_pseudo), np.nan)
    real_hat = np.full(len(Xtr), np.nan)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, hold_idx in skf.split(Xtr, ytr):
        mask = np.isin(owner, hold_idx)
        if not mask.any() and not return_real:
            continue
        model = factory().fit(Xtr[fit_idx], ytr[fit_idx])
        if mask.any():
            pd_hat[mask] = model.predict_proba(X_pseudo[mask])[:, 1]
        if return_real:
            real_hat[hold_idx] = model.predict_proba(Xtr[hold_idx])[:, 1]
    if np.isnan(pd_hat).any():
        raise RuntimeError("some pseudo rows were not scored")
    return (pd_hat, real_hat) if return_real else pd_hat


def platt_calibrate(real_hat, ytr, pseudo_hat, eps=1e-6):
    """Map pseudo-row PDs through a Platt (logistic-on-logit) recalibration fitted on the
    cross-fitted PDs of the real outer-train rows and their real labels (outer-train only)."""
    from sklearn.linear_model import LogisticRegression

    def logit(v):
        v = np.clip(np.asarray(v, dtype=np.float64), eps, 1 - eps)
        return (np.log(v) - np.log1p(-v))[:, None]

    ok = np.isfinite(real_hat)
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(logit(real_hat[ok]), ytr[ok])
    return (cal.predict_proba(logit(pseudo_hat))[:, 1],
            {"platt_slope": float(cal.coef_[0, 0]), "platt_intercept": float(cal.intercept_[0])})


def augment(Xtr, ytr, X_pseudo, p, mode, lam=0.5, k=2.0):
    """Return (X, y, w, is_pseudo). Real rows keep weight 1."""
    n = len(Xtr)
    if mode == "none" or len(X_pseudo) == 0:
        return Xtr, ytr, np.ones(n), np.zeros(n, bool)
    if mode in ("fuzzy", "parcel"):
        q = np.clip(p * (k if mode == "parcel" else 1.0), 0.0, 1.0)
        Xp = np.vstack([X_pseudo, X_pseudo])
        yp = np.r_[np.ones(len(q)), np.zeros(len(q))]
        wp = lam * np.r_[q, 1.0 - q]
    elif mode == "hard_bad":
        Xp, yp, wp = X_pseudo, np.ones(len(X_pseudo)), np.full(len(X_pseudo), lam)
    else:
        raise ValueError(mode)
    keep = wp > 0
    Xp, yp, wp = Xp[keep], yp[keep], wp[keep]
    return (np.vstack([Xtr, Xp]), np.r_[ytr, yp].astype(np.int32), np.r_[np.ones(n), wp],
            np.r_[np.zeros(n, bool), np.ones(len(yp), bool)])


def evaluate(yva, p, p_base, has_refusal):
    d = delong_test(yva, p, p_base)
    out = {"auroc": d["auc1"], "auprc": float(average_precision_score(yva, p)),
           "delta_vs_baseline": d["delta"], "se": d["se"], "p": d["p"],
           "ci_low": d["ci_low"], "ci_high": d["ci_high"], "n_valid": int(len(yva))}
    for flag, tag in ((True, "with_refusal"), (False, "without_refusal")):
        m = has_refusal == flag
        out[f"n_valid_{tag}"] = int(m.sum())
        if m.sum() and len(np.unique(yva[m])) == 2:
            out[f"auroc_{tag}"] = float(roc_auc_score(yva[m], p[m]))
            out[f"delta_{tag}"] = out[f"auroc_{tag}"] - float(roc_auc_score(yva[m], p_base[m]))
    return out


def run_variants(Xtr, ytr, Xva, yva, names, X_pseudo, owner, has_refusal_va, *, lam=0.5, k=2.0,
                 n_jobs=2, model_factory=None, pd_factory=None, variants=None,
                 pd_calibration="platt"):
    """Fit every variant on outer-train (+pseudo) rows; score real validation rows only."""
    factory = model_factory or (lambda: baseline_lgbm(n_jobs=n_jobs))
    variants = variants or ["baseline", "no_refusal_hist", "ri_fuzzy", "ri_parcel",
                            "ri_hard_bad"]
    t = time.perf_counter()
    if len(X_pseudo):
        p_pseudo, p_real = crossfit_pseudo_pd(Xtr, ytr, X_pseudo, owner, n_jobs=n_jobs,
                                              model_factory=pd_factory, return_real=True)
    else:
        p_pseudo, p_real = np.empty(0), np.full(len(Xtr), np.nan)
    nan = float("nan")
    pd_info = {"pseudo_pd_mean": float(p_pseudo.mean()) if len(p_pseudo) else nan,
               # same cross-fitted models scored on the owners' own real rows (one value per
               # pseudo row, so directly comparable with pseudo_pd_mean)
               "owner_real_row_crossfit_pd_mean": float(p_real[owner].mean()) if len(owner) else nan,
               "train_crossfit_pd_mean": float(np.nanmean(p_real)) if len(owner) else nan,
               "owner_real_default_rate": float(ytr[owner].mean()) if len(owner) else nan,
               "train_default_rate": float(ytr.mean()),
               "crossfit_seconds": time.perf_counter() - t,
               "pd_calibration": pd_calibration}
    if pd_calibration == "platt" and len(p_pseudo):
        p_pseudo, cal_info = platt_calibrate(p_real, ytr, p_pseudo)
        pd_info.update(cal_info)
        pd_info["pseudo_pd_mean_calibrated"] = float(p_pseudo.mean())
        pd_info["owner_real_row_pd_mean_calibrated"] = float(
            platt_calibrate(p_real, ytr, p_real[owner])[0].mean())
    elif pd_calibration not in ("platt", "none"):
        raise ValueError(pd_calibration)
    keep_cols = np.array([not REFUSAL_PATTERN.search(n) for n in names])
    preds, rows = {}, []
    for v in variants:
        t = time.perf_counter()
        cols = keep_cols if v == "no_refusal_hist" else np.ones(len(names), bool)
        mode = {"ri_fuzzy": "fuzzy", "ri_parcel": "parcel", "ri_hard_bad": "hard_bad"}.get(v, "none")
        X, y, w, is_pseudo = augment(Xtr, ytr, X_pseudo, p_pseudo, mode, lam=lam, k=k)
        model = factory().fit(X[:, cols], y, sample_weight=w)
        preds[v] = model.predict_proba(Xva[:, cols])[:, 1]   # real validation rows only
        rows.append({"variant": v, "n_train_rows": int(len(y)), "n_pseudo_rows": int(is_pseudo.sum()),
                     "pseudo_weight_sum": float(w[is_pseudo].sum()),
                     "pseudo_weighted_bad_share": float((w * y)[is_pseudo].sum() / w[is_pseudo].sum())
                     if is_pseudo.any() else float("nan"),
                     "n_features": int(cols.sum()), "fit_seconds": time.perf_counter() - t})
    base = preds.get("baseline")
    if base is None:
        raise ValueError("variants must include baseline")
    for r in rows:
        r.update(evaluate(yva, preds[r["variant"]], base, has_refusal_va))
    return rows, preds, pd_info


# ----- CLI --------------------------------------------------------------------------------

def load_previous(raw_dir, ids):
    prev = pd.read_csv(Path(raw_dir) / "previous_application.csv", usecols=PREV_COLUMNS)
    return prev.loc[prev["SK_ID_CURR"].isin(set(np.asarray(ids).tolist()))].reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--lam", type=float, default=0.5, help="total weight per pseudo row")
    ap.add_argument("--parcel-k", type=float, default=2.0)
    ap.add_argument("--max-refusals-per-applicant", type=int, default=3)
    ap.add_argument("--pd-calibration", choices=["platt", "none"], default="platt",
                    help="recalibrate cross-fitted pseudo PDs on real outer-train OOF PDs")
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    run_dir = Path(pilot_run_dir("s1_reject_inference", a.sample_frac, vars(a)))
    frame, y, splits = load_sample(a.sample_frac)
    ids = frame["SK_ID_CURR"].to_numpy()
    enc = encoded_fold(frame, y, splits, fold=a.fold, sample_frac=a.sample_frac)
    del frame
    tr, va = enc["train_idx"], enc["valid_idx"]
    names = enc["names"]
    if set(ids[tr]) & set(ids[va]):
        raise RuntimeError("train/valid applicant overlap")
    prev = load_previous(a.raw_dir, ids)
    refusals = select_refusals(prev, ids[tr], a.max_refusals_per_applicant)
    assert not refusals["SK_ID_CURR"].isin(set(ids[va].tolist())).any()
    X_pseudo, owner, mapping = build_pseudo_rows(enc["train"], names, ids[tr], refusals)
    refused_va = set(prev.loc[prev["NAME_CONTRACT_STATUS"].eq("Refused"), "SK_ID_CURR"].tolist())
    has_refusal_va = np.isin(ids[va], list(refused_va))
    mapping.update({"n_train_applicants": int(len(tr)), "n_valid_applicants": int(len(va)),
                    "n_train_applicants_with_refusal": int(len(set(refusals["SK_ID_CURR"]))),
                    "n_valid_applicants_with_refusal": int(has_refusal_va.sum()),
                    "refusal_history_columns_dropped_in_ablation":
                        [n for n in names if REFUSAL_PATTERN.search(n)]})
    (run_dir / "mapping_report.json").write_text(json.dumps(mapping, indent=2, default=str),
                                                  encoding="utf-8")
    del prev
    rows, preds, pd_info = run_variants(enc["train"], y[tr], enc["valid"], y[va], names,
                                        X_pseudo, owner, has_refusal_va, lam=a.lam,
                                        k=a.parcel_k, n_jobs=a.n_jobs,
                                        pd_calibration=a.pd_calibration)
    res = pd.DataFrame(rows)
    res.to_csv(run_dir / "variants.csv", index=False)
    (run_dir / "oof").mkdir(exist_ok=True)
    pd.DataFrame({"SK_ID_CURR": ids[va], "TARGET": y[va].astype(float), "fold": a.fold,
                  "has_refusal": has_refusal_va, **{f"p_{k}": v for k, v in preds.items()}}
                 ).to_csv(run_dir / "oof" / "valid_predictions.csv", index=False)
    print(res.to_string(index=False), flush=True)
    write_summary(run_dir, {
        "protocol": "pilot E2 encoder matrices, one outer fold; pseudo rows only from refused "
                    "previous applications of outer-train applicants; validation = real rows "
                    "and labels only; DeLong vs baseline",
        "sample_frac": a.sample_frac, "fold": a.fold, "lam": a.lam, "parcel_k": a.parcel_k,
        "pd_calibration": a.pd_calibration,
        "max_refusals_per_applicant": a.max_refusals_per_applicant,
        "mapping": {k: v for k, v in mapping.items()
                    if k not in ("columns_recomputed", "refusal_history_columns_dropped_in_ablation")},
        "pseudo_labels": pd_info, "variants": rows,
        "elapsed_seconds": time.perf_counter() - t0, "run_dir": str(run_dir)})


if __name__ == "__main__":
    main()
