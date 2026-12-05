"""Pilot F4: cost of interpretability (WoE scorecard, monotone LightGBM vs free LightGBM).

Single outer fold (fold 1) of a 20% stratified sample; cached E2 encoder matrices
(49,152 outer-train x 696, 12,350 validation). Everything is fitted on fold-1 outer-train
rows only; fold-1 validation rows are used only for the final metrics.

Variants
  free_lgbm      baseline LightGBM (src/traditional_models.lightgbm, 300 trees, lr 0.05),
                 all 696 encoded columns.
  monotone_lgbm  same params + monotone_constraints on a domain-logic feature list
                 (MONOTONE below; signs fixed a priori, never chosen on validation).
  woe_insample   WoE scorecard on the top-30 features by free-LightGBM gain (outer-train fit):
                 <=10 quantile bins on outer-train (missing = own bin; string categoricals
                 behind encoded columns are binned on their RAW categories: top-9 + other +
                 missing), Laplace-smoothed WoE from outer-train labels, L2 LogisticRegression
                 on WoE(outer-train). Train WoE is in-sample (standard scorecard practice).
  woe_oof        same bins; outer-train WoE values from 5 inner stratified folds (WoE maps
                 fitted on 4/5, applied to the held-out 1/5); validation WoE from the map fitted
                 on all outer-train rows. LR fitted on the OOF WoE matrix.
  lgbm_top30     (decomposition aid) free LightGBM restricted to the same 30 columns:
                 separates "fewer features" from "additive/binned form".

Single-fold 20% numbers are noisy: this is a cost/benefit pilot, not a result.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.metrics import calculate_metrics, delong_test  # noqa: E402
from src.predict_kaggle import _features  # noqa: E402

N_JOBS = 4
SAMPLE_FRAC = 0.2
FOLD = 1
TOP_K = 30
MAX_BINS = 10
LAPLACE = 0.5
INNER_FOLDS = 5
LR_C = 1.0

# Domain-logic monotone directions (+1: higher value -> higher predicted default risk).
# Note the project's DAYS_* columns are NEGATIVE day counts (DAYS_BIRTH__years ranges -69..-21),
# so "older / longer employed -> lower risk" becomes +1 on these columns (value closer to 0 =
# younger / shorter tenure). DAYS_EMPLOYED's 365243 pensioner code is already NaN upstream.
MONOTONE = {
    # third-party bureau scores: higher score -> lower risk
    "EXT_SOURCE_1": -1, "EXT_SOURCE_2": -1, "EXT_SOURCE_3": -1,
    # affordability ratios: heavier burden -> higher risk
    "credit_to_income": +1, "annuity_to_income": +1,
    # age / employment tenure (negative-day encodings, see note above)
    "DAYS_BIRTH": +1, "DAYS_BIRTH__years": +1, "DAYS_BIRTH__months": +1,
    "DAYS_EMPLOYED": +1, "DAYS_EMPLOYED__years": +1, "DAYS_EMPLOYED__months": +1,
    # education ordinal (0 lower secondary .. 4 academic degree): more education -> lower risk
    "NAME_EDUCATION_TYPE__ordinal": -1,
    # region rating (1 best .. 3 worst)
    "REGION_RATING_CLIENT": +1, "REGION_RATING_CLIENT_W_CITY": +1,
    # past delinquency / refusals -> higher risk
    "bureau_overdue_count": +1, "bureau_balance_dpd": +1,
    "installment_late_count": +1, "installment_dpd_mean": +1,
    "pos_dpd_mean": +1, "pos_dpd_def_mean": +1, "card_dpd_mean": +1,
    "previous_refused_rate": +1,
}

ENCODED_SUFFIXES = ("__target_mean", "__frequency", "__ordinal")


# ----- WoE binning ------------------------------------------------------------------------

class Binner:
    """Bin assignment fitted on outer-train values only (labels not used)."""

    def __init__(self, values, categorical):
        self.categorical = categorical
        if categorical:
            s = pd.Series(values, dtype="string")
            counts = s.dropna().value_counts()
            self.levels = list(counts.index[:MAX_BINS - 1])  # top-9 + "other"
            self.n_bins = len(self.levels) + 2  # + other + missing
        else:
            v = np.asarray(values, dtype=np.float64)
            v = v[np.isfinite(v)]
            qs = np.quantile(v, np.linspace(0, 1, MAX_BINS + 1)[1:-1]) if v.size else np.array([])
            self.edges = np.unique(qs)
            self.n_bins = len(self.edges) + 2  # numeric bins + missing

    def transform(self, values):
        if self.categorical:
            s = pd.Series(values, dtype="string")
            lookup = {lvl: i for i, lvl in enumerate(self.levels)}
            out = s.map(lookup).astype("float64").to_numpy()
            other, missing = len(self.levels), len(self.levels) + 1
            out = np.where(np.isnan(out), other, out)
            out[s.isna().to_numpy()] = missing
            return out.astype(np.int64)
        v = np.asarray(values, dtype=np.float64)
        out = np.searchsorted(self.edges, v, side="right")
        out[~np.isfinite(v)] = self.n_bins - 1
        return out.astype(np.int64)


def woe_map(bins, y, n_bins):
    """WoE = ln(%good / %bad) per bin with Laplace smoothing (higher WoE = lower risk)."""
    bad = np.bincount(bins, weights=y, minlength=n_bins)
    tot = np.bincount(bins, minlength=n_bins).astype(np.float64)
    good = tot - bad
    pg = (good + LAPLACE) / (good.sum() + LAPLACE * n_bins)
    pb = (bad + LAPLACE) / (bad.sum() + LAPLACE * n_bins)
    return np.log(pg / pb)


def information_value(bins, y, n_bins):
    bad = np.bincount(bins, weights=y, minlength=n_bins)
    tot = np.bincount(bins, minlength=n_bins).astype(np.float64)
    good = tot - bad
    pg = (good + LAPLACE) / (good.sum() + LAPLACE * n_bins)
    pb = (bad + LAPLACE) / (bad.sum() + LAPLACE * n_bins)
    return float(np.sum((pg - pb) * np.log(pg / pb)))


# ----- helpers ----------------------------------------------------------------------------

def fit_lgbm(Xtr, ytr, Xva, **overrides):
    start = time.perf_counter()
    model = baseline_lgbm(n_jobs=N_JOBS, **overrides)
    model.fit(Xtr, ytr)
    return model, model.predict_proba(Xva)[:, 1], time.perf_counter() - start


def fit_lr(Wtr, ytr, Wva):
    start = time.perf_counter()
    lr = LogisticRegression(C=LR_C, penalty="l2", max_iter=2000, solver="lbfgs")
    lr.fit(Wtr, ytr)
    return lr, lr.predict_proba(Wva)[:, 1], time.perf_counter() - start


def compare(yva, p_variant, p_free):
    d = delong_test(yva, p_variant, p_free)
    return {"auroc_variant": d["auc1"], "auroc_free_lgbm": d["auc2"],
            "delta_variant_minus_free": d["delta"], "se": d["se"],
            "ci95_low": d["ci_low"], "ci95_high": d["ci_high"], "p": d["p"]}


def raw_source(name, raw_X):
    """Raw string categorical behind an encoded column, else None."""
    for suf in ENCODED_SUFFIXES:
        if name.endswith(suf):
            base = name[: -len(suf)]
            if base in raw_X.columns and raw_X[base].dtype == "string":
                return base
    return None


def main():
    t0 = time.perf_counter()
    run_dir = pilot_run_dir("f4_interpretability_cost", sample_frac=SAMPLE_FRAC,
                            args={"fold": FOLD, "n_jobs": N_JOBS, "top_k": TOP_K,
                                  "max_bins": MAX_BINS, "laplace": LAPLACE,
                                  "inner_folds": INNER_FOLDS, "lr_C": LR_C})
    frame, y, splits = load_sample(SAMPLE_FRAC)
    enc = encoded_fold(frame, y, splits, fold=FOLD, sample_frac=SAMPLE_FRAC)
    tr_idx, va_idx = enc["train_idx"], enc["valid_idx"]
    Xtr, Xva = enc["train"], enc["valid"]
    ytr, yva = y[tr_idx], y[va_idx]
    names = enc["names"]
    raw_X = _features(frame)
    raw_tr, raw_va = raw_X.iloc[tr_idx], raw_X.iloc[va_idx]
    print(f"fold {FOLD}: train {Xtr.shape}, valid {Xva.shape}, pos rate train {ytr.mean():.4f}")

    preds, timings, n_features = {}, {}, {}

    # (3) free LightGBM
    free, preds["free_lgbm"], timings["free_lgbm"] = fit_lgbm(Xtr, ytr, Xva)
    n_features["free_lgbm"] = int(Xtr.shape[1])
    gain = free.booster_.feature_importance(importance_type="gain")
    n_used_free = int((gain > 0).sum())

    # (2) monotone LightGBM
    constraints = [0] * len(names)
    applied = []
    for j, n in enumerate(names):
        if n in MONOTONE:
            constraints[j] = MONOTONE[n]
            applied.append({"feature": n, "column_index": j, "sign": MONOTONE[n],
                            "free_gain_rank": int((gain > gain[j]).sum()) + 1})
    missing_mono = sorted(set(MONOTONE) - {a["feature"] for a in applied})
    mono, preds["monotone_lgbm"], timings["monotone_lgbm"] = fit_lgbm(
        Xtr, ytr, Xva, monotone_constraints=constraints)
    n_features["monotone_lgbm"] = int(Xtr.shape[1])
    mono_gain = mono.booster_.feature_importance(importance_type="gain")

    # (1) WoE scorecard on top-30 by free-LightGBM gain (outer-train fit)
    order = np.argsort(-gain, kind="stable")
    top_cols = [int(j) for j in order[:TOP_K]]
    specs, seen_raw = [], set()
    for j in top_cols:
        n = names[j]
        base = raw_source(n, raw_X)
        if base is not None:
            if base in seen_raw:  # two encodings of one raw categorical -> one WoE variable
                continue
            seen_raw.add(base)
            specs.append({"encoded": n, "column_index": j, "binned_on": f"raw:{base}",
                          "tr": raw_tr[base].to_numpy(), "va": raw_va[base].to_numpy(),
                          "categorical": True})
        else:
            specs.append({"encoded": n, "column_index": j, "binned_on": f"encoded:{n}",
                          "tr": Xtr[:, j], "va": Xva[:, j], "categorical": False})

    start = time.perf_counter()
    Btr, Bva, binners = [], [], []
    for s in specs:
        b = Binner(s["tr"], s["categorical"])
        binners.append(b)
        Btr.append(b.transform(s["tr"]))
        Bva.append(b.transform(s["va"]))
    Btr, Bva = np.column_stack(Btr), np.column_stack(Bva)
    n_bins = [b.n_bins for b in binners]

    W_in_tr = np.empty(Btr.shape)
    W_va = np.empty(Bva.shape)
    for k, nb in enumerate(n_bins):
        m = woe_map(Btr[:, k], ytr, nb)
        W_in_tr[:, k] = m[Btr[:, k]]
        W_va[:, k] = m[Bva[:, k]]
    W_oof_tr = np.empty(Btr.shape)
    inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    for fit_i, hold_i in inner.split(Btr, ytr):
        for k, nb in enumerate(n_bins):
            m = woe_map(Btr[fit_i, k], ytr[fit_i], nb)
            W_oof_tr[hold_i, k] = m[Btr[hold_i, k]]
    woe_seconds = time.perf_counter() - start

    lr_in, preds["woe_insample"], t_in = fit_lr(W_in_tr, ytr, W_va)
    lr_oof, preds["woe_oof"], t_oof = fit_lr(W_oof_tr, ytr, W_va)
    timings["woe_insample"] = woe_seconds + t_in
    timings["woe_oof"] = woe_seconds + t_oof
    n_features["woe_insample"] = n_features["woe_oof"] = len(specs)

    # decomposition aid: LightGBM on the same top-30 encoded columns
    _, preds["lgbm_top30"], timings["lgbm_top30"] = fit_lgbm(Xtr[:, top_cols], ytr, Xva[:, top_cols])
    n_features["lgbm_top30"] = len(top_cols)

    # ----- metrics ---------------------------------------------------------------------
    rows = []
    for name, p in preds.items():
        m = calculate_metrics(yva, p)
        row = {"variant": name, "n_features": n_features[name], "fit_seconds": timings[name],
               **{k: m[k] for k in ("AUROC", "PR-AUC", "Brier", "KS", "ECE")}}
        if name != "free_lgbm":
            row.update(compare(yva, p, preds["free_lgbm"]))
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(Path(run_dir) / "metrics.csv", index=False)
    print(table.to_string(index=False))

    scorecard = []
    for k, s in enumerate(specs):
        scorecard.append({"variable": s["encoded"], "binned_on": s["binned_on"],
                          "n_bins": n_bins[k], "free_gain_rank": top_cols.index(s["column_index"]) + 1,
                          "IV_outer_train": information_value(Btr[:, k], ytr, n_bins[k]),
                          "lr_coef_insample": float(lr_in.coef_[0, k]),
                          "lr_coef_oof": float(lr_oof.coef_[0, k])})
    pd.DataFrame(scorecard).to_csv(Path(run_dir) / "woe_scorecard_variables.csv", index=False)
    pd.DataFrame(applied).to_csv(Path(run_dir) / "monotone_constraints.csv", index=False)
    np.savez_compressed(Path(run_dir) / "valid_predictions.npz", y=yva,
                        **{k: v.astype(np.float32) for k, v in preds.items()})

    summary = {
        "pilot": "F4 cost of interpretability",
        "protocol": f"sample_frac={SAMPLE_FRAC}, outer fold {FOLD} only, seed {SEED}, n_jobs={N_JOBS}",
        "n_train": int(len(tr_idx)), "n_valid": int(len(va_idx)),
        "n_valid_pos": int(yva.sum()),
        "metrics": rows,
        "free_lgbm_n_features_with_positive_gain": n_used_free,
        "monotone_constraints_applied": applied,
        "monotone_features_not_found": missing_mono,
        "monotone_constrained_features_total_gain_share_free": float(
            gain[[a["column_index"] for a in applied]].sum() / gain.sum()),
        "monotone_constrained_features_total_gain_share_mono": float(
            mono_gain[[a["column_index"] for a in applied]].sum() / mono_gain.sum()),
        "woe_variables": [{k: v for k, v in s.items() if k not in ("tr", "va")} for s in specs],
        "woe_top_k_requested": TOP_K, "woe_n_variables_after_dedupe": len(specs),
        "notes": [
            "Single-fold 20% sample: numbers are noisy; DeLong CIs are within-fold only and "
            "ignore training variance.",
            "free/monotone LightGBM use class_weight='balanced' (project config) so their Brier/"
            "ECE are not comparable to the unweighted logistic scorecards; compare AUROC/PR-AUC.",
            "woe_insample uses in-sample WoE on outer-train rows (standard scorecard practice); "
            "woe_oof uses 5-fold inner OOF WoE for outer-train rows.",
            "Monotone signs were fixed from domain logic before any fit; none chosen by validation.",
        ],
        "total_seconds": time.perf_counter() - t0,
    }
    write_summary(run_dir, summary)
    print(f"run_dir: {run_dir}")


if __name__ == "__main__":
    main()
