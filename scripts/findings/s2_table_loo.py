"""S2: table leave-one-out + grouped permutation importance per relational table family.

Protocol (pilot, non-official, results/smoke/):
  * stratified ``--sample-frac`` (default 0.2) of application_train with external features,
    fixed fold ``--fold`` (default 1) from folds.csv, encoder-only (E2-style) matrices from
    scripts/pilots/common.encoded_fold (cached, fitted on outer-train rows only);
  * every encoded column is mapped to a table family from its name (see ``family_of``):
      bureau               bureau_* (bureau.csv + bureau_balance.csv aggregates)
      previous_application previous_* (incl. encoded previous_most_recent_product_combination)
      installments         installment_* and annuity_to_max_installment (uses installment_max_due)
      pos_cash             pos_*
      credit_card          card_*
      application          everything else (application_train columns, app-level ratios,
                           implicit_interest_*, ext_* external data, cohort/neighbour encodings)
      cross_table          EXT_SOURCE_<k>_oof_imputed / _oof_residual: the in-fold EXT_SOURCE
                           imputer (src/preprocessing) regresses on *all* numeric columns,
                           including every relational aggregate, so these columns carry
                           information from all tables and cannot be attributed to one family
    missing indicators ``is_missing_<col>`` (possibly nested) follow their source column;
  * arms: ``full`` (all columns), ``full_no_cross`` (cross_table removed; the reference arm),
    ``drop_<family>`` for each relational family and ``app_only`` (all five relational
    families dropped); every arm except ``full`` excludes cross_table, so a dropped table
    cannot leak back in through the EXT_SOURCE imputer. Baseline LightGBM
    (common.baseline_lgbm) trained on the fold's train rows, scored on its validation rows;
    paired DeLong reference vs each arm (delta = AUROC(reference) - AUROC(arm)); the reference
    is ``full_no_cross`` for drop/app_only arms and ``full`` for ``full_no_cross``;
  * grouped permutation importance of the ``full`` model on the validation rows: one row
    permutation is applied jointly to all columns of a family (keeps within-family structure),
    ``--perm-repeats`` repeats; importance = AUROC(full) - AUROC(permuted). The model is never
    refitted for permutation (measurement only).
Outputs: family_map.csv (column -> family), arms.csv, permutation.csv, summary.json.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "pilots"))

FAMILIES = ("bureau", "previous_application", "installments", "pos_cash", "credit_card")
PREFIXES = (("bureau_", "bureau"), ("previous_", "previous_application"),
            ("installment_", "installments"), ("pos_", "pos_cash"), ("card_", "credit_card"))
SPECIAL = {"annuity_to_max_installment": "installments"}
MISSING = "is_missing_"
CROSS = "cross_table"
CROSS_PATTERN = re.compile(r"^EXT_SOURCE_\d+_oof_(imputed|residual)$")
ENCODED_SUFFIXES = ("__target_mean", "__frequency")


def family_of(name: str) -> str:
    base = str(name)
    while base.startswith(MISSING):
        base = base[len(MISSING):]
    if base in SPECIAL:
        return SPECIAL[base]
    if CROSS_PATTERN.match(base):
        return CROSS
    for prefix, family in PREFIXES:
        if base.startswith(prefix):
            return family
    return "application"


def family_map(names) -> pd.DataFrame:
    return pd.DataFrame({"column": list(names), "family": [family_of(n) for n in names]})


def arm_columns(fmap: pd.DataFrame) -> dict[str, np.ndarray]:
    fam = fmap["family"].to_numpy()
    clean = fam != CROSS
    arms = {"full": np.arange(len(fam))}
    if (~clean).any():
        arms["full_no_cross"] = np.flatnonzero(clean)
    for family in FAMILIES:
        if (fam == family).any():
            arms[f"drop_{family}"] = np.flatnonzero(clean & (fam != family))
    arms["app_only"] = np.flatnonzero(fam == "application")
    return arms


def run_arms(X_tr, y_tr, X_va, y_va, fmap, model_factory, log=print):
    """Train one model per arm; return (arms DataFrame, full model, full validation scores)."""
    from src.metrics import delong_test
    preds, rows, full_model = {}, [], None
    for arm, cols in arm_columns(fmap).items():
        t0 = time.perf_counter()
        model = model_factory()
        model.fit(X_tr[:, cols], y_tr)
        preds[arm] = model.predict_proba(X_va[:, cols])[:, 1]
        if arm == "full":
            full_model = model
        rows.append({"arm": arm, "n_features": int(len(cols)),
                     "auroc": float(roc_auc_score(y_va, preds[arm])),
                     "seconds": round(time.perf_counter() - t0, 1)})
        log(f"{arm}: n_features={len(cols)} auroc={rows[-1]['auroc']:.5f} "
            f"({rows[-1]['seconds']}s)")
    ref = "full_no_cross" if "full_no_cross" in preds else "full"
    for row in rows:
        if row["arm"] == "full":
            continue
        reference = "full" if row["arm"] == ref else ref
        d = delong_test(y_va, preds[reference], preds[row["arm"]])
        row.update({"reference": reference,
                    "delta_ref_minus_arm": d["delta"], "delong_se": d["se"],
                    "delong_ci_low": d["ci_low"], "delong_ci_high": d["ci_high"],
                    "delong_p": d["p"]})
    return pd.DataFrame(rows), full_model, preds["full"]


def grouped_permutation(model, X_va, y_va, fmap, n_repeats=3, seed=42):
    """AUROC drop when all columns of one family are permuted jointly (same row order)."""
    base = float(roc_auc_score(y_va, model.predict_proba(X_va)[:, 1]))
    fam = fmap["family"].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for family in ("application",) + FAMILIES + (CROSS,):
        cols = np.flatnonzero(fam == family)
        if len(cols) == 0:
            continue
        drops = []
        for _ in range(n_repeats):
            Xp = X_va.copy()
            order = rng.permutation(len(Xp))
            Xp[:, cols] = X_va[order][:, cols]
            drops.append(base - float(roc_auc_score(y_va, model.predict_proba(Xp)[:, 1])))
        rows.append({"family": family, "n_features": int(len(cols)), "base_auroc": base,
                     "perm_auc_drop_mean": float(np.mean(drops)),
                     "perm_auc_drop_std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0,
                     "n_repeats": n_repeats})
    return pd.DataFrame(rows)


def coverage(X_va, fmap) -> dict[str, float]:
    """Share of validation rows with at least one non-NaN value-column.

    Excludes is_missing_* indicators and categorical encodings (__target_mean/__frequency),
    which the encoder fills for every row (also for applicants without the table).
    """
    out = {}
    names = fmap["column"].astype(str)
    value = ~names.str.startswith(MISSING).to_numpy() & ~names.str.endswith(ENCODED_SUFFIXES).to_numpy()
    for family in FAMILIES:
        cols = np.flatnonzero((fmap["family"] == family).to_numpy() & value)
        if len(cols):
            out[family] = float(np.mean(np.isfinite(X_va[:, cols]).any(axis=1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--perm-repeats", type=int, default=3)
    args = ap.parse_args()

    from common import SEED, baseline_lgbm, encoded_fold, load_sample, pilot_run_dir, write_summary

    t_start = time.perf_counter()
    run_dir = pilot_run_dir("s2_table_loo", args.sample_frac, vars(args))
    frame, y, splits = load_sample(args.sample_frac)
    enc = encoded_fold(frame, y, splits, fold=args.fold, sample_frac=args.sample_frac)
    del frame
    y_tr, y_va = y[enc["train_idx"]], y[enc["valid_idx"]]
    fmap = family_map(enc["names"])
    fmap.to_csv(run_dir / "family_map.csv", index=False)
    counts = fmap["family"].value_counts().to_dict()
    print("family column counts:", counts)

    arms, full_model, _ = run_arms(enc["train"], y_tr, enc["valid"], y_va, fmap,
                                   lambda: baseline_lgbm(n_jobs=args.n_jobs))
    arms.to_csv(run_dir / "arms.csv", index=False)
    perm = grouped_permutation(full_model, enc["valid"], y_va, fmap, args.perm_repeats, SEED)
    perm.to_csv(run_dir / "permutation.csv", index=False)

    summary = {
        "idea": "s2_table_loo", "sample_frac": args.sample_frac, "fold": args.fold,
        "n_train": int(len(y_tr)), "n_valid": int(len(y_va)),
        "valid_default_rate": float(y_va.mean()),
        "family_column_counts": {k: int(v) for k, v in counts.items()},
        "family_prefix_rules": {f: p for p, f in PREFIXES} | {"installments_extra": list(SPECIAL)},
        "valid_row_coverage": coverage(enc["valid"], fmap),
        "arms": arms.to_dict(orient="records"),
        "permutation": perm.to_dict(orient="records"),
        "seconds_total": round(time.perf_counter() - t_start, 1),
        "notes": ("Pilot (results/smoke), single fold, single seed, no multiplicity correction. "
                  "delta_ref_minus_arm > 0 means the dropped table helps given the others "
                  "(LOO understates tables whose signal is redundant with other tables). "
                  "Reference = full_no_cross (EXT_SOURCE OOF-imputer columns removed because "
                  "they are regressed on all tables). Permutation is measurement only on "
                  "the full model."),
    }
    write_summary(run_dir, summary)
    print("run_dir:", run_dir)


if __name__ == "__main__":
    main()
