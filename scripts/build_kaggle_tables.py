"""Build tables/kaggle_top10_private_lb.csv and tables/kaggle_submissions.csv.

* Top-10 private-leaderboard AUCs are the values confirmed by the user (2026-12-03).
* Pre-audit submission scores are user-reported (uploaded before the audit). The pre-audit
  LightGBM CV AUROC is recomputed from the backed-up full-length OOF file; prototype rows
  stay blank when only 5 % smoke OOF files exist. Post-fix rows are left empty until the
  approved full runs; values already filled in an existing CSV are kept.

Run from the repository root: ``python scripts/build_kaggle_tables.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TABLES = Path("tables")
BACKUP_OOF = Path("results_backup_pre_p0/oof_predictions")
RAW_TRAIN = Path("data/raw/application_train.csv")
BACKUP_DIAGNOSTICS = Path("results_backup_pre_p0/kaggle_submission_diagnostics.csv")
FULL_TRAIN_ROWS = 307_511

TOP10_PRIVATE = (0.80570, 0.80561, 0.80511, 0.80474, 0.80449,
                 0.80419, 0.80396, 0.80376, 0.80374, 0.80354)
TOP10_SOURCE = ("Kaggle Home Credit Default Risk private leaderboard, top-10 values "
                "confirmed by the user on 2026-12-03")
LB_SOURCE = ("User-reported Kaggle late-submission scores, given as (public, private); "
             "uploaded before the audit; the exact uploaded files were not retained")

# model, pre-audit file uploaded (docs/CLAUDE_CODE_FINAL_PLAN.md), backup OOF stem, public, private
PRE_AUDIT = (
    ("LightGBM", "sub_lightgbm_baseline.csv", "lightgbm_all_features.csv", 0.76905, 0.76712),
    ("Dual-Manifold prototype", "sub_dual_manifold_prototype.csv",
     "dual-manifold_prototype_oof-calibrated.csv", 0.55559, 0.55194),
    ("Hybrid prototype-GBDT", "sub_calibrated_hybrid_ensemble.csv",
     "hybrid_prototype-gbdt_oof_stack.csv", 0.51700, 0.50912),
)
POST_FIX = (
    ("LightGBM", "sub_lightgbm.csv"),
    ("Dual-Manifold prototype", "sub_dual_manifold_prototype.csv"),
    ("Hybrid prototype-GBDT", "sub_hybrid_prototype_gbdt.csv"),
    ("Stacked L2 (logit OOF, cross-fitted)", "sub_stacked_l2_logit.csv"),
)
COLUMNS = ["model", "submission_stage", "cv_auroc_oof", "public_lb", "private_lb",
           "source", "notes"]


def top10_table() -> pd.DataFrame:
    return pd.DataFrame({
        "rank": np.arange(1, len(TOP10_PRIVATE) + 1),
        "private_lb_auc": TOP10_PRIVATE,
        "source": TOP10_SOURCE,
    })


def backup_oof_auroc(stem: str) -> tuple[float | None, str]:
    """AUROC of a backed-up OOF file if it covers all training rows; else (None, reason)."""
    path = BACKUP_OOF / stem
    if not path.is_file():
        return None, f"{path.as_posix()} not found; cv_auroc_oof left blank."
    oof = pd.read_csv(path)
    if len(oof) != FULL_TRAIN_ROWS:
        return None, (f"{path.as_posix()} has {len(oof):,} rows (5% smoke run, not "
                      f"{FULL_TRAIN_ROWS:,}); cv_auroc_oof left blank.")
    if not {"SK_ID_CURR", "TARGET", "PREDICTION"} <= set(oof.columns):
        return None, f"{path.as_posix()} lacks SK_ID_CURR/TARGET/PREDICTION; left blank."
    raw = pd.read_csv(RAW_TRAIN, usecols=["SK_ID_CURR", "TARGET"]).set_index("SK_ID_CURR")
    raw_target = raw["TARGET"].reindex(oof["SK_ID_CURR"].to_numpy()).to_numpy()
    mismatches = int(np.sum(raw_target != oof["TARGET"].to_numpy()))
    auroc = float(roc_auc_score(oof["TARGET"].astype(int), oof["PREDICTION"]))
    note = (f"cv_auroc_oof = roc_auc_score(TARGET, PREDICTION) over the {len(oof):,} rows of "
            f"{path.as_posix()} (file has its own TARGET column; checked against "
            f"{RAW_TRAIN.as_posix()} joined on SK_ID_CURR: {mismatches} mismatches).")
    return auroc, note


def hybrid_upload_note() -> str:
    """Note on which Hybrid file was uploaded; the Spearman value is read from the backup."""
    note = (" Inference (from the pre-audit code, NOT confirmed by the user): the uploaded file "
            "was the rank/Ridge 'calibrated hybrid ensemble' blend (weight chosen on "
            "test-prediction statistics, audit R3.2-5).")
    if not BACKUP_DIAGNOSTICS.is_file():
        return note + f" {BACKUP_DIAGNOSTICS.as_posix()} not found."
    spearman = float(pd.read_csv(BACKUP_DIAGNOSTICS)["hybrid_lgbm_spearman_correlation"].iloc[0])
    return note + (" results_backup_pre_p0/submissions/ holds a file of the same name whose "
                   f"logged Spearman vs LightGBM is {spearman:.4f} "
                   f"({BACKUP_DIAGNOSTICS.as_posix()}), which is inconsistent with the "
                   "0.51700/0.50912 scores, so that backup file is not treated as the "
                   "uploaded file.")


def submissions_table(existing: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for model, filename, stem, public, private in PRE_AUDIT:
        auroc, note = backup_oof_auroc(stem)
        rows.append({
            "model": model, "submission_stage": "pre-audit",
            "cv_auroc_oof": None if auroc is None else round(auroc, 6),
            "public_lb": public, "private_lb": private, "source": LB_SOURCE,
            "notes": f"Uploaded file: {filename}. {note}",
        })
    rows[2]["notes"] += hybrid_upload_note()
    for model, filename in POST_FIX:
        rows.append({
            "model": model, "submission_stage": "post-fix", "cv_auroc_oof": None,
            "public_lb": None, "private_lb": None, "source": "",
            "notes": f"File: {filename} from src/predict_kaggle.py; to be filled after the "
                     "approved full run.",
        })
    table = pd.DataFrame(rows, columns=COLUMNS)
    if existing is not None and not existing.empty:
        filled = existing.loc[existing["submission_stage"] == "post-fix"].set_index("model")
        for index, row in table.loc[table["submission_stage"] == "post-fix"].iterrows():
            if row["model"] in filled.index:
                previous = filled.loc[row["model"]]
                for column in ("cv_auroc_oof", "public_lb", "private_lb", "source", "notes"):
                    if pd.notna(previous.get(column)) and str(previous.get(column)) != "":
                        table.at[index, column] = previous[column]
    return table


def main() -> None:
    TABLES.mkdir(exist_ok=True)
    top10_table().to_csv(TABLES / "kaggle_top10_private_lb.csv", index=False,
                         float_format="%.5f")
    path = TABLES / "kaggle_submissions.csv"
    existing = pd.read_csv(path) if path.is_file() else None
    table = submissions_table(existing)
    for column in ("public_lb", "private_lb"):
        table[column] = table[column].map(lambda v: "" if pd.isna(v) else f"{float(v):.5f}")
    table.to_csv(path, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
