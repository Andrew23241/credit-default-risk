"""Build the course dataset deliverable (group_B_part_2_team_19_dataset.zip).

Full-data, applicant-level preprocessed tables, built with the project's own
loader (src.data_loader.load_application / load_application_test) and external
join (src.external_data.add_external_features, sources A, B, C), i.e. the same
table that src/run_experiments.py --suites export writes, but on all rows and
into a new folder (results/dataset_export/), so data/processed is untouched.

Fold-dependent steps (clipping, imputation, scaling, target encoding, feature
ranking, calibration) are fitted inside each CV training fold and therefore are
not baked into these files; data/processed/folds.csv fixes the folds.

Run from the repo root:  python -m scripts.export_dataset
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import load_application, load_application_test  # noqa: E402
from src.external_data import add_external_features  # noqa: E402
from src.run_experiments import write_processed_readme  # noqa: E402

NAME = "group_B_part_2_team_19_dataset"
OUT = ROOT / "results" / "dataset_export"
STAGE = OUT / NAME


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def to32(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.select_dtypes(include=[np.float64]).columns:
        df[c] = df[c].astype(np.float32)
    return df


def main() -> int:
    if STAGE.exists() or (OUT / f"{NAME}.zip").exists():
        print(f"REFUSED: {STAGE} or the zip already exists; remove it first", file=sys.stderr)
        return 2
    STAGE.mkdir(parents=True)
    t0 = datetime.now(timezone.utc)

    train = add_external_features(load_application(sample_frac=1.0))
    y = train.pop("TARGET")
    train["TARGET"] = y
    train = to32(train)
    test = to32(add_external_features(load_application_test()))
    missing = [c for c in train.columns if c != "TARGET" and c not in test.columns]
    if missing:
        print(f"WARNING: {len(missing)} train columns absent from test: {missing[:10]}", file=sys.stderr)
    test = test[[c for c in train.columns if c != "TARGET" and c in test.columns]]

    files = {
        "home_credit_train_preprocessed.csv": lambda p: train.to_csv(p, index=False),
        "home_credit_train_preprocessed.parquet": lambda p: train.to_parquet(p, index=False),
        "home_credit_test_preprocessed.csv": lambda p: test.to_csv(p, index=False),
        "home_credit_test_preprocessed.parquet": lambda p: test.to_parquet(p, index=False),
    }
    for fn, w in files.items():
        w(STAGE / fn)
    shutil.copy2(ROOT / "data/processed/folds.csv", STAGE / "folds.csv")
    write_processed_readme(train, STAGE)  # column dictionary -> README_dataset.txt
    (STAGE / "README_dataset.txt").rename(STAGE / "COLUMN_DICTIONARY.txt")

    sizes = {p.name: p.stat().st_size for p in sorted(STAGE.iterdir())}
    hashes = {p.name: sha256(p) for p in sorted(STAGE.iterdir())}
    rate = float(train["TARGET"].mean())
    readme = f"""DSP 2026 Fall term project, team 19 - Home Credit default risk
Dataset deliverable: {NAME}.zip
Built {t0:%Y-%m-%d %H:%M} UTC by scripts/export_dataset.py (repository branch final-upgrade).

SOURCE
- Home Credit Default Risk (Kaggle competition data): application_train/test, bureau,
  bureau_balance, previous_application, POS_CASH_balance, installments_payments,
  credit_card_balance. Raw files are not redistributed here; see the Kaggle competition page
  for the original data and its licence.
- External data joined as columns (sources A, B, C of the project; ILOSTAT occupational wages,
  OECD/World Bank macro constants, cost-of-living): see data/external/**/metadata/manifest.json
  in the repository for URLs and access dates. Report Section 6 ("External data: is it
  justified?") shows these columns are equivalent to internal-only within 0.001 AUROC.

FILES
- home_credit_train_preprocessed.csv / .parquet: {len(train):,} rows (one per SK_ID_CURR),
  {train.shape[1]} columns (SK_ID_CURR, {train.shape[1] - 2} features, TARGET last).
  TARGET = 1 payment difficulties, 0 otherwise; default rate {rate:.5f}.
- home_credit_test_preprocessed.csv / .parquet: {len(test):,} rows, the same columns without TARGET
  (Kaggle test applicants; never used for training or selection).
- folds.csv: the fixed 5-fold stratified split (SK_ID_CURR -> fold, seed 42) used by every
  experiment.
- COLUMN_DICTIONARY.txt: description of every column.
CSV and Parquet hold identical data (floats stored as float32); use either.

PREPROCESSING IN THESE FILES (applicant level, no label information)
- application table joined with per-applicant aggregates of the relational tables
  (counts, sums, means, ratios, delinquency counts), engineered ratios, is_missing_* flags,
  and the external columns. Raw missing values are kept as missing.
- No DAYS_*-derived calendar dates are created (durations relative to the application only).

PREPROCESSING NOT IN THESE FILES (fitted inside each CV training fold, see report Section 4)
- percentile clipping, median imputation, scaling, out-of-fold target/categorical encoding,
  feature ranking and probability calibration. These depend on the training fold, so storing
  them would leak labels; folds.csv plus the repository code reproduce them.
- The final model st7 (cross-fitted logistic stack of 11 members, OOF AUROC 0.80500) uses a
  larger fold-wise feature cache built by scripts/push/ from these raw sources; it is rebuilt
  by code rather than shipped.

SIZES AND SHA-256
""" + "\n".join(f"- {n}: {sizes[n]:,} bytes, {hashes[n]}" for n in sizes) + "\n"
    (STAGE / "README.txt").write_text(readme, encoding="utf-8")

    zpath = OUT / f"{NAME}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(STAGE.iterdir()):
            z.write(p, f"{NAME}/{p.name}")
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
    print(f"train {train.shape}, test {test.shape}, rate {rate:.5f}")
    print(f"zip {zpath} {zpath.stat().st_size:,} bytes, testzip {bad}")
    return 0 if bad is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
