"""Q&A Q2 add-on: H5-style coverage reweighting of the FINAL model (U1 bag3) OOF.

H5 (results/findings/h5_shift_coverage_full) used the single-seed U1 OOF file. This applies the
same estimator (scripts/findings/h5_shift_coverage.coverage_weights, imported read-only) to the
u1_bag3 column and, additionally, combines coverage cells with contract type
(2^6 coverage patterns x 2 contract types) to see whether contract type adds anything.
Estimate of test AUROC under covariate shift in these cells only; not a test-set score.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/qa/qa_shift_coverage_bag.py
"""
from __future__ import annotations

import hashlib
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

from scripts.findings.h5_shift_coverage import coverage_weights  # noqa: E402  (read-only)

RAW = ROOT / "data" / "raw"
U1_OOF = ROOT / "results" / "runs" / "20261205T174713Z_predict_kaggle_u1" / "kaggle_oof_predictions.csv"
COV_CACHE = ROOT / "results" / "smoke" / "_pilot_cache" / "h5_coverage_flags.parquet"
FOLDS = ROOT / "data" / "processed" / "folds.csv"
COV = ["has_bureau", "has_previous_application", "has_installments", "has_pos_cash",
       "has_credit_card", "has_bureau_balance"]


def main():
    t0 = time.perf_counter()
    out = ROOT / "results" / "findings" / "qa_shift_coverage_bag" / "20261214T000000Z"
    out.mkdir(parents=True, exist_ok=True)
    flags = pd.read_parquet(COV_CACHE)
    ct_tr = pd.read_csv(RAW / "application_train.csv", usecols=["SK_ID_CURR", "NAME_CONTRACT_TYPE"])
    ct_te = pd.read_csv(RAW / "application_test.csv", usecols=["SK_ID_CURR", "NAME_CONTRACT_TYPE"])
    ct = pd.concat([ct_tr, ct_te]).set_index("SK_ID_CURR")["NAME_CONTRACT_TYPE"]
    flags = flags.join(ct)
    flags["is_cash"] = (flags["NAME_CONTRACT_TYPE"] == "Cash loans")
    oof = pd.read_csv(U1_OOF)
    tr_flags = flags.reindex(oof["SK_ID_CURR"].to_numpy())
    te_flags = flags[flags["split"] == "test"]
    y = oof["TARGET"].to_numpy()
    res = {}
    for name, cols in (("coverage_6tables", COV), ("bureau_balance_only", ["has_bureau_balance"]),
                       ("contract_only", ["is_cash"]), ("coverage_6tables_x_contract", COV + ["is_cash"])):
        w, unc, pat = coverage_weights(tr_flags, te_flags, cols)
        pat.to_csv(out / f"patterns_{name}.csv")
        r = {"cols": cols, "test_mass_unseen": unc, "ess": float(w.sum() ** 2 / (w ** 2).sum())}
        for col in ("u1_bag3", "u1_seed42"):
            p = oof[col].to_numpy()
            r[f"{col}_auroc"] = float(roc_auc_score(y, p))
            r[f"{col}_auroc_weighted"] = float(roc_auc_score(y, p, sample_weight=w))
            r[f"{col}_delta"] = r[f"{col}_auroc_weighted"] - r[f"{col}_auroc"]
        r["default_rate_weighted"] = float(np.average(y, weights=w))
        res[name] = r
        print(name, json.dumps(r), flush=True)
    summary = {"inputs": {"oof": str(U1_OOF.relative_to(ROOT)), "coverage": str(COV_CACHE.relative_to(ROOT)),
                          "contract": "data/raw/application_{train,test}.csv NAME_CONTRACT_TYPE"},
               "method": __doc__, "n": int(len(oof)),
               "folds_sha256": hashlib.sha256(FOLDS.read_bytes()).hexdigest(),
               "results": res, "seconds": time.perf_counter() - t0}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
