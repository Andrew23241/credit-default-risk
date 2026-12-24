"""R0 open risk 1 (audit/R0_inventory.md §5): src/features_v2.py::_cat_share picks the top-30 category levels
by frequency over the relational rows of train AND test applicants. Read-only check of how much that matters.

For every categorical column passed to _cat_share it compares the level set used in features_v2 (top 30 by
frequency over all rows, values as str so NaN -> 'nan') with the set a train-only selection would give
(top 30 over the rows of application_train applicants), and lists levels that occur only in rows of
applicants outside application_train (such levels create dummy columns that are all zero for every
training applicant). No labels are read.

Usage: .venv/Scripts/python.exe scripts/revision/r0_features_v2_levels.py
Output: results/revision/r0_features_v2_levels.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MAX_LEVELS = 30          # src/features_v2.py::_cat_share default
TABLES = {               # table -> categorical columns passed to _cat_share (src/features_v2.py)
    "bureau": ["CREDIT_ACTIVE", "CREDIT_TYPE", "CREDIT_CURRENCY"],
    "previous_application": ["NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS", "NAME_PAYMENT_TYPE",
                             "CODE_REJECT_REASON", "NAME_CLIENT_TYPE", "NAME_GOODS_CATEGORY", "NAME_PORTFOLIO",
                             "NAME_PRODUCT_TYPE", "CHANNEL_TYPE", "NAME_SELLER_INDUSTRY", "NAME_YIELD_GROUP",
                             "PRODUCT_COMBINATION", "NAME_CASH_LOAN_PURPOSE", "NAME_TYPE_SUITE"],
    "POS_CASH_balance": ["NAME_CONTRACT_STATUS"],
    "credit_card_balance": ["NAME_CONTRACT_STATUS"],
}


def main():
    train_ids = set(pd.read_csv(RAW / "application_train.csv", usecols=["SK_ID_CURR"])["SK_ID_CURR"])
    out = {"max_levels": MAX_LEVELS, "columns": {}}
    for table, cols in TABLES.items():
        df = pd.read_csv(RAW / f"{table}.csv", usecols=["SK_ID_CURR"] + cols)
        is_train = df["SK_ID_CURR"].isin(train_ids)
        for c in cols:
            s = df[c].astype(str)
            vc_all, vc_tr = s.value_counts(), s[is_train].value_counts()
            top_all, top_tr = list(vc_all.index[:MAX_LEVELS]), list(vc_tr.index[:MAX_LEVELS])
            only_non_train = sorted(set(vc_all.index) - set(vc_tr.index))
            out["columns"][f"{table}.{c}"] = {
                "rows": int(len(s)), "rows_train_applicants": int(is_train.sum()),
                "levels_all": int(len(vc_all)), "levels_train_applicants": int(len(vc_tr)),
                "top_set_identical": set(top_all) == set(top_tr),
                "in_features_v2_not_in_train_only_selection": sorted(set(top_all) - set(top_tr)),
                "in_train_only_selection_not_in_features_v2": sorted(set(top_tr) - set(top_all)),
                "levels_only_in_non_train_applicants": only_non_train,
                "rows_of_those_levels": int(s.isin(only_non_train).sum()),
            }
            print(f"{table}.{c}: levels {len(vc_all)} (train-applicant rows {len(vc_tr)}), "
                  f"top-{MAX_LEVELS} identical {set(top_all) == set(top_tr)}, "
                  f"non-train-only levels {only_non_train}", flush=True)
    cols = out["columns"].values()
    out["summary"] = {
        "columns_checked": len(out["columns"]),
        "columns_with_different_top_set": sum(not v["top_set_identical"] for v in cols),
        "columns_with_non_train_only_levels": sum(bool(v["levels_only_in_non_train_applicants"]) for v in cols),
        "non_train_only_levels_total": sum(len(v["levels_only_in_non_train_applicants"]) for v in cols),
    }
    path = ROOT / "results" / "revision" / "r0_features_v2_levels.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
