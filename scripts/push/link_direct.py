"""LINK direct (pilot): match each previous_application contract of applicant i to the current
application row j that IS that contract: same gender, AMT_CREDIT, AMT_ANNUITY, and
DAYS_BIRTH_j = DAYS_BIRTH_i - DAYS_DECISION (+-2 days). Only durations/offsets are used."""
import json
import numpy as np
import pandas as pd

RAW = "data/raw/"
C = ["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]


def main():
    tr = pd.read_csv(RAW + "application_train.csv", usecols=C + ["TARGET"])
    te = pd.read_csv(RAW + "application_test.csv", usecols=C)
    a = pd.concat([tr, te], ignore_index=True)
    prev = pd.read_csv(RAW + "previous_application.csv",
                       usecols=["SK_ID_PREV", "SK_ID_CURR", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_DECISION", "NAME_CONTRACT_STATUS"])
    prev = prev[prev.NAME_CONTRACT_STATUS == "Approved"]
    p = prev.merge(a[["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH"]], on="SK_ID_CURR")
    p["target_birth"] = p.DAYS_BIRTH - p.DAYS_DECISION
    cand = a.rename(columns={c: c + "_j" for c in a.columns})
    out = []
    for sh in [0, -1, 1, -2, 2]:
        q = p.assign(tb=p.target_birth + sh).merge(
            cand, left_on=["CODE_GENDER", "tb", "AMT_CREDIT", "AMT_ANNUITY"],
            right_on=["CODE_GENDER_j", "DAYS_BIRTH_j", "AMT_CREDIT_j", "AMT_ANNUITY_j"])
        out.append(q.assign(shift=sh))
    m = pd.concat(out).drop_duplicates(["SK_ID_PREV", "SK_ID_CURR_j"])
    m = m[m.SK_ID_CURR != m.SK_ID_CURR_j]
    m["lag"] = -m.DAYS_DECISION
    r = {"approved_prev_contracts": int(len(prev)), "matched_contracts": int(m.SK_ID_PREV.nunique()),
         "ambiguous_prev": int((m.groupby("SK_ID_PREV").size() > 1).sum()),
         "later_rows_linked": int(m.SK_ID_CURR.nunique()),
         "later_train_rows_linked": int(m[m.SK_ID_CURR.isin(tr.SK_ID_CURR)].SK_ID_CURR.nunique()),
         "later_test_rows_linked": int(m[m.SK_ID_CURR.isin(te.SK_ID_CURR)].SK_ID_CURR.nunique()),
         "earlier_rows_linked": int(m.SK_ID_CURR_j.nunique()),
         "lag_quantiles": m.lag.quantile([0, .1, .5, .9, 1]).tolist(),
         "shift_counts": m["shift"].value_counts().to_dict()}
    folds = pd.read_csv("data/processed/folds.csv").set_index("SK_ID_CURR")["fold"]
    t = m[m.SK_ID_CURR.isin(tr.SK_ID_CURR)]
    t = t.merge(tr[["SK_ID_CURR", "TARGET"]], on="SK_ID_CURR")
    f1 = set(folds[folds != 1].index)
    q = t[t.SK_ID_CURR.isin(f1) & t.SK_ID_CURR_j.isin(f1)]
    r["fold1_pairs"] = int(len(q))
    r["fold1_P(yi=1|yj=1)"] = float(q.loc[q.TARGET_j == 1, "TARGET"].mean())
    r["fold1_P(yi=1|yj=0)"] = float(q.loc[q.TARGET_j == 0, "TARGET"].mean())
    r["fold1_n_yj1"] = int((q.TARGET_j == 1).sum())
    r["train_base_rate_linked_later"] = float(t.drop_duplicates("SK_ID_CURR").TARGET.mean())
    print(json.dumps(r, indent=1, default=str))
    json.dump(r, open("results/push/link/direct.json", "w"), indent=1, default=str)
    m.to_parquet("results/push/link/direct_pairs.parquet")


if __name__ == "__main__":
    main()
