"""LINK stage A (pilot, label-free go/no-go plus one label diagnostic on fold-1 outer-train).

Shift-invariant person key: for one person who applies twice, DAYS_BIRTH, DAYS_ID_PUBLISH and
DAYS_REGISTRATION all shift by the same lag, so the durations
    age_at_id  = DAYS_BIRTH - DAYS_ID_PUBLISH
    age_at_reg = DAYS_BIRTH - DAYS_REGISTRATION
stay fixed (no calendar dates are formed). Rows sharing (gender, age_at_id, age_at_reg) are
candidate same-person pairs; lag = DAYS_BIRTH_earlier - DAYS_BIRTH_later (days, >0).

Verification without labels: if the earlier application became a Home Credit loan, the later
row's previous_application should contain a contract with the same AMT_CREDIT/AMT_ANNUITY
decided about `lag` days before the later application.
Permutation null: shuffle age_at_reg within gender and recount.
"""
import json
import numpy as np
import pandas as pd

RAW = "data/raw/"
COLS = ["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION",
        "DAYS_EMPLOYED", "AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def pairs_from(df, key):
    g = df.groupby(key, sort=False)
    df = df.assign(gid=g.ngroup(), gsize=g["SK_ID_CURR"].transform("size"))
    d = df[df.gsize > 1]
    m = d.merge(d, on="gid", suffixes=("_i", "_j"))
    m = m[m.SK_ID_CURR_i != m.SK_ID_CURR_j]
    m["lag"] = m.DAYS_BIRTH_j - m.DAYS_BIRTH_i      # >0: j applied lag days before i
    return d, m[m.lag > 0]


def main():
    tr = pd.read_csv(RAW + "application_train.csv", usecols=COLS + ["TARGET"])
    te = pd.read_csv(RAW + "application_test.csv", usecols=COLS)
    te["TARGET"] = np.nan
    a = pd.concat([tr, te], ignore_index=True)
    a["is_test"] = a.TARGET.isna()
    a["age_at_id"] = a.DAYS_BIRTH - a.DAYS_ID_PUBLISH
    a["age_at_reg"] = (a.DAYS_BIRTH - a.DAYS_REGISTRATION).round().astype("Int64")
    key = ["CODE_GENDER", "age_at_id", "age_at_reg"]
    out = {}
    grp, pr = pairs_from(a, key)
    out["rows_in_groups"] = int(len(grp)); out["groups"] = int(grp.gid.nunique())
    out["directed_pairs_lag_gt0"] = int(len(pr))
    out["same_day_pairs"] = int(len(grp.merge(grp, on="gid").query("SK_ID_CURR_x < SK_ID_CURR_y and DAYS_BIRTH_x == DAYS_BIRTH_y")))
    rng = np.random.default_rng(0)
    nulls = []
    for s in range(3):
        b = a.copy()
        b["age_at_reg"] = b.groupby("CODE_GENDER")["age_at_reg"].transform(lambda x: x.sample(frac=1, random_state=s).values)
        gb, _ = pairs_from(b, key)
        nulls.append(int(gb.gid.nunique()))
    out["null_groups"] = nulls
    for L in [0, 30, 180, 365]:
        p = pr[pr.lag >= L]
        out[f"L{L}_pairs"] = int(len(p))
        out[f"L{L}_later_rows_with_earlier_partner"] = int(p.SK_ID_CURR_i.nunique())
        out[f"L{L}_train_later_rows"] = int(p[~p.is_test_i].SK_ID_CURR_i.nunique())
        out[f"L{L}_test_later_rows"] = int(p[p.is_test_i].SK_ID_CURR_i.nunique())
    # verification through previous_application
    prev = pd.read_csv(RAW + "previous_application.csv", usecols=["SK_ID_CURR", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_DECISION"])
    p = pr[["SK_ID_CURR_i", "SK_ID_CURR_j", "AMT_CREDIT_j", "AMT_ANNUITY_j", "lag"]]
    v = p.merge(prev, left_on="SK_ID_CURR_i", right_on="SK_ID_CURR")
    v = v[(np.isclose(v.AMT_CREDIT, v.AMT_CREDIT_j)) & ((v.DAYS_DECISION + v.lag).abs() <= 3)]
    ver = set(map(tuple, v[["SK_ID_CURR_i", "SK_ID_CURR_j"]].values))
    pr["verified"] = [(i, j) in ver for i, j in zip(pr.SK_ID_CURR_i, pr.SK_ID_CURR_j)]
    out["verified_pairs"] = int(pr.verified.sum())
    out["verified_rate_by_lag"] = {f"{lo}-{hi}": [int(((pr.lag >= lo) & (pr.lag < hi)).sum()),
                                                  float(pr.verified[(pr.lag >= lo) & (pr.lag < hi)].mean()) if ((pr.lag >= lo) & (pr.lag < hi)).any() else None]
                                  for lo, hi in [(1, 30), (30, 180), (180, 365), (365, 730), (730, 3000)]}
    # label diagnostic on fold-1 outer-train only (both rows in outer-train)
    folds = pd.read_csv("data/processed/folds.csv")
    fcol = [c for c in folds.columns if c != "SK_ID_CURR"][0]
    f1_tr = set(folds.loc[folds[fcol] != 1, "SK_ID_CURR"])
    q = pr[pr.SK_ID_CURR_i.isin(f1_tr) & pr.SK_ID_CURR_j.isin(f1_tr)]
    out["fold1_train_pairs"] = int(len(q))
    for L in [0, 365]:
        qq = q[q.lag >= L]
        if len(qq):
            out[f"fold1_L{L}_P(yi=1|yj=1)"] = float(qq.loc[qq.TARGET_j == 1, "TARGET_i"].mean()) if (qq.TARGET_j == 1).any() else None
            out[f"fold1_L{L}_P(yi=1|yj=0)"] = float(qq.loc[qq.TARGET_j == 0, "TARGET_i"].mean())
            out[f"fold1_L{L}_n_yj1"] = int((qq.TARGET_j == 1).sum())
    # cross-fold leakage audit: pairs whose two rows sit in different folds (train only)
    fm = folds.set_index("SK_ID_CURR")[fcol]
    t = pr[~pr.is_test_i & ~pr.is_test_j]
    out["train_pairs_cross_fold_share"] = float((t.SK_ID_CURR_i.map(fm) != t.SK_ID_CURR_j.map(fm)).mean()) if len(t) else None
    out["n_train"] = int((~a.is_test).sum())
    print(json.dumps(out, indent=1))
    import os; os.makedirs("results/push/link", exist_ok=True)
    json.dump(out, open("results/push/link/stageA.json", "w"), indent=1)
    pr.to_parquet("results/push/link/pairs.parquet")


if __name__ == "__main__":
    main()
