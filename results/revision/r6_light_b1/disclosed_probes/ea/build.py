"""Read-only: build a scratch frame of st7 OOF logits, member OOF logits, and label-free segment columns."""
import json, sys, numpy as np, pandas as pd
R = sys.argv[1]; OUT = sys.argv[2]
m = json.load(open(f"{R}/results/push/cache/meta.json"))
ids = np.asarray(m["train_ids"]); y = np.asarray(m["y"]); n = len(ids)
fold = np.zeros(n, int)
for k, f in enumerate(m["folds"]): fold[np.asarray(f["valid"])] = k + 1
lg = lambda p: np.log(np.clip(p,1e-7,1-1e-7)/(1-np.clip(p,1e-7,1-1e-7)))
seeds = {"f5_v3":[42],"f5_v2lllpd_lr02":[1,2,42],"f5m_xgb":[1,2,42],"f5m_cat":[1,2,42],"f5m_lin":[42],"f5v_hist":[42],
         "f5v_noext":[42],"f5m_dae":[42],"f5m_tabm":[1,2,42],"f5m_mlp":[42]}
Z = {}; ZT = {}
for t, ss in seeds.items():
    z = np.full(n, np.nan); tp = []
    for k in range(1,6):
        v = np.asarray(m["folds"][k-1]["valid"])
        z[v] = lg(np.mean([np.load(f"{R}/results/push/runs/{t}/fold{k}_seed{s}_valid.npy") for s in ss], 0))
        tp += [np.load(f"{R}/results/push/runs/{t}/fold{k}_seed{s}_test.npy") for s in ss]
    Z[t] = z; ZT[t] = lg(np.mean(tp, 0))
z = np.full(n, np.nan); tp=[]
for k in range(1,6):
    v = np.asarray(m["folds"][k-1]["valid"]); z[v] = np.load(f"{R}/results/push/nn/fold{k}_valid.npy")[:,0]
    tp.append(np.load(f"{R}/results/push/nn/fold{k}_test.npy")[:,0])
Z["nn"] = z; ZT["nn"] = np.mean(tp,0)
oc = np.load(f"{R}/results/push/stack/st7/oof_combiners.npz")
df = pd.DataFrame({"SK_ID_CURR": ids, "y": y, "fold": fold, "st7": oc["c_lr"]})
for t in Z: df["z_"+t] = Z[t]
tl = np.load(f"{R}/results/push/analysis/tl2_mask.npz"); assert (tl["ids"] == ids).all(); df["tl2"] = tl["tl2"]
cols = ["SK_ID_CURR","NAME_CONTRACT_TYPE","NAME_INCOME_TYPE","DAYS_BIRTH","DAYS_EMPLOYED","EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3",
        "CODE_GENDER","FLAG_OWN_CAR","FLAG_OWN_REALTY","NAME_EDUCATION_TYPE","NAME_FAMILY_STATUS","OCCUPATION_TYPE","AMT_CREDIT","AMT_ANNUITY",
        "AMT_GOODS_PRICE","AMT_INCOME_TOTAL","DAYS_ID_PUBLISH","DAYS_REGISTRATION","REGION_RATING_CLIENT","NAME_HOUSING_TYPE","CNT_CHILDREN"]
def app(f):
    a = pd.read_csv(f"{R}/data/raw/{f}", usecols=cols)
    b = pd.read_csv(f"{R}/data/raw/bureau.csv", usecols=["SK_ID_CURR","SK_ID_BUREAU"])
    return a
A = pd.read_csv(f"{R}/data/raw/application_train.csv", usecols=cols); AT = pd.read_csv(f"{R}/data/raw/application_test.csv", usecols=cols)
B = pd.read_csv(f"{R}/data/raw/bureau.csv", usecols=["SK_ID_CURR","SK_ID_BUREAU"])
bc = B.groupby("SK_ID_CURR").size().rename("n_bureau")
P = pd.read_csv(f"{R}/data/raw/previous_application.csv", usecols=["SK_ID_CURR","SK_ID_PREV"])
pc = P.groupby("SK_ID_CURR").size().rename("n_prev")
seg = pd.read_parquet(f"{R}/results/push/stack/_cache/segments.parquet")
def enrich(a):
    a = a.merge(bc, on="SK_ID_CURR", how="left").merge(pc, on="SK_ID_CURR", how="left")
    a[["n_bureau","n_prev"]] = a[["n_bureau","n_prev"]].fillna(0)
    # repeat-applicant key from plan_beyond_u1.md l.73 (label-free; DAYS differences, no calendar dates)
    a["pkey"] = a["CODE_GENDER"].astype(str)+"_"+(a["DAYS_BIRTH"]-a["DAYS_ID_PUBLISH"]).astype(str)+"_"+(a["DAYS_BIRTH"]-a["DAYS_REGISTRATION"]).round(0).astype(str)
    return a
A = enrich(A); AT = enrich(AT)
allk = pd.concat([A[["SK_ID_CURR","pkey"]], AT[["SK_ID_CURR","pkey"]]])
cnt = allk.groupby("pkey").size()
A["pkey_n"] = A["pkey"].map(cnt).values; AT["pkey_n"] = AT["pkey"].map(cnt).values
df = df.merge(A, on="SK_ID_CURR", how="left")
print("seg cols", seg.columns.tolist(), seg.shape)
df.to_parquet(f"{OUT}/train_frame.parquet")
T = pd.DataFrame({"SK_ID_CURR": np.asarray(m["test_ids"])})
for t in ZT: T["z_"+t] = ZT[t]
T = T.merge(AT, on="SK_ID_CURR", how="left"); T.to_parquet(f"{OUT}/test_frame.parquet")
print(df.shape, T.shape, df["st7"].isna().sum(), df[[c for c in df if c.startswith("z_")]].isna().sum().sum())
