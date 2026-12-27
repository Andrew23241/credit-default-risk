"""Observed/expected scan of st7 OOF by deciles of application columns (diagnostic) + single-covariate VC ceilings with nulls."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
W = sys.argv[1]
D = pd.read_parquet(W+"/train_frame.parquet"); F = pd.read_parquet(W+"/rep_train.parquet")
y = D.y.values; tl = D.tl2.values; p = 1/(1+np.exp(-D.st7.values))
D["age"] = -D.DAYS_BIRTH/365.25; D["emp_y"] = (-D.DAYS_EMPLOYED.where(D.DAYS_EMPLOYED!=365243))/365.25
D["cred_inc"] = D.AMT_CREDIT/D.AMT_INCOME_TOTAL; D["ann_inc"] = D.AMT_ANNUITY/D.AMT_INCOME_TOTAL; D["term"] = D.AMT_CREDIT/D.AMT_ANNUITY
D["goods_ratio"] = D.AMT_CREDIT/D.AMT_GOODS_PRICE; D["lbur"]=np.log1p(D.n_bureau); D["lprev"]=np.log1p(D.n_prev)
cols = ["age","emp_y","EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3","AMT_INCOME_TOTAL","AMT_CREDIT","cred_inc","ann_inc","term","goods_ratio","n_bureau","n_prev","DAYS_ID_PUBLISH","DAYS_REGISTRATION","CNT_CHILDREN"]
rows=[]
for c in cols:
    v = D[c]; q = pd.qcut(v.rank(method="first"), 10, labels=False)
    q = q.where(v.notna(), -1)
    g = pd.DataFrame({"q":q,"y":y,"p":p}).groupby("q").agg(n=("y","size"),o=("y","sum"),e=("p","sum"))
    g["oe"] = g.o/g.e; g["z"] = (g.o-g.e)/np.sqrt((p*(1-p)).sum()*g.n/len(p))
    rows.append((c, g.oe.min(), g.oe.max(), g.z.abs().max(), g.oe.round(3).tolist()))
for r in rows: print(f"{r[0]:18s} O/E min {r[1]:.3f} max {r[2]:.3f} max|z| {r[3]:.2f}  {r[4]}")
mem = [c for c in D if c.startswith("z_")]
Z = StandardScaler().fit_transform(D[mem].values)
def lr(X): return LogisticRegression(C=1.0, max_iter=3000).fit(X, y).decision_function(X)
s0 = lr(Z); b = (A(y,s0), A(y[tl],s0[tl]))
rng = np.random.default_rng(1)
print("single-covariate VC (Z, c, Z*c; missing->0 + indicator), with permuted-c null")
for c in ["age","emp_y","EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3","cred_inc","ann_inc","term","lbur","lprev","AMT_INCOME_TOTAL"]:
    v = D[c].values.astype(float); mi = np.isnan(v); v = np.where(mi, np.nanmean(v), v)
    if c in ("cred_inc","ann_inc","AMT_INCOME_TOTAL","term"): v = np.log(v)
    v = (v-v.mean())/v.std()
    def X(vv, mm): 
        cv = [vv] + ([mm.astype(float)] if mm.any() else [])
        return np.hstack([Z, np.column_stack(cv)] + [Z*k[:,None] for k in cv])
    s = lr(X(v, mi)); perm = rng.permutation(len(v)); sn = lr(X(v[perm], mi[perm]))
    print(f"  {c:16s} dPooled {A(y,s)-b[0]:+.5f} dTL2 {A(y[tl],s[tl])-b[1]:+.5f} | null {A(y,sn)-b[0]:+.5f} / {A(y[tl],sn[tl])-b[1]:+.5f}")
