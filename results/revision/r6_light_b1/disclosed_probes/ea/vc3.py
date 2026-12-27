import sys, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
W, R = sys.argv[1], sys.argv[2]
D = pd.read_parquet(W+"/train_frame.parquet")
y = D.y.values; tl = D.tl2.values
mem = [c for c in D if c.startswith("z_")]
sc = StandardScaler().fit(D[mem].values); Z = sc.transform(D[mem].values)
def fit(X): m = LogisticRegression(C=1.0, max_iter=4000).fit(X, y); return m, m.decision_function(X)
m0, s0 = fit(Z); b = (A(y,s0), A(y[tl],s0[tl]))
def prep(c, log=False):
    v = D[c].values.astype(float)
    if c=="DAYS_EMPLOYED": v = np.where(v==365243, np.nan, -v/365.25)
    if c=="DAYS_BIRTH": v = -v/365.25
    mi = np.isnan(v); v = np.where(mi, np.nanmean(v), v); v = (v-v.mean())/v.std(); return v, mi.astype(float)
cov = []; names=[]
for c in ["DAYS_BIRTH","DAYS_EMPLOYED","EXT_SOURCE_1","EXT_SOURCE_3"]:
    v, mi = prep(c); cov.append(v); names.append(c)
    if mi.any(): cov.append(mi); names.append(c+"_miss")
C = np.column_stack(cov)
def X(Cm): return np.hstack([Z, Cm] + [Z*Cm[:,[j]] for j in range(Cm.shape[1])])
m1, s1 = fit(X(C))
print(f"VC4 [age, emp, EXT1, EXT3 + miss] p={X(C).shape[1]} dPooled {A(y,s1)-b[0]:+.5f} dTL2 {A(y[tl],s1[tl])-b[1]:+.5f}")
rng = np.random.default_rng(2)
for r in range(3):
    Cp = C[rng.permutation(len(C))]; _, sn = fit(X(Cp))
    print(f"  NULL permuted rows r{r}: dPooled {A(y,sn)-b[0]:+.5f} dTL2 {A(y[tl],sn[tl])-b[1]:+.5f}")
co = m1.coef_[0]; k = len(mem); nc = C.shape[1]
tab = pd.DataFrame({"base": co[:k]}, index=[m.replace("z_","") for m in mem])
for j, n in enumerate(names): tab["x"+n] = co[k+nc+j*k : k+nc+(j+1)*k]
print(tab.round(3).to_string())
# seed-spread gating
m = json.load(open(f"{R}/results/push/cache/meta.json")); n = len(y)
three = ["f5_v2lllpd_lr02","f5m_xgb","f5m_cat","f5m_tabm"]
lg = lambda p: np.log(np.clip(p,1e-7,1-1e-7)/(1-np.clip(p,1e-7,1-1e-7)))
SD = np.zeros((n, len(three)))
for i,t in enumerate(three):
    for kf in range(1,6):
        v = np.asarray(m["folds"][kf-1]["valid"])
        L = np.stack([lg(np.load(f"{R}/results/push/runs/{t}/fold{kf}_seed{s}_valid.npy")) for s in (1,2,42)])
        SD[v,i] = L.std(0)
lsd = np.log(SD+1e-4); lsd = (lsd-lsd.mean(0))/lsd.std(0)
print("seed-spread logit sd median per member", dict(zip(three, np.round(np.median(SD,0),4))))
idx = [mem.index("z_"+t) for t in three]
Xg = np.hstack([Z, lsd, Z[:,idx]*lsd])
_, sg = fit(Xg); print(f"seed-spread gating p={Xg.shape[1]} dPooled {A(y,sg)-b[0]:+.5f} dTL2 {A(y[tl],sg[tl])-b[1]:+.5f}")
for r in range(2):
    lp = lsd[rng.permutation(n)]; _, sn = fit(np.hstack([Z, lp, Z[:,idx]*lp]))
    print(f"  NULL r{r}: dPooled {A(y,sn)-b[0]:+.5f} dTL2 {A(y[tl],sn[tl])-b[1]:+.5f}")
