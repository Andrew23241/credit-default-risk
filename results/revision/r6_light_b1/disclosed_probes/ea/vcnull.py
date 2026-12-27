import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
W = sys.argv[1]
D = pd.read_parquet(W+"/train_frame.parquet"); F = pd.read_parquet(W+"/rep_train.parquet")
y = D.y.values; tl = D.tl2.values; n=len(y)
mem = [c for c in D if c.startswith("z_")]; Z = StandardScaler().fit_transform(D[mem].values)
def sc(X): return LogisticRegression(C=1.0, max_iter=4000).fit(X, y).decision_function(X)
s0 = sc(Z); b = (A(y,s0), A(y[tl],s0[tl]))
def cov(c):
    v = D[c].values.astype(float)
    if c=="DAYS_EMPLOYED": v = np.where(v==365243, np.nan, v)
    mi = np.isnan(v); v = np.where(mi, np.nanmean(v), v); v=(v-v.mean())/v.std()
    return [v, mi.astype(float)] if mi.any() else [v]
def X(cs): C = np.column_stack(cs); return np.hstack([Z, C] + [Z*C[:,[j]] for j in range(C.shape[1])])
rng = np.random.default_rng(7)
for nm, cs in [("EXT3", cov("EXT_SOURCE_3")), ("EXT1", cov("EXT_SOURCE_1")), ("EXT1+EXT3", cov("EXT_SOURCE_1")+cov("EXT_SOURCE_3")), ("emp", cov("DAYS_EMPLOYED"))]:
    s = sc(X(cs)); real = (A(y,s)-b[0], A(y[tl],s[tl])-b[1]); nulls=[]
    for r in range(5):
        pr = rng.permutation(n); sn = sc(X([c[pr] for c in cs])); nulls.append((A(y,sn)-b[0], A(y[tl],sn[tl])-b[1]))
    nulls = np.array(nulls)
    print(f"{nm:10s} real {real[0]:+.5f}/{real[1]:+.5f} | null mean {nulls[:,0].mean():+.5f}/{nulls[:,1].mean():+.5f} max {nulls[:,0].max():+.5f}/{nulls[:,1].max():+.5f}")
# repeat-applicant offsets with null (permute indicator)
e = (F.n_earlier.values>0).astype(float); le = np.log1p(F.n_earlier.values)
s = sc(np.hstack([Z, e[:,None], le[:,None]])); real=(A(y,s)-b[0], A(y[tl],s[tl])-b[1]); nulls=[]
for r in range(5):
    pr = rng.permutation(n); sn = sc(np.hstack([Z, e[pr,None], le[pr,None]])); nulls.append((A(y,sn)-b[0], A(y[tl],sn[tl])-b[1]))
nulls=np.array(nulls); print(f"repeat-earlier offset (Z + earlier + log1p n_earlier) real {real[0]:+.5f}/{real[1]:+.5f} | null mean {nulls[:,0].mean():+.5f}/{nulls[:,1].mean():+.5f} max {nulls[:,0].max():+.5f}/{nulls[:,1].max():+.5f}")
