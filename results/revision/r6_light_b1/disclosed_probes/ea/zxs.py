"""IN-SAMPLE ceilings of segment-specific member weights (LR on [Z, S, Z x S]) vs in-sample LR on Z. Diagnostic only."""
import sys, time, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
W = sys.argv[1]
D = pd.read_parquet(W+"/train_frame.parquet"); F = pd.read_parquet(W+"/rep_train.parquet")
y = D.y.values; tl = D.tl2.values
mem = [c for c in D if c.startswith("z_")]
Z = StandardScaler().fit_transform(D[mem].values)
def lr(X): 
    m = LogisticRegression(C=1.0, max_iter=3000).fit(X, y); s = m.decision_function(X); return s
t=time.time(); s0 = lr(Z); print("in-sample c_lr on Z: pooled %.5f TL2 %.5f (%.1fs)" % (A(y,s0), A(y[tl],s0[tl]), time.time()-t))
print("cross-fitted st7 c_lr: pooled %.5f TL2 %.5f" % (A(y,D.st7), A(y[tl],D.st7[tl])))
age = -D.DAYS_BIRTH/365.25
segs = {
 "age6": pd.cut(age,[0,25,30,40,50,60,100]).astype(str),
 "age3": pd.cut(age,[0,30,55,100]).astype(str),
 "income4": D.NAME_INCOME_TYPE.where(D.NAME_INCOME_TYPE.isin(["Working","Commercial associate","Pensioner","State servant"]),"Working"),
 "gender": D.CODE_GENDER.replace("XNA","F"),
 "ext_count": (3-D[["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]].isna().sum(1)).clip(1,3).astype(str),
 "ext1_miss": D.EXT_SOURCE_1.isna().astype(str),
 "contract": D.NAME_CONTRACT_TYPE,
 "nprev0": (D.n_prev==0).astype(str),
 "bb_proxy_nbur0": (D.n_bureau==0).astype(str),
 "repeat_earlier": (F.n_earlier>0).astype(str),
 "educ_higher": (D.NAME_EDUCATION_TYPE=="Higher education").astype(str),
 "region3": D.REGION_RATING_CLIENT.astype(str),
 "tl2": pd.Series(tl.astype(str)),
}
for nm, s in segs.items():
    S = pd.get_dummies(pd.Series(np.asarray(s)), drop_first=True).values.astype(float)
    X = np.hstack([Z, S] + [Z*S[:,[j]] for j in range(S.shape[1])])
    t=time.time(); s1 = lr(X)
    print(f"{nm:16s} k={S.shape[1]+1:2d} p={X.shape[1]:3d}  dPooled {A(y,s1)-A(y,s0):+.5f}  dTL2 {A(y[tl],s1[tl])-A(y[tl],s0[tl]):+.5f}  ({time.time()-t:.1f}s)")
