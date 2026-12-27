"""IN-SAMPLE ceilings only (no cross-fitting, no test): how much pooled/TL2 AUROC could a level-3 correction move at most."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
W = sys.argv[1]
D = pd.read_parquet(W+"/train_frame.parquet"); F = pd.read_parquet(W+"/rep_train.parquet")
y = D.y.values; z = D.st7.values; tl = D.tl2.values
base = (A(y,z), A(y[tl],z[tl])); print("raw st7 pooled %.5f TL2 %.5f" % base)
age = -D.DAYS_BIRTH/365.25
S = {
 "earlier": (F.n_earlier.values>0).astype(float), "same": (F.n_same.values>0).astype(float),
 "l_earlier": np.log1p(F.n_earlier.values),
 "nprev0": (D.n_prev.values==0).astype(float), "nbur0": (D.n_bureau.values==0).astype(float),
 "rev": (D.NAME_CONTRACT_TYPE.values=="Revolving loans").astype(float),
 "pens": (D.NAME_INCOME_TYPE.values=="Pensioner").astype(float), "comm": (D.NAME_INCOME_TYPE.values=="Commercial associate").astype(float),
 "male": (D.CODE_GENDER.values=="M").astype(float),
 "next1": ((3-D[["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]].isna().sum(1))==1).astype(float).values,
 "next3": ((3-D[["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]].isna().sum(1))==3).astype(float).values,
}
for b in ["(0, 25]","(25, 30]","(50, 60]","(60, 100]"]:
    S["age"+b] = (pd.cut(age,[0,25,30,40,50,60,100]).astype(str).values==b).astype(float)
def fit(cols, inter=False):
    X = [z[:,None]] + [S[c][:,None] for c in cols] + ([ (S[c]*z)[:,None] for c in cols] if inter else [])
    X = np.hstack(X)
    lr = LogisticRegression(C=1e4, max_iter=3000).fit(X, y); s = lr.decision_function(X)
    return A(y,s)-base[0], A(y[tl],s[tl])-base[1], np.round(lr.coef_[0],3)
sets = {"repeat(earlier,same)": ["earlier","same"], "repeat+l_earlier": ["earlier","same","l_earlier"],
        "history(nprev0,nbur0)": ["nprev0","nbur0"], "age bands": [k for k in S if k.startswith("age")],
        "income(pens,comm)": ["pens","comm"], "ext count": ["next1","next3"], "gender": ["male"], "contract": ["rev"],
        "ALL": list(S)}
for nm, cols in sets.items():
    for inter in (False, True):
        dp, dt, co = fit(cols, inter)
        print(f"{nm:24s} inter={inter!s:5s} dPooled {dp:+.5f} dTL2 {dt:+.5f} coef {co[:1+len(cols)]}" + (f" slopes {co[1+len(cols):]}" if inter else ""))
# LR on st7 alone (monotone): should be 0
print("LR on z alone", fit([])[:2])
