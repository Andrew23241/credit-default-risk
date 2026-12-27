"""IN-SAMPLE: smooth varying-coefficient ceilings + permutation-null ceilings (random segment labels) to size optimism."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
W = sys.argv[1]
D = pd.read_parquet(W+"/train_frame.parquet")
y = D.y.values; tl = D.tl2.values
mem = [c for c in D if c.startswith("z_")]
Z = StandardScaler().fit_transform(D[mem].values)
def lr(X): return LogisticRegression(C=1.0, max_iter=3000).fit(X, y).decision_function(X)
s0 = lr(Z); b = (A(y,s0), A(y[tl],s0[tl]))
def rep(nm, X):
    s = lr(X); print(f"{nm:34s} p={X.shape[1]:3d} dPooled {A(y,s)-b[0]:+.5f} dTL2 {A(y[tl],s[tl])-b[1]:+.5f}")
    return s
age = (-D.DAYS_BIRTH/365.25).values; a = (age-age.mean())/age.std()
ext_n = (3-D[["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]].isna().sum(1)).values.astype(float); e = (ext_n-ext_n.mean())/ext_n.std()
male = (D.CODE_GENDER.values=="M").astype(float)
lb = np.log1p(D.n_bureau.values); lb=(lb-lb.mean())/lb.std(); lp = np.log1p(D.n_prev.values); lp=(lp-lp.mean())/lp.std()
def vc(covs): return np.hstack([Z, np.column_stack(covs)] + [Z*c[:,None] for c in covs])
rep("VC age (lin)", vc([a]))
rep("VC age (lin+quad)", vc([a, a**2]))
rep("VC age+male", vc([a, male]))
rep("VC age,age2,male", vc([a, a**2, male]))
rep("VC age,age2,male,extn,lb,lp", vc([a, a**2, male, e, lb, lp]))
rep("offsets only age,age2,male (no ZxS)", np.hstack([Z, np.column_stack([a,a**2,male])]))
# permutation null: same-size random 6-way segments, ZxS -> optimism of p=71 in-sample
rng = np.random.default_rng(0)
seg = pd.cut(age,[0,25,30,40,50,60,100]).astype(str)
for r in range(3):
    sp = rng.permutation(np.asarray(seg))
    S = pd.get_dummies(pd.Series(sp), drop_first=True).values.astype(float)
    rep(f"NULL random age6 labels r{r}", np.hstack([Z,S]+[Z*S[:,[j]] for j in range(S.shape[1])]))
for r in range(2):
    ap = rng.permutation(a); mp = rng.permutation(male)
    rep(f"NULL VC age,age2,male permuted r{r}", vc([ap, ap**2, mp]))
