import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
W = sys.argv[1]
D = pd.read_parquet(W+"/train_frame.parquet"); F = pd.read_parquet(W+"/rep_train.parquet")
assert (F.SK_ID_CURR.values == D.SK_ID_CURR.values).all()
y = D.y.values; z = D.st7.values; tl2 = D.tl2.values
# per-row rank loss: defaulter -> share of non-defaulters scored >= it; non-defaulter -> share of defaulters scored <= it
def rankloss(y, z):
    r = rankdata(z)  # average ranks
    neg = (y==0); pos = ~neg
    rn = rankdata(z[neg]); rp = rankdata(z[pos])
    out = np.zeros(len(y))
    # for defaulter i: #neg with score > z_i  ~= (n - r_i) - (#pos above) ; compute via searchsorted
    zn = np.sort(z[neg]); zp = np.sort(z[pos])
    out[pos] = (len(zn) - np.searchsorted(zn, z[pos], side="right") + 0.5*(np.searchsorted(zn, z[pos], side="right")-np.searchsorted(zn, z[pos], side="left")))/len(zn)
    out[neg] = (np.searchsorted(zp, z[neg], side="left") + 0.5*(np.searchsorted(zp, z[neg], side="right")-np.searchsorted(zp, z[neg], side="left")))/len(zp)
    return out
for lens, mk in [("pooled", np.ones(len(y), bool)), ("TL2", tl2)]:
    L = rankloss(y[mk], z[mk]); yy = y[mk]
    print(lens, "1-AUROC", round(1-roc_auc_score(yy, z[mk]),5), "mean defaulter loss", round(L[yy==1].mean(),5))
    d = D[mk].copy(); d["L"] = L; d["earlier"] = F.n_earlier.values[mk]>0; d["same"] = F.n_same.values[mk]>0
    age = -d.DAYS_BIRTH/365.25; d["ageb"] = pd.cut(age,[0,25,30,40,50,60,100]).astype(str)
    d["next"] = (3 - d[["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]].isna().sum(1))
    d["inc"] = d.NAME_INCOME_TYPE.where(d.NAME_INCOME_TYPE.isin(["Working","Commercial associate","Pensioner","State servant"]),"other")
    d["nprev0"] = d.n_prev==0; d["nbur0"] = d.n_bureau==0
    for g in ["ageb","inc","next","earlier","same","nprev0","nbur0","CODE_GENDER","NAME_CONTRACT_TYPE"]:
        t = d.groupby(g).apply(lambda x: pd.Series({"n": len(x), "def": int(x.y.sum()), "def_share": x.y.sum()/yy.sum(),
                     "def_loss": x.L[x.y==1].mean(), "nondef_loss": x.L[x.y==0].mean(),
                     "disc_share_def": x.L[x.y==1].sum()/L[yy==1].sum()}), include_groups=False)
        print(t.round(4).to_string())
