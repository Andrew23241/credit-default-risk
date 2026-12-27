import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
D = pd.read_parquet(sys.argv[1]+"/train_frame.parquet"); T = pd.read_parquet(sys.argv[1]+"/test_frame.parquet")
mem = [c for c in D if c.startswith("z_")]
def segs(d):
    s = {}
    s["contract"] = d.NAME_CONTRACT_TYPE
    s["income"] = d.NAME_INCOME_TYPE.where(d.NAME_INCOME_TYPE.isin(["Working","Commercial associate","Pensioner","State servant"]), "other")
    age = -d.DAYS_BIRTH/365.25; s["age"] = pd.cut(age,[0,25,30,40,50,60,100]).astype(str)
    s["ext_miss"] = d.EXT_SOURCE_1.isna().map({True:"1m",False:"1p"})+d.EXT_SOURCE_2.isna().map({True:"2m",False:"2p"})+d.EXT_SOURCE_3.isna().map({True:"3m",False:"3p"})
    s["n_ext_present"] = (3 - d[["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]].isna().sum(1)).astype(str)
    s["n_bureau"] = pd.cut(d.n_bureau,[-1,0,2,5,10,1000]).astype(str)
    s["n_prev"] = pd.cut(d.n_prev,[-1,0,1,3,6,1000]).astype(str)
    s["hist_depth"] = ((d.n_bureau>0).astype(int)+(d.n_prev>0).astype(int)).astype(str)
    s["repeat"] = np.where(d.pkey_n>1,"repeat","single")
    s["emp_placeholder"] = np.where(d.DAYS_EMPLOYED==365243,"ph","real")
    s["gender"] = d.CODE_GENDER
    s["occ_missing"] = d.OCCUPATION_TYPE.isna().map({True:"miss",False:"pres"})
    s["goods_missing"] = d.AMT_GOODS_PRICE.isna().map({True:"miss",False:"pres"})
    s["educ"] = d.NAME_EDUCATION_TYPE
    s["region_rating"] = d.REGION_RATING_CLIENT.astype(str)
    return s
S = segs(D); ST = segs(T)
y = D.y.values; z = D.st7.values
glob_auc = roc_auc_score(y, z); tl2 = D.tl2.values
print("pooled", round(glob_auc,5), "TL2", round(roc_auc_score(y[tl2], z[tl2]),5))
rows=[]
for name, s in S.items():
    s = pd.Series(np.asarray(s)); st = pd.Series(np.asarray(ST[name]))
    for lev in sorted(s.unique(), key=str):
        mk = (s==lev).values; n = mk.sum(); pos = y[mk].sum()
        if pos < 30 or n-pos < 30: continue
        auc = roc_auc_score(y[mk], z[mk])
        maucs = {c: roc_auc_score(y[mk], D[c].values[mk]) for c in mem}
        bm = max(maucs, key=maucs.get)
        p = 1/(1+np.exp(-z[mk]))
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(z[mk,None], y[mk])
        mk2 = mk & tl2
        auc_tl2 = roc_auc_score(y[mk2], z[mk2]) if (y[mk2].sum()>=30 and (mk2.sum()-y[mk2].sum())>=30) else np.nan
        rows.append(dict(seg=name, lev=lev, n=n, train_share=n/len(y), test_share=(st==lev).mean(), tl2_n=mk2.sum(), rate=y[mk].mean(), meanpd=p.mean(),
                         auc=auc, auc_tl2=auc_tl2, best_mem=bm.replace("z_",""), best_mem_auc=maucs[bm], tabm=maucs["z_f5m_tabm"], v3=maucs["z_f5_v3"],
                         slope=lr.coef_[0,0], icpt=lr.intercept_[0]))
R = pd.DataFrame(rows)
pd.set_option("display.width",250); pd.set_option("display.max_rows",200)
print(R.round(4).to_string(index=False))
R.to_csv(sys.argv[1]+"/seg_table.csv", index=False)
