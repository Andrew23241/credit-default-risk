import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
W = sys.argv[1]
D = pd.read_parquet(W+"/train_frame.parquet"); y=D.y.values; z=D.st7.values; f=D.fold.values; tl=D.tl2.values
pf = [A(y[f==k], z[f==k]) for k in range(1,6)]; pt = [A(y[(f==k)&tl], z[(f==k)&tl]) for k in range(1,6)]
print("per-fold st7", np.round(pf,5), "mean %.5f pooled %.5f" % (np.mean(pf), A(y,z)))
print("per-fold TL2", np.round(pt,5), "mean %.5f pooled %.5f" % (np.mean(pt), A(y[tl],z[tl])))
print("per-fold mean logit", [round(z[f==k].mean(),4) for k in range(1,6)], "rate", [round(y[f==k].mean(),4) for k in range(1,6)])
# repeat applicants: earlier partner in same fold vs different fold
P = D[["SK_ID_CURR","pkey","DAYS_BIRTH","fold","y"]]
M = P.merge(P.rename(columns={"SK_ID_CURR":"pid","DAYS_BIRTH":"pdb","fold":"pfold","y":"py"}), on="pkey")
M = M[(M.SK_ID_CURR!=M.pid)]; M["lag"]=M.pdb-M.DAYS_BIRTH; M=M[(M.lag>0)&(M.lag<=365)]
g = M.groupby("SK_ID_CURR").agg(any_diff=("pfold", "size"))
M["diff"] = M.fold!=M.pfold
h = M.groupby("SK_ID_CURR").agg(n=("pid","size"), all_same=("diff", lambda s: (~s).all()), all_diff=("diff","all"))
print("rows with earlier partner", len(h), "share of partner links in a different fold %.3f" % M["diff"].mean())
p = 1/(1+np.exp(-z)); idx = pd.Series(np.arange(len(D)), index=D.SK_ID_CURR)
for nm, ids in [("partner(s) same fold only", h.index[h.all_same]), ("partner(s) other fold only", h.index[h.all_diff])]:
    ii = idx[ids].values
    print(f"{nm:28s} n {len(ii)} def {y[ii].sum()} rate {y[ii].mean():.4f} PD {p[ii].mean():.4f} O/E {y[ii].sum()/p[ii].sum():.3f} AUROC {A(y[ii],z[ii]):.4f}")
