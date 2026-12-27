import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
D = pd.read_parquet(sys.argv[1]+"/train_frame.parquet"); T = pd.read_parquet(sys.argv[1]+"/test_frame.parquet")
y = D.y.values; z = D.st7.values; p = 1/(1+np.exp(-z))
def partners(pool, q, max_lag=365, self_pool=True):
    """For each row of q: count partners in pool with same key; earlier = partner applied before (partner DAYS_BIRTH > own, i.e. lag>0)."""
    P = pool[["SK_ID_CURR","pkey","DAYS_BIRTH"]].rename(columns={"SK_ID_CURR":"pid","DAYS_BIRTH":"pdb"})
    Q = q[["SK_ID_CURR","pkey","DAYS_BIRTH"]]
    M = Q.merge(P, on="pkey")
    if self_pool: M = M[M.SK_ID_CURR != M.pid]
    M["lag"] = M.pdb - M.DAYS_BIRTH   # >0: partner's application is earlier (partner younger at its application)
    M = M[M.lag.abs() <= max_lag]
    e = M[M.lag > 0].groupby("SK_ID_CURR").size(); s = M[M.lag == 0].groupby("SK_ID_CURR").size(); l = M[M.lag < 0].groupby("SK_ID_CURR").size()
    out = pd.DataFrame({"SK_ID_CURR": q.SK_ID_CURR.values})
    for nm, ser in [("n_earlier", e), ("n_same", s), ("n_later", l)]:
        out[nm] = out.SK_ID_CURR.map(ser).fillna(0).values
    return out
F = partners(D, D)
FT = partners(D, T, self_pool=False)  # test rows vs train pool only (no test-test matching)
for nm, mk in [("earlier>0", F.n_earlier.values>0), ("same>0", F.n_same.values>0), ("later>0", F.n_later.values>0),
               ("earlier only", (F.n_earlier.values>0)&(F.n_later.values==0)), ("later only", (F.n_later.values>0)&(F.n_earlier.values==0)),
               ("any", (F[["n_earlier","n_same","n_later"]].sum(1).values>0)), ("none", (F[["n_earlier","n_same","n_later"]].sum(1).values==0))]:
    tl = mk & D.tl2.values
    print(f"{nm:14s} n {mk.sum():6d} share {mk.mean():.4f} rate {y[mk].mean():.4f} meanPD {p[mk].mean():.4f} ratio {y[mk].mean()/p[mk].mean():.3f} auc {roc_auc_score(y[mk], z[mk]):.4f} | tl2 n {tl.sum()} rate {y[tl].mean():.4f} pd {p[tl].mean():.4f}")
print("test: earlier>0 share", (FT.n_earlier>0).mean(), "same>0", (FT.n_same>0).mean(), "later>0", (FT.n_later>0).mean())
F.to_parquet(sys.argv[1]+"/rep_train.parquet"); FT.to_parquet(sys.argv[1]+"/rep_test.parquet")
