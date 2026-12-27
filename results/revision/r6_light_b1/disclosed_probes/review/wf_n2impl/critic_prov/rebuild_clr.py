import os, sys, json, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
R = "C:/Users/andrew/Desktop/credit-default-risk/results/push/"
t0=time.perf_counter()
meta=json.load(open(R+"cache/meta.json"))
S=json.load(open(R+"stack/st7/summary.json"))
y=np.asarray(meta["y"],int); n=len(y); nte=len(meta["test_ids"])
fold=np.zeros(n,int)
for k in range(1,6): fold[np.asarray(meta["folds"][k-1]["valid"])]=k
def logit(p):
    p=np.clip(np.asarray(p,dtype=np.float64),1e-7,1-1e-7); return np.log(p/(1-p))
Z=np.zeros((n,11)); Zt=np.zeros((nte,11))
for j,t in enumerate(S["members"]):
    if t=="nn":
        tests=[]
        for k in range(1,6):
            c=json.load(open(R+f"nn/fold{k}_names.json")).index("nn_logit")
            va=np.asarray(meta["folds"][k-1]["valid"])
            Z[va,j]=np.load(R+f"nn/fold{k}_valid.npy")[:,c].astype(np.float64)
            tests.append(np.load(R+f"nn/fold{k}_test.npy")[:,c].astype(np.float64))
        Zt[:,j]=np.mean(tests,axis=0)
    else:
        oof=np.full(n,np.nan); tests=[]
        for k in range(1,6):
            ss=S["member_folds"][t][str(k)]
            va=np.asarray(meta["folds"][k-1]["valid"])
            oof[va]=np.mean([np.load(R+f"runs/{t}/fold{k}_seed{s}_valid.npy") for s in ss],axis=0)
            tests += [np.load(R+f"runs/{t}/fold{k}_seed{s}_test.npy") for s in ss]
        Z[:,j]=logit(oof); Zt[:,j]=logit(np.mean(tests,axis=0))
t1=time.perf_counter()
ref=np.load(R+"stack/st7/oof_combiners.npz")["c_lr"]
out=np.full(n,np.nan); p3=[]
for k in range(1,6):
    h=fold==k
    m=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=2000)).fit(Z[~h],y[~h])
    out[h]=m.decision_function(Z[h])
    cr=m[1].coef_.ravel()/m[0].scale_
    p3.append(float(np.max(np.abs(cr-np.asarray(S["combiners"]["c_lr"]["fold_fits"][str(k)]["coef_raw"])))))
    print("fold",k,"n_iter",int(m[1].n_iter_[0]))
t2=time.perf_counter()
full=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=2000)).fit(Z,y)
pt=expit(full.decision_function(Zt))
sub=pd.read_csv(R+"stack/st7/submission_st7.csv")
t3=time.perf_counter()
print("P1 max|diff| logit", float(np.max(np.abs(out-ref))))
print("rebuilt AUROC", roc_auc_score(y,out), "ref", S["combiners"]["c_lr"]["auroc"])
print("P2 max|diff| prob", float(np.max(np.abs(pt-sub.TARGET.values))), "ids eq", bool(np.array_equal(sub.SK_ID_CURR.values, np.asarray(meta["test_ids"]))))
cr=full[1].coef_.ravel()/full[0].scale_
print("all-rows coef_raw max|diff|", float(np.max(np.abs(cr-np.asarray(S["all_rows_fit"]["c_lr"]["coef_raw"])))), "n_iter", int(full[1].n_iter_[0]))
print("P3 per-fold coef_raw max|diff|", p3)
# nn test averaged in float32 instead (sensitivity of P2 to the cast)
print("timing load %.1f crossfit %.1f full %.1f"%(t1-t0,t2-t1,t3-t2))
