import sys, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
W, R = sys.argv[1], sys.argv[2]
D = pd.read_parquet(W+"/train_frame.parquet"); y = D.y.values; tl = D.tl2.values; n=len(y)
mem = [c for c in D if c.startswith("z_")]; Z = StandardScaler().fit_transform(D[mem].values)
def sc(X): m = LogisticRegression(C=1.0, max_iter=4000).fit(X, y); return m.decision_function(X)
s0 = sc(Z); b = (A(y,s0), A(y[tl],s0[tl]))
def rep(nm, X): s = sc(X); print(f"{nm:40s} p={X.shape[1]:3d} dPooled {A(y,s)-b[0]:+.5f} dTL2 {A(y[tl],s[tl])-b[1]:+.5f}")
m = json.load(open(f"{R}/results/push/cache/meta.json"))
AUX = np.zeros((n,6)); nm = json.load(open(f"{R}/results/push/nn/fold1_names.json")); print(nm)
for k in range(1,6):
    v = np.asarray(m["folds"][k-1]["valid"]); AUX[v] = np.load(f"{R}/results/push/nn/fold{k}_valid.npy")[:,1:]
MISS = np.isnan(AUX).astype(float); AUX = np.where(np.isnan(AUX), 0.0, AUX)
AUXs = np.hstack([StandardScaler().fit_transform(AUX), MISS[:,MISS.std(0)>0]])
rep("Z + nn aux 6", np.hstack([Z, AUXs]))
rep("Z + nn_prev, nn_bur only", np.hstack([Z, AUXs[:,:2]]))
rng = np.random.default_rng(3)
rep("NULL Z + 6 noise cols", np.hstack([Z, rng.standard_normal((n,6))]))
# spline-additive combiner (GAM on member logits)
Sp = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit_transform(Z)
rep("spline-additive (5 knots) on 11 members", Sp)
rep("Z + spline(st7-style mean) only", np.hstack([Z, SplineTransformer(n_knots=5, degree=3, include_bias=False).fit_transform(s0[:,None])]))
rep("NULL Z + %d noise cols" % (Sp.shape[1]-Z.shape[1]), np.hstack([Z, rng.standard_normal((n, Sp.shape[1]-Z.shape[1]))]))
# where do defaulters rank badly: st7 score deciles, which member ranks the low-score defaulters best
z = D.st7.values; dec = pd.qcut(z, 10, labels=False)
lo = dec <= 2
print("low-score (deciles 1-3) n", lo.sum(), "defaults", y[lo].sum(), "st7 AUROC within", round(A(y[lo], z[lo]),4))
print({c.replace('z_',''): round(A(y[lo], D[c].values[lo]),4) for c in mem})
hi = dec >= 7
print("high-score (deciles 8-10) n", hi.sum(), "defaults", y[hi].sum(), "st7 AUROC within", round(A(y[hi], z[hi]),4))
print({c.replace('z_',''): round(A(y[hi], D[c].values[hi]),4) for c in mem})
