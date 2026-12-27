# Timing only, SYNTHETIC data with the draft's shapes (no repository labels, no batch-1 statistic).
import os, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(0)
nfit=246008; M=11
Z=rng.standard_normal((nfit,M)) + 0.5*rng.standard_normal((nfit,1))
y=(rng.random(nfit) < 1/(1+np.exp(-(-2.5+0.8*Z.mean(1))))).astype(int)
# Caruana: one AUROC on a 50% bag
idx=rng.choice(nfit, nfit//2, replace=False); s=Z[idx].mean(1)
t=time.perf_counter()
for _ in range(20): roc_auc_score(y[idx], s)
a=(time.perf_counter()-t)/20
print("roc_auc_score on %d rows: %.4f s -> 2200 evals per fit: %.0f s; 6 fits: %.1f min" % (len(idx), a, 2200*a, 6*2200*a/60))
# pairwise L-BFGS on 2e6 pairs
Zs=StandardScaler().fit_transform(Z); pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
t=time.perf_counter()
D=Zs[rng.choice(pos,2_000_000)]-Zs[rng.choice(neg,2_000_000)]
td=time.perf_counter()-t
def f(w):
    m=D@w; l=np.logaddexp(0,-m); g=-(1/(1+np.exp(m)))
    return l.mean()+1e-6*w@w, D.T@g/len(m)+2e-6*w
t=time.perf_counter(); r=minimize(f, np.full(M,0.1), jac=True, method="L-BFGS-B", options={"maxiter":1000})
print("pair D build %.1f s; L-BFGS-B %.1f s, nit %d, nfev %d -> 18 fits ~ %.1f min" % (td, time.perf_counter()-t, r.nit, r.nfev, 18*(time.perf_counter()-t+td)/60))
# spline arm: one fit
t=time.perf_counter()
X=StandardScaler().fit_transform(SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="linear", include_bias=False).fit_transform(Zs))
m=LogisticRegression(C=1.0, max_iter=2000).fit(X,y)
print("spline 77 cols one fit %.1f s, n_iter %d" % (time.perf_counter()-t, m.n_iter_[0]))
# fwls arm: 59 cols one fit
C4=rng.standard_normal((nfit,4)); Xf=StandardScaler().fit_transform(np.hstack([Z,C4]+[Zs*C4[:,[j]] for j in range(4)]))
t=time.perf_counter(); m=LogisticRegression(C=1.0, max_iter=2000).fit(Xf,y)
print("fwls 59 cols one fit %.1f s, n_iter %d" % (time.perf_counter()-t, m.n_iter_[0]))
