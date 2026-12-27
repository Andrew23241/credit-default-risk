"""Scratch timing probe: EBM (interactions=0) and pairwise-logistic linear fit on a 2% sample of st7 member logits. n_jobs 2."""
import json, sys, time, glob
import numpy as np
ROOT = sys.argv[1]
m = json.load(open(f"{ROOT}/results/push/cache/meta.json"))
y = np.asarray(m["y"]); n = len(y)
TAGS = ["f5_v3","f5_v2lllpd_lr02","f5m_xgb","f5m_cat","f5m_lin","f5v_hist","f5v_noext","f5m_dae","f5m_tabm","f5m_mlp"]
def lg(p): p=np.clip(p,1e-7,1-1e-7); return np.log(p/(1-p))
Z = np.zeros((n, 11))
for j,t in enumerate(TAGS):
    for k in range(1,6):
        va = np.asarray(m["folds"][k-1]["valid"])
        Z[va, j] = lg(np.mean([np.load(f) for f in sorted(glob.glob(f"{ROOT}/results/push/runs/{t}/fold{k}_seed*_valid.npy"))],0))
for k in range(1,6):
    va = np.asarray(m["folds"][k-1]["valid"]); Z[va,10] = np.load(f"{ROOT}/results/push/nn/fold{k}_valid.npy")[:,0]
rng = np.random.default_rng(0); s = rng.choice(n, int(0.02*n), replace=False)
Zs, ys = Z[s], y[s]; out = {"n": int(len(s))}
try:
    from interpret.glassbox import ExplainableBoostingClassifier
    t0=time.perf_counter()
    ebm = ExplainableBoostingClassifier(interactions=0, n_jobs=2, random_state=0).fit(Zs, ys)
    out["ebm_2pct_s"] = round(time.perf_counter()-t0,2)
except Exception as e:
    out["ebm_err"] = repr(e)[:200]
# pairwise logistic, all pairs on the 2% sample
from scipy.optimize import minimize
mu, sd = Zs.mean(0), Zs.std(0); X = (Zs-mu)/sd
P, N = X[ys==1], X[ys==0]
ip = rng.integers(0, len(P), 200000); ineg = rng.integers(0, len(N), 200000); D = P[ip]-N[ineg]
def f(w):
    m_ = D@w; l = np.logaddexp(0, -m_).mean(); g = -(D*(1/(1+np.exp(m_)))[:,None]).mean(0); return l+1e-6*w@w, g+2e-6*w
t0=time.perf_counter(); r = minimize(f, np.ones(11)/11, jac=True, method="L-BFGS-B"); out["pairwise_200k_pairs_s"]=round(time.perf_counter()-t0,2); out["pairwise_iters"]=int(r.nit)
print(json.dumps(out))
