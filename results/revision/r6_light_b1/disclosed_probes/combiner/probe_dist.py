"""Scratch probe (combiner-theory scout): member-logit shape stats on a 2% random sample; nn additive-part check;
timing of spline-LR and pairwise objective on 2% rows. Read-only on the repo."""
import json, sys, time, glob
import numpy as np
from scipy import stats
ROOT = sys.argv[1]
m = json.load(open(f"{ROOT}/results/push/cache/meta.json"))
y = np.asarray(m["y"]); n = len(y)
TAGS = ["f5_v3","f5_v2lllpd_lr02","f5m_xgb","f5m_cat","f5m_lin","f5v_hist","f5v_noext","f5m_dae","f5m_tabm","f5m_mlp"]
def lg(p): p=np.clip(p,1e-7,1-1e-7); return np.log(p/(1-p))
Z = np.zeros((n, 11)); spread = {}
for j,t in enumerate(TAGS):
    for k in range(1,6):
        va = np.asarray(m["folds"][k-1]["valid"])
        fs = sorted(glob.glob(f"{ROOT}/results/push/runs/{t}/fold{k}_seed*_valid.npy"))
        P = np.array([np.load(f) for f in fs])
        Z[va, j] = lg(P.mean(0))
        if len(fs) > 1:
            spread.setdefault(t, np.zeros(n))[va] = lg(P).std(0)
nnA = np.zeros((n,7))
for k in range(1,6):
    va = np.asarray(m["folds"][k-1]["valid"]); nnA[va] = np.load(f"{ROOT}/results/push/nn/fold{k}_valid.npy")
Z[:,10] = nnA[:,0]
names = TAGS+["nn"]
rng = np.random.default_rng(0); s = rng.choice(n, int(0.02*n), replace=False)
out = {"n_sample": int(len(s))}
out["shape"] = {nm: {"skew": round(float(stats.skew(Z[s,j])),3), "exkurt": round(float(stats.kurtosis(Z[s,j])),3),
                     "sd": round(float(Z[s,j].std()),3)} for j,nm in enumerate(names)}
# nn additive check
r = nnA[s,0] - nnA[s,1] - nnA[s,2]
out["nn_logit_minus_prev_bur"] = {"mean": round(float(r.mean()),4), "sd": round(float(r.std()),4)}
out["corr_nn_prev_bur"] = round(float(np.corrcoef(nnA[s,1], nnA[s,2])[0,1]),3)
out["seed_spread_mean"] = {t: round(float(v[s].mean()),4) for t,v in spread.items()}
# check st7 c_lr logit vs my Z (LR fit on sample to check reproducibility not needed)
c = np.load(f"{ROOT}/results/push/stack/st7/oof_combiners.npz")["c_lr"]
out["corr_clr_vs_v3"] = round(float(np.corrcoef(c[s], Z[s,0])[0,1]),4)
# timing: spline-LR on the 2% sample
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
t0=time.perf_counter()
pipe = make_pipeline(StandardScaler(), SplineTransformer(n_knots=6, degree=3, knots="quantile"), LogisticRegression(C=1.0, max_iter=2000))
pipe.fit(Z[s], y[s]); out["spline_lr_2pct_s"] = round(time.perf_counter()-t0,2)
# timing: one AUROC eval on full n (for direct WMW search)
from sklearn.metrics import roc_auc_score
t0=time.perf_counter(); a=roc_auc_score(y, c); out["full_auroc_eval_s"]=round(time.perf_counter()-t0,3); out["st7_clr_pooled_auroc_recomputed"]=round(float(a),5)
print(json.dumps(out, indent=1))
