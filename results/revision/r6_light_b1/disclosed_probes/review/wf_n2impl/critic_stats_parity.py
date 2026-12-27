"""Critic probe (read-only on repo): c_lr rebuild parity P0-P2 as specified in light_mods_b1.yaml draft."""
import json, sys, time, hashlib
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
R = sys.argv[1]
t0 = time.perf_counter()
m = json.load(open(f"{R}/results/push/cache/meta.json", encoding="utf-8"))
s = json.load(open(f"{R}/results/push/stack/st7/summary.json", encoding="utf-8"))
y = np.asarray(m["y"]); n = len(y)
fold = np.zeros(n, int)
for k, f in enumerate(m["folds"]): fold[np.asarray(f["valid"])] = k + 1
print("folds sha meta", m["folds_sha256"][:16], "file", hashlib.sha256(open(f"{R}/data/processed/folds.csv","rb").read()).hexdigest()[:16])
def lg(p): p = np.clip(np.asarray(p, float), 1e-7, 1-1e-7); return np.log(p/(1-p))
names = s["members"]; print("members", names)
Z = np.full((n, len(names)), np.nan); Zt = []
for j, t in enumerate(names):
    if t == "nn":
        tv = []
        for k in range(1, 6):
            nm = json.load(open(f"{R}/results/push/nn/fold{k}_names.json", encoding="utf-8")); c = nm.index("nn_logit")
            va = np.asarray(m["folds"][k-1]["valid"]); Z[va, j] = np.load(f"{R}/results/push/nn/fold{k}_valid.npy")[:, c]
            tv.append(np.load(f"{R}/results/push/nn/fold{k}_test.npy")[:, c].astype(np.float64))
        Zt.append(np.mean(tv, 0))
    else:
        tv = []
        for k in range(1, 6):
            ss = s["member_folds"][t][str(k)]
            va = np.asarray(m["folds"][k-1]["valid"])
            Z[va, j] = lg(np.mean([np.load(f"{R}/results/push/runs/{t}/fold{k}_seed{q}_valid.npy") for q in ss], 0))
            tv += [np.load(f"{R}/results/push/runs/{t}/fold{k}_seed{q}_test.npy") for q in ss]
        Zt.append(lg(np.mean(tv, 0)))
Zt = np.column_stack(Zt)
assert not np.isnan(Z).any()
oc = np.load(f"{R}/results/push/stack/st7/oof_combiners.npz")
print("rows == arange", np.array_equal(oc["rows"], np.arange(n)))
ref = oc["c_lr"]
out = np.full(n, np.nan); coefd = []
for k in range(1, 6):
    h = fold == k
    p = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Z[~h], y[~h])
    out[h] = p.decision_function(Z[h])
    sc, lr = p[0], p[1]; raw = lr.coef_.ravel() / sc.scale_
    coefd.append(float(np.max(np.abs(raw - np.asarray(s["combiners"]["c_lr"]["fold_fits"][str(k)]["coef_raw"])))))
print("P1 max|rebuilt - saved c_lr| =", float(np.max(np.abs(out - ref))))
print("P3 per-fold max|coef_raw diff|", coefd)
print("pooled AUROC rebuilt", roc_auc_score(y, out), "saved", roc_auc_score(y, ref), "summary", s["combiners"]["c_lr"]["auroc"])
tl = np.load(f"{R}/results/push/analysis/tl2_mask.npz"); assert np.array_equal(tl["ids"], np.asarray(m["train_ids"]))
T = tl["tl2"].astype(bool); print("TL2 n", T.sum(), "pos", y[T].sum(), "AUROC saved", roc_auc_score(y[T], ref[T]))
pa = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Z, y)
sub = pd.read_csv(f"{R}/results/push/stack/st7/submission_st7.csv")
print("sub ids == test_ids", np.array_equal(sub.SK_ID_CURR.to_numpy(), np.asarray(m["test_ids"])))
print("P2 max|expit(all-rows c_lr on Zt) - TARGET| =", float(np.max(np.abs(pa.predict_proba(Zt)[:, 1] - sub.TARGET.to_numpy()))))
print("per-fold n_iter", "all-rows n_iter", int(pa[1].n_iter_[0]))
print("OOF vs test member logit SD (descriptive, matches gap_members?)", np.round(Z.std(0), 3).tolist(), np.round(Zt.std(0), 3).tolist())
print("seconds", round(time.perf_counter() - t0, 1))
