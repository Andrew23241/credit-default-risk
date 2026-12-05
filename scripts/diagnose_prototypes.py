"""One-fold diagnostic of prototype distance geometry and Dual/Hybrid degeneracy (5% sample, read-only)."""
import sys, os, numpy as np, warnings; sys.path.insert(0, os.getcwd()); warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score as auc
from src.data_loader import load_application
from src.external_data import add_external_features
from src.run_experiments import numeric_features
from src.preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor
from src.prototype_model import BalancedPrototypeClassifier, DualManifoldPrototypeClassifier
from src.traditional_models import HybridPrototypeGBDTClassifier
from src.folds import get_folds
f = add_external_features(load_application(sample_frac=0.05)); y = f.TARGET.to_numpy(np.int32)
X = f.drop(columns=["TARGET","SK_ID_CURR"])
tr, va = get_folds(f, y)[0]
enc = FoldCategoricalEncoder(random_state=42).fit(X.iloc[tr], y[tr])
Etr, Eva = enc.transform_training(X.iloc[tr]), enc.transform(X.iloc[va])
pp = LeakFreePreprocessor(top_k=40, feature_names=enc.feature_names_out_).fit(Etr, y[tr])
A, Am = pp.transform_with_mask(Etr); B, Bm = pp.transform_with_mask(Eva)
A = A.astype(np.float32).copy(); B = B.astype(np.float32).copy(); A[Am==0]=np.nan; B[Bm==0]=np.nan
w = pp.weights_.astype(np.float32)
print("n_features", A.shape[1], "weights: nonzero", int((w>0).sum()), "sum", float(w.sum()), "max", float(w.max()))
print("feature value range (abs p99 over cols): median", float(np.nanmedian(np.nanpercentile(np.abs(A),99,axis=0))), "max", float(np.nanmax(np.nanpercentile(np.abs(A),99,axis=0))))
for K in (3, 10, 30):
    bal = BalancedPrototypeClassifier(submodel="balanced_cluster", K=K, center_update="kmedians", feature_weights=w).fit(A, y[tr])
    D = bal.distances(B, bal.class_centers_, bal.center_masks_)
    S = np.exp(-bal.gamma*D**2)
    sup = bal._support_scores(B); p = bal.predict_proba(B)[:,1]
    print(f"K={K} D: min {D.min():.3g} med {np.median(D):.3g} max {D.max():.3g} | frac sim==0: {(S==0).mean():.3f} | rows all-zero sim: {(S.sum(1)==0).mean():.3f} | support uniq {len(np.unique(sup))} AUROC {auc(y[va],p):.4f}")
    # oracle: nearest-class-center margin
    lab = bal.class_labels_; margin = D[:, lab==0].min(1) - D[:, lab==1].min(1)
    print(f"   distance-margin AUROC {auc(y[va], margin):.4f}")
    out = BalancedPrototypeClassifier(submodel="outlier_cluster", K=K, outlier_score_mode="top_m", feature_weights=w).fit(A, y[tr])
    print(f"   outlier AUROC {auc(y[va], out.predict_proba(B)[:,1]):.4f}  calibrator coef {out.calibrator_.coef_.ravel()}")
dual = DualManifoldPrototypeClassifier(K=3, feature_weights=w).fit(A, y[tr]); pd_ = dual.predict_proba(B)[:,1]
print("Dual AUROC", round(auc(y[va], pd_),4), "uniq", len(np.unique(pd_)), "stack coef", [c.estimator[-1].coef_.ravel().round(3).tolist() for c in dual.stack_.calibrated_classifiers_])
M = dual.transform_meta_features(B)
print("Dual meta-feature AUROCs:", [round(max(auc(y[va],M[:,j]),1-auc(y[va],M[:,j])),3) if np.std(M[:,j])>0 else 'const' for j in range(M.shape[1])])
h = HybridPrototypeGBDTClassifier(K=3, n_splits=2, feature_weights=w, fast_mode=True).fit(A, y[tr])
ph = h.predict_proba(B)[:,1]; Mh = h.transform_meta_features(B)
print("Hybrid AUROC", round(auc(y[va], ph),4), "uniq", len(np.unique(ph)))
print("Hybrid meta col AUROCs (last3 = lgbm,xgb,cat):", [round(auc(y[va],Mh[:,j]),3) if np.std(Mh[:,j])>0 else 'const' for j in range(Mh.shape[1])])
print("Hybrid meta col scales (std):", np.round(Mh.std(0),3).tolist())
print("Hybrid stack coef (split 1, standardised):", np.round(h.stack_.calibrated_classifiers_[0].estimator[-1].coef_.ravel(),3).tolist())
raw = h.stack_.predict_proba(Mh[:, h.meta_keep_])[:,1]; print("Hybrid stack AUROC on averaged meta", round(auc(y[va], raw),4))
from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
