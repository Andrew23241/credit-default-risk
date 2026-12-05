"""Class-geometry diagnostics: are defaulters (y=1) outliers, clustered, or graph-connected?

Exploratory analysis on ONE outer fold (data/processed/folds.csv):
  * every transform / model is fitted on the outer-TRAIN rows only;
  * every separation score (AUROC, purity) is measured on the outer-VALIDATION rows.

Feature space: the fold's LeakFreePreprocessor (observed-robust scaling, top-K by MI+gain
fitted on train), then StandardScaler fitted on train so every axis has equal weight.

Analyses
  A. PCA: explained variance; AUROC of LR on the first k PCs (k = 1..K); 2-D scatter + density.
  B. LDA (Fisher): 1-D projection by class; AUROC; Fisher separation ratio.
  C. t-SNE on a validation subsample (visual only; distances in t-SNE are not interpretable).
  D. Outlier hypothesis: IsolationForest / LOF (novelty) / Mahalanobis fitted on y=0 train rows
     only; AUROC of the anomaly score for predicting default on validation rows.
  E. Neighbourhood structure: share of defaulters among the k nearest TRAIN neighbours of each
     validation row (lift over the base rate) and kNN AUROC.
  F. Connected components: mutual-kNN graph inside each class (train), compared with a random
     equal-size subsample of non-defaulters (null); edge homophily of the full train kNN graph;
     HDBSCAN cluster/noise shares per class.

Usage: python scripts/class_geometry.py [--sample-frac 0.2] [--fold 1] [--top-k 40]
Outputs go to a run dir from src.results_log.make_run_dir (sampled runs -> results/smoke/).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from sklearn.cluster import HDBSCAN  # noqa: E402
from sklearn.covariance import LedoitWolf  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors, kneighbors_graph  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.data_loader import load_application  # noqa: E402
from src.external_data import add_external_features  # noqa: E402
from src.folds import ensure_folds_sha256, get_folds  # noqa: E402
from src.preprocessing import FoldCategoricalEncoder, LeakFreePreprocessor  # noqa: E402
from src.results_log import make_run_dir  # noqa: E402

SEED = 42
C0, C1 = "#4C78A8", "#E45756"  # non-default, default


def auc_max(y, s):
    a = roc_auc_score(y, s)
    return max(a, 1 - a), a


def fold_space(sample_frac, fold, top_k):
    frame = add_external_features(load_application(sample_frac=sample_frac))
    y = frame["TARGET"].to_numpy(np.int32)
    X = frame.drop(columns=["TARGET", "SK_ID_CURR"])
    train, valid = get_folds(frame, y)[fold - 1]
    enc = FoldCategoricalEncoder(random_state=SEED).fit(X.iloc[train], y[train])
    pre = LeakFreePreprocessor(feature_selection="top_k", top_k=top_k,
                               feature_names=enc.feature_names_out_).fit(
        enc.transform_training(X.iloc[train]), y[train])
    Xt = pre.transform(enc.transform_training(X.iloc[train]))
    Xv = pre.transform(enc.transform(X.iloc[valid]))
    names = np.asarray(enc.feature_names_out_)[pre.selected_features_].tolist()
    std = StandardScaler().fit(Xt)
    return std.transform(Xt), y[train], std.transform(Xv), y[valid], names


def mutual_knn_components(Z, k):
    """Connected components of the symmetric mutual-kNN graph on Z."""
    G = kneighbors_graph(Z, n_neighbors=min(k, len(Z) - 1), mode="connectivity", n_jobs=-1)
    mutual = G.minimum(G.T)
    n, labels = connected_components(mutual, directed=False)
    sizes = np.bincount(labels)
    return {"n_components": int(n), "largest_share": float(sizes.max() / len(Z)),
            "singleton_share": float(np.sum(sizes == 1) / len(Z)),
            "components_per_1000": float(1000 * n / len(Z))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--knn", type=int, default=15)
    args = ap.parse_args()
    t0 = time.time()
    out = make_run_dir("class_geometry", sample_frac=args.sample_frac, smoke=False,
                       args=args, folds_sha256=ensure_folds_sha256())
    Xt, yt, Xv, yv, names = fold_space(args.sample_frac, args.fold, args.top_k)
    rng = np.random.default_rng(SEED)
    base = float(yt.mean())
    rows = []

    def rec(section, metric, value, note=""):
        rows.append({"section": section, "metric": metric, "value": value, "note": note})

    rec("data", "n_train", len(yt)); rec("data", "n_valid", len(yv))
    rec("data", "default_rate_train", base); rec("data", "n_features", Xt.shape[1])

    # ---------------- A. PCA ----------------
    pca = PCA(random_state=SEED).fit(Xt)
    Pt, Pv = pca.transform(Xt), pca.transform(Xv)
    evr = pca.explained_variance_ratio_
    for k in (1, 2, 5, 10):
        rec("A_pca", f"cum_explained_var_{k}", float(evr[:k].sum()))
    for j in range(3):
        rec("A_pca", f"auroc_max_PC{j+1}", auc_max(yv, Pv[:, j])[0])
    ks = [k for k in (1, 2, 3, 5, 10, 20, Xt.shape[1]) if k <= Xt.shape[1]]
    pca_curve = []
    for k in ks:
        lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Pt[:, :k], yt)
        a = roc_auc_score(yv, lr.predict_proba(Pv[:, :k])[:, 1])
        pca_curve.append((k, a)); rec("A_pca", f"lr_auroc_first_{k}_PCs", a)

    # ---------------- B. LDA ----------------
    lda = LinearDiscriminantAnalysis().fit(Xt, yt)
    Lt, Lv = lda.transform(Xt)[:, 0], lda.transform(Xv)[:, 0]
    rec("B_lda", "auroc_valid", roc_auc_score(yv, lda.decision_function(Xv)))
    m0, m1 = Lv[yv == 0].mean(), Lv[yv == 1].mean()
    fisher = (m1 - m0) ** 2 / (Lv[yv == 0].var() + Lv[yv == 1].var())
    rec("B_lda", "fisher_ratio_valid", float(fisher), "(mu1-mu0)^2/(var0+var1) on LDA axis")
    rec("B_lda", "overlap_share_defaulters_below_median0", float(np.mean(Lv[yv == 1] < np.median(Lv[yv == 0]))),
        "share of validation defaulters projected below the non-default median")
    top = np.argsort(np.abs(lda.scalings_[:, 0]))[::-1][:10]
    rec("B_lda", "top_coefficients", "; ".join(f"{names[i]}={lda.scalings_[i,0]:+.3f}" for i in top))

    # ---------------- D. outlier hypothesis ----------------
    normal = Xt[yt == 0]
    fit_rows = normal[rng.choice(len(normal), min(20000, len(normal)), replace=False)]
    iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1).fit(fit_rows)
    s_iso = -iso.score_samples(Xv)
    lof = LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=-1).fit(fit_rows)
    s_lof = -lof.score_samples(Xv)
    lw = LedoitWolf().fit(fit_rows)
    s_mah = lw.mahalanobis(Xv)
    for nm, s in (("isolation_forest", s_iso), ("lof", s_lof), ("mahalanobis", s_mah)):
        raw = roc_auc_score(yv, s)
        rec("D_outlier", f"auroc_{nm}", raw, ">0.5 means defaulters look MORE anomalous w.r.t. y=0")
        top_decile = s >= np.quantile(s, 0.9)
        rec("D_outlier", f"default_rate_top_decile_{nm}", float(yv[top_decile].mean()),
            f"base {yv.mean():.4f}")

    # ---------------- E. neighbourhood purity ----------------
    nn = NearestNeighbors(n_neighbors=args.knn, n_jobs=-1).fit(Xt)
    idx = nn.kneighbors(Xv, return_distance=False)
    frac = yt[idx].mean(axis=1)
    rec("E_knn", f"knn{args.knn}_auroc", roc_auc_score(yv, frac))
    rec("E_knn", "mean_default_share_around_defaulters", float(frac[yv == 1].mean()))
    rec("E_knn", "mean_default_share_around_nondefaulters", float(frac[yv == 0].mean()))
    rec("E_knn", "lift_defaulter_neighbourhood", float(frac[yv == 1].mean() / base),
        "1.0 = no clustering of defaulters")
    rec("E_knn", "share_defaulters_with_no_default_neighbour", float(np.mean(frac[yv == 1] == 0)))

    # ---------------- F. connected components / clusters ----------------
    D1 = Xt[yt == 1]
    comp1 = mutual_knn_components(D1, 10)
    for k_, v in comp1.items():
        rec("F_graph", f"defaulters_{k_}", v, f"mutual 10-NN graph on {len(D1)} train defaulters")
    nulls = []
    for r in range(5):
        sub = normal[np.random.default_rng(SEED + r).choice(len(normal), len(D1), replace=False)]
        nulls.append(mutual_knn_components(sub, 10))
    for k_ in comp1:
        vals = [n[k_] for n in nulls]
        rec("F_graph", f"null_nondefaulters_{k_}_mean", float(np.mean(vals)),
            f"5 random equal-size y=0 subsamples, sd {np.std(vals):.4f}")
    G = kneighbors_graph(Xt, n_neighbors=10, mode="connectivity", n_jobs=-1).tocoo()
    same11 = np.mean((yt[G.row] == 1) & (yt[G.col] == 1))
    from_def = np.mean(yt[G.col][yt[G.row] == 1])
    rec("F_graph", "edge_share_default_to_default", float(from_def),
        f"P(neighbour is default | node is default); random mixing = {base:.4f}")
    rec("F_graph", "edge_share_both_default", float(same11), f"random mixing = {base**2:.5f}")
    hd_rows = {}
    for label, Z in (("defaulters", D1), ("nondefault_sample", normal[rng.choice(len(normal), len(D1), replace=False)])):
        hd = HDBSCAN(min_cluster_size=max(15, len(Z) // 200), min_samples=10).fit(Z)
        lab = hd.labels_
        hd_rows[label] = (int(lab.max() + 1), float(np.mean(lab == -1)))
        rec("F_hdbscan", f"{label}_n_clusters", hd_rows[label][0])
        rec("F_hdbscan", f"{label}_noise_share", hd_rows[label][1])

    # ---------------- figures ----------------
    vsub = np.concatenate([np.flatnonzero(yv == 0)[rng.permutation((yv == 0).sum())[:6000]],
                           np.flatnonzero(yv == 1)])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ax = axes[0]
    for cls, col, lab in ((0, C0, "non-default"), (1, C1, "default")):
        m = yv[vsub] == cls
        ax.scatter(Pv[vsub][m, 0], Pv[vsub][m, 1], s=3, alpha=0.25 if cls == 0 else 0.5, c=col, label=lab)
    ax.set_xlabel(f"PC1 ({evr[0]:.1%})"); ax.set_ylabel(f"PC2 ({evr[1]:.1%})")
    ax.set_title("A. PCA of validation rows"); ax.legend(markerscale=4)
    ax = axes[1]
    ax.plot(*zip(*pca_curve), marker="o", color=C1)
    ax.axhline(roc_auc_score(yv, lda.decision_function(Xv)), ls="--", color="gray", label="LDA (all features)")
    ax.set_xscale("log"); ax.set_xlabel("number of leading PCs"); ax.set_ylabel("validation AUROC (LR)")
    ax.set_title("A. How much signal do leading PCs keep?"); ax.legend()
    ax = axes[2]
    bins = np.linspace(np.percentile(Lv, 0.5), np.percentile(Lv, 99.5), 60)
    ax.hist(Lv[yv == 0], bins=bins, density=True, alpha=0.55, color=C0, label="non-default")
    ax.hist(Lv[yv == 1], bins=bins, density=True, alpha=0.55, color=C1, label="default")
    ax.set_title(f"B. LDA projection (validation), Fisher ratio {fisher:.3f}"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "fig_geometry_pca_lda.png", dpi=200); plt.close(fig)

    tsub = np.concatenate([np.flatnonzero(yv == 0)[rng.permutation((yv == 0).sum())[:3000]],
                           np.flatnonzero(yv == 1)[rng.permutation((yv == 1).sum())[:1000]]])
    emb = TSNE(n_components=2, perplexity=40, init="pca", random_state=SEED).fit_transform(Xv[tsub])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axes[0]
    for cls, col, lab in ((0, C0, "non-default (3,000 sampled)"), (1, C1, "default (up to 1,000)")):
        m = yv[tsub] == cls
        ax.scatter(emb[m, 0], emb[m, 1], s=4, alpha=0.45, c=col, label=lab)
    ax.set_title("C. t-SNE of validation rows (default oversampled ~3x)"); ax.legend(markerscale=4)
    ax.set_xticks([]); ax.set_yticks([])
    ax = axes[1]
    for nm, s in (("IsolationForest", s_iso), ("LOF", s_lof), ("Mahalanobis", s_mah)):
        r = pd.Series(s).rank(pct=True).to_numpy()
        ax.hist(r[yv == 1], bins=20, histtype="step", density=True, lw=2,
                label=f"{nm} (AUROC {roc_auc_score(yv, s):.3f})")
    ax.axhline(1.0, color="gray", ls="--", label="no effect (uniform)")
    ax.set_xlabel("anomaly-score percentile (fitted on y=0 only)")
    ax.set_ylabel("density of validation defaulters")
    ax.set_title("D. Are defaulters outliers of the non-default population?"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_geometry_tsne_outlier.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.hist(frac[yv == 0], bins=np.arange(args.knn + 2) / args.knn - 0.5 / args.knn, density=True,
            alpha=0.55, color=C0, label="non-default")
    ax.hist(frac[yv == 1], bins=np.arange(args.knn + 2) / args.knn - 0.5 / args.knn, density=True,
            alpha=0.55, color=C1, label="default")
    ax.axvline(base, color="k", ls="--", label=f"base rate {base:.3f}")
    ax.set_xlabel(f"share of defaulters among {args.knn} nearest train rows")
    ax.set_title("E. Neighbourhood purity (validation rows)"); ax.legend()
    ax = axes[1]
    labels_ = ["components\nper 1,000 nodes", "singleton\nshare x100", "largest comp.\nshare x100"]
    dv = [comp1["components_per_1000"], 100 * comp1["singleton_share"], 100 * comp1["largest_share"]]
    nv = [np.mean([n["components_per_1000"] for n in nulls]), 100 * np.mean([n["singleton_share"] for n in nulls]),
          100 * np.mean([n["largest_share"] for n in nulls])]
    xx = np.arange(3)
    ax.bar(xx - 0.2, dv, 0.4, color=C1, label="defaulters")
    ax.bar(xx + 0.2, nv, 0.4, color=C0, label="random non-default (null)")
    ax.set_xticks(xx); ax.set_xticklabels(labels_)
    ax.set_title("F. Mutual 10-NN graph connected components"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "fig_geometry_knn_components.png", dpi=200); plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "class_geometry_summary.csv", index=False)
    (out / "class_geometry_meta.json").write_text(json.dumps(
        {"args": vars(args), "features": names, "runtime_s": round(time.time() - t0, 1)}, indent=2))
    pd.set_option("display.width", 200, "display.max_colwidth", 120)
    print(summary.to_string(index=False))
    print("OUT", out, "runtime_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
