"""Idea C1: correlation clustering of features (pilot by default, NOT a final result).

Question: how redundant is the encoded feature matrix, which groups of features carry the
signal once correlated columns are treated as one unit, and does a "one feature per
cluster" model keep the AUROC?

Protocol (one outer fold of the fixed folds, encoder-only E2-style matrices from
scripts/pilots/common.encoded_fold; every DECISION uses outer-TRAIN rows only):
  1. Spearman correlation on outer-train rows (seeded subsample, --corr-max-rows): columns
     are ranked over their non-missing values, then pairwise-complete Pearson on the ranks
     (s5_collinearity.pairwise_corr). Approximation: ranks are not recomputed per pair
     overlap. NaN correlations (constant / tiny overlap) count as r = 0.
  2. Similarity graph at each tau in --taus (default 0.7 0.8 0.9):
       abs mode (default): "+" edge if |r| > tau, "-" edge otherwise;
       signed mode:        "+" edge if  r  > tau, "-" edge otherwise.
     Correlation clustering (disagreement objective) via the KwikCluster pivot algorithm
     (Ailon, Charikar & Newman 2008), --n-seeds random pivot orders. Reported: mean/std of
     #clusters and objective over seeds, mean pairwise ARI between seed partitions
     (stability); the lowest-cost partition is kept as "pivot".
     Baseline: agglomerative clustering on d = 1 - |r| (or 1 - r) cut at d < 1 - tau, with
     complete and average linkage (complete = every pair within a cluster passes tau).
     ARI pivot-vs-hierarchical and each partition's correlation-clustering cost.
  3. Full model: project baseline LightGBM (common.baseline_lgbm) fitted on outer-train,
     scored on outer-valid.
     (a) grouped importance for the pivot partition at --primary-tau: summed train-model
         gain per cluster and the AUROC drop on VALID rows when all of a cluster's columns
         are permuted jointly (same row permutation, --perm-repeats). For multi-member
         clusters the members' individual permutation drops are also computed, to show how
         much single-feature importance understates a correlated group.
     (b) representative model for every (method, tau): keep one column per cluster (highest
         TRAIN-model gain; tie -> more non-missing train values -> earlier column), refit,
         paired DeLong (reduced - full) on valid rows, feature-count reduction.
Columns are handled by POSITION (encoder output can have duplicate names).

Run (pilot): .venv/Scripts/python.exe scripts/findings/c1_feature_corrclust.py
Smoke:       ... --sample-frac 0.02 --n-seeds 5 --perm-repeats 1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.findings.s5_collinearity import compare, fit_score, pairwise_corr  # noqa: E402

TRIPLET_SUFFIXES = ("_AVG", "_MODE", "_MEDI")


# ----------------------------------------------------------------------------- correlation
def spearman_corr(X):
    """Pairwise-complete Spearman-style correlation (NaN-aware ranks, then Pearson)."""
    R = pd.DataFrame(np.asarray(X, dtype=np.float64)).rank(method="average").to_numpy()
    r, n = pairwise_corr(R)
    return r, n


def similarity(r, mode="abs"):
    s = np.nan_to_num(np.asarray(r, dtype=np.float64), nan=0.0)
    s = np.abs(s) if mode == "abs" else s
    np.fill_diagonal(s, 1.0)
    return s


# ----------------------------------------------------------------------------- clustering
def canonical(labels):
    """Relabel clusters 0..k-1 in order of their first (lowest-position) member."""
    labels = np.asarray(labels)
    _, first = np.unique(labels, return_index=True)
    order = labels[np.sort(first)]
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[v] for v in labels], dtype=np.int64)


def pivot_cluster(adj, rng):
    """KwikCluster: random pivot, cluster = pivot + its unclustered '+' neighbours."""
    adj = np.asarray(adj, dtype=bool)
    p = adj.shape[0]
    labels = np.full(p, -1, dtype=np.int64)
    c = 0
    for i in rng.permutation(p):
        if labels[i] >= 0:
            continue
        members = adj[i] & (labels < 0)
        members[i] = True
        labels[members] = c
        c += 1
    return canonical(labels)


def cc_cost(adj, labels):
    """Correlation-clustering disagreements: '+' pairs split + '-' pairs joined (i<j)."""
    adj = np.asarray(adj, dtype=bool)
    labels = np.asarray(labels)
    same = labels[:, None] == labels[None, :]
    iu = np.triu_indices(len(labels), k=1)
    return int((adj & ~same)[iu].sum() + (~adj & same)[iu].sum())


def hierarchical_cluster(sim, tau, method="complete"):
    """Agglomerative clustering on d = 1 - sim, cut so merged distances are < 1 - tau."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    p = sim.shape[0]
    if p == 1:
        return np.zeros(1, dtype=np.int64)
    D = np.clip(1.0 - sim, 0.0, None)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method=method)
    t = (1.0 - tau) - 1e-12
    return canonical(fcluster(Z, t=t, criterion="distance"))


def mean_pairwise_ari(partitions, max_pairs=200, seed=0):
    from sklearn.metrics import adjusted_rand_score
    k = len(partitions)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    if not pairs:
        return float("nan")
    if len(pairs) > max_pairs:
        idx = np.random.default_rng(seed).choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[i] for i in idx]
    return float(np.mean([adjusted_rand_score(partitions[i], partitions[j]) for i, j in pairs]))


def run_pivot(adj, n_seeds, seed):
    parts, costs = [], []
    for s in range(n_seeds):
        lab = pivot_cluster(adj, np.random.default_rng(seed + s))
        parts.append(lab)
        costs.append(cc_cost(adj, lab))
    best = int(np.argmin(costs))
    ks = [int(lab.max() + 1) for lab in parts]
    stats = {"n_seeds": n_seeds, "n_clusters_mean": float(np.mean(ks)),
             "n_clusters_std": float(np.std(ks)), "n_clusters_min": int(min(ks)),
             "n_clusters_max": int(max(ks)), "cost_mean": float(np.mean(costs)),
             "cost_std": float(np.std(costs)), "cost_best": int(costs[best]),
             "best_seed": seed + best, "seed_stability_mean_ari": mean_pairwise_ari(parts)}
    return parts[best], stats


def cluster_composition(labels, names):
    """Tag clusters by content: building triplet family, is_missing flags, sizes."""
    rows = []
    for c in np.unique(labels):
        pos = np.flatnonzero(labels == c)
        nm = [str(names[i]) for i in pos]
        n_flag = sum(n.startswith("is_missing_") for n in nm)
        n_trip = sum(n.endswith(TRIPLET_SUFFIXES) for n in nm)
        rows.append({"cluster": int(c), "size": len(pos), "n_is_missing": n_flag,
                     "n_avg_mode_medi": n_trip, "first_member": nm[0],
                     "members": "|".join(nm)})
    return pd.DataFrame(rows).sort_values(["size", "cluster"], ascending=[False, True])


def summarize_partition(labels, adj, names):
    sizes = np.bincount(labels)
    comp = cluster_composition(labels, names)
    multi = comp[comp["size"] > 1]
    return {"n_features": int(len(labels)), "n_clusters": int(len(sizes)),
            "n_singletons": int((sizes == 1).sum()), "n_multi": int((sizes > 1).sum()),
            "largest_size": int(sizes.max()), "cc_cost": cc_cost(adj, labels),
            "features_in_multi": int(multi["size"].sum()),
            "multi_all_is_missing": int((multi["n_is_missing"] == multi["size"]).sum()),
            "multi_all_avg_mode_medi": int((multi["n_avg_mode_medi"] == multi["size"]).sum())}


# ----------------------------------------------------------------------------- importance
def representatives(labels, gain, nonmiss):
    """One column position per cluster: max gain, then max non-missing, then lowest pos."""
    keep = []
    for c in np.unique(labels):
        pos = np.flatnonzero(labels == c)
        order = np.lexsort((pos, -np.asarray(nonmiss)[pos], -np.asarray(gain)[pos]))
        keep.append(int(pos[order[0]]))
    return np.array(sorted(keep), dtype=np.int64)


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def perm_drop(model, X, y, cols, base_auc, repeats, rng):
    """AUROC drop when columns `cols` are permuted jointly (one row permutation)."""
    cols = np.asarray(cols, dtype=np.int64)
    drops = []
    Xp = X.copy()
    for _ in range(repeats):
        perm = rng.permutation(len(X))
        Xp[:, cols] = X[perm][:, cols]
        drops.append(base_auc - auc(y, model.predict_proba(Xp)[:, 1]))
        Xp[:, cols] = X[:, cols]
    return float(np.mean(drops)), float(np.std(drops))


def grouped_importance(model, labels, names, Xva, yva, gain, repeats=3, member_perm=True,
                       seed=42):
    rng = np.random.default_rng(seed)
    base = auc(yva, model.predict_proba(Xva)[:, 1])
    total_gain = float(gain.sum()) or float("nan")
    rows, member_rows = [], []
    for c in np.unique(labels):
        pos = np.flatnonzero(labels == c)
        m, s = perm_drop(model, Xva, yva, pos, base, repeats, rng)
        row = {"cluster": int(c), "size": len(pos), "gain_sum": float(gain[pos].sum()),
               "gain_share": float(gain[pos].sum()) / total_gain,
               "top_gain_member": str(names[pos[np.argmax(gain[pos])]]),
               "perm_auc_drop_joint": m, "perm_auc_drop_joint_std": s,
               "members": "|".join(str(names[i]) for i in pos)}
        if member_perm and len(pos) > 1 and gain[pos].sum() > 0:
            singles = []
            for i in pos:
                if gain[i] > 0:
                    mi, si = perm_drop(model, Xva, yva, [i], base, repeats, rng)
                else:
                    mi, si = 0.0, 0.0   # unused by the trees -> permutation cannot matter
                singles.append(mi)
                member_rows.append({"cluster": int(c), "pos": int(i), "name": str(names[i]),
                                    "gain": float(gain[i]), "perm_auc_drop": mi,
                                    "perm_auc_drop_std": si})
            row["perm_auc_drop_sum_of_members"] = float(np.sum(singles))
            row["perm_auc_drop_max_member"] = float(np.max(singles))
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("perm_auc_drop_joint", ascending=False)
    return df, pd.DataFrame(member_rows), base


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.7, 0.8, 0.9])
    ap.add_argument("--primary-tau", type=float, default=0.8,
                    help="tau used for grouped importance (must be in --taus)")
    ap.add_argument("--similarity", choices=["abs", "signed"], default="abs")
    ap.add_argument("--n-seeds", type=int, default=50, help="KwikCluster pivot orders")
    ap.add_argument("--linkages", nargs="+", default=["complete", "average"])
    ap.add_argument("--corr-max-rows", type=int, default=50000,
                    help="seeded subsample of TRAIN rows for the correlation matrix")
    ap.add_argument("--perm-repeats", type=int, default=3)
    ap.add_argument("--no-member-perm", action="store_true",
                    help="skip per-member permutation inside multi-member clusters")
    ap.add_argument("--no-reduced-models", action="store_true")
    a = ap.parse_args(argv)
    if a.primary_tau not in a.taus:
        ap.error("--primary-tau must be one of --taus")

    from sklearn.metrics import adjusted_rand_score

    from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,
                                       pilot_run_dir, write_summary)
    t0 = time.perf_counter()
    run_dir = Path(pilot_run_dir("c1_feature_corrclust", a.sample_frac, vars(a)))
    frame, y, splits = load_sample(a.sample_frac)
    enc = encoded_fold(frame, y, splits, fold=a.fold, sample_frac=a.sample_frac)
    Xtr, Xva, names = enc["train"], enc["valid"], enc["names"]
    ytr, yva = y[enc["train_idx"]], y[enc["valid_idx"]]
    p = Xtr.shape[1]

    rows = np.arange(len(Xtr))
    if a.corr_max_rows and len(rows) > a.corr_max_rows:
        rows = np.sort(np.random.default_rng(SEED).choice(rows, a.corr_max_rows, replace=False))
    t = time.perf_counter()
    r, _ = spearman_corr(Xtr[rows])
    corr_secs = time.perf_counter() - t
    sim = similarity(r, a.similarity)
    nonmiss = np.isfinite(Xtr).sum(axis=0)
    print(f"{p} features, spearman on {len(rows)} train rows in {corr_secs:.1f}s", flush=True)

    m_full, p_full, s_full = fit_score(baseline_lgbm(n_jobs=a.n_jobs), Xtr, ytr, Xva)
    gain = m_full.booster_.feature_importance(importance_type="gain").astype(np.float64)

    part_dir = run_dir / "partitions"
    part_dir.mkdir(exist_ok=True)
    clustering, partitions = [], {}
    for tau in a.taus:
        adj = sim > tau
        np.fill_diagonal(adj, True)
        t = time.perf_counter()
        lab_piv, piv_stats = run_pivot(adj, a.n_seeds, SEED)
        piv_secs = time.perf_counter() - t
        partitions[("pivot", tau)] = lab_piv
        rec = {"method": "pivot", "tau": tau, "seconds": piv_secs,
               **summarize_partition(lab_piv, adj, names), **piv_stats}
        clustering.append(rec)
        for link in a.linkages:
            t = time.perf_counter()
            lab_h = hierarchical_cluster(sim, tau, link)
            secs = time.perf_counter() - t
            partitions[(f"hier_{link}", tau)] = lab_h
            clustering.append({"method": f"hier_{link}", "tau": tau, "seconds": secs,
                               **summarize_partition(lab_h, adj, names),
                               "ari_vs_pivot": float(adjusted_rand_score(lab_piv, lab_h))})
        for (meth, tt), lab in partitions.items():
            if tt != tau:
                continue
            comp = cluster_composition(lab, names)
            comp.to_csv(part_dir / f"clusters_{meth}_tau{tau}.csv", index=False)
            pd.DataFrame({"pos": np.arange(p), "name": names, "cluster": lab,
                          "train_gain": gain, "train_nonmissing": nonmiss}).to_csv(
                part_dir / f"labels_{meth}_tau{tau}.csv", index=False)
        print(f"tau={tau}: pivot k={rec['n_clusters']} (cost {rec['cc_cost']}), "
              + ", ".join(f"{c['method']} k={c['n_clusters']} (cost {c['cc_cost']})"
                          for c in clustering if c["tau"] == tau and c["method"] != "pivot"),
              flush=True)
    pd.DataFrame(clustering).to_csv(run_dir / "clustering_summary.csv", index=False)

    lab_primary = partitions[("pivot", a.primary_tau)]
    t = time.perf_counter()
    gi, members, base_auc = grouped_importance(m_full, lab_primary, names, Xva, yva, gain,
                                               a.perm_repeats, not a.no_member_perm, SEED)
    gi_secs = time.perf_counter() - t
    gi.to_csv(run_dir / f"grouped_importance_pivot_tau{a.primary_tau}.csv", index=False)
    if len(members):
        members.to_csv(run_dir / f"member_perm_pivot_tau{a.primary_tau}.csv", index=False)

    reduced = []
    ids = frame["SK_ID_CURR"].to_numpy()[enc["valid_idx"]]
    (run_dir / "oof").mkdir(exist_ok=True)
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": yva.astype(float), "PREDICTION": p_full,
                  "fold": a.fold}).to_csv(run_dir / "oof" / "lightgbm_e2_full.csv", index=False)
    if not a.no_reduced_models:
        for (meth, tau), lab in partitions.items():
            keep = representatives(lab, gain, nonmiss)
            _, p_red, s_red = fit_score(baseline_lgbm(n_jobs=a.n_jobs), Xtr[:, keep], ytr,
                                        Xva[:, keep])
            tag = f"{meth}_tau{tau}"
            pd.DataFrame({"pos": keep, "name": [names[i] for i in keep]}).to_csv(
                part_dir / f"representatives_{tag}.csv", index=False)
            pd.DataFrame({"SK_ID_CURR": ids, "TARGET": yva.astype(float),
                          "PREDICTION": p_red, "fold": a.fold}).to_csv(
                run_dir / "oof" / f"lightgbm_e2_rep_{tag}.csv", index=False)
            reduced.append({"method": meth, "tau": tau, "n_features_full": p,
                            "n_features_reduced": int(len(keep)),
                            "feature_reduction_frac": 1 - len(keep) / p,
                            "fit_seconds_reduced": s_red,
                            **{f"delong_{k}": v for k, v in compare(yva, p_full, p_red).items()}})
            print(f"rep {tag}: {len(keep)}/{p} feats, delta "
                  f"{reduced[-1]['delong_delta_reduced_minus_full']:+.5f}", flush=True)
        pd.DataFrame(reduced).to_csv(run_dir / "representative_models.csv", index=False)

    top = gi.head(10)
    summary = {
        "protocol": "pilot E2 encoder matrices, one outer fold; clustering, gain and "
                    "representative choice on outer-train rows; permutation and DeLong on "
                    "outer-valid rows",
        "sample_frac": a.sample_frac, "fold": a.fold, "similarity": a.similarity,
        "taus": a.taus, "primary_tau": a.primary_tau, "n_seeds": a.n_seeds,
        "rows": {"outer_train": int(len(Xtr)), "valid": int(len(Xva)), "corr_rows": int(len(rows))},
        "n_features": int(p), "full_model_features_with_gain": int((gain > 0).sum()),
        "auroc_full_valid": base_auc, "fit_seconds_full": s_full,
        "clustering": clustering,
        "largest_clusters_primary": cluster_composition(lab_primary, names).head(10)
                                    .to_dict(orient="records"),
        "grouped_importance_top10": top.to_dict(orient="records"),
        "representative_models": reduced,
        "seconds": {"spearman": corr_secs, "grouped_importance": gi_secs,
                    "total": time.perf_counter() - t0},
        "timing_note": "wall clock on a shared machine; indicative only",
        "run_dir": str(run_dir),
    }
    write_summary(run_dir, summary)
    return summary


if __name__ == "__main__":
    main()
