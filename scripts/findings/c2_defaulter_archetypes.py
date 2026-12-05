"""C2 defaulter archetypes: graph clustering of defaulters + per-archetype model coverage.

Analysis + clustering only (no model training). Steps:
  1. Take application_train rows with TARGET=1 (optionally a random --sample-frac of the OOF
     rows for smoke tests) and build a compact, interpretable raw-feature set:
     age years (-DAYS_BIRTH/365.25, a duration), log income/credit/annuity, credit/income,
     annuity/income, employment years (DAYS_EMPLOYED == 365243 sentinel -> 0 + flag),
     EXT_SOURCE_1..3 (median-imputed) + their missing count, cash-loan flag, education
     ordinal, married / single flags, own car / realty, REGION_RATING_CLIENT_W_CITY, and
     bureau / previous_application coverage flags (h5 cache, ID columns only).
     Scaler (clip at 1st/99th pct, z-score) is fitted on the defaulters only.
  2. Symmetrised kNN graph (k=15) on the standardised defaulters; Louvain communities
     (networkx.louvain_communities if installed, else a built-in Louvain with the same
     modularity objective; fixed seed). Communities smaller than --min-size are merged into
     the nearest large community centroid.
     Comparison: correlation clustering by the KwikCluster pivot algorithm on the signed
     similarity graph (cosine > --cc-tau is '+', else '-'); reported via ARI vs Louvain.
  3. Profile each archetype (medians, shares) and derive a short descriptive name from its
     largest standardised mean deviations.
  4. Using the OOF predictions (default: R1 U1 tuned LightGBM, all features): global
     threshold approving --approve (80%) of ALL OOF rows; per archetype: n defaulters,
     recall (defaulters with p > threshold) with a Wilson 95% CI, mean PD percentile rank.
     ALL applicants are mapped to the nearest archetype centroid -> per-archetype AUROC,
     default rate, approval rate. Archetypes with recall < overall recall - --miss-margin
     are flagged as 'missed'.

CODE_GENDER is used for profiling only (share female), never for clustering.
No calendar dates are derived; data/raw is read-only.
Outputs: archetypes.csv, assignments_defaulters.csv, cc_clusters.csv, summary.json.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEED = 42
DEFAULT_OOF = (ROOT / "results" / "runs" / "20261205T113854Z_run_experiments_baselines" / "oof"
               / "lightgbm_tuned_u1_all_features.csv")
DEFAULT_OUT = ROOT / "results" / "findings" / "c2_defaulter_archetypes_full"
RAW_TRAIN = ROOT / "data" / "raw" / "application_train.csv"
SENTINEL = 365243

RAW_COLUMNS = ["SK_ID_CURR", "DAYS_BIRTH", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
               "DAYS_EMPLOYED", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
               "NAME_CONTRACT_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
               "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "REGION_RATING_CLIENT_W_CITY", "CODE_GENDER"]
EDUCATION_ORDER = {"Lower secondary": 0, "Secondary / secondary special": 1,
                   "Incomplete higher": 2, "Higher education": 3, "Academic degree": 4}

# feature -> readable label used for auto-naming ("high"/"low" prefix is added)
LABELS = {
    "age_years": ("older", "young"), "log_income": ("high income", "low income"),
    "log_credit": ("large loan", "small loan"), "log_annuity": ("high annuity", "low annuity"),
    "credit_income": ("high credit/income", "low credit/income"),
    "annuity_income": ("high annuity/income", "low annuity/income"),
    "employed_years": ("long-tenured", "short-tenured"),
    "employed_sentinel": ("pensioner/unemployed (365243)", "employed"),
    "ext_source_1": ("high EXT1", "low EXT1"), "ext_source_2": ("high EXT2", "low EXT2"),
    "ext_source_3": ("high EXT3", "low EXT3"),
    "ext_missing_count": ("missing EXT scores", "EXT scores present"),
    "cash_loan": ("cash loan", "revolving loan"), "education": ("higher educated", "low education"),
    "married": ("married", "not married"), "single": ("single", "not single"),
    "own_car": ("car owner", "no car"), "own_realty": ("home owner", "no realty"),
    "region_rating": ("poor region rating", "good region rating"),
    "has_bureau": ("bureau history", "no bureau history"),
    "has_previous_application": ("prior Home Credit apps", "no prior apps"),
}
FEATURES = list(LABELS)
IMPLIED = {"married": ("single",), "single": ("married",),
           "employed_sentinel": ("employed_years",), "employed_years": ("employed_sentinel",),
           "log_annuity": ("log_credit",), "log_credit": ("log_annuity",)}


# --------------------------------------------------------------------------- features
def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Interpretable unscaled feature frame (index aligned with ``raw``)."""
    f = pd.DataFrame(index=raw.index)
    f["age_years"] = -raw["DAYS_BIRTH"].astype(float) / 365.25
    inc, cred, ann = (raw[c].astype(float) for c in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"))
    f["log_income"] = np.log1p(inc)
    f["log_credit"] = np.log1p(cred)
    f["log_annuity"] = np.log1p(ann)
    f["credit_income"] = cred / inc
    f["annuity_income"] = ann / inc
    emp = raw["DAYS_EMPLOYED"].astype(float)
    sentinel = emp == SENTINEL
    f["employed_years"] = np.where(sentinel, 0.0, -emp / 365.25)
    f["employed_sentinel"] = sentinel.astype(float)
    for i in (1, 2, 3):
        f[f"ext_source_{i}"] = raw[f"EXT_SOURCE_{i}"].astype(float)
    f["ext_missing_count"] = raw[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].isna().sum(1).astype(float)
    f["cash_loan"] = (raw["NAME_CONTRACT_TYPE"] == "Cash loans").astype(float)
    f["education"] = raw["NAME_EDUCATION_TYPE"].map(EDUCATION_ORDER).astype(float)
    f["married"] = raw["NAME_FAMILY_STATUS"].isin(["Married", "Civil marriage"]).astype(float)
    f["single"] = (raw["NAME_FAMILY_STATUS"] == "Single / not married").astype(float)
    f["own_car"] = (raw["FLAG_OWN_CAR"] == "Y").astype(float)
    f["own_realty"] = (raw["FLAG_OWN_REALTY"] == "Y").astype(float)
    f["region_rating"] = raw["REGION_RATING_CLIENT_W_CITY"].astype(float)
    f["has_bureau"] = raw["has_bureau"].astype(float)
    f["has_previous_application"] = raw["has_previous_application"].astype(float)
    return f.replace([np.inf, -np.inf], np.nan)[FEATURES]


class Scaler:
    """Median-impute, clip at [lo, hi] quantiles, z-score; fitted on one frame."""

    def fit(self, f: pd.DataFrame, q=(0.01, 0.99)):
        self.median = f.median()
        filled = f.fillna(self.median)
        self.lo, self.hi = filled.quantile(q[0]), filled.quantile(q[1])
        clipped = filled.clip(self.lo, self.hi, axis=1)
        self.mean, self.std = clipped.mean(), clipped.std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, f: pd.DataFrame) -> np.ndarray:
        z = (f.fillna(self.median).clip(self.lo, self.hi, axis=1) - self.mean) / self.std
        return z.to_numpy(dtype=np.float64)


# --------------------------------------------------------------------------- graph + Louvain
def knn_graph(Z: np.ndarray, k: int = 15, n_jobs: int = 2) -> sparse.csr_matrix:
    from sklearn.neighbors import NearestNeighbors
    k = min(k, len(Z) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=n_jobs).fit(Z)
    _, ind = nn.kneighbors(Z)
    rows = np.repeat(np.arange(len(Z)), k)
    A = sparse.csr_matrix((np.ones(rows.size), (rows, ind[:, 1:].ravel())), shape=(len(Z),) * 2)
    A = A.maximum(A.T).tocsr()  # union, unweighted
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def modularity(A: sparse.csr_matrix, labels: np.ndarray, resolution: float = 1.0) -> float:
    m2 = A.sum()
    k = np.asarray(A.sum(1)).ravel()
    coo = A.tocoo()
    same = labels[coo.row] == labels[coo.col]
    inside = np.bincount(labels[coo.row[same]], weights=coo.data[same], minlength=labels.max() + 1)
    tot = np.bincount(labels, weights=k, minlength=labels.max() + 1)
    return float((inside / m2 - resolution * (tot / m2) ** 2).sum())


def _local_move(A, resolution, rng):
    n = A.shape[0]
    k = np.asarray(A.sum(1)).ravel()
    m2 = A.sum()
    comm = np.arange(n)
    tot = k.copy()
    indptr, indices, data = A.indptr, A.indices, A.data
    improved_any, improved = False, True
    while improved:
        improved = False
        for i in rng.permutation(n):
            nb, w = indices[indptr[i]:indptr[i + 1]], data[indptr[i]:indptr[i + 1]]
            mask = nb != i
            nb, w = nb[mask], w[mask]
            ci = comm[i]
            tot[ci] -= k[i]
            if nb.size == 0:
                tot[ci] += k[i]
                continue
            cs, inv = np.unique(comm[nb], return_inverse=True)
            w_c = np.bincount(inv, weights=w)
            gain = w_c - resolution * tot[cs] * k[i] / m2
            own = np.flatnonzero(cs == ci)
            own_gain = gain[own[0]] if own.size else -resolution * tot[ci] * k[i] / m2
            best = int(np.argmax(gain))
            if gain[best] > own_gain + 1e-12 and cs[best] != ci:
                comm[i] = cs[best]
                improved = improved_any = True
            tot[comm[i]] += k[i]
    return np.unique(comm, return_inverse=True)[1], improved_any


def louvain_builtin(A: sparse.csr_matrix, resolution: float = 1.0, seed: int = SEED) -> np.ndarray:
    """Louvain (local moving + aggregation) on a symmetric sparse weighted graph."""
    rng = np.random.default_rng(seed)
    labels = np.arange(A.shape[0])
    G = A.tocsr().astype(np.float64)
    while True:
        part, improved = _local_move(G, resolution, rng)
        if not improved:
            break
        labels = part[labels]
        P = sparse.csr_matrix((np.ones(G.shape[0]), (np.arange(G.shape[0]), part)),
                              shape=(G.shape[0], part.max() + 1))
        G = (P.T @ G @ P).tocsr()
        if G.shape[0] == 1:
            break
    return np.unique(labels, return_inverse=True)[1]


def louvain(A: sparse.csr_matrix, resolution: float = 1.0, seed: int = SEED, method: str = "auto"):
    """Return (labels, backend)."""
    if method in ("auto", "networkx"):
        try:
            import networkx as nx
            G = nx.from_scipy_sparse_array(A)
            comms = nx.community.louvain_communities(G, resolution=resolution, seed=seed)
            labels = np.empty(A.shape[0], dtype=int)
            for c, members in enumerate(sorted(comms, key=len, reverse=True)):
                labels[list(members)] = c
            return labels, f"networkx {nx.__version__}"
        except ImportError:
            if method == "networkx":
                raise
    return louvain_builtin(A, resolution, seed), "builtin"


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    uniq, counts = np.unique(labels, return_counts=True)
    order = uniq[np.argsort(-counts, kind="stable")]
    remap = np.empty(labels.max() + 1, dtype=int)
    remap[order] = np.arange(order.size)
    return remap[labels]


def merge_small(Z: np.ndarray, labels: np.ndarray, min_size: int) -> np.ndarray:
    """Reassign members of communities with < min_size rows to the nearest large centroid."""
    labels = relabel_by_size(labels)
    counts = np.bincount(labels)
    big = np.flatnonzero(counts >= min_size)
    if big.size == 0:
        big = np.array([0])
    cent = centroids(Z, labels, big)
    small = ~np.isin(labels, big)
    if small.any():
        labels = labels.copy()
        labels[small] = big[nearest(Z[small], cent)]
    return relabel_by_size(labels)


def centroids(Z, labels, ids):
    return np.vstack([Z[labels == c].mean(0) for c in ids])


def nearest(Z, cent, chunk=50_000):
    out = np.empty(len(Z), dtype=int)
    c2 = (cent ** 2).sum(1)
    for s in range(0, len(Z), chunk):
        z = Z[s:s + chunk]
        out[s:s + chunk] = np.argmin(c2[None, :] - 2 * z @ cent.T, axis=1)
    return out


# --------------------------------------------------------------------------- correlation clustering
def pivot_correlation_clustering(Z: np.ndarray, tau: float = 0.5, seed: int = SEED) -> np.ndarray:
    """KwikCluster on the complete signed graph: edge(i,j) '+' iff cosine(z_i, z_j) > tau."""
    norm = np.linalg.norm(Z, axis=1, keepdims=True)
    U = Z / np.where(norm == 0, 1.0, norm)
    labels = np.full(len(Z), -1, dtype=int)
    remaining = np.random.default_rng(seed).permutation(len(Z))
    c = 0
    while remaining.size:
        p = remaining[0]
        pos = (U[remaining] @ U[p]) > tau
        pos[0] = True
        labels[remaining[pos]] = c
        remaining = remaining[~pos]
        c += 1
    return relabel_by_size(labels)


# --------------------------------------------------------------------------- metrics
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(mid - half), float(mid + half)


def global_threshold(p, approve):
    """Rows with p <= t are approved (~``approve`` share); p > t rejected."""
    return float(np.quantile(np.asarray(p, dtype=float), approve))


def archetype_metrics(y_all, p_all, arch_all, threshold, n_arch):
    """Per-archetype recall of defaulters + AUROC over all applicants mapped to it."""
    y_all = np.asarray(y_all).astype(int)
    p_all = np.asarray(p_all, dtype=float)
    rank = pd.Series(p_all).rank(pct=True).to_numpy()
    rejected = p_all > threshold
    rows = []
    for a in range(n_arch):
        m = arch_all == a
        d = m & (y_all == 1)
        nd = int(d.sum())
        caught = int(rejected[d].sum())
        lo, hi = wilson(caught, nd)
        two = 0 < y_all[m].sum() < m.sum()
        rows.append({
            "archetype": a, "n_defaulters": nd, "recall_at_threshold": caught / nd if nd else np.nan,
            "recall_ci_low": lo, "recall_ci_high": hi,
            "mean_pd_rank_defaulters": float(rank[d].mean()) if nd else np.nan,
            "median_pd_defaulters": float(np.median(p_all[d])) if nd else np.nan,
            "n_all_mapped": int(m.sum()), "default_rate_mapped": float(y_all[m].mean()) if m.any() else np.nan,
            "approval_rate_mapped": float((~rejected[m]).mean()) if m.any() else np.nan,
            "auroc_mapped": float(roc_auc_score(y_all[m], p_all[m])) if two else np.nan,
            "mean_pd_rank_nondefaulters": float(rank[m & (y_all == 0)].mean()) if (m & (y_all == 0)).any() else np.nan,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- profiling
CONT_PROFILE = ["age_years", "log_income", "log_credit", "log_annuity", "credit_income",
                "annuity_income", "employed_years", "ext_source_1", "ext_source_2",
                "ext_source_3", "ext_missing_count", "region_rating", "education"]
SHARE_PROFILE = ["employed_sentinel", "cash_loan", "married", "single", "own_car",
                 "own_realty", "has_bureau", "has_previous_application"]


def profile(F: pd.DataFrame, Z: np.ndarray, labels: np.ndarray, female: np.ndarray | None = None,
            n_terms: int = 3, min_abs_z: float = 0.4):
    rows = []
    for a in np.unique(labels):
        m = labels == a
        row = {"archetype": int(a), "n_defaulters_cluster": int(m.sum()),
               "share_of_defaulters": float(m.mean())}
        sub = F[m]
        for c in CONT_PROFILE:
            row[f"median_{c}"] = float(sub[c].median())
        row["median_income"] = float(np.expm1(sub["log_income"].median()))
        row["median_credit"] = float(np.expm1(sub["log_credit"].median()))
        row["median_annuity"] = float(np.expm1(sub["log_annuity"].median()))
        row["median_employed_years_excl_sentinel"] = float(sub.loc[sub["employed_sentinel"] == 0, "employed_years"].median())
        for c in SHARE_PROFILE:
            row[f"share_{c}"] = float(sub[c].mean())
        if female is not None:
            row["share_female"] = float(np.mean(female[m]))
        zmean = Z[m].mean(0)
        order = np.argsort(-np.abs(zmean))
        terms, used = [], set()
        for j in order:
            if len(terms) == n_terms or abs(zmean[j]) < min_abs_z:
                break
            if FEATURES[j] in used:  # implied by an earlier term (e.g. single -> not married)
                continue
            terms.append(LABELS[FEATURES[j]][0 if zmean[j] > 0 else 1])
            used |= {FEATURES[j], *IMPLIED.get(FEATURES[j], ())}
        row["name"] = ", ".join(terms) if terms else "typical defaulter"
        row["top_z"] = "; ".join(f"{FEATURES[j]}={zmean[j]:+.2f}" for j in order[:5])
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- pipeline
def load_raw(path=RAW_TRAIN, flags=None):
    raw = pd.read_csv(path, usecols=RAW_COLUMNS)
    if flags is None:
        from scripts.findings.h5_shift_coverage import coverage_flags  # read-only import
        flags = coverage_flags()
    fl = flags[["has_bureau", "has_previous_application"]]
    raw = raw.merge(fl, left_on="SK_ID_CURR", right_index=True, how="left")
    raw[["has_bureau", "has_previous_application"]] = raw[["has_bureau", "has_previous_application"]].fillna(False)
    return raw


def load_oof(path):
    df = pd.read_csv(path)
    return pd.DataFrame({"SK_ID_CURR": df["SK_ID_CURR"].astype(np.int64),
                         "y": df["TARGET"].astype(int), "p": df["PREDICTION"].astype(float)})


def run(raw: pd.DataFrame, oof: pd.DataFrame, k=15, resolution=1.0, min_size=None, approve=0.8,
        cc_tau=0.5, miss_margin=0.10, method="auto", seed=SEED, n_jobs=2):
    t0 = time.perf_counter()
    data = oof.merge(raw, on="SK_ID_CURR", how="left", validate="one_to_one")
    if data["DAYS_BIRTH"].isna().any():
        raise ValueError("OOF ids missing from application_train")
    F_all = build_features(data)
    is_def = data["y"].to_numpy() == 1
    F_def = F_all[is_def]
    scaler = Scaler().fit(F_def)
    Z_def = scaler.transform(F_def)
    n_def = len(Z_def)
    min_size = min_size or max(30, int(0.01 * n_def))

    A = knn_graph(Z_def, k, n_jobs)
    raw_labels, backend = louvain(A, resolution, seed, method)
    q_raw = modularity(A, raw_labels, resolution)
    labels = merge_small(Z_def, raw_labels, min_size)
    n_arch = int(labels.max() + 1)
    cent = centroids(Z_def, labels, range(n_arch))
    t_louvain = time.perf_counter() - t0

    cc = pivot_correlation_clustering(Z_def, cc_tau, seed)
    cc_sizes = np.bincount(cc)
    t_cc = time.perf_counter() - t0 - t_louvain

    Z_all = scaler.transform(F_all)
    arch_all = nearest(Z_all, cent)
    threshold = global_threshold(data["p"], approve)
    met = archetype_metrics(data["y"], data["p"], arch_all, threshold, n_arch)
    female = (data.loc[is_def, "CODE_GENDER"] == "F").to_numpy()
    prof = profile(F_def, Z_def, labels, female)
    table = prof.merge(met, on="archetype")

    rejected = data["p"].to_numpy() > threshold
    overall_recall = float(rejected[is_def].mean())
    overall_auc = float(roc_auc_score(data["y"], data["p"]))
    table["recall_gap_vs_overall"] = table["recall_at_threshold"] - overall_recall
    table["auroc_gap_vs_overall"] = table["auroc_mapped"] - overall_auc
    table["missed"] = table["recall_at_threshold"] < overall_recall - miss_margin
    table = table.sort_values("recall_at_threshold").reset_index(drop=True)

    big_cc = cc_sizes >= min_size
    summary = {
        "n_rows": int(len(data)), "n_defaulters": int(n_def), "features": FEATURES,
        "k": k, "resolution": resolution, "seed": seed, "louvain_backend": backend,
        "graph_edges": int(A.nnz // 2), "n_raw_communities": int(raw_labels.max() + 1),
        "modularity_raw": q_raw, "modularity_merged": modularity(A, labels, resolution),
        "min_size": int(min_size), "n_archetypes": n_arch,
        "nearest_centroid_consistency_defaulters": float((nearest(Z_def, cent) == labels).mean()),
        "approve": approve, "threshold": threshold, "overall_auroc": overall_auc,
        "overall_recall_at_threshold": overall_recall, "miss_margin": miss_margin,
        "missed_archetypes": table.loc[table["missed"], ["archetype", "name", "n_defaulters",
                                                         "recall_at_threshold", "auroc_mapped"]].to_dict("records"),
        "correlation_clustering": {
            "tau": cc_tau, "n_clusters": int(cc_sizes.size),
            "n_clusters_ge_min_size": int(big_cc.sum()),
            "share_in_clusters_ge_min_size": float(cc_sizes[big_cc].sum() / n_def),
            "n_singletons": int((cc_sizes == 1).sum()),
            "ari_vs_louvain": float(adjusted_rand_score(labels, cc)),
            "ari_vs_louvain_large_cc_only": float(adjusted_rand_score(labels[big_cc[cc]], cc[big_cc[cc]]))
            if big_cc.any() else None,
        },
        "seconds_louvain": t_louvain, "seconds_cc": t_cc, "seconds_total": time.perf_counter() - t0,
        "note": "Archetypes are clusters of DEFAULTERS only (scaler fitted on defaulters); all "
                "applicants are mapped to the nearest centroid for AUROC. Recall = share of the "
                "archetype's defaulters with OOF PD above the global 80%-approval threshold.",
    }
    assign = pd.DataFrame({"SK_ID_CURR": data.loc[is_def, "SK_ID_CURR"].to_numpy(),
                           "archetype": labels, "louvain_raw": raw_labels, "cc_cluster": cc,
                           "p": data.loc[is_def, "p"].to_numpy()})
    cc_table = pd.DataFrame({"cc_cluster": np.arange(cc_sizes.size), "size": cc_sizes})
    return table, assign, cc_table, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", default=str(DEFAULT_OOF))
    ap.add_argument("--raw", default=str(RAW_TRAIN))
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--resolution", type=float, default=1.0)
    ap.add_argument("--min-size", type=int, default=None, help="default max(30, 1%% of defaulters)")
    ap.add_argument("--approve", type=float, default=0.8)
    ap.add_argument("--cc-tau", type=float, default=0.5)
    ap.add_argument("--miss-margin", type=float, default=0.10)
    ap.add_argument("--method", choices=["auto", "networkx", "builtin"], default="auto")
    ap.add_argument("--sample-frac", type=float, default=1.0,
                    help="random share of OOF rows (smoke tests); <1 writes to results/smoke")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=None, help=f"default {DEFAULT_OUT} (full) or pilot_run_dir (sample)")
    args = ap.parse_args(argv)

    oof = load_oof(args.oof)
    if args.sample_frac < 1.0:
        oof = oof.sample(frac=args.sample_frac, random_state=args.seed).reset_index(drop=True)
    if args.out:
        out = Path(args.out)
    elif args.sample_frac < 1.0:
        from scripts.pilots.common import pilot_run_dir
        out = Path(pilot_run_dir("c2_defaulter_archetypes", sample_frac=args.sample_frac, args=vars(args)))
    else:
        out = DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)

    table, assign, cc_table, summary = run(
        load_raw(args.raw), oof, k=args.k, resolution=args.resolution, min_size=args.min_size,
        approve=args.approve, cc_tau=args.cc_tau, miss_margin=args.miss_margin,
        method=args.method, seed=args.seed, n_jobs=args.n_jobs)
    summary.update({"oof_file": str(args.oof), "sample_frac": args.sample_frac})
    table.to_csv(out / "archetypes.csv", index=False)
    assign.to_csv(out / "assignments_defaulters.csv", index=False)
    cc_table.to_csv(out / "cc_clusters.csv", index=False)
    from scripts.pilots.common import write_summary
    write_summary(out, summary)
    cols = ["archetype", "name", "n_defaulters", "share_of_defaulters", "recall_at_threshold",
            "mean_pd_rank_defaulters", "n_all_mapped", "auroc_mapped", "missed"]
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(table[cols].round(4).to_string(index=False))
    print("output:", out)


if __name__ == "__main__":
    main()
