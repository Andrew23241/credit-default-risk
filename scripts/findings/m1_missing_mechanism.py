"""M1: missingness-mechanism map of the raw application table.

For every raw application_train.csv column with a missing share in [--min-rate, --max-rate]
(default 1%-99%; SK_ID_CURR and TARGET excluded) the script reports

(a) missing rate in train vs test (+ difference, two-proportion z test);
(b) predictability of the missingness from the *fully observed* raw columns (0 NaN in train;
    TARGET and SK_ID_CURR never used): cross-validated AUROC of a small LightGBM
    (``--n-trees`` 100, ``--n-jobs`` 4) predicting is_missing, fitted on a ``--sample-rows``
    (default 100k) random sample of train with the project folds (data/processed/folds.csv via
    src.folds.fold_assignment) as CV folds; pooled out-of-fold AUROC. Label:
    AUROC < 0.60 -> "MCAR-like", 0.60-0.75 -> "weak MAR", >= 0.75 -> "MAR". Identical masks
    share one fit. Missing-at-random vs MNAR is not identifiable from the data; a high AUROC only
    rejects MCAR;
(c) default rate when missing vs observed on all train rows, Wilson 95% CIs for each rate and
    a Wald 95% CI for the difference (missing - observed) -> "informative missingness";
(d) co-missing blocks: complete-linkage clustering of the train missing masks with Jaccard
    distance; every pair inside a block has Jaccard >= ``--jaccard`` (default 0.9).

Raw CSV values are used as-is: DAYS_EMPLOYED = 365243 is NOT NaN here (the loader recodes it
later), so it never appears as a missing column. No DAYS_* calendar dates are derived.
Missingness models predict missingness, not default; no model sees TARGET.

Outputs (``--out``, default results/findings/m1_missing_mechanism_full/):
  missing_mechanism.csv   one row per column (a)-(d) + top-3 predictors of the missingness
  comissing_blocks.csv    one row per block (members, size, min within-block Jaccard)
  summary.json
and the figure ``--fig`` (default report/latex/figures/fig_missing_mechanism.png).

Run:
  .venv/Scripts/python.exe scripts/findings/m1_missing_mechanism.py
       [--sample-rows 100000] [--n-trees 100] [--n-jobs 4] [--jaccard 0.9]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "findings" / "m1_missing_mechanism_full"
FIG = ROOT / "report" / "latex" / "figures" / "fig_missing_mechanism.png"
EXCLUDE = ("SK_ID_CURR", "TARGET")
Z95 = float(norm.ppf(0.975))
MCAR_MAX, WEAK_MAX = 0.60, 0.75

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# ----------------------------------------------------------------------------- helpers
def candidate_columns(train: pd.DataFrame, min_rate=0.01, max_rate=0.99):
    rate = train.drop(columns=[c for c in EXCLUDE if c in train], errors="ignore").isna().mean()
    return [c for c, r in rate.items() if min_rate <= r <= max_rate]


def observed_columns(train: pd.DataFrame):
    """Columns with no NaN in train (TARGET/SK_ID_CURR excluded)."""
    return [c for c in train.columns if c not in EXCLUDE and not train[c].isna().any()]


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + Z95 ** 2 / n
    centre = (p + Z95 ** 2 / (2 * n)) / den
    half = Z95 * np.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n ** 2)) / den
    return p, centre - half, centre + half


def default_rate_contrast(mask: np.ndarray, y: np.ndarray) -> dict:
    mask = np.asarray(mask, bool)
    y = np.asarray(y, int)
    n1, n0 = int(mask.sum()), int((~mask).sum())
    k1, k0 = int(y[mask].sum()), int(y[~mask].sum())
    p1, l1, h1 = wilson(k1, n1)
    p0, l0, h0 = wilson(k0, n0)
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0) if n1 and n0 else np.nan
    d = p1 - p0
    return {"n_missing_train": n1, "default_rate_missing": p1, "dr_missing_ci_low": l1,
            "dr_missing_ci_high": h1, "default_rate_observed": p0, "dr_observed_ci_low": l0,
            "dr_observed_ci_high": h0, "dr_diff": d, "dr_diff_ci_low": d - Z95 * se,
            "dr_diff_ci_high": d + Z95 * se,
            "dr_diff_p": float(2 * norm.sf(abs(d / se))) if se and se > 0 else np.nan}


def rate_shift(n_tr, k_tr, n_te, k_te) -> dict:
    p1, p2 = k_tr / n_tr, k_te / n_te
    p = (k_tr + k_te) / (n_tr + n_te)
    se = np.sqrt(p * (1 - p) * (1 / n_tr + 1 / n_te))
    z = (p2 - p1) / se if se > 0 else 0.0
    return {"missing_rate_train": p1, "missing_rate_test": p2, "missing_rate_diff": p2 - p1,
            "missing_rate_ratio": p2 / p1 if p1 > 0 else np.nan,
            "missing_rate_p": float(2 * norm.sf(abs(z)))}


def predictor_matrix(frame: pd.DataFrame, cols) -> pd.DataFrame:
    X = frame[cols].copy()
    for c in X.columns:
        if X[c].dtype == object or str(X[c].dtype) == "category":
            X[c] = X[c].astype("category")
    return X


def fold_ids(frame: pd.DataFrame, n_folds: int, seed: int):
    """(fold labels, source): project folds.csv when every id is in it, else seeded random."""
    try:
        from src.folds import fold_assignment
        return np.asarray(fold_assignment(frame, ROOT / "data" / "processed" / "folds.csv")),             "data/processed/folds.csv"
    except (KeyError, FileNotFoundError, ImportError):  # synthetic data / ids not in folds.csv
        rng = np.random.default_rng(seed)
        return rng.integers(1, n_folds + 1, len(frame)), f"random_{n_folds}fold_seed{seed}"


def cv_missing_auroc(X: pd.DataFrame, target: np.ndarray, folds: np.ndarray, n_trees=100,
                     n_jobs=4, seed=42):
    """Pooled out-of-fold AUROC of is_missing ~ X, plus mean gain per feature."""
    import lightgbm as lgb
    target = np.asarray(target, int)
    if target.min() == target.max():
        return np.nan, pd.Series(dtype=float)
    oof = np.full(len(target), np.nan)
    gain = np.zeros(X.shape[1])
    for f in np.unique(folds):
        va = folds == f
        tr = ~va
        if np.unique(target[tr]).size < 2:
            continue
        m = lgb.LGBMClassifier(n_estimators=n_trees, learning_rate=0.1, num_leaves=31,
                               min_child_samples=50, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=seed, n_jobs=n_jobs,
                               verbose=-1)
        m.fit(X[tr], target[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
        gain += m.booster_.feature_importance(importance_type="gain")
    ok = ~np.isnan(oof)
    if np.unique(target[ok]).size < 2:
        return np.nan, pd.Series(dtype=float)
    auc = float(roc_auc_score(target[ok], oof[ok]))
    g = pd.Series(gain, index=X.columns)
    return auc, g / g.sum() if g.sum() > 0 else g


def mechanism_label(auc):
    if not np.isfinite(auc):
        return "n/a"
    if auc < MCAR_MAX:
        return "MCAR-like"
    return "weak MAR" if auc < WEAK_MAX else "MAR"


def comissing_blocks(masks: pd.DataFrame, threshold=0.9):
    """Complete-linkage blocks on Jaccard distance: all pairs in a block have J >= threshold."""
    cols = list(masks.columns)
    if len(cols) == 1:
        return pd.Series([1], index=cols), pd.DataFrame(
            [{"block": 1, "size": 1, "members": cols[0], "min_jaccard": 1.0}])
    M = masks.to_numpy(dtype=bool).T
    D = pdist(M, metric="jaccard")
    labels = fcluster(linkage(D, method="complete"), t=1 - threshold, criterion="distance")
    from scipy.spatial.distance import squareform
    J = 1 - squareform(D)
    # renumber blocks by size desc, then first column order
    lab = pd.Series(labels, index=cols)
    order = (lab.value_counts().rename("n").to_frame()
             .assign(first=lambda d: [cols.index(lab[lab == b].index[0]) for b in d.index])
             .sort_values(["n", "first"], ascending=[False, True]).index)
    remap = {b: i + 1 for i, b in enumerate(order)}
    lab = lab.map(remap)
    rows = []
    for b in sorted(lab.unique()):
        idx = [i for i, c in enumerate(cols) if lab[c] == b]
        sub = J[np.ix_(idx, idx)]
        rows.append({"block": int(b), "size": len(idx),
                     "members": ";".join(cols[i] for i in idx),
                     "min_jaccard": float(sub.min()),
                     "mean_missing_rate": float(M[idx].mean())})
    return lab, pd.DataFrame(rows)


# ----------------------------------------------------------------------------- core
def analyse(train: pd.DataFrame, test: pd.DataFrame, sample_rows=100_000, n_trees=100,
            n_jobs=4, jaccard=0.9, min_rate=0.01, max_rate=0.99, seed=42, log=print):
    y = train["TARGET"].to_numpy(int)
    cand = candidate_columns(train, min_rate, max_rate)
    obs = observed_columns(train)
    log(f"{len(cand)} columns with {min_rate:.0%}-{max_rate:.0%} missing; "
        f"{len(obs)} fully observed predictor columns")

    rng = np.random.default_rng(seed)
    n_s = min(sample_rows, len(train))
    s_idx = np.sort(rng.choice(len(train), n_s, replace=False))
    samp = train.iloc[s_idx].reset_index(drop=True)
    X = predictor_matrix(samp, obs)
    folds, fold_source = fold_ids(samp, 5, seed)
    log(f"CV folds: {fold_source}")

    masks = train[cand].isna()
    cache, rows = {}, []
    for i, c in enumerate(cand):
        t0 = time.perf_counter()
        m_s = samp[c].isna().to_numpy()
        key = hash(m_s.tobytes())
        if key not in cache:
            cache[key] = cv_missing_auroc(X, m_s.astype(int), folds, n_trees, n_jobs, seed)
        auc, gain = cache[key]
        top = gain.sort_values(ascending=False).head(3) if len(gain) else gain
        row = {"column": c,
               **rate_shift(len(train), int(masks[c].sum()), len(test),
                            int(test[c].isna().sum()) if c in test else 0),
               "missing_auroc_cv": auc, "mechanism": mechanism_label(auc),
               "n_missing_sample": int(m_s.sum()),
               **{f"top{j + 1}_predictor": (top.index[j] if j < len(top) else "")
                  for j in range(3)},
               **{f"top{j + 1}_gain_share": (float(top.iloc[j]) if j < len(top) else np.nan)
                  for j in range(3)},
               **default_rate_contrast(masks[c].to_numpy(), y)}
        rows.append(row)
        log(f"  [{i + 1}/{len(cand)}] {c}: miss={row['missing_rate_train']:.3f} "
            f"AUROC={auc:.3f} dDR={row['dr_diff']:+.4f} ({time.perf_counter() - t0:.1f}s)")
    table = pd.DataFrame(rows)
    table["informative"] = (table["dr_diff_ci_low"] > 0) | (table["dr_diff_ci_high"] < 0)
    lab, blocks = comissing_blocks(masks, jaccard)
    table["block"] = table["column"].map(lab).astype(int)
    sizes = blocks.set_index("block")["size"]
    table["block_size"] = table["block"].map(sizes).astype(int)
    meta = {"n_train": int(len(train)), "n_test": int(len(test)), "n_columns": len(cand),
            "n_observed_predictors": len(obs), "observed_predictors": obs,
            "sample_rows": int(n_s), "fold_source": fold_source, "n_trees": n_trees, "jaccard_threshold": jaccard,
            "n_unique_masks_fitted": len(cache), "thresholds": {"MCAR-like": f"< {MCAR_MAX}",
                                                                "weak MAR": f"[{MCAR_MAX}, {WEAK_MAX})",
                                                                "MAR": f">= {WEAK_MAX}"},
            "base_default_rate": float(y.mean())}
    return table, blocks, meta


def make_figure(table: pd.DataFrame, path: Path, n_label=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2,
                         "axes.spines.top": False, "axes.spines.right": False})
    t = table.dropna(subset=["missing_auroc_cv"]).copy()
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    ax.axhline(0, color=TEXT2, lw=0.8, zorder=1)
    for v in (MCAR_MAX, WEAK_MAX):
        ax.axvline(v, color=GRID, lw=1, ls="--", zorder=1)
    col = np.where(~t["informative"], GRAY, np.where(t["dr_diff"] > 0, ORANGE, BLUE))
    size = 15 + 400 * t["missing_rate_train"]
    ax.errorbar(t["missing_auroc_cv"], 100 * t["dr_diff"],
                yerr=[100 * (t["dr_diff"] - t["dr_diff_ci_low"]),
                      100 * (t["dr_diff_ci_high"] - t["dr_diff"])],
                fmt="none", ecolor=GRID, elinewidth=0.8, zorder=2)
    ax.scatter(t["missing_auroc_cv"], 100 * t["dr_diff"], s=size, c=col, alpha=0.75,
               edgecolors="white", linewidths=0.8, zorder=3)
    # label: one representative per block (largest |diff|), then top |diff| / extreme AUROC
    rep = t.loc[t.groupby("block")["dr_diff"].apply(lambda s: s.abs().idxmax())]
    score = rep["dr_diff"].abs() / max(t["dr_diff"].abs().max(), 1e-9) \
        + (rep["missing_auroc_cv"] - 0.5).abs() \
        + rep["block_size"] / max(t["block_size"].max(), 1)  # big blocks win label overlaps
    xr = max(t["missing_auroc_cv"].max() - min(0.5, t["missing_auroc_cv"].min()), 1e-6)
    yr = max(100 * (t["dr_diff"].max() - min(0, t["dr_diff"].min())), 1e-6)
    placed, hidden = [], []
    for i in score.sort_values(ascending=False).index:
        r = rep.loc[i]
        x, yv = r["missing_auroc_cv"], 100 * r["dr_diff"]
        if len(placed) >= n_label or any(abs(x - px) / xr < 0.12 and abs(yv - py) / yr < 0.08
                                         for px, py in placed):
            hidden.append(r)
            continue
        placed.append((x, yv))
        name = r["column"] + (f" (+{r['block_size'] - 1})" if r["block_size"] > 1 else "")
        ax.annotate(name, (x, yv), xytext=(5, 4), textcoords="offset points", fontsize=6,
                    color=TEXT)
    if hidden:
        n_cols = int(sum(r["block_size"] for r in hidden))
        ax.text(0.01, 0.02, f"Unlabelled: {len(hidden)} more blocks ({n_cols} columns) "
                "overlapping labelled points; see missing_mechanism.csv",
                transform=ax.transAxes, fontsize=6, color=TEXT2)
    ymax = ax.get_ylim()[1]
    for x, s in ((0.5 + MCAR_MAX) / 2, "MCAR-like"), ((MCAR_MAX + WEAK_MAX) / 2, "weak MAR"), \
            ((WEAK_MAX + 1) / 2, "MAR"):
        ax.text(x, ymax, s, ha="center", va="top", fontsize=7, color=TEXT2)
    ax.set_xlim(min(0.48, t["missing_auroc_cv"].min() - 0.02), 1.06)
    ax.set_xlabel("Missingness predictability: CV AUROC of is_missing ~ fully observed raw columns")
    ax.set_ylabel("Default rate if missing − if observed (pp)")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], marker="o", ls="", color=ORANGE, label="missing → riskier (95% CI excl. 0)"),
               Line2D([], [], marker="o", ls="", color=BLUE, label="missing → safer (95% CI excl. 0)"),
               Line2D([], [], marker="o", ls="", color=GRAY, label="not significant")]
    counts = ((t["informative"] & (t["dr_diff"] > 0)).sum(),
              (t["informative"] & (t["dr_diff"] < 0)).sum(), (~t["informative"]).sum())
    handles = [h for h, n in zip(handles, counts) if n]  # no legend entry for absent classes
    ax.legend(handles=handles, fontsize=6.5, frameon=False, loc="center left")
    ax.set_title("Missingness mechanism of raw application columns "
                 "(marker area ∝ train missing rate; '+k' = k co-missing columns)",
                 fontsize=8, color=TEXT, loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fig", type=Path, default=FIG)
    ap.add_argument("--sample-rows", type=int, default=100_000)
    ap.add_argument("--n-trees", type=int, default=100)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--jaccard", type=float, default=0.9)
    ap.add_argument("--min-rate", type=float, default=0.01)
    ap.add_argument("--max-rate", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figure from <out>/missing_mechanism.csv (no fitting)")
    a = ap.parse_args(argv)
    if a.figure_only:
        make_figure(pd.read_csv(a.out / "missing_mechanism.csv"), a.fig)
        return
    t0 = time.perf_counter()
    train = pd.read_csv(a.raw / "application_train.csv")
    test = pd.read_csv(a.raw / "application_test.csv")
    table, blocks, meta = analyse(train, test, a.sample_rows, a.n_trees, min(a.n_jobs, 4),
                                  a.jaccard, a.min_rate, a.max_rate, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    table.sort_values(["block", "column"]).to_csv(a.out / "missing_mechanism.csv", index=False)
    blocks.to_csv(a.out / "comissing_blocks.csv", index=False)
    make_figure(table, a.fig)
    meta.update({
        "counts_by_mechanism": table["mechanism"].value_counts().to_dict(),
        "n_informative": int(table["informative"].sum()),
        "n_blocks": int(len(blocks)), "n_blocks_multi": int((blocks["size"] > 1).sum()),
        "max_abs_missing_rate_shift": float(table["missing_rate_diff"].abs().max()),
        "figure": str(a.fig), "runtime_s": round(time.perf_counter() - t0, 1)})
    (a.out / "summary.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != "observed_predictors"}, indent=2,
                     default=str))


if __name__ == "__main__":
    main()
