"""O9: Population Stability Index (PSI) / Characteristic Stability Index (CSI), train vs test.

Analysis only (no training). For
  * every numeric column of the raw application table (application_train vs application_test),
  * every categorical (object) column (CSI: PSI over category shares),
  * the model score: U1 3-seed bag OOF (train) vs U1 bag test predictions, overall and within
    NAME_CONTRACT_TYPE (Cash loans / Revolving loans),
  * the H5 coverage flags (has_bureau_balance etc.; label-free, ID columns only),
it reports PSI = sum_b (q_b - p_b) * ln(q_b / p_b), with p = train (expected) and q = test
(actual) bin shares. Numeric bins: 10 quantile bins cut on TRAIN (duplicate edges merged,
outer edges open), plus a separate MISSING bin. Shares are epsilon-smoothed
(share + eps, renormalised) so empty bins do not give infinite PSI.
Bands (industry convention): <0.10 stable, 0.10-0.25 moderate, >0.25 major.

Raw DAYS_* columns are used as-is (relative day counts); no calendar dates are derived.

Outputs (--out): psi_features.csv, psi_score.csv, psi_flags.csv, top_drift.csv,
score_bins.csv, summary.json, fig_psi.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
U1_RUN = ROOT / "results" / "runs" / "20261205T174713Z_predict_kaggle_u1"
EPS = 1e-4
N_BINS = 10
ID_COLS = {"SK_ID_CURR", "TARGET"}


def band(psi: float) -> str:
    if not np.isfinite(psi):
        return "n/a"
    if psi < 0.10:
        return "stable"
    if psi <= 0.25:
        return "moderate"
    return "major"


def _smooth(counts: np.ndarray, eps: float = EPS) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    share = counts / counts.sum() if counts.sum() > 0 else np.zeros_like(counts)
    share = share + eps
    return share / share.sum()


def psi_from_counts(expected: np.ndarray, actual: np.ndarray, eps: float = EPS) -> float:
    p, q = _smooth(expected, eps), _smooth(actual, eps)
    return float(np.sum((q - p) * np.log(q / p)))


def quantile_edges(train: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Inner cut points from train quantiles (duplicates merged). Empty array -> single bin."""
    x = train[np.isfinite(train)]
    if x.size == 0:
        return np.array([])
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(qs)


def numeric_bins(train: pd.Series, test: pd.Series, n_bins: int = N_BINS):
    """Counts per bin (quantile bins from train + MISSING bin) for train and test."""
    a = pd.to_numeric(train, errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(test, errors="coerce").to_numpy(dtype=float)
    edges = quantile_edges(a, n_bins)
    nb = len(edges) + 1

    def counts(v):
        fin = np.isfinite(v)
        idx = np.searchsorted(edges, v[fin], side="left")  # right-closed bins (a,b] on train cuts
        c = np.bincount(idx, minlength=nb).astype(float)
        return np.append(c, (~fin).sum())

    labels = ([f"(-inf,{edges[0]:.4g}]"] if len(edges) else ["(-inf,inf)"])
    labels += [f"({edges[i]:.4g},{edges[i + 1]:.4g}]" for i in range(len(edges) - 1)]
    if len(edges):
        labels += [f"({edges[-1]:.4g},inf)"]
    labels += ["MISSING"]
    return labels, counts(a), counts(b)


def numeric_psi(train: pd.Series, test: pd.Series, n_bins: int = N_BINS, eps: float = EPS):
    labels, ca, cb = numeric_bins(train, test, n_bins)
    keep = (ca + cb) > 0  # drop MISSING bin when neither side has NaN
    return psi_from_counts(ca[keep], cb[keep], eps), int(keep.sum())


def categorical_psi(train: pd.Series, test: pd.Series, eps: float = EPS):
    a = train.astype("object").where(train.notna(), "MISSING")
    b = test.astype("object").where(test.notna(), "MISSING")
    cats = sorted(set(a.unique()) | set(b.unique()), key=str)
    ca = a.value_counts().reindex(cats, fill_value=0).to_numpy()
    cb = b.value_counts().reindex(cats, fill_value=0).to_numpy()
    return psi_from_counts(ca, cb, eps), len(cats)


def feature_table(train: pd.DataFrame, test: pd.DataFrame, n_bins: int = N_BINS,
                  eps: float = EPS) -> pd.DataFrame:
    rows = []
    for col in train.columns:
        if col in ID_COLS or col not in test.columns:
            continue
        s_tr, s_te = train[col], test[col]
        if pd.api.types.is_numeric_dtype(s_tr) and pd.api.types.is_numeric_dtype(s_te):
            psi, nb = numeric_psi(s_tr, s_te, n_bins, eps)
            kind, idx = "numeric(PSI)", "PSI"
            extra = {"train_median": float(s_tr.median()) if s_tr.notna().any() else np.nan,
                     "test_median": float(s_te.median()) if s_te.notna().any() else np.nan}
        else:
            psi, nb = categorical_psi(s_tr, s_te, eps)
            kind, idx = "categorical(CSI)", "CSI"
            extra = {"train_mode": str(s_tr.mode(dropna=True).iloc[0]) if s_tr.notna().any() else "",
                     "test_mode": str(s_te.mode(dropna=True).iloc[0]) if s_te.notna().any() else ""}
        rows.append({"feature": col, "kind": kind, "index": idx, "psi": psi, "band": band(psi),
                     "n_bins_used": nb, "train_missing_rate": float(s_tr.isna().mean()),
                     "test_missing_rate": float(s_te.isna().mean()), **extra})
    out = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    return out


def score_psi(train_score: pd.Series, test_score: pd.Series, n_bins: int = N_BINS,
              eps: float = EPS):
    labels, ca, cb = numeric_bins(train_score, test_score, n_bins)
    keep = (ca + cb) > 0
    psi = psi_from_counts(ca[keep], cb[keep], eps)
    bins = pd.DataFrame({"bin": np.array(labels)[keep], "train_share": ca[keep] / ca.sum(),
                         "test_share": cb[keep] / cb.sum()})
    return psi, bins


def load_scores(run_dir: Path, col: str = "u1_bag3"):
    oof = pd.read_csv(run_dir / "kaggle_oof_predictions.csv", usecols=["SK_ID_CURR", col])
    te = pd.read_csv(run_dir / "kaggle_test_predictions.csv", usecols=["SK_ID_CURR", col])
    return oof, te


def analyse(app_tr: pd.DataFrame, app_te: pd.DataFrame, oof: pd.DataFrame, te: pd.DataFrame,
            flags: pd.DataFrame | None, score_col: str = "u1_bag3", n_bins: int = N_BINS,
            eps: float = EPS):
    feats = feature_table(app_tr, app_te, n_bins, eps)

    seg = "NAME_CONTRACT_TYPE"
    o = oof.merge(app_tr[["SK_ID_CURR", seg]], on="SK_ID_CURR", how="left")
    t = te.merge(app_te[["SK_ID_CURR", seg]], on="SK_ID_CURR", how="left")
    if o[seg].isna().any() or t[seg].isna().any():
        raise ValueError("score file has SK_ID_CURR not present in the application table")
    rows, bins_all = [], []
    groups = [("all", o, t)] + [(g, o[o[seg] == g], t[t[seg] == g])
                                for g in sorted(set(o[seg]) | set(t[seg]))]
    for name, a, b in groups:
        if len(a) == 0 or len(b) == 0:
            rows.append({"segment": name, "n_train": len(a), "n_test": len(b), "psi": np.nan,
                         "band": "n/a"})
            continue
        # bins cut on the segment's own train scores
        psi, bins = score_psi(a[score_col], b[score_col], n_bins, eps)
        rows.append({"segment": name, "n_train": len(a), "n_test": len(b), "psi": psi,
                     "band": band(psi), "train_mean_score": float(a[score_col].mean()),
                     "test_mean_score": float(b[score_col].mean()),
                     "train_median_score": float(a[score_col].median()),
                     "test_median_score": float(b[score_col].median())})
        bins_all.append(bins.assign(segment=name))
    score = pd.DataFrame(rows)
    score_bins = pd.concat(bins_all, ignore_index=True) if bins_all else pd.DataFrame()

    flag_tab = pd.DataFrame()
    if flags is not None:
        fr = []
        tr_f = flags[flags["split"] == "train"]
        te_f = flags[flags["split"] == "test"]
        for c in [c for c in flags.columns if c.startswith("has_")]:
            psi, _ = categorical_psi(tr_f[c].astype(int), te_f[c].astype(int), eps)
            fr.append({"flag": c, "train_rate": float(tr_f[c].mean()),
                       "test_rate": float(te_f[c].mean()), "psi": psi, "band": band(psi)})
        flag_tab = pd.DataFrame(fr).sort_values("psi", ascending=False).reset_index(drop=True)
    return feats, score, score_bins, flag_tab


def plot(feats: pd.DataFrame, score: pd.DataFrame, flag_tab: pd.DataFrame, path: Path,
         top: int = 20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = feats.head(top).iloc[::-1]
    extra = []
    for _, r in score.iterrows():
        if np.isfinite(r["psi"]):
            extra.append((f"model score ({r['segment']})", r["psi"]))
    if len(flag_tab):
        r = flag_tab.set_index("flag")
        if "has_bureau_balance" in r.index:
            extra.append(("has_bureau_balance flag (H5)", r.loc["has_bureau_balance", "psi"]))
    names = [*(n for n, _ in extra[::-1]), *f["feature"]]
    vals = [*(v for _, v in extra[::-1]), *f["psi"]]
    colors = ["#c0504d" if v > 0.25 else "#e6a23c" if v >= 0.10 else "#4f81bd" for v in vals]
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(names) + 1.4))
    y = np.arange(len(names))
    ax.barh(y, vals, color=colors)
    ax.set_yticks(y, names, fontsize=8)
    ax.axvline(0.10, color="grey", ls="--", lw=0.8)
    ax.axvline(0.25, color="grey", ls=":", lw=0.8)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("PSI / CSI, train vs test (symlog; dashed 0.10, dotted 0.25)")
    ax.set_title(f"Train-test drift: model score, H5 flag, top-{top} raw application columns",
                 fontsize=9)
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" {v:.3f}", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default=str(U1_RUN))
    ap.add_argument("--score-col", default="u1_bag3")
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(ROOT / "results" / "findings" / "o9_psi_drift_full"))
    ap.add_argument("--n-bins", type=int, default=N_BINS)
    ap.add_argument("--eps", type=float, default=EPS)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args(argv)
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    app_tr = pd.read_csv(raw / "application_train.csv")
    app_te = pd.read_csv(raw / "application_test.csv")
    oof, te = load_scores(Path(a.run_dir), a.score_col)
    from scripts.findings.h5_shift_coverage import coverage_flags
    flags = coverage_flags(raw=raw)

    feats, score, score_bins, flag_tab = analyse(app_tr, app_te, oof, te, flags, a.score_col,
                                                 a.n_bins, a.eps)
    feats.to_csv(out / "psi_features.csv", index=False)
    feats.head(a.top).to_csv(out / "top_drift.csv", index=False)
    score.to_csv(out / "psi_score.csv", index=False)
    score_bins.to_csv(out / "score_bins.csv", index=False)
    flag_tab.to_csv(out / "psi_flags.csv", index=False)
    plot(feats, score, flag_tab, out / "fig_psi.png", a.top)

    summary = {
        "score_file_train": str(Path(a.run_dir) / "kaggle_oof_predictions.csv"),
        "score_file_test": str(Path(a.run_dir) / "kaggle_test_predictions.csv"),
        "score_col": a.score_col, "n_bins": a.n_bins, "eps": a.eps,
        "n_features": int(len(feats)),
        "band_counts": feats["band"].value_counts().to_dict(),
        "band_counts_numeric": feats[feats["index"] == "PSI"]["band"].value_counts().to_dict(),
        "band_counts_categorical": feats[feats["index"] == "CSI"]["band"].value_counts().to_dict(),
        "score_psi": {r["segment"]: r["psi"] for _, r in score.iterrows()},
        "flag_psi": {r["flag"]: r["psi"] for _, r in flag_tab.iterrows()},
        "caveat": "Train score = out-of-fold prediction of one fold model; test score = average "
                  "of 5 fold models (and 3 seeds in both). Averaging shrinks test-score variance "
                  "slightly, which itself contributes a little score PSI.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(feats.head(a.top).round(4).to_string())
    print(score.round(4).to_string())
    print(flag_tab.round(4).to_string())
    print("output:", out)


if __name__ == "__main__":
    main()
