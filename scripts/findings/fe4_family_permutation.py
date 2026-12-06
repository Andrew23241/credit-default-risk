"""FE4: feature-family permutation importance for the final U1 model (inference only).

Question: which feature FAMILIES (application raw, derived application ratios, EXT_SOURCE,
target encodings, neighbours, bureau, previous applications, installments, POS, credit
card, external macro/wage data, missingness indicators) does the final U1 LightGBM rely on,
and how much does per-column importance understate a correlated family?

Protocol (no refit; every number is on outer-validation rows the pipeline never saw):
  * For each fixed outer fold k (data/processed/folds.csv via get_folds) and each seed in
    --seeds (default 42), load the SAVED pipeline
    results/runs/20261205T174713Z_predict_kaggle_u1/pipelines/u1_seed{s}_fold{k}.joblib,
    rebuild the raw validation rows of fold k exactly as predict_kaggle does
    (load_application -> add_external_features -> _features) and transform them with the
    fitted ``pipeline.features_`` (outer-train encoder/preprocessor maps).
  * Baseline AUROC per fold is checked against the saved OOF column u1_seed{s}
    (kaggle_oof_predictions.csv): AUROC difference and max |probability difference|.
  * Families are assigned from the encoded/selected feature names (``assign_family``;
    the mapping is written to family_map.csv). Columns are handled by POSITION.
  * Joint permutation: one random row permutation applied to ALL columns of a family at
    once (rows of the family block move together, so within-family dependence is kept and
    the family's link to the label and to other families is broken). The observed mask is
    permuted with the same rows. AUROC drop = baseline - permuted, --repeats permutations
    per (fold, seed). Reported mean and sd over all fold x repeat cells, plus the sd of
    the per-fold means.
  * Joint vs sum: for the families in --single-families every member column is also
    permuted alone (same repeats); the gap = joint drop - sum of single-column drops.
    A positive gap means per-column importance understates the family (shared/redundant
    signal: permuting one member leaves its correlated siblings to carry the signal).

Caveats: permutation creates off-manifold rows (e.g. an is_missing_X flag that disagrees
with X); drops are model-reliance measures on this fitted model, not causal effects.

Run (full data, inference only, ~writes results/findings/fe4_family_permutation_full/):
    .venv/Scripts/python.exe scripts/findings/fe4_family_permutation.py
Smoke: ... --sample-frac 0.02 --repeats 1 --folds 1 --out-root results/smoke
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

U1_RUN = ROOT / "results" / "runs" / "20261205T174713Z_predict_kaggle_u1"
OUT_ROOT = ROOT / "results" / "findings" / "fe4_family_permutation_full"
FIGURE = ROOT / "report" / "latex" / "figures" / "fig_family_importance.png"

FAMILY_ORDER = [
    "is_missing", "target_encoding", "neighbors", "ext_source", "external", "bureau",
    "previous", "installment", "pos", "credit_card", "categorical_freq_ordinal",
    "app_derived", "app_raw",
]
FAMILY_LABELS = {
    "is_missing": "Missingness indicators (is_missing_*)",
    "target_encoding": "Target encodings (__target_mean)",
    "neighbors": "Neighbour target mean (neighbors_*)",
    "ext_source": "EXT_SOURCE family",
    "external": "External macro / wage data (ext_*)",
    "bureau": "Bureau (bureau_*)",
    "previous": "Previous applications (previous_*)",
    "installment": "Installments (installment_*)",
    "pos": "POS cash balance (pos_*)",
    "credit_card": "Credit card (card_*)",
    "categorical_freq_ordinal": "Categorical frequency / ordinal",
    "app_derived": "Application ratios / transforms",
    "app_raw": "Application raw columns",
}
DEFAULT_SINGLE_FAMILIES = ("ext_source", "target_encoding", "external")

# External-data columns as defined in src/run_experiments.py (ext_* minus the EXT_SOURCE
# derived ext_source_* columns, plus the four named interaction columns).
EXTERNAL_NAMED = {"applicant_income_to_ext_occ_ratio", "ext_source_mean_x_occ_wage_ratio",
                  "net_disposable_income_after_col", "annuity_to_net_disposable_income"}
APP_DERIVED_NAMED = {"annuity_to_income", "credit_to_income", "CREDIT_ANNUITY_RATIO",
                     "downpayment_gap", "annuity_to_max_installment", "days_employed_to_birth",
                     "is_unemployed_pensioner"}


def assign_family(name: str) -> str:
    """Family of one encoded/selected feature name (first matching rule wins)."""
    n = str(name)
    if n.startswith("is_missing_"):
        return "is_missing"
    if n.endswith("__target_mean"):
        return "target_encoding"
    if n.startswith("neighbors_"):
        return "neighbors"
    if n in EXTERNAL_NAMED or re.match(r"^ext2?_(?!source_)", n):
        return "external"
    if n.startswith(("EXT_SOURCE_", "ext_source_")):
        return "ext_source"
    if n.startswith("bureau_"):
        return "bureau"
    if n.startswith("previous_"):
        return "previous"
    if n.startswith("installment_"):
        return "installment"
    if n.startswith("pos_"):
        return "pos"
    if n.startswith("card_"):
        return "credit_card"
    if n.endswith(("__frequency", "__ordinal")):
        return "categorical_freq_ordinal"
    if (n in APP_DERIVED_NAMED or n.startswith("implicit_interest_")
            or re.search(r"__(log1p|years|months|group_mean|group_diff|standardized)$", n)):
        return "app_derived"
    return "app_raw"


def family_map(names) -> pd.DataFrame:
    fam = [assign_family(n) for n in names]
    return pd.DataFrame({"position": np.arange(len(names)), "feature": list(names), "family": fam})


def auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(y), np.asarray(s, dtype=np.float64)))


def permutation_drops(score_fn, X, mask, y, groups: dict, repeats: int, rng, base=None):
    """AUROC drop per group when the group's columns are permuted jointly.

    ``groups`` maps a label to column positions. Returns (rows, base_auroc). The work
    matrices are restored after every group, so one copy of X/mask is kept.
    """
    X = np.asarray(X)
    mask = None if mask is None else np.asarray(mask)
    base = auroc(y, score_fn(X, mask)) if base is None else base
    Xw = X.copy()
    Mw = None if mask is None else mask.copy()
    rows = []
    n = len(X)
    for label, cols in groups.items():
        cols = np.asarray(cols, dtype=np.int64)
        if cols.size == 0:
            continue
        for r in range(repeats):
            perm = rng.permutation(n)
            Xw[:, cols] = X[np.ix_(perm, cols)]
            if Mw is not None:
                Mw[:, cols] = mask[np.ix_(perm, cols)]
            a = auroc(y, score_fn(Xw, Mw))
            rows.append({"group": label, "repeat": r, "n_columns": int(cols.size),
                         "auroc_permuted": a, "auroc_drop": base - a})
            Xw[:, cols] = X[:, cols]
            if Mw is not None:
                Mw[:, cols] = mask[:, cols]
    return rows, base


def summarise(drops: pd.DataFrame, key: str) -> pd.DataFrame:
    g = drops.groupby(key)
    fold_means = drops.groupby([key, "fold"])["auroc_drop"].mean().groupby(level=0)
    out = pd.DataFrame({
        "n_columns": g["n_columns"].first(),
        "drop_mean": g["auroc_drop"].mean(),
        "drop_sd": g["auroc_drop"].std(ddof=1),
        "drop_sd_of_fold_means": fold_means.std(ddof=1),
        "drop_min": g["auroc_drop"].min(),
        "drop_max": g["auroc_drop"].max(),
        "n_cells": g["auroc_drop"].size(),
    })
    return out.sort_values("drop_mean", ascending=False).reset_index()


def joint_vs_sum(family_drops: pd.DataFrame, single_drops: pd.DataFrame) -> pd.DataFrame:
    """Per (seed, fold): joint family drop vs sum of its single-column drops (repeat means)."""
    if single_drops.empty:
        return pd.DataFrame()
    joint = family_drops.groupby(["family", "seed", "fold"])["auroc_drop"].mean()
    singles = (single_drops.groupby(["family", "seed", "fold", "position"])["auroc_drop"].mean()
               .groupby(level=[0, 1, 2]))
    per = pd.DataFrame({"joint_drop": joint.reindex(singles.sum().index),
                        "sum_single_drops": singles.sum(),
                        "max_single_drop": singles.max(),
                        "n_columns": singles.size()}).reset_index()
    per["gap_joint_minus_sum"] = per["joint_drop"] - per["sum_single_drops"]
    per["ratio_joint_to_max_single"] = per["joint_drop"] / per["max_single_drop"].where(
        per["max_single_drop"] > 0)
    return per


def plot_family(summary: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = summary.iloc[::-1]
    labels = [f"{FAMILY_LABELS.get(f, f)}  [{c}]" for f, c in zip(data["family"], data["n_columns"])]
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(data) + 1.3))
    ax.barh(labels, data["drop_mean"], xerr=data["drop_sd"], color="#257de0", height=0.62,
            error_kw={"ecolor": "#444444", "elinewidth": 1, "capsize": 2})
    ax.axvline(0, color="#888888", linewidth=0.8)
    ax.set_xlabel("AUROC drop when the family is permuted jointly (mean ± sd)")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- data I/O
def load_frame(sample_frac=1.0):
    from src.data_loader import load_application
    from src.external_data import add_external_features
    return add_external_features(load_application(sample_frac=sample_frac))


def default_splits(frame):
    from src.folds import get_folds
    return get_folds(frame, frame["TARGET"].to_numpy())


def default_loader(path, n_jobs):
    from src.posthoc_full import load_pipeline
    return load_pipeline(path, n_jobs=n_jobs)


def default_features(frame):
    from src.predict_kaggle import _features
    return _features(frame)


def run(seeds=(42,), folds=(1, 2, 3, 4, 5), repeats=3, single_families=DEFAULT_SINGLE_FAMILIES,
        sample_frac=1.0, n_jobs=4, seed=42, run_dir=U1_RUN, out_dir=None, figure=FIGURE,
        frame=None, splits=None, loader=default_loader, features_fn=default_features):
    started = time.perf_counter()
    run_dir = Path(run_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(out_dir) if out_dir else OUT_ROOT / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    if frame is None:
        frame = load_frame(sample_frac)
    if splits is None:
        splits = default_splits(frame)
    y_all = frame["TARGET"].to_numpy().astype(int)
    oof = pd.read_csv(run_dir / "kaggle_oof_predictions.csv").set_index("SK_ID_CURR")
    X_frame_all = features_fn(frame)
    rng = np.random.default_rng(seed)
    fam_rows, single_rows, parity_rows, maps = [], [], [], {}
    for s in seeds:
        col = f"u1_seed{s}"
        for k in folds:
            t0 = time.perf_counter()
            _, valid = splits[k - 1]
            pipeline = loader(run_dir / "pipelines" / f"u1_seed{s}_fold{k}.joblib", n_jobs)
            X, mask = pipeline.features_.transform(X_frame_all.iloc[valid])
            X = np.asarray(X, dtype=np.float32)
            names = list(pipeline.features_.selected_feature_names_)
            fmap = family_map(names)
            maps[(s, k)] = fmap
            y = y_all[valid]

            def score(Xm, Mm, _p=pipeline):
                return np.asarray(_p.predict_proba_matrix(Xm, Mm))[:, 1]

            p_base = score(X, mask)
            base = auroc(y, p_base)
            ids = frame["SK_ID_CURR"].to_numpy()[valid]
            saved = oof[col].reindex(ids).to_numpy(dtype=np.float64)
            ok = np.isfinite(saved)
            parity_rows.append({
                "seed": s, "fold": k, "n_valid": int(len(valid)),
                "auroc_recomputed": base,
                "auroc_saved_oof": auroc(y[ok], saved[ok]) if ok.all() and len(set(y)) > 1 else np.nan,
                "max_abs_prob_diff": float(np.max(np.abs(saved[ok] - p_base[ok]))) if ok.any() else np.nan,
                "n_missing_in_oof": int((~ok).sum())})
            parity_rows[-1]["auroc_diff"] = parity_rows[-1]["auroc_recomputed"] - parity_rows[-1]["auroc_saved_oof"]
            groups = {f: fmap.loc[fmap["family"] == f, "position"].to_numpy() for f in FAMILY_ORDER}
            rows, _ = permutation_drops(score, X, mask, y, groups, repeats, rng, base=base)
            for r in rows:
                fam_rows.append({"seed": s, "fold": k, "family": r.pop("group"), "auroc_base": base, **r})
            for f in single_families:
                members = fmap.loc[fmap["family"] == f, "position"].to_numpy()
                sg = {int(p): [int(p)] for p in members}
                rows, _ = permutation_drops(score, X, mask, y, sg, repeats, rng, base=base)
                for r in rows:
                    pos = r.pop("group")
                    single_rows.append({"seed": s, "fold": k, "family": f, "position": pos,
                                        "feature": names[pos], "auroc_base": base, **r})
            print(f"seed {s} fold {k}: base AUROC {base:.6f} (saved {parity_rows[-1]['auroc_saved_oof']:.6f}),"
                  f" {time.perf_counter() - t0:.0f}s", flush=True)
            del pipeline, X, mask
    # family mapping must be identical across fold pipelines
    first = next(iter(maps.values()))
    same_map = all(m[["feature", "family"]].equals(first[["feature", "family"]]) for m in maps.values())
    fam = pd.DataFrame(fam_rows)
    singles = pd.DataFrame(single_rows)
    parity = pd.DataFrame(parity_rows)
    fsum = summarise(fam, "family")
    jvs = joint_vs_sum(fam, singles)
    jvs_summary = pd.DataFrame()
    if not jvs.empty:
        jvs_summary = jvs.groupby("family").agg(
            n_columns=("n_columns", "first"), joint_drop_mean=("joint_drop", "mean"),
            sum_single_drops_mean=("sum_single_drops", "mean"),
            max_single_drop_mean=("max_single_drop", "mean"),
            gap_joint_minus_sum_mean=("gap_joint_minus_sum", "mean"),
            gap_joint_minus_sum_sd=("gap_joint_minus_sum", "std"),
            n_folds=("fold", "size")).reset_index()
        top = (singles.groupby(["family", "feature"])["auroc_drop"].mean().reset_index()
               .sort_values(["family", "auroc_drop"], ascending=[True, False]))
        top.to_csv(out_dir / "fe4_single_column_summary.csv", index=False)
    first.assign(family_label=first["family"].map(FAMILY_LABELS)).to_csv(out_dir / "fe4_family_map.csv", index=False)
    first.groupby("family").size().rename("n_columns").reindex(FAMILY_ORDER).fillna(0).astype(int) \
        .reset_index().to_csv(out_dir / "fe4_family_sizes.csv", index=False)
    fam.to_csv(out_dir / "fe4_family_drops_by_fold.csv", index=False)
    fsum.to_csv(out_dir / "fe4_family_importance.csv", index=False)
    singles.to_csv(out_dir / "fe4_single_column_drops.csv", index=False)
    jvs.to_csv(out_dir / "fe4_joint_vs_sum_by_fold.csv", index=False)
    jvs_summary.to_csv(out_dir / "fe4_joint_vs_sum.csv", index=False)
    parity.to_csv(out_dir / "fe4_parity.csv", index=False)
    if figure:
        plot_family(fsum, Path(figure))
    summary = {
        "out_dir": out_dir.as_posix(), "u1_run": run_dir.as_posix(), "seeds": list(seeds),
        "folds": list(folds), "repeats": repeats, "sample_frac": sample_frac,
        "single_families": list(single_families), "permutation_seed": seed,
        "family_map_identical_across_folds": bool(same_map),
        "n_features": int(len(first)),
        "parity_max_abs_auroc_diff": float(parity["auroc_diff"].abs().max()),
        "parity_max_abs_prob_diff": float(parity["max_abs_prob_diff"].max()),
        "family_importance": fsum.to_dict(orient="records"),
        "joint_vs_sum": jvs_summary.to_dict(orient="records"),
        "figure": str(figure) if figure else None,
        "seconds": time.perf_counter() - started,
        "notes": ["Inference only on saved U1 pipelines; no refit.",
                  "Drops: baseline fold AUROC minus AUROC with the family's columns permuted "
                  "jointly (one row permutation, observed mask permuted alongside).",
                  "drop_sd is over all fold x repeat cells; drop_sd_of_fold_means over folds.",
                  "ext_source_* (EXT_SOURCE-derived) are in the EXT_SOURCE family; "
                  "ext_source_mean_x_occ_wage_ratio follows src/run_experiments.py and is external.",
                  "annuity_to_max_installment (application annuity / installment max due) is "
                  "counted as app_derived; implicit_interest_* are application-derived."],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"FE4 done in {summary['seconds']:.0f}s -> {out_dir}")
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--single-families", nargs="*", default=list(DEFAULT_SINGLE_FAMILIES))
    p.add_argument("--sample-frac", type=float, default=1.0)
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=42, help="permutation RNG seed")
    p.add_argument("--out-root", default=None, help="parent dir (default results/findings/fe4_family_permutation_full)")
    p.add_argument("--no-figure", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.n_jobs > 4:
        raise SystemExit("--n-jobs must be <= 4")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    smoke = a.sample_frac < 1.0
    root = Path(a.out_root) if a.out_root else (ROOT / "results" / "smoke" if smoke else OUT_ROOT)
    out_dir = root / (f"{stamp}_fe4_family_permutation" if a.out_root or smoke else stamp)
    figure = None if (a.no_figure or smoke) else FIGURE
    return run(seeds=a.seeds, folds=a.folds, repeats=a.repeats, single_families=a.single_families,
               sample_frac=a.sample_frac, n_jobs=a.n_jobs, seed=a.seed, out_dir=out_dir, figure=figure)


if __name__ == "__main__":
    main()
