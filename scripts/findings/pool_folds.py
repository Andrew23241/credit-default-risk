"""Pool the per-fold outputs of single-fold finding scripts into 5-fold results (analysis only).

The finding scripts S4 (s4_ebm.py), C7 (c7_perturbation_stability.py), N2 (n2_topk_curve.py),
C1 (c1_feature_corrclust.py) and N1 (n1_missingness_only.py) each run ONE outer fold of the
fixed folds (``--fold k``) and write to ``results/smoke/<stamp>_<name>/`` through
scripts/pilots/common.pilot_run_dir (smoke=True, so never an official run dir, even at
``--sample-frac 1.0``). This script reads those per-fold dirs (never writes into them) and

* when the finding saves per-row validation predictions (S4, N2, C1, N1): concatenates them
  into pooled OOF predictions (one row per applicant; every applicant appears once because
  the fixed folds partition the rows), checks that the ids are unique and, for SK_ID_CURR-
  keyed files, that each fold's ids sit in that fold of data/processed/folds.csv, then reports
  pooled AUROC with a DeLong 95% CI per arm, paired DeLong on the pooled rows for the
  finding's arm pairs, and per-fold AUROC / delta (mean, sd, sign counts) alongside;
* when it does not (C7 saves only per-fold tables): pools the flip COUNTS exactly
  (sum n_flips / sum n_eligible, Wilson 95% CI) and combines the per-fold paired flip-share
  differences by fold mean +- sd and an approximate inverse-variance (fixed-effect)
  combination with SE = (ci_high - ci_low) / (2 * 1.96). That combination treats the folds as
  independent (validation rows are disjoint; training sets overlap), so it is approximate.
  ``summary.json`` records which method was used (``pooling``).

Caveats written to summary.json: pooled OOF AUROC mixes five separately fitted models (as R1
does); DeLong CIs condition on the fitted models (no training variance).

Run selection: per fold, the newest dir (UTC-stamp order) whose run_meta ``args.sample_frac``
equals ``--sample-frac`` and that has the finding's completion files; all of ``--folds`` must be
present, share one folds_sha256 and agree on every arg except fold / n_jobs (else error).
Alternatively pass the dirs explicitly with ``--run-dirs`` (fold read from run_meta).

Usage:
  .venv/Scripts/python.exe scripts/findings/pool_folds.py --finding n2            # full, folds 1-5
  .venv/Scripts/python.exe scripts/findings/pool_folds.py --finding c1 --sample-frac 0.02 --folds 1 2
Writes results/findings/<finding>_full_pooled/ (sample_frac 1.0) or
results/smoke/<stamp>_pool_<finding>_frac<f>/ (other fractions). Refuses a non-empty --out.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import _delong_components, delong_test  # noqa: E402

SMOKE = ROOT / "results" / "smoke"
FINDINGS_OUT = ROOT / "results" / "findings"
FOLDS_CSV = ROOT / "data" / "processed" / "folds.csv"
Z975 = 1.959963984540054
IGNORED_ARGS = {"fold", "n_jobs"}

# Per finding: run-dir glob, completion files, how per-row predictions are stored.
FINDINGS: dict[str, dict] = {
    "s4": {"glob": "*_pilot_s4_ebm", "required": ["summary.json", "valid_predictions.npz"],
           "kind": "npz", "file": "valid_predictions.npz", "id": "sk_id_curr", "y": "y",
           "reference": "free_lgbm",
           "pairs": [("ebm_top50", "free_lgbm"), ("ebm_top50", "lgbm_top50"),
                     ("lgbm_top50", "free_lgbm"), ("gam_top50", "free_lgbm"),
                     ("ebm_top50", "gam_top50")]},
    "n2": {"glob": "*_pilot_n2_topk_curve", "required": ["summary.json", "valid_predictions.csv"],
           "kind": "csv", "file": "valid_predictions.csv", "id": "SK_ID_CURR", "y": "TARGET",
           "reference": "max_lgbm_topk", "pairs": "each_vs_reference+woe_vs_lgbm"},
    "c1": {"glob": "*_pilot_c1_feature_corrclust", "required": ["summary.json", "oof"],
           "kind": "oof_dir", "id": "SK_ID_CURR", "y": "TARGET",
           "reference": "lightgbm_e2_full", "pairs": "each_vs_reference"},
    "n1": {"glob": "*_pilot_findings_n1_missingness_only",
           "required": ["summary.json", "valid_predictions.csv"],
           "kind": "csv", "file": "valid_predictions.csv", "id": "row", "y": "TARGET",
           "reference": "baseline",
           "pairs": [("miss_ind", "baseline"), ("miss_ind_no_ext", "baseline"),
                     ("miss_count", "baseline"), ("miss_count_lgbm", "baseline"),
                     ("miss_ind", "miss_count"), ("miss_ind", "miss_ind_no_ext")]},
    "c7": {"glob": "*_pilot_c7_perturbation_stability",
           "required": ["summary.json", "c7_stability_by_perturbation.csv",
                        "c7_paired_flip_diff.csv"],
           "kind": "tables"},
}


# ----------------------------------------------------------------------------- run selection
def _meta(d: Path) -> dict:
    return json.loads((d / "run_meta.json").read_text(encoding="utf-8"))


def find_fold_dirs(finding: str, smoke_dir: Path = SMOKE, sample_frac: float = 1.0,
                   folds=(1, 2, 3, 4, 5)) -> dict[int, Path]:
    """Newest complete run dir per requested fold with args.sample_frac == sample_frac."""
    spec = FINDINGS[finding]
    out: dict[int, Path] = {}
    for d in sorted(Path(smoke_dir).glob(spec["glob"])):  # UTC stamp prefix -> newest last
        if not (d / "run_meta.json").exists() or not all((d / r).exists() for r in spec["required"]):
            continue
        args = _meta(d).get("args", {})
        if float(args.get("sample_frac", -1)) != float(sample_frac):
            continue
        fold = int(args.get("fold", -1))
        if fold in folds:
            out[fold] = d
    missing = sorted(set(folds) - set(out))
    if missing:
        raise FileNotFoundError(f"{finding}: no complete run with sample_frac={sample_frac} "
                                f"for fold(s) {missing} under {smoke_dir}")
    return dict(sorted(out.items()))


def dirs_from_list(run_dirs) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for d in map(Path, run_dirs):
        fold = int(_meta(d)["args"]["fold"])
        if fold in out:
            raise ValueError(f"two run dirs for fold {fold}: {out[fold]} and {d}")
        out[fold] = d
    return dict(sorted(out.items()))


def check_consistency(fold_dirs: dict[int, Path]) -> dict:
    """All runs share folds_sha256, sample_frac and every arg except fold / n_jobs."""
    metas = {f: _meta(d) for f, d in fold_dirs.items()}
    shas = {m.get("folds_sha256") for m in metas.values()}
    if len(shas) != 1:
        raise ValueError(f"per-fold runs disagree on folds_sha256: {shas}")
    ref_fold = min(metas)
    ref = {k: v for k, v in metas[ref_fold].get("args", {}).items() if k not in IGNORED_ARGS}
    for f, m in metas.items():
        other = {k: v for k, v in m.get("args", {}).items() if k not in IGNORED_ARGS}
        if other != ref:
            diff = sorted(k for k in set(ref) | set(other) if ref.get(k) != other.get(k))
            raise ValueError(f"fold {f} args differ from fold {ref_fold} on {diff}")
    return {"folds_sha256": shas.pop(), "args": ref}


# ----------------------------------------------------------------------------- loading
def load_fold_predictions(finding: str, d: Path) -> pd.DataFrame:
    """One fold's per-row validation predictions: columns id, y, <arm>..."""
    spec = FINDINGS[finding]
    if spec["kind"] == "npz":
        z = np.load(d / spec["file"], allow_pickle=False)
        cols = {"id": z[spec["id"]], "y": z[spec["y"]]}
        cols.update({k: z[k] for k in z.files if k not in (spec["id"], spec["y"])})
        return pd.DataFrame(cols)
    if spec["kind"] == "csv":
        t = pd.read_csv(d / spec["file"])
        if finding == "n2":
            # Honest per-fold k: k_star_inner was chosen on the fold's inner holdout (outer-train
            # rows only), so pooling lgbm_top{k_star} across folds is a cross-fitted arm.
            k_star = json.loads((d / "summary.json").read_text(encoding="utf-8")).get("k_star_inner")
            if k_star is not None and f"lgbm_top{int(k_star)}" in t.columns:
                t["lgbm_k_star_inner"] = t[f"lgbm_top{int(k_star)}"]
        return t.rename(columns={spec["id"]: "id", spec["y"]: "y"})
    if spec["kind"] == "oof_dir":
        merged = None
        for p in sorted((d / "oof").glob("*.csv")):
            t = pd.read_csv(p)[[spec["id"], spec["y"], "PREDICTION"]]
            t = t.rename(columns={spec["id"]: "id", spec["y"]: "y", "PREDICTION": p.stem})
            if merged is None:
                merged = t
            else:
                m = merged.merge(t, on="id", how="outer", suffixes=("", "_r"), validate="1:1")
                if m["y_r"].isna().any() or m["y"].isna().any() or (m["y"] != m["y_r"]).any():
                    raise ValueError(f"{p}: ids/labels differ between oof files in {d}")
                merged = m.drop(columns="y_r")
        if merged is None:
            raise FileNotFoundError(f"no oof/*.csv in {d}")
        return merged
    raise ValueError(f"{finding} has no per-row predictions")


def pool_predictions(finding: str, fold_dirs: dict[int, Path],
                     folds_csv: Path | None = FOLDS_CSV) -> pd.DataFrame:
    frames = []
    for fold, d in fold_dirs.items():
        t = load_fold_predictions(finding, d)
        t.insert(0, "fold", fold)
        frames.append(t)
    arm_sets = [set(t.columns) for t in frames]
    if any(s != arm_sets[0] for s in arm_sets):
        raise ValueError(f"arms differ between folds: {[sorted(s) for s in arm_sets]}")
    pooled = pd.concat(frames, ignore_index=True)
    if pooled["id"].duplicated().any():
        raise ValueError(f"{int(pooled['id'].duplicated().sum())} ids appear in more than one fold")
    if pooled.drop(columns=["id", "fold"]).isna().any().any():
        raise ValueError("missing predictions in pooled frame")
    if FINDINGS[finding]["id"].lower() == "sk_id_curr" and folds_csv is not None \
            and Path(folds_csv).exists():
        assign = pd.read_csv(folds_csv).set_index("SK_ID_CURR")["fold"]
        got = assign.reindex(pooled["id"].to_numpy()).to_numpy()
        if np.isnan(got.astype(float)).any() or (got != pooled["fold"].to_numpy()).any():
            raise ValueError("pooled rows do not match their fold in folds.csv")
    if folds_csv is not None and Path(folds_csv).exists() and len(fold_dirs) == 5:
        n_expected = len(pd.read_csv(folds_csv, usecols=["SK_ID_CURR"]))
        frac = float(_meta(next(iter(fold_dirs.values()))).get("args", {}).get("sample_frac", 0))
        if frac == 1.0 and len(pooled) != n_expected:
            raise ValueError(f"5-fold full pool has {len(pooled)} rows, folds.csv has {n_expected}")
    return pooled


# ----------------------------------------------------------------------------- statistics
def single_auc_ci(y, p) -> dict:
    aucs, cov = _delong_components(np.asarray(y), np.asarray(p, dtype=np.float64)[None, :])
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    a = float(aucs[0])
    return {"auroc": a, "se": se, "ci_low": a - Z975 * se, "ci_high": a + Z975 * se}


def resolve_pairs(finding: str, arms: list[str]) -> tuple[str, list[tuple[str, str]]]:
    spec = FINDINGS[finding]
    ref = spec["reference"]
    if ref == "max_lgbm_topk":
        topk = [a for a in arms if a.startswith("lgbm_top")]
        ref = max(topk, key=lambda a: int(a.removeprefix("lgbm_top")))
    pairs = spec["pairs"]
    if isinstance(pairs, str):
        out = [(a, ref) for a in arms if a != ref]
        if "woe_vs_lgbm" in pairs:
            for a in arms:
                if a.startswith("woe_oof_top"):
                    twin = "lgbm_top" + a.removeprefix("woe_oof_top")
                    if twin in arms:
                        out.append((a, twin))
        pairs = out
    return ref, [(a, b) for a, b in pairs if a in arms and b in arms]


def pooled_tables(finding: str, pooled: pd.DataFrame):
    arms = [c for c in pooled.columns if c not in ("fold", "id", "y")]
    ref, pairs = resolve_pairs(finding, arms)
    y = pooled["y"].to_numpy().astype(int)
    folds = sorted(pooled["fold"].unique())

    per_fold = []
    for f in folds:
        g = pooled[pooled["fold"] == f]
        for a in arms:
            per_fold.append({"fold": f, "arm": a, "n": len(g), "n_pos": int(g["y"].sum()),
                             **single_auc_ci(g["y"].to_numpy(), g[a].to_numpy())})
    per_fold = pd.DataFrame(per_fold)

    arm_rows = []
    for a in arms:
        pf = per_fold.loc[per_fold["arm"] == a, "auroc"]
        arm_rows.append({"arm": a, "n": len(pooled), "n_pos": int(y.sum()),
                         **{f"pooled_{k}": v for k, v in single_auc_ci(y, pooled[a]).items()},
                         "fold_mean_auroc": pf.mean(),
                         "fold_sd_auroc": pf.std(ddof=1) if len(pf) > 1 else np.nan,
                         "fold_min_auroc": pf.min(), "fold_max_auroc": pf.max()})
    arm_tab = pd.DataFrame(arm_rows)

    pair_rows = []
    for a, b in pairs:
        r = delong_test(y, pooled[a], pooled[b])
        fold_d, n_pos_sig, n_neg_sig = [], 0, 0
        for f in folds:
            g = pooled[pooled["fold"] == f]
            rf = delong_test(g["y"].to_numpy(), g[a], g[b])
            fold_d.append(rf["delta"])
            n_pos_sig += rf["p"] < 0.05 and rf["delta"] > 0
            n_neg_sig += rf["p"] < 0.05 and rf["delta"] < 0
        fd = np.asarray(fold_d)
        pair_rows.append({"arm": a, "vs": b, "pooled_auroc_arm": r["auc1"],
                          "pooled_auroc_vs": r["auc2"], "pooled_delta": r["delta"],
                          "pooled_se": r["se"], "pooled_ci_low": r["ci_low"],
                          "pooled_ci_high": r["ci_high"], "pooled_z": r["z"], "pooled_p": r["p"],
                          "fold_mean_delta": fd.mean(),
                          "fold_sd_delta": fd.std(ddof=1) if len(fd) > 1 else np.nan,
                          "folds_delta_positive": int((fd > 0).sum()),
                          "folds_sig_positive": int(n_pos_sig),
                          "folds_sig_negative": int(n_neg_sig), "n_folds": len(fd)})
    return ref, arm_tab, pd.DataFrame(pair_rows), per_fold


def wilson(k: float, n: float) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + Z975 ** 2 / n
    c = (p + Z975 ** 2 / (2 * n)) / den
    h = Z975 * np.sqrt(p * (1 - p) / n + Z975 ** 2 / (4 * n * n)) / den
    return c - h, c + h


def pool_c7(fold_dirs: dict[int, Path]):
    """C7 has no per-row predictions: pool flip counts and combine paired diffs (approx.)."""
    stab, diff = [], []
    for fold, d in fold_dirs.items():
        s = pd.read_csv(d / "c7_stability_by_perturbation.csv"); s.insert(0, "fold", fold)
        p = pd.read_csv(d / "c7_paired_flip_diff.csv"); p.insert(0, "fold", fold)
        stab.append(s); diff.append(p)
    stab, diff = pd.concat(stab, ignore_index=True), pd.concat(diff, ignore_index=True)

    rows = []
    for (model, pert), g in stab.groupby(["model", "perturbation"], sort=False):
        k, n = float(g["n_flips"].sum()), float(g["n_eligible"].sum())
        lo, hi = wilson(k, n)
        rows.append({"model": model, "perturbation": pert, "n_folds": g["fold"].nunique(),
                     "n_flips": int(k), "n_eligible": int(n), "pooled_flip_share": k / n,
                     "wilson_ci_low": lo, "wilson_ci_high": hi,
                     "fold_mean_flip_share": g["flip_share"].mean(),
                     "fold_sd_flip_share": g["flip_share"].std(ddof=1) if len(g) > 1 else np.nan,
                     "fold_mean_abs_dpd": g["mean_abs_dpd"].mean()})
    flips = pd.DataFrame(rows)

    rows = []
    for (pert, a, b), g in diff.groupby(["perturbation", "model_a", "model_b"], sort=False):
        se = (g["ci_high"] - g["ci_low"]) / (2 * Z975)
        w = 1.0 / se.pow(2)
        fe = float((w * g["diff"]).sum() / w.sum()) if np.isfinite(w).all() else np.nan
        fe_se = float(np.sqrt(1.0 / w.sum())) if np.isfinite(w).all() else np.nan
        rows.append({"perturbation": pert, "model_a": a, "model_b": b, "n_folds": len(g),
                     "fold_mean_diff": g["diff"].mean(),
                     "fold_sd_diff": g["diff"].std(ddof=1) if len(g) > 1 else np.nan,
                     "folds_ci_excludes_0_negative": int((g["ci_high"] < 0).sum()),
                     "folds_ci_excludes_0_positive": int((g["ci_low"] > 0).sum()),
                     "fe_diff_approx": fe, "fe_se_approx": fe_se,
                     "fe_ci_low_approx": fe - Z975 * fe_se, "fe_ci_high_approx": fe + Z975 * fe_se,
                     "fe_p_approx": float(2 * norm.sf(abs(fe / fe_se))) if fe_se > 0 else np.nan})
    return flips, pd.DataFrame(rows), stab, diff


# ----------------------------------------------------------------------------- main
def default_out(finding: str, sample_frac: float) -> Path:
    if sample_frac == 1.0:
        return FINDINGS_OUT / f"{finding}_full_pooled"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return SMOKE / f"{stamp}_pool_{finding}_frac{sample_frac}"


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--finding", required=True, choices=sorted(FINDINGS))
    ap.add_argument("--sample-frac", type=float, default=1.0)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--run-dirs", nargs="+", default=None,
                    help="explicit per-fold dirs (overrides the search)")
    ap.add_argument("--smoke-dir", default=str(SMOKE))
    ap.add_argument("--folds-csv", default=str(FOLDS_CSV))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()

    fold_dirs = (dirs_from_list(a.run_dirs) if a.run_dirs else
                 find_fold_dirs(a.finding, Path(a.smoke_dir), a.sample_frac, tuple(a.folds)))
    consistency = check_consistency(fold_dirs)
    out = Path(a.out) if a.out else default_out(a.finding, a.sample_frac)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)

    summary = {"finding": a.finding, "sample_frac": a.sample_frac,
               "folds": sorted(fold_dirs), "run_dirs": {str(f): _rel(d) for f, d in fold_dirs.items()},
               "folds_sha256": consistency["folds_sha256"], "per_fold_args": consistency["args"],
               "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if FINDINGS[a.finding]["kind"] == "tables":
        flips, diffs, stab, diff = pool_c7(fold_dirs)
        flips.to_csv(out / "pooled_flip_shares.csv", index=False)
        diffs.to_csv(out / "pooled_paired_flip_diff.csv", index=False)
        stab.to_csv(out / "per_fold_stability.csv", index=False)
        diff.to_csv(out / "per_fold_paired_flip_diff.csv", index=False)
        summary["pooling"] = ("counts pooled exactly (sum n_flips / sum n_eligible, Wilson CI); "
                              "paired model differences: fold mean +- sd and approximate "
                              "fixed-effect combination (SE from per-fold CIs). No per-row "
                              "predictions are saved by this finding, so no pooled DeLong.")
        summary["caveats"] = ["fixed-effect combination treats folds as independent "
                              "(training sets overlap): approximate",
                              "the approval cutoff is set per fold (approval_rate quantile "
                              "on that fold's validation rows)"]
        summary["headline"] = diffs.to_dict(orient="records")
    else:
        pooled = pool_predictions(a.finding, fold_dirs,
                                  Path(a.folds_csv) if a.folds_csv else None)
        ref, arm_tab, pair_tab, per_fold = pooled_tables(a.finding, pooled)
        pooled.rename(columns={"id": FINDINGS[a.finding]["id"], "y": "TARGET"}).to_csv(
            out / "pooled_oof_predictions.csv", index=False)
        arm_tab.to_csv(out / "pooled_arms.csv", index=False)
        pair_tab.to_csv(out / "pooled_delong.csv", index=False)
        per_fold.to_csv(out / "per_fold_auroc.csv", index=False)
        summary["pooling"] = ("per-row validation predictions concatenated into pooled OOF; "
                              "pooled AUROC with DeLong CI and paired DeLong on pooled rows")
        summary["reference_arm"] = ref
        if a.finding == "n2":
            summary["k_star_inner_per_fold"] = {
                str(f): json.loads((d / "summary.json").read_text(encoding="utf-8")).get("k_star_inner")
                for f, d in fold_dirs.items()}
        summary["n_rows"] = int(len(pooled))
        summary["n_pos"] = int(pooled["y"].sum())
        summary["caveats"] = ["pooled OOF AUROC mixes five separately fitted models",
                              "DeLong CIs condition on the fitted models (no training variance)"]
        summary["arms"] = arm_tab[["arm", "pooled_auroc", "pooled_ci_low", "pooled_ci_high",
                                   "fold_mean_auroc", "fold_sd_auroc"]].to_dict(orient="records")
        summary["pairs"] = pair_tab[["arm", "vs", "pooled_delta", "pooled_ci_low",
                                     "pooled_ci_high", "pooled_p", "fold_mean_delta",
                                     "fold_sd_delta", "folds_sig_positive",
                                     "folds_sig_negative"]].to_dict(orient="records")
    if len(fold_dirs) < 5:
        summary["caveats"].append(f"only folds {sorted(fold_dirs)} pooled: not a 5-fold result")
    if a.sample_frac < 1.0:
        summary["caveats"].append(f"sample_frac={a.sample_frac}: smoke/pilot, not a full result")
    summary["seconds"] = time.perf_counter() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("finding", "folds", "pooling")}, indent=2))
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
