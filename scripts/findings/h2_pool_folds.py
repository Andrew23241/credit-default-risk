"""H2 full data: pool the five per-fold outputs of h2_imbalance_calibration.py (analysis only).

Reads, never writes, the per-fold run dirs ``results/smoke/*_pilot_h2_imbalance_calibration``
whose ``run_meta.json`` has ``args.sample_frac == 1.0``; the newest run per fold is used, and
folds 1-5 must all be present with one ``folds_sha256``.

The per-fold script does not save per-row validation predictions, so pooled OOF AUROC and a
pooled DeLong test cannot be computed. Instead, per arm and metric: fold mean, sample sd
(ddof=1), min, max over the 5 folds. For the DeLong delta vs 'none': fold mean +- sd, number of
folds with p<0.05 in each direction, and an approximate inverse-variance (fixed-effect)
combination of the per-fold deltas, SE taken from each fold's 95% CI as (hi-lo)/(2*1.96).
The fixed-effect combination treats folds as independent; validation rows are disjoint but the
training sets overlap, so it is approximate and labelled as such.

Writes results/findings/h2_full_pooled/{h2_pooled_arms.csv, h2_pooled_delong.csv,
h2_per_fold_long.csv, summary.json}. Refuses to overwrite an existing non-empty output dir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "results" / "smoke"
DEFAULT_OUT = ROOT / "results" / "findings" / "h2_full_pooled"
METRICS = ["auroc", "pr_auc", "brier", "ece10", "mean_pred", "observed_rate",
           "auroc_platt", "brier_platt", "ece10_platt", "mean_pred_platt"]
Z975 = 1.959963984540054


def find_fold_dirs(smoke_dir: Path, sample_frac: float = 1.0) -> dict[int, Path]:
    """Newest run dir per fold with the requested sample_frac (dir names start with a UTC stamp)."""
    out: dict[int, Path] = {}
    for d in sorted(smoke_dir.glob("*_pilot_h2_imbalance_calibration")):
        meta_p, arms_p = d / "run_meta.json", d / "h2_arms.csv"
        if not (meta_p.exists() and arms_p.exists()):
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        args = meta.get("args", {})
        if float(args.get("sample_frac", -1)) != sample_frac:
            continue
        out[int(args["fold"])] = d  # sorted ascending -> newest wins
    return out


def load_long(fold_dirs: dict[int, Path]) -> tuple[pd.DataFrame, list[str]]:
    frames, shas = [], set()
    for fold, d in sorted(fold_dirs.items()):
        meta = json.loads((d / "run_meta.json").read_text(encoding="utf-8"))
        shas.add(meta.get("folds_sha256"))
        a = pd.read_csv(d / "h2_arms.csv")
        a.insert(0, "fold", fold)
        a.insert(1, "run_dir", str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d))
        frames.append(a)
    if len(shas) != 1:
        raise ValueError(f"per-fold runs disagree on folds_sha256: {shas}")
    return pd.concat(frames, ignore_index=True), sorted(shas)


def pool_arms(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm, g in long.groupby("arm", sort=False):
        r = {"arm": arm, "n_folds": int(g["fold"].nunique())}
        for m in METRICS:
            v = g[m].astype(float)
            r[f"{m}_mean"] = v.mean()
            r[f"{m}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
            r[f"{m}_min"] = v.min()
            r[f"{m}_max"] = v.max()
        rows.append(r)
    return pd.DataFrame(rows)


def pool_delong(long: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for arm, g in long[long["arm"] != "none"].groupby("arm", sort=False):
        d = g["delong_delta_vs_none"].astype(float).to_numpy()
        p = g["delong_p"].astype(float).to_numpy()
        se = (g["delong_ci_high"].astype(float) - g["delong_ci_low"].astype(float)).to_numpy() / (2 * Z975)
        w = 1.0 / se ** 2
        fe = float(np.sum(w * d) / np.sum(w))
        fe_se = float(np.sqrt(1.0 / np.sum(w)))
        fe_p = float(2 * norm.sf(abs(fe / fe_se)))
        rows.append({
            "arm": arm, "n_folds": len(d),
            "delta_mean": d.mean(), "delta_sd": d.std(ddof=1) if len(d) > 1 else np.nan,
            "delta_min": d.min(), "delta_max": d.max(),
            "n_folds_pos": int((d > 0).sum()), "n_folds_neg": int((d < 0).sum()),
            "n_folds_sig_pos": int(((p < alpha) & (d > 0)).sum()),
            "n_folds_sig_neg": int(((p < alpha) & (d < 0)).sum()),
            "approx_fixed_effect_delta": fe, "approx_fixed_effect_se": fe_se,
            "approx_fixed_effect_ci_low": fe - Z975 * fe_se,
            "approx_fixed_effect_ci_high": fe + Z975 * fe_se,
            "approx_fixed_effect_p": fe_p,
        })
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-dir", default=str(SMOKE))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--expect-folds", default="1,2,3,4,5")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty {out}")
    fold_dirs = find_fold_dirs(Path(a.smoke_dir))
    want = [int(x) for x in a.expect_folds.split(",")]
    missing = [f for f in want if f not in fold_dirs]
    if missing:
        raise SystemExit(f"missing full-data H2 folds: {missing}")
    fold_dirs = {f: fold_dirs[f] for f in want}

    long, shas = load_long(fold_dirs)
    arms = pool_arms(long)
    dl = pool_delong(long)

    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "h2_per_fold_long.csv", index=False)
    arms.to_csv(out / "h2_pooled_arms.csv", index=False)
    dl.to_csv(out / "h2_pooled_delong.csv", index=False)
    summary = {
        "finding": "H2 full data, pooled over folds",
        "inputs": {str(f): str(d) for f, d in fold_dirs.items()},
        "folds_sha256": shas[0],
        "per_row_predictions_available": False,
        "method": "fold mean / sd (ddof=1) / min / max of per-fold metrics; DeLong deltas vs "
                  "'none' summarised per fold plus an approximate inverse-variance fixed-effect "
                  "combination (SE from per-fold 95% CI; folds treated as independent although "
                  "training sets overlap). No pooled OOF AUROC: per-row predictions not saved.",
        "arms": arms.to_dict(orient="records"),
        "delong_vs_none": dl.to_dict(orient="records"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(arms[["arm", "auroc_mean", "auroc_sd", "brier_mean", "ece10_mean", "mean_pred_mean",
                "brier_platt_mean", "ece10_platt_mean"]].to_string(index=False))
    print(dl.to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
