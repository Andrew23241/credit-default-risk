"""U7 / Idea 6: small-data learning curve, plain LightGBM (E3) vs + prototype features (E4, E5).

Protocol (pilot, non-official, results/smoke/):
  * load a stratified ``--sample-frac`` (default 0.2) of application_train with external
    features (scripts/pilots/common.load_sample) on the fixed folds (folds.csv, fold 1);
  * train fractions are fractions of the FULL-DATA fold-1 outer-train size (n_full_train
    = rows of folds.csv with fold != --fold, 246,008 for fold 1); each is a
    stratified subsample (without replacement) of the sample's outer-train rows, ``--repeats`` different seeds;
  * validation = all fold-1 validation rows of the loaded sample (fixed across arms/repeats);
  * arms use the ablation runner's own FoldCache (src/ablation_experiments, imported read-only)
    with the full ablation settings (non-smoke): E3 = preprocessed + missing indicators,
    LightGBM; E4 = E3 + cross-fitted fixed-K prototype distances; E5 = E4 + FL-Median;
  * per repeat: paired DeLong E4-E3 and E5-E3 on the validation rows (src/metrics.delong_test).
The 100% point is read from the full-data R4 table (5-fold OOF, not fold 1 only); it is
appended to u7_auroc_by_fraction.csv as fraction 1.0 with source="R4_5fold_oof".
Per-arm ``seconds`` include the lazily built FoldCache blocks that arm first needs (E3: encode +
preprocess; E4: fixed-K block; E5: FL-Median block) plus the LightGBM fit/predict.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "pilots"))

from common import load_sample, pilot_run_dir, write_summary, SEED  # noqa: E402
from src.ablation_experiments import (FoldCache, _base_models, _process_peak_mb,  # noqa: E402
                                      column_sets, resolve_settings)
from src.metrics import calculate_metrics, delong_test  # noqa: E402

R4 = ROOT / "results/runs/20261205T065127Z_ablation_e0_e9/ablation_e0_e9.csv"
ARMS = ("E3", "E4", "E5")


def stratified_subsample(y_tr, n, rng):
    rows = []
    for label in (0, 1):
        idx = np.flatnonzero(y_tr == label)
        k = max(2, int(round(n * len(idx) / len(y_tr))))
        rows.append(rng.choice(idx, min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(rows))


def aggregate(long, full=None, n_full_train=None):
    """Per-fraction AUROC mean/sd per arm and DeLong delta summaries over repeats.

    ``full`` (optional): {arm: AUROC} of the full-data R4 5-fold OOF table, appended as a
    fraction-1.0 row with source="R4_5fold_oof" (fold-1 rows carry source="fold1_subsample").
    """
    aur = long[long["arm"].isin(ARMS)]
    agg = aur.groupby(["fraction", "arm"]).agg(n_train=("n_train", "mean"),
                                               n_repeats=("AUROC", "size"),
                                               AUROC_mean=("AUROC", "mean"),
                                               AUROC_sd=("AUROC", "std")).reset_index()
    agg["source"] = "fold1_subsample"
    if full:
        extra = pd.DataFrame([{"fraction": 1.0, "arm": arm, "n_train": n_full_train,
                               "n_repeats": 1, "AUROC_mean": auc, "AUROC_sd": np.nan,
                               "source": "R4_5fold_oof"} for arm, auc in full.items()])
        agg = pd.concat([agg, extra], ignore_index=True)
    dl = long[long["arm"].str.contains("-")]
    dagg = dl.groupby(["fraction", "arm"]).agg(n_repeats=("delta", "size"),
                                               delta_mean=("delta", "mean"),
                                               delta_sd=("delta", "std"),
                                               n_p_lt_005=("p", lambda s: int((s < 0.05).sum())),
                                               min_p=("p", "min"),
                                               max_p=("p", "max")).reset_index()
    return agg, dagg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fractions", default="0.01,0.02,0.05,0.10")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()
    fractions = [float(f) for f in args.fractions.split(",")]
    t_start = time.perf_counter()
    r4 = pd.read_csv(R4).set_index("stage")  # fail fast if the 100% reference is missing
    full = {s: float(r4.loc[s, "AUROC"]) for s in ARMS}

    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    settings = resolve_settings(config, smoke=False)
    settings["n_jobs"] = args.n_jobs
    run_dir = pilot_run_dir("u7_small_data_curve", args.sample_frac, vars(args))
    frame, y, splits = load_sample(args.sample_frac)
    X_all = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore")
    sets = column_sets(X_all.columns)
    train_idx, valid_idx = splits[args.fold - 1]
    # exact full-data outer-train size of this fold (folds.csv), not len(train_idx)/sample_frac
    folds = pd.read_csv(ROOT / "data/processed/folds.csv", usecols=["fold"])["fold"]
    n_full_train = int((folds != args.fold).sum())
    rows = []
    for frac in fractions:
        n_target = int(round(frac * n_full_train))
        if n_target > len(train_idx):
            print(f"skip fraction {frac}: needs {n_target} > {len(train_idx)} sample train rows")
            continue
        for rep in range(args.repeats):
            rng = np.random.default_rng(SEED + 1000 * rep + int(frac * 1e4))
            sub = train_idx[stratified_subsample(y[train_idx], n_target, rng)]
            cache = FoldCache(args.fold, X_all, None, y, sub, valid_idx, settings, SEED + rep, sets)
            preds = {}
            for arm in ARMS:
                t0 = time.perf_counter()
                Xt, Xv, _, info = cache.stage_matrices(arm)
                model = _base_models(arm, SEED + args.fold, settings)[0][1]
                model.fit(Xt, y[sub])
                preds[arm] = model.predict_proba(Xv)[:, 1]
                m = calculate_metrics(y[valid_idx], preds[arm])
                rows.append({"fraction": frac, "repeat": rep, "arm": arm, "n_train": len(sub),
                             "n_train_pos": int(y[sub].sum()), "n_valid": len(valid_idx),
                             "AUROC": m["AUROC"], "PR-AUC": m["PR-AUC"],
                             "n_features": Xt.shape[1],
                             "n_proto_c0": info.get("n_prototypes_c0"),
                             "n_proto_c1": info.get("n_prototypes_c1"),
                             "seconds": time.perf_counter() - t0,
                             "peak_rss_mb": _process_peak_mb()})
                print(f"frac {frac} rep {rep} {arm}: AUROC {m['AUROC']:.4f} "
                      f"(n={len(sub)}, {rows[-1]['seconds']:.0f}s)", flush=True)
            for arm in ("E4", "E5"):
                d = delong_test(y[valid_idx], preds[arm], preds["E3"])
                rows.append({"fraction": frac, "repeat": rep, "arm": f"{arm}-E3",
                             "n_train": len(sub), "delta": d["delta"], "se": d["se"],
                             "p": d["p"],
                             "ci_low": d.get("ci_low"), "ci_high": d.get("ci_high")})
            del cache
            pd.DataFrame(rows).to_csv(run_dir / "u7_per_repeat.csv", index=False)  # incremental
    long = pd.DataFrame(rows)
    long.to_csv(run_dir / "u7_per_repeat.csv", index=False)
    agg, dagg = aggregate(long, full, n_full_train)
    agg.to_csv(run_dir / "u7_auroc_by_fraction.csv", index=False)
    dagg.to_csv(run_dir / "u7_delta_by_fraction.csv", index=False)
    write_summary(run_dir, {
        "auroc_by_fraction": agg.to_dict("records"), "delta_by_fraction": dagg.to_dict("records"),
        "full_data_R4_5fold_oof": {**full, "E4-E3": full["E4"] - full["E3"],
                                   "E5-E3": full["E5"] - full["E3"], "source": str(R4)},
        "n_full_train_fold": n_full_train, "n_valid": int(len(valid_idx)),
        "peak_rss_mb": _process_peak_mb(), "total_seconds": time.perf_counter() - t_start,
        "settings": settings})


if __name__ == "__main__":
    main()
