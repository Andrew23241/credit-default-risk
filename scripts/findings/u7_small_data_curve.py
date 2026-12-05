"""U7 / Idea 6: small-data learning curve, plain LightGBM (E3) vs + prototype features (E4, E5).

Protocol (pilot, non-official, results/smoke/):
  * load a stratified ``--sample-frac`` (default 0.2) of application_train with external
    features (scripts/pilots/common.load_sample) on the fixed folds (folds.csv, fold 1);
  * train fractions are fractions of the FULL-DATA fold-1 outer-train size (n_full_train
    = len(train_idx) / sample_frac); each is a stratified subsample (without replacement) of
    the sample's outer-train rows, ``--repeats`` different seeds;
  * validation = all fold-1 validation rows of the loaded sample (fixed across arms/repeats);
  * arms use the ablation runner's own FoldCache (src/ablation_experiments, imported read-only)
    with the full ablation settings (non-smoke): E3 = preprocessed + missing indicators,
    LightGBM; E4 = E3 + cross-fitted fixed-K prototype distances; E5 = E4 + FL-Median;
  * per repeat: paired DeLong E4-E3 and E5-E3 on the validation rows (src/metrics.delong_test).
The 100% point is read from the full-data R4 table (5-fold OOF, not fold 1 only).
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
from src.ablation_experiments import (FoldCache, _base_models, column_sets,  # noqa: E402
                                      resolve_settings)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fractions", default="0.01,0.02,0.05,0.10")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()
    fractions = [float(f) for f in args.fractions.split(",")]

    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    settings = resolve_settings(config, smoke=False)
    settings["n_jobs"] = args.n_jobs
    run_dir = pilot_run_dir("u7_small_data_curve", args.sample_frac, vars(args))
    frame, y, splits = load_sample(args.sample_frac)
    X_all = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore")
    sets = column_sets(X_all.columns)
    train_idx, valid_idx = splits[args.fold - 1]
    n_full_train = len(train_idx) / args.sample_frac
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
                             "seconds": time.perf_counter() - t0})
                print(f"frac {frac} rep {rep} {arm}: AUROC {m['AUROC']:.4f} "
                      f"(n={len(sub)}, {rows[-1]['seconds']:.0f}s)", flush=True)
            for arm in ("E4", "E5"):
                d = delong_test(y[valid_idx], preds[arm], preds["E3"])
                rows.append({"fraction": frac, "repeat": rep, "arm": f"{arm}-E3",
                             "n_train": len(sub), "delta": d["delta"], "se": d["se"],
                             "p": d["p_value"] if "p_value" in d else d.get("p"),
                             "ci_low": d.get("ci_low"), "ci_high": d.get("ci_high")})
            del cache
            pd.DataFrame(rows).to_csv(run_dir / "u7_per_repeat.csv", index=False)  # incremental
    long = pd.DataFrame(rows)
    long.to_csv(run_dir / "u7_per_repeat.csv", index=False)
    aur = long[long["arm"].isin(ARMS)]
    agg = aur.groupby(["fraction", "arm"]).agg(n_train=("n_train", "mean"),
                                               AUROC_mean=("AUROC", "mean"),
                                               AUROC_sd=("AUROC", "std")).reset_index()
    dl = long[long["arm"].str.contains("-")]
    dagg = dl.groupby(["fraction", "arm"]).agg(delta_mean=("delta", "mean"),
                                               delta_sd=("delta", "std"),
                                               n_p_lt_005=("p", lambda s: int((s < 0.05).sum())),
                                               max_p=("p", "max")).reset_index()
    agg.to_csv(run_dir / "u7_auroc_by_fraction.csv", index=False)
    dagg.to_csv(run_dir / "u7_delta_by_fraction.csv", index=False)
    r4 = pd.read_csv(R4).set_index("stage")
    full = {s: float(r4.loc[s, "AUROC"]) for s in ARMS}
    write_summary(run_dir, {
        "auroc_by_fraction": agg.to_dict("records"), "delta_by_fraction": dagg.to_dict("records"),
        "full_data_R4_5fold_oof": {**full, "E4-E3": full["E4"] - full["E3"],
                                   "E5-E3": full["E5"] - full["E3"], "source": str(R4)},
        "n_full_train_fold": n_full_train, "n_valid": int(len(valid_idx)),
        "settings": settings})


if __name__ == "__main__":
    main()
