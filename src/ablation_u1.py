"""Experiment A: does the prototype / class-geometry feature block help the TUNED model?

R4 (``src.ablation_experiments``) measured E4/E5/G1 with a fixed 300-tree LightGBM. This module
reuses R4's per-fold feature builders unchanged (``FoldCache``: FoldCategoricalEncoder and
LeakFreePreprocessor fitted on outer-train rows; cross-fitted prototype / LDA blocks via
``crossfit_feature``) and swaps the learner for the U1 tuned LightGBM
(``TunedLightGBMClassifier(random_state=seed, fold=k)``: inner 10% early-stopping holdout seeded
``seed + k``, refit on 100% of outer-train). The outer split is ``get_folds`` (never rebuilt).

Stages (cumulative as in R4; every stage is compared to E3 with a paired DeLong test):
  E3  base features (application + external + relational + temporal), mixed preprocessing
      and missingness indicators
  E4  E3 + fixed-K balanced prototype distance summaries
  E5  E4 + adaptive FL-Median class-medoid summaries
  G1  E3 + shrinkage-LDA score
Any non-ensemble, preprocessed R4 stage (E3-E7, G1-G3) can be requested with ``--stages``.

Outputs (run dir from RunContext; official only for sample_frac == 1.0, not --smoke and all
five folds): ``oof/fold_<k>.csv`` written as each fold finishes (``--resume`` continues an
unfinished run), ``ablation_u1_oof.csv`` (per-row OOF, one column per stage x seed, plus
``<stage>_bag<n>`` for several seeds), ``ablation_u1_summary.csv`` (pooled metrics + DeLong vs
E3 + Holm), ``ablation_u1_fold_delong.csv`` (per-fold DeLong vs E3), ``fit_info.csv`` (trees,
inner AUROC, fit seconds), ``timings.json`` (per-fold seconds, peak memory) and, when the R4
OOF directory is available, ``r4_reference.csv`` (R4 300-tree delta vs E3 on the same rows and
the tuned-minus-300-tree gain per stage) and ``u1_reference.csv`` (each stage vs the shipped U1
OOF); both diagnostic only and written only when sample_frac == 1.0.

Kaggle test rows are not scored (CV question only; no leaderboard use).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .ablation_experiments import (STAGE_SPEC, DESCRIPTION, FoldCache, _process_peak_mb,
                                   _rss_mb, column_sets, resolve_settings)
from .data_loader import load_application
from .external_data import add_external_features
from .folds import ensure_folds_sha256, get_folds
from .metrics import calculate_metrics, delong_test
from .results_log import RunContext, metrics_to_master
from .traditional_models import TunedLightGBMClassifier

EXP_NAME = "ablation_u1"
DEFAULT_STAGES = ("E3", "E4", "E5", "G1")
REFERENCE = "E3"
ALLOWED = tuple(s for s, spec in STAGE_SPEC.items()
                if spec["preprocessed"] and not spec.get("ensemble"))
R4_DIR = Path("results/runs/20261205T065127Z_ablation_e0_e9")
U1_OOF = Path("results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv")


def parse_stages(stages) -> list[str]:
    """Requested stages (+ E3, the reference) in R4 order; only tuned-compatible stages."""
    if isinstance(stages, str):
        stages = stages.split(",")
    requested = {s.strip().upper() for s in stages if s.strip()}
    unknown = sorted(requested - set(ALLOWED))
    if unknown:
        raise ValueError(f"Stages {unknown} not supported; choose from {list(ALLOWED)}")
    requested.add(REFERENCE)
    return [s for s in ALLOWED if s in requested]


def parse_folds(folds) -> list[int]:
    folds = sorted({int(f) for f in (folds or range(1, 6))})
    if not folds or folds[0] < 1 or folds[-1] > 5:
        raise ValueError(f"--folds must be within 1..5, got {folds}")
    return folds


def column_names(stage: str, seeds) -> list[str]:
    names = [f"{stage}_seed{seed}" for seed in seeds]
    if len(seeds) > 1:
        names.append(f"{stage}_bag{len(seeds)}")
    return names


def primary_column(stage: str, seeds) -> str:
    """The column a stage is judged by: the seed bag when several seeds, else the seed."""
    return column_names(stage, seeds)[-1]


def holm(p_values) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted.tolist()


def compare_to_reference(oof: pd.DataFrame, stages, seeds) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pooled and per-fold paired DeLong of every stage's primary column vs E3's.

    ``oof`` has TARGET, fold and the stage columns. Pooled rows carry Holm-adjusted p over
    the non-reference stages; per-fold rows report the fold-level test and AUROCs.
    """
    y = oof["TARGET"].to_numpy()
    ref = oof[primary_column(REFERENCE, seeds)].to_numpy()
    pooled, per_fold = [], []
    for stage in stages:
        column = primary_column(stage, seeds)
        p = oof[column].to_numpy()
        metrics = calculate_metrics(y, p)
        row = {"stage": stage, "description": DESCRIPTION[stage], "column": column,
               "n_rows": int(len(y)),
               **{k: metrics[k] for k in ("AUROC", "Gini", "PR-AUC", "Brier", "KS", "ECE")}}
        fold_aurocs = []
        for fold, part in oof.groupby("fold", sort=True):
            yf = part["TARGET"].to_numpy()
            auc_stage = calculate_metrics(yf, part[column].to_numpy())["AUROC"]
            fold_aurocs.append(auc_stage)
            if stage == REFERENCE:
                continue
            test = delong_test(yf, part[column].to_numpy(),
                               part[primary_column(REFERENCE, seeds)].to_numpy())
            per_fold.append({"stage": stage, "fold": int(fold), "n_rows": int(len(part)),
                             "AUROC": test["auc1"], "AUROC_E3": test["auc2"],
                             "delta_AUROC": test["delta"], "ci_low": test["ci_low"],
                             "ci_high": test["ci_high"], "delong_p": test["p"]})
        row["AUROC_fold_mean"] = float(np.mean(fold_aurocs))
        row["AUROC_fold_std"] = float(np.std(fold_aurocs, ddof=1)) if len(fold_aurocs) > 1 else None
        if stage != REFERENCE:
            test = delong_test(y, p, ref)
            deltas = [r["delta_AUROC"] for r in per_fold if r["stage"] == stage]
            row.update({"compare_to": REFERENCE, "delta_AUROC": test["delta"],
                        "delta_ci_low": test["ci_low"], "delta_ci_high": test["ci_high"],
                        "delong_p": test["p"], "folds_positive": int(sum(d > 0 for d in deltas)),
                        "n_folds": len(deltas)})
        pooled.append(row)
    table = pd.DataFrame(pooled)
    if "delong_p" in table:
        mask = table["delong_p"].notna()
        table.loc[mask, "delong_p_holm"] = holm(table.loc[mask, "delong_p"].to_list())
    return table, pd.DataFrame(per_fold)


def seed_comparisons(oof: pd.DataFrame, stages, seeds) -> pd.DataFrame:
    """Per-seed DeLong vs E3 with the SAME seed (does the sign survive seed noise?)."""
    if len(seeds) < 2:
        return pd.DataFrame()
    y = oof["TARGET"].to_numpy()
    rows = []
    for stage in stages:
        if stage == REFERENCE:
            continue
        for seed in seeds:
            test = delong_test(y, oof[f"{stage}_seed{seed}"].to_numpy(),
                               oof[f"{REFERENCE}_seed{seed}"].to_numpy())
            rows.append({"stage": stage, "seed": seed, "AUROC": test["auc1"],
                         "AUROC_E3": test["auc2"], "delta_AUROC": test["delta"],
                         "delong_p": test["p"]})
    return pd.DataFrame(rows)


def r4_reference(oof: pd.DataFrame, stages, seeds, r4_dir: Path) -> pd.DataFrame:
    """R4 300-tree OOF on the same rows: R4 delta vs E3 and tuned-minus-R4 per stage.

    Diagnostic only (R4 is a different learner; same features and folds). Rows missing from
    the R4 OOF (none for full data) are dropped.
    """
    rows = []
    r4_dir = Path(r4_dir)
    ref_path = r4_dir / "oof" / "ablation_e3.csv"
    if not ref_path.is_file():
        return pd.DataFrame()
    base = oof[["SK_ID_CURR", "TARGET", "fold"]].copy()
    r4_ref = pd.read_csv(ref_path).rename(columns={"oof": "r4_E3", "fold": "r4_fold"})
    for stage in stages:
        path = r4_dir / "oof" / f"ablation_{stage.lower()}.csv"
        if not path.is_file():
            continue
        r4 = pd.read_csv(path).rename(columns={"oof": "r4", "fold": "r4_fold_s"})
        merged = (base.assign(tuned=oof[primary_column(stage, seeds)].to_numpy(),
                              tuned_E3=oof[primary_column(REFERENCE, seeds)].to_numpy())
                  .merge(r4_ref, on="SK_ID_CURR").merge(r4, on="SK_ID_CURR"))
        if not (merged["fold"] == merged["r4_fold"]).all():
            raise ValueError("Fold assignment differs from R4")
        y = merged["TARGET"].to_numpy()
        r4_vs_e3 = delong_test(y, merged["r4"].to_numpy(), merged["r4_E3"].to_numpy())
        tuned_vs_r4 = delong_test(y, merged["tuned"].to_numpy(), merged["r4"].to_numpy())
        tuned_vs_e3 = delong_test(y, merged["tuned"].to_numpy(), merged["tuned_E3"].to_numpy())
        rows.append({"stage": stage, "n_rows": int(len(merged)),
                     "AUROC_r4_300tree": r4_vs_e3["auc1"], "AUROC_tuned": tuned_vs_r4["auc1"],
                     "tuned_minus_r4": tuned_vs_r4["delta"], "tuned_minus_r4_p": tuned_vs_r4["p"],
                     "r4_delta_vs_E3": r4_vs_e3["delta"], "r4_delta_vs_E3_p": r4_vs_e3["p"],
                     "tuned_delta_vs_E3": tuned_vs_e3["delta"],
                     "tuned_delta_vs_E3_p": tuned_vs_e3["p"]})
    return pd.DataFrame(rows)


def u1_reference(oof: pd.DataFrame, stages, seeds, u1_path: Path,
                 u1_column: str = "u1_seed42") -> pd.DataFrame:
    """Each stage vs the production U1 OOF (FoldFeatures pipeline, same learner, same folds).

    Diagnostic only: tells whether any ablation stage beats the shipped U1 feature pipeline.
    """
    u1_path = Path(u1_path)
    if not u1_path.is_file():
        return pd.DataFrame()
    u1 = pd.read_csv(u1_path, usecols=["SK_ID_CURR", "fold", u1_column]).rename(
        columns={"fold": "u1_fold", u1_column: "u1"})
    merged = oof.merge(u1, on="SK_ID_CURR")
    if not (merged["fold"] == merged["u1_fold"]).all():
        raise ValueError("Fold assignment differs from the U1 run")
    y = merged["TARGET"].to_numpy()
    rows = []
    for stage in stages:
        test = delong_test(y, merged[primary_column(stage, seeds)].to_numpy(),
                           merged["u1"].to_numpy())
        rows.append({"stage": stage, "u1_column": u1_column, "n_rows": int(len(merged)),
                     "AUROC_stage": test["auc1"], "AUROC_u1": test["auc2"],
                     "stage_minus_u1": test["delta"], "ci_low": test["ci_low"],
                     "ci_high": test["ci_high"], "delong_p": test["p"]})
    return pd.DataFrame(rows)


def _fold_path(ctx, fold):
    return ctx.path(Path("oof") / f"fold_{fold}.csv")


def _fold_info_path(ctx, fold):
    return ctx.path(Path("oof") / f"fold_{fold}_info.json")


def _resume_context(run_dir) -> tuple[RunContext, dict]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    if meta.get("exp_name") != EXP_NAME:
        raise ValueError(f"{run_dir} is not an {EXP_NAME} run (exp_name={meta.get('exp_name')})")
    return RunContext(EXP_NAME, sample_frac=meta["sample_frac"], smoke=meta["smoke"],
                      seed=meta.get("seed", 42), folds_sha256=meta.get("folds_sha256"),
                      root=run_dir.parent.parent, run_dir=run_dir), meta["args"]


def run(stages=DEFAULT_STAGES, folds=None, seeds=(42,), sample_frac=1.0,
        config_path="config.yaml", smoke=False, n_jobs=6, resume=None, r4_dir=R4_DIR,
        u1_oof=U1_OOF, train_frame=None, results_root=None):
    config = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    random_state = int(config.get("random_state", 42))
    stages, folds = parse_stages(stages), parse_folds(folds)
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds must be distinct and non-empty; got {seeds}")
    args = {"stages": stages, "folds": folds, "seeds": seeds, "sample_frac": sample_frac,
            "config": config_path, "smoke": smoke, "n_jobs": n_jobs}
    if resume:
        ctx, saved = _resume_context(resume)
        for key in ("stages", "folds", "seeds", "sample_frac", "smoke"):
            if saved.get(key) != args[key]:
                raise ValueError(f"--resume: {key}={args[key]} differs from the run's {saved.get(key)}")
    else:
        extra = {} if results_root is None else {"root": Path(results_root)}
        ctx = RunContext(
            EXP_NAME, sample_frac=sample_frac, smoke=smoke or len(folds) < 5, args=args,
            seed=random_state, folds_sha256=ensure_folds_sha256(), **extra)
    print(f"Run directory: {ctx.run_dir} (official={ctx.official})", flush=True)
    settings = resolve_settings(config, smoke)
    settings["n_jobs"] = int(n_jobs)
    print(f"Stages {stages}; folds {folds}; seeds {seeds}; settings {settings}", flush=True)

    pending = [f for f in folds if not _fold_path(ctx, f).is_file()]
    for fold_number in sorted(set(folds) - set(pending)):
        print(f"[fold {fold_number}] already done, skipping (resume)", flush=True)
    load_seconds = 0.0
    if pending:
        load_start = time.perf_counter()
        if train_frame is None:
            train_frame = add_external_features(load_application(sample_frac=sample_frac))
        load_seconds = time.perf_counter() - load_start
        y = train_frame["TARGET"].to_numpy(dtype=np.int32)
        ids = train_frame["SK_ID_CURR"].to_numpy()
        splits = get_folds(train_frame, y)
        X_all = train_frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore")
        sets = column_sets(X_all.columns)

    fold_timings = []
    for fold_number in pending:
        train, valid = splits[fold_number - 1]
        fold_start = time.perf_counter()
        cache = FoldCache(fold_number, X_all, None, y, train, valid, settings, random_state, sets)
        frame = pd.DataFrame({"SK_ID_CURR": ids[valid], "TARGET": y[valid], "fold": fold_number})
        fit_rows = []
        for stage in stages:
            Xt, Xv, _, info = cache.stage_matrices(stage)
            predictions = []
            for seed in seeds:
                model = TunedLightGBMClassifier(random_state=seed, fold=fold_number, n_jobs=n_jobs)
                if smoke:
                    model.set_params(max_estimators=400, patience=50)
                start = time.perf_counter()
                model.fit(Xt, y[train])
                fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                p = model.predict_proba(Xv)[:, 1].astype(np.float64)
                predict_seconds = time.perf_counter() - start
                if not np.isfinite(p).all():
                    raise ValueError(f"{stage} seed {seed} fold {fold_number}: non-finite output")
                frame[f"{stage}_seed{seed}"] = p
                predictions.append(p)
                fit_rows.append({"stage": stage, "seed": seed, "fold": fold_number,
                                 "n_features": int(Xt.shape[1]), "fit_seconds": fit_seconds,
                                 "predict_seconds": predict_seconds, "rss_mb": _rss_mb(),
                                 **{k: v for k, v in info.items()
                                    if k != "n_prototypes_hier"},
                                 **getattr(model, "fit_info_", {})})
                auc = calculate_metrics(y[valid], p)["AUROC"]
                print(f"[fold {fold_number}] {stage} seed {seed}: AUROC {auc:.5f}, "
                      f"{Xt.shape[1]} features, trees {model.refit_n_estimators_}, "
                      f"fit {fit_seconds:.0f}s", flush=True)
                del model
            if len(seeds) > 1:
                frame[f"{stage}_bag{len(seeds)}"] = np.mean(predictions, axis=0)
            del Xt, Xv
        timing = {"fold": fold_number, **cache.timings,
                  "fold_seconds": time.perf_counter() - fold_start,
                  "process_peak_mb": _process_peak_mb(), "fits": fit_rows}
        frame.to_csv(_fold_path(ctx, fold_number), index=False)
        _fold_info_path(ctx, fold_number).write_text(json.dumps(timing, indent=2, default=float),
                                                     encoding="utf-8")
        fold_timings.append(timing)
        del cache
        gc.collect()

    # ---- aggregate every finished fold (also those from an earlier, resumed session) ----
    frames, infos = [], []
    for fold_number in folds:
        frames.append(pd.read_csv(_fold_path(ctx, fold_number)))
        infos.append(json.loads(_fold_info_path(ctx, fold_number).read_text(encoding="utf-8")))
    oof = pd.concat(frames, ignore_index=True)
    oof.to_csv(ctx.path("ablation_u1_oof.csv"), index=False)
    summary, per_fold = compare_to_reference(oof, stages, seeds)
    fit_info = pd.DataFrame([row for info in infos for row in info["fits"]])
    means = fit_info.groupby("stage").agg(n_features=("n_features", "mean"),
                                          trees_mean=("refit_n_estimators", "mean"),
                                          fit_seconds_mean=("fit_seconds", "mean"))
    summary = summary.merge(means, left_on="stage", right_index=True, how="left")
    summary.to_csv(ctx.path("ablation_u1_summary.csv"), index=False)
    per_fold.to_csv(ctx.path("ablation_u1_fold_delong.csv"), index=False)
    fit_info.to_csv(ctx.path("fit_info.csv"), index=False)
    seeds_table = seed_comparisons(oof, stages, seeds)
    if len(seeds_table):
        seeds_table.to_csv(ctx.path("ablation_u1_seed_delong.csv"), index=False)
    # R4 / U1 references were trained on the FULL training set: only comparable for
    # sample_frac == 1.0 (sampled runs would compare a small-data model with a full-data one).
    full_data = float(sample_frac) == 1.0
    reference = (r4_reference(oof, stages, seeds, r4_dir) if r4_dir and full_data
                 else pd.DataFrame())
    if len(reference):
        reference.to_csv(ctx.path("r4_reference.csv"), index=False)
    u1_table = u1_reference(oof, stages, seeds, u1_oof) if u1_oof and full_data else pd.DataFrame()
    if len(u1_table):
        u1_table.to_csv(ctx.path("u1_reference.csv"), index=False)

    for _, row in summary.iterrows():
        stage_fits = fit_info[fit_info["stage"] == row["stage"]]
        ctx.log([ctx.master_row(
            exp_id=f"ablation_u1_{row['stage'].lower()}", model="lightgbm_tuned_u1",
            feature_set=row["stage"], external_sources="A,B,C",
            ablation_tag=f"u1_{row['stage']}", fold="all", n_rows=int(row["n_rows"]),
            n_features=row["n_features"], train_time_s=float(stage_fits["fit_seconds"].sum()),
            **metrics_to_master({k: row[k] for k in ("AUROC", "Gini", "PR-AUC", "Brier", "KS")}))])

    timings = {"load_seconds": load_seconds, "folds_this_session": [t["fold"] for t in fold_timings],
               "fold_seconds": {i["fold"]: i["fold_seconds"] for i in infos},
               "process_peak_mb_session": _process_peak_mb(),
               "process_peak_mb_by_fold": {i["fold"]: i["process_peak_mb"] for i in infos},
               "n_rows": int(len(oof)), "official": ctx.official, "settings": settings}
    ctx.path("timings.json").write_text(json.dumps(timings, indent=2, default=str),
                                        encoding="utf-8")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(summary[[c for c in ("stage", "AUROC", "Brier", "delta_AUROC", "delta_ci_low",
                                   "delta_ci_high", "delong_p", "delong_p_holm",
                                   "folds_positive", "n_features", "trees_mean")
                       if c in summary]].to_string(index=False))
        for extra_table in (reference, u1_table):
            if len(extra_table):
                print(extra_table.to_string(index=False))
    print(f"Outputs: {ctx.run_dir} (official={ctx.official}); peak "
          f"{timings['process_peak_mb_session']:.0f} MB", flush=True)
    return ctx.run_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stages", default=",".join(DEFAULT_STAGES),
                        help=f"comma list from {','.join(ALLOWED)} (E3 always added)")
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="fold numbers 1..5 (fewer than 5 = non-official)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true",
                        help="R4 smoke generator settings + max 400 trees")
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--resume", default=None, help="unfinished ablation_u1 run dir")
    parser.add_argument("--r4-dir", default=str(R4_DIR))
    parser.add_argument("--u1-oof", default=str(U1_OOF))
    return parser.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    return run(stages=a.stages, folds=a.folds, seeds=a.seeds, sample_frac=a.sample_frac,
               config_path=a.config, smoke=a.smoke, n_jobs=a.n_jobs, resume=a.resume,
               r4_dir=a.r4_dir or None, u1_oof=a.u1_oof or None)


if __name__ == "__main__":
    main()
