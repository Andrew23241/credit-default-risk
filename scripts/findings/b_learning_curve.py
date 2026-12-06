"""Experiment B: full-data learning curve, default LightGBM vs U1 tuned LightGBM.

Question: how much does each model gain from more training rows, does U1's lead over the
default LightGBM grow or shrink with n, and what does a (clearly labelled) power-law
extrapolation say about the value of more data?

Protocol
  * Fixed outer folds from data/processed/folds.csv (src.folds.get_folds); never changed.
  * For outer fold k and fraction f in --fractions (default 0.05,0.10,0.25,0.50,1.00) the
    training set is a stratified subsample of the outer-train rows. Subsamples are NESTED
    (f1 < f2 => rows(f1) subset of rows(f2)): one fixed per-class permutation per fold
    (seed = --seed + k), and fraction f takes the first round(f * n_class) rows of each class.
  * Everything is refitted on the subsample itself: FoldFeatures (encoder + leak-free
    preprocessor, exactly as src.predict_kaggle / R1) is fitted on the subsample, so a
    fraction is an honest "smaller training set", not a smaller model on full-data features.
  * Models: default LightGBM (src.traditional_models.lightgbm(42), as R1 "LightGBM all
    features") and U1 (TunedLightGBMClassifier(random_state=42, fold=k), as R1 / u1_seed42).
    U1's early stopping uses an inner 10% holdout of the subsample only.
  * Evaluation: always the FULL outer-validation fold k (identical rows for every fraction).
  * --reuse-full: fraction 1.00 is read from the existing official OOF files (R1
    lightgbm_all_features.csv PREDICTION; U1 run kaggle_oof_predictions.csv u1_seed42) after
    asserting that ids, labels and fold ids match folds.csv. Only allowed with sample_frac 1.

Outputs (run dir from src.results_log.RunContext; official only when sample_frac == 1.0):
  oof_predictions.csv       SK_ID_CURR, TARGET, fold, one column per model x fraction
  fold_metrics.csv          per fold x fraction x model metrics + timing + peak memory
  pooled_metrics.csv        pooled OOF AUROC / PR-AUC / Brier / ECE per fraction x model
  delong_u1_vs_lgbm.csv     pooled DeLong U1 - LightGBM per fraction
  power_law.csv             EXTRAPOLATION: AUROC(n) = a - b * (n / n_ref) ** (-c) fits,
                            backtest (fit without f=1, predict f=1) and bootstrap CIs
  summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEED = 42
MODELS = ("lgbm", "u1")
DEFAULT_FRACTIONS = "0.05,0.10,0.25,0.50,1.00"
R1_LGBM_OOF = ROOT / "results/runs/20261205T113854Z_run_experiments_baselines/oof/lightgbm_all_features.csv"
U1_RUN_OOF = ROOT / "results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv"
U1_REUSE_COLUMN = "u1_seed42"
EXTRAPOLATION_MULTIPLES = (2.0, 5.0, 10.0)


# ----- helpers (pure, unit-tested) ---------------------------------------------------------

def peak_memory_mb() -> float:
    """Process peak working set (Windows peak_wset) or current RSS where unavailable."""
    import psutil
    info = psutil.Process().memory_info()
    return float(max(getattr(info, "peak_wset", 0) or 0, info.rss) / 2 ** 20)


def parse_fractions(text):
    fractions = sorted({round(float(f), 6) for f in str(text).split(",") if f.strip()})
    if not fractions or fractions[0] <= 0 or fractions[-1] > 1:
        raise ValueError(f"fractions must lie in (0, 1]; got {text!r}")
    return fractions


def column_name(model, fraction):
    return f"{model}_f{fraction:.2f}"


def nested_subsamples(y_train, fractions, seed):
    """{fraction: sorted positions into y_train}; stratified and nested across fractions.

    One permutation per class (fixed seed); fraction f keeps the first round(f * n_class)
    rows of each class (at least 2 per class), so smaller fractions are subsets of larger ones.
    Fraction 1.0 returns every row.
    """
    y_train = np.asarray(y_train)
    rng = np.random.default_rng(int(seed))
    orders = {label: rng.permutation(np.flatnonzero(y_train == label)) for label in (0, 1)}
    out = {}
    for fraction in sorted(fractions):
        parts = []
        for label, order in orders.items():
            k = len(order) if fraction >= 1.0 else min(len(order), max(2, int(round(fraction * len(order)))))
            parts.append(order[:k])
        out[fraction] = np.sort(np.concatenate(parts))
    return out


def load_reused_full(ids, y, fold, r1_path=R1_LGBM_OOF, u1_path=U1_RUN_OOF,
                     u1_column=U1_REUSE_COLUMN):
    """Fraction-1.00 OOF of both models from the existing official runs, aligned to ``ids``.

    Asserts that every id is present exactly once and that labels and fold ids agree with
    the current frame (which carries the folds.csv assignment).
    """
    ids = np.asarray(ids, dtype=np.int64)
    base = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": np.asarray(y, dtype=np.int64),
                         "fold": np.asarray(fold, dtype=np.int64)})
    sources = {"lgbm": (Path(r1_path), "PREDICTION"), "u1": (Path(u1_path), u1_column)}
    out = {}
    for model, (path, column) in sources.items():
        frame = pd.read_csv(path, usecols=["SK_ID_CURR", "TARGET", "fold", column])
        if frame["SK_ID_CURR"].duplicated().any():
            raise ValueError(f"{path}: duplicated SK_ID_CURR")
        merged = base.merge(frame, on="SK_ID_CURR", how="left", suffixes=("", "_src"),
                            validate="one_to_one")
        if merged[column].isna().any():
            raise ValueError(f"{path}: {int(merged[column].isna().sum())} ids missing")
        if not np.array_equal(merged["fold"].to_numpy(), merged["fold_src"].to_numpy(dtype=np.int64)):
            raise ValueError(f"{path}: fold ids differ from folds.csv")
        if not np.array_equal(merged["TARGET"].to_numpy(), merged["TARGET_src"].to_numpy(dtype=np.int64)):
            raise ValueError(f"{path}: TARGET differs")
        out[model] = merged[column].to_numpy(dtype=np.float64)
    return out


def pooled_tables(oof, fractions, models=MODELS, n_train_by_fraction=None):
    """Pooled metrics per fraction x model and pooled DeLong U1 - LightGBM per fraction."""
    from src.metrics import calculate_metrics, delong_test

    y = oof["TARGET"].to_numpy()
    rows, dl = [], []
    for fraction in fractions:
        for model in models:
            col = column_name(model, fraction)
            m = calculate_metrics(y, oof[col].to_numpy())
            rows.append({"fraction": fraction, "model": model, "n_valid": int(len(y)),
                         "n_train_mean": (n_train_by_fraction or {}).get(fraction, np.nan),
                         **{k: m[k] for k in ("AUROC", "PR-AUC", "Brier", "ECE", "KS")}})
        if {"u1", "lgbm"} <= set(models):
            d = delong_test(y, oof[column_name("u1", fraction)].to_numpy(),
                            oof[column_name("lgbm", fraction)].to_numpy())
            dl.append({"fraction": fraction, "n_train_mean": (n_train_by_fraction or {}).get(fraction, np.nan),
                       "auroc_u1": d["auc1"], "auroc_lgbm": d["auc2"], "delta_u1_minus_lgbm": d["delta"],
                       "se": d["se"], "ci_low": d.get("ci_low"), "ci_high": d.get("ci_high"), "p": d["p"]})
    return pd.DataFrame(rows), pd.DataFrame(dl)


def power_law(x, a, b, c):
    return a - b * np.power(x, -c)


def fit_power_law(n, auc, n_ref):
    """Least-squares AUROC(n) = a - b * (n / n_ref) ** (-c); returns (a, b, c) or NaNs."""
    from scipy.optimize import curve_fit

    x = np.asarray(n, dtype=float) / float(n_ref)
    auc = np.asarray(auc, dtype=float)
    if len(x) < 3:
        return (np.nan, np.nan, np.nan)
    p0 = (min(0.999, auc.max() + 0.01), 0.01, 0.5)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            params, _ = curve_fit(power_law, x, auc, p0=p0, maxfev=20000,
                                  bounds=([0.5, 0.0, 1e-3], [1.0, 1.0, 3.0]))
        return tuple(float(v) for v in params)
    except (RuntimeError, ValueError):
        return (np.nan, np.nan, np.nan)


def power_law_tables(oof, fractions, n_train_by_fraction, n_ref, n_boot=200, seed=SEED,
                     models=MODELS, multiples=EXTRAPOLATION_MULTIPLES):
    """Power-law fits per model (all fractions), a backtest (fit without the largest fraction,
    predict it) and a paired, class-stratified row bootstrap of the validation rows.

    Every number here is an EXTRAPOLATION from a 3-parameter curve; it is not a measurement.
    """
    from sklearn.metrics import roc_auc_score

    y = oof["TARGET"].to_numpy()
    fr = list(fractions)
    n = np.array([n_train_by_fraction[f] for f in fr], dtype=float)
    preds = {m: np.column_stack([oof[column_name(m, f)].to_numpy() for f in fr]) for m in models}

    def evaluate(index):
        out = {}
        for model in models:
            auc = np.array([roc_auc_score(y[index], preds[model][index, j]) for j in range(len(fr))])
            a, b, c = fit_power_law(n, auc, n_ref)
            # 1.0 when a parameter sits on its bound (a=1, c at 1e-3 or 3): the curve is then
            # not identified from these points and its extrapolation is meaningless.
            at_bound = float(np.isfinite(a) and (a >= 0.999 or c <= 1.01e-3 or c >= 2.99))
            rec = {"a_asymptote": a, "b": b, "c": c, "fit_at_bound": at_bound}
            for mult in multiples:
                rec[f"auroc_at_{mult:g}x"] = power_law(mult, a, b, c) if np.isfinite(a) else np.nan
            if len(fr) >= 4:
                a2, b2, c2 = fit_power_law(n[:-1], auc[:-1], n_ref)
                pred_last = power_law(n[-1] / n_ref, a2, b2, c2) if np.isfinite(a2) else np.nan
                rec["backtest_pred_last"] = pred_last
                rec["backtest_obs_last"] = auc[-1]
                rec["backtest_error"] = pred_last - auc[-1]
            out[model] = rec
        return out

    point = evaluate(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = {m: [] for m in models}
    for _ in range(int(n_boot)):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        res = evaluate(idx)
        for m in models:
            boots[m].append(res[m])
    rows = []
    for m in models:
        bdf = pd.DataFrame(boots[m]) if boots[m] else pd.DataFrame(columns=list(point[m]))
        for key, value in point[m].items():
            col = bdf[key] if key in bdf else pd.Series(dtype=float)
            rows.append({"model": m, "quantity": key, "estimate": value,
                         "boot_ci_low": float(np.nanpercentile(col, 2.5)) if col.notna().any() else np.nan,
                         "boot_ci_high": float(np.nanpercentile(col, 97.5)) if col.notna().any() else np.nan,
                         "n_boot_ok": int(col.notna().sum()),
                         "label": "EXTRAPOLATION (power-law fit), not a measured result"})
    # paired U1 - LightGBM gap at the extrapolated sizes
    if {"u1", "lgbm"} <= set(models):
        for mult in multiples:
            key = f"auroc_at_{mult:g}x"
            est = point["u1"][key] - point["lgbm"][key]
            diff = np.array([bu[key] - bl[key] for bu, bl in zip(boots["u1"], boots["lgbm"])])
            ok = np.isfinite(diff)
            rows.append({"model": "u1-lgbm", "quantity": key, "estimate": est,
                         "boot_ci_low": float(np.percentile(diff[ok], 2.5)) if ok.any() else np.nan,
                         "boot_ci_high": float(np.percentile(diff[ok], 97.5)) if ok.any() else np.nan,
                         "n_boot_ok": int(ok.sum()),
                         "label": "EXTRAPOLATION (power-law fit), not a measured result"})
    return pd.DataFrame(rows)


# ----- training ----------------------------------------------------------------------------

def make_model(model, fold_number, n_jobs, smoke=False):
    from src.traditional_models import TunedLightGBMClassifier, lightgbm

    if model == "lgbm":
        est = lightgbm(SEED).set_params(n_jobs=int(n_jobs))
        if smoke:
            est.set_params(n_estimators=50)
        return est
    if model == "u1":
        est = TunedLightGBMClassifier(random_state=SEED, fold=int(fold_number), n_jobs=int(n_jobs))
        if smoke:
            est.set_params(max_estimators=400, patience=50)
        return est
    raise ValueError(model)


def _feature_params():
    import yaml
    from src.predict_kaggle_u1 import _feature_params as fp

    path = ROOT / "config.yaml"
    return fp(yaml.safe_load(path.read_text()) if path.exists() else {})


def run_fold(fold_number, X, y, train, valid, fractions, n_jobs, smoke, feature_params,
             skip_full=False, log=print):
    """Fit FoldFeatures + both models on every nested subsample of ``train``; score ``valid``."""
    from src.metrics import calculate_metrics
    from src.predict_kaggle import FoldFeatures, FoldPipeline

    subs = nested_subsamples(y[train], fractions, SEED + int(fold_number))
    preds, rows = {}, []
    for fraction in fractions:
        if skip_full and fraction >= 1.0:
            continue
        rows_tr = train[subs[fraction]]
        t0 = time.perf_counter()
        features = FoldFeatures(**feature_params).fit(X.iloc[rows_tr], y[rows_tr])
        X_fit, fit_mask = features.transform_training(X.iloc[rows_tr])
        features.strip_training_cache()
        X_valid, valid_mask = features.transform(X.iloc[valid])
        feature_seconds = time.perf_counter() - t0
        for model in MODELS:
            est = make_model(model, fold_number, n_jobs, smoke)
            pipe = FoldPipeline(est, feature_params=feature_params)
            pipe.fit_matrix(features, X_fit, fit_mask, y[rows_tr])
            p = pipe.predict_proba_matrix(X_valid, valid_mask)[:, 1].astype(np.float64)
            if not np.isfinite(p).all():
                raise ValueError(f"fold {fold_number} f={fraction} {model}: non-finite scores")
            preds[column_name(model, fraction)] = p
            m = calculate_metrics(y[valid], p)
            info = getattr(est, "fit_info_", {})
            rows.append({"fold": fold_number, "fraction": fraction, "model": model,
                         "source": "refit", "n_train": int(len(rows_tr)),
                         "n_train_pos": int(y[rows_tr].sum()), "n_valid": int(len(valid)),
                         "n_features": int(X_fit.shape[1]),
                         **{k: m[k] for k in ("AUROC", "PR-AUC", "Brier", "ECE")},
                         "feature_seconds": feature_seconds, "fit_seconds": pipe.fit_seconds_,
                         "refit_n_estimators": info.get("refit_n_estimators"),
                         "inner_auc": info.get("inner_auc"), "peak_mb": peak_memory_mb()})
            log(f"fold={fold_number} f={fraction:.2f} {model}: AUROC={m['AUROC']:.4f} "
                f"n={len(rows_tr)} feat={feature_seconds:.0f}s fit={pipe.fit_seconds_:.0f}s "
                f"peak={rows[-1]['peak_mb']:.0f}MB")
            del pipe, est
        del features, X_fit, fit_mask, X_valid, valid_mask
    return preds, rows


def run(sample_frac=1.0, folds_to_run=(1, 2, 3, 4, 5), fractions=None, n_jobs=6, smoke=False,
        reuse_full=False, n_boot=200, resume_dir=None):
    from src.data_loader import load_application
    from src.external_data import add_external_features
    from src.folds import check_split_config, ensure_folds_sha256, fold_assignment, get_folds
    from src.predict_kaggle import _features
    from src.results_log import RunContext

    t_start = time.perf_counter()
    fractions = parse_fractions(fractions or DEFAULT_FRACTIONS)
    folds_to_run = sorted({int(k) for k in folds_to_run})
    if reuse_full and float(sample_frac) < 1.0:
        raise ValueError("--reuse-full reads full-data OOF; it requires --sample-frac 1.0")
    if reuse_full and 1.0 not in fractions:
        raise ValueError("--reuse-full needs fraction 1.00 in --fractions")
    check_split_config(5, SEED)
    if resume_dir:
        meta = json.loads((Path(resume_dir) / "run_meta.json").read_text(encoding="utf-8"))
        if meta.get("exp_name") != "b_learning_curve" or float(meta.get("sample_frac")) != float(sample_frac):
            raise ValueError("--resume-dir must be a b_learning_curve run dir with the same --sample-frac")
    args = {"sample_frac": sample_frac, "folds": folds_to_run, "fractions": fractions,
            "n_jobs": n_jobs, "smoke": smoke, "reuse_full": reuse_full, "n_boot": n_boot,
            "resume_dir": str(resume_dir) if resume_dir else None}
    ctx = RunContext("b_learning_curve", sample_frac=sample_frac, smoke=smoke, args=args,
                     seed=SEED, folds_sha256=ensure_folds_sha256(),
                     run_dir=resume_dir)
    print(f"Learning-curve run dir: {ctx.run_dir} (official={ctx.official})", flush=True)

    t_load = time.perf_counter()
    frame = add_external_features(load_application(sample_frac=sample_frac))
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    ids = frame["SK_ID_CURR"].to_numpy(dtype=np.int64)
    fold_ids = fold_assignment(frame)
    folds = get_folds(frame, y)
    X = _features(frame)
    del frame
    load_seconds = time.perf_counter() - t_load
    print(f"loaded {len(y):,} rows, {X.shape[1]} raw columns in {load_seconds:.0f}s", flush=True)

    oof_path, fm_path = ctx.path("oof_predictions.csv"), ctx.path("fold_metrics.csv")
    columns = [column_name(m, f) for f in fractions for m in MODELS]
    if resume_dir and oof_path.exists():
        oof = pd.read_csv(oof_path)
        if not np.array_equal(oof["SK_ID_CURR"].to_numpy(), ids):
            raise ValueError("resume: row order differs")
        fold_rows = pd.read_csv(fm_path).to_dict("records") if fm_path.exists() else []
    else:
        oof = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "fold": fold_ids})
        for c in columns:
            oof[c] = np.nan
        fold_rows = []

    reused = None
    if reuse_full:
        reused = load_reused_full(ids, y, fold_ids)
        for model in MODELS:
            oof[column_name(model, 1.0)] = reused[model]

    done = {(int(r["fold"]), float(r["fraction"])) for r in fold_rows if r.get("source") == "refit"}
    fp = _feature_params()
    for k in folds_to_run:
        train, valid = folds[k - 1]
        todo = [f for f in fractions if (k, f) not in done and not (reuse_full and f >= 1.0)]
        if not todo:
            print(f"fold {k}: nothing to do", flush=True)
        else:
            preds, rows = run_fold(k, X, y, train, valid, todo, n_jobs, smoke, fp)
            for c, p in preds.items():
                oof.loc[valid, c] = p
            fold_rows.extend(rows)
        if reuse_full:
            from src.metrics import calculate_metrics
            for model in MODELS:
                if not any(r["fold"] == k and r["fraction"] == 1.0 and r["model"] == model for r in fold_rows):
                    m = calculate_metrics(y[valid], reused[model][valid])
                    fold_rows.append({"fold": k, "fraction": 1.0, "model": model,
                                      "source": "reused_official_oof", "n_train": int(len(train)),
                                      "n_train_pos": int(y[train].sum()), "n_valid": int(len(valid)),
                                      **{kk: m[kk] for kk in ("AUROC", "PR-AUC", "Brier", "ECE")}})
        # checkpoint after every fold (own run dir only)
        oof.to_csv(oof_path, index=False)
        pd.DataFrame(fold_rows).to_csv(fm_path, index=False)

    rows_done = oof["fold"].isin(folds_to_run).to_numpy()
    sub = oof.loc[rows_done].reset_index(drop=True)
    if sub[columns].isna().any().any():
        raise ValueError("incomplete OOF predictions for the requested folds")
    fm = pd.DataFrame(fold_rows)
    fm = fm[fm["fold"].isin(folds_to_run)]
    n_by_f = fm.groupby("fraction")["n_train"].mean().to_dict()
    pooled, delong = pooled_tables(sub, fractions, n_train_by_fraction=n_by_f)
    pooled.to_csv(ctx.path("pooled_metrics.csv"), index=False)
    delong.to_csv(ctx.path("delong_u1_vs_lgbm.csv"), index=False)
    n_ref = float(n_by_f[max(fractions)])
    plaw = power_law_tables(sub, fractions, n_by_f, n_ref, n_boot=n_boot)
    plaw.to_csv(ctx.path("power_law.csv"), index=False)

    timing = (fm[fm["source"] == "refit"].groupby(["fraction", "model"])
              [["feature_seconds", "fit_seconds"]].sum().reset_index().to_dict("records")
              if (fm["source"] == "refit").any() else [])
    summary = {
        "experiment": "B learning curve (default LightGBM vs U1), features refitted per subsample",
        "official": ctx.official, "sample_frac": sample_frac, "folds": folds_to_run,
        "complete_5_folds": folds_to_run == [1, 2, 3, 4, 5], "fractions": fractions,
        "n_valid_pooled": int(len(sub)), "n_train_mean_by_fraction": n_by_f, "n_ref": n_ref,
        "reuse_full": bool(reuse_full),
        "reuse_sources": {"lgbm": str(R1_LGBM_OOF.relative_to(ROOT)),
                          "u1": f"{U1_RUN_OOF.relative_to(ROOT)}:{U1_REUSE_COLUMN}"} if reuse_full else None,
        "pooled_metrics": pooled.to_dict("records"), "delong_u1_vs_lgbm": delong.to_dict("records"),
        "power_law": plaw.to_dict("records"),
        "power_law_caveat": ("AUROC(n) = a - b*(n/n_ref)^(-c) fitted by least squares to the pooled "
                             f"AUROC at {len(fractions)} training sizes; values at k x n_ref and the "
                             "asymptote a are EXTRAPOLATIONS, not measurements. backtest_* fits "
                             "without the largest fraction and predicts it."),
        "caveats": ["default LightGBM uses class_weight=balanced, so its Brier/ECE are poor by "
                    "construction (R1); compare models on AUROC/PR-AUC",
                    "one subsample seed per fold (nested); subsample noise is folded into the "
                    "per-fraction estimate, not separately quantified"],
        "timing_by_fraction_model_seconds": timing,
        "load_seconds": load_seconds, "total_seconds": time.perf_counter() - t_start,
        "peak_mb": peak_memory_mb(), "smoke": smoke, "n_jobs": n_jobs,
    }
    ctx.path("summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(pooled.to_string(index=False))
    print(delong.to_string(index=False))
    print(f"done in {summary['total_seconds']:.0f}s, peak {summary['peak_mb']:.0f} MB -> {ctx.run_dir}")
    return ctx.run_dir


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample-frac", type=float, default=1.0)
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--fractions", default=DEFAULT_FRACTIONS)
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="fewer trees (U1 400/50, LGBM 50)")
    ap.add_argument("--reuse-full", action="store_true",
                    help="read fraction 1.00 from the official R1 / U1 OOF instead of refitting")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--resume-dir", default=None,
                    help="continue a run of THIS script in its own run dir (skips finished cells)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    return run(sample_frac=a.sample_frac, folds_to_run=[int(k) for k in a.folds.split(",")],
               fractions=a.fractions, n_jobs=a.n_jobs, smoke=a.smoke, reuse_full=a.reuse_full,
               n_boot=a.n_boot, resume_dir=a.resume_dir)


if __name__ == "__main__":
    main()
