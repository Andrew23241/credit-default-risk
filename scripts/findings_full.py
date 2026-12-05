"""Multi-fold runner for the Checkpoint C findings F2 (EXT_SOURCE dependence) and F4
(interpretability cost), and shared helpers for their full-data mode.

Protocol (same for every finding):
  * ``load_application(sample_frac)`` (+ external features), fixed outer folds from
    data/processed/folds.csv via ``src.folds.get_folds``;
  * for each requested outer fold, the E2 encoder (FoldCategoricalEncoder) is fitted on that
    fold's outer-train rows only (``scripts.pilots.common.encoded_fold``); every model of every
    arm is fitted on the same outer-train rows; the outer-validation rows are only predicted;
  * predictions of all requested folds are pooled into one OOF table per finding
    (SK_ID_CURR, fold, TARGET, one column per arm) and scored once: pooled OOF AUROC, paired
    DeLong vs the finding's reference arm, per-fold AUROC, and subgroup tables.

No statistic of validation rows is used for any choice (feature lists, monotone signs, WoE
bins, top-k columns are all fixed a priori or fitted on outer-train rows).

Output location: ``make_run_dir`` / ``RunContext``. A run is official (results/runs/, rows in
results/results_master.csv) only when sample_frac == 1.0, all five folds are requested and
--smoke is not given; everything else lands in results/smoke/.

Encoder caching: ``--cache auto`` (default) reuses results/smoke/_pilot_cache for sampled runs
(same key as the pilots: sample_frac, fold, folds.csv hash) and disables caching for
sample_frac == 1.0 (each full-size fold matrix is ~0.9 GB). ``--cache on`` with
sample_frac == 1.0 caches under results/runs/_cache instead; ``--cache off`` never caches.

Usage (shared runner: one encoder fit per fold feeds both findings):
  python scripts/findings_full.py --findings f2 f4 --sample-frac 1.0 --folds 1 2 3 4 5 --n-jobs 4
The single-finding scripts accept the same flags:
  python scripts/pilots/f2_ext_source_dependence.py --sample-frac 1.0 --folds 1 2 3 4 5
  python scripts/pilots/f4_interpretability_cost.py --sample-frac 1.0 --folds 1 2 3 4 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots import common  # noqa: E402
from src.folds import N_SPLITS, ensure_folds_sha256  # noqa: E402
from src.metrics import calculate_metrics, delong_test  # noqa: E402
from src.results_log import RESULTS_ROOT, RunContext, is_official, metrics_to_master  # noqa: E402

SEED = common.SEED
ALL_FOLDS = tuple(range(1, N_SPLITS + 1))
FULL_CACHE_DIR = ROOT / RESULTS_ROOT / "runs" / "_cache"


# ----- CLI ----------------------------------------------------------------------------------

def add_common_args(parser: argparse.ArgumentParser, default_frac: float = 0.2,
                    default_folds=(1,), default_n_jobs: int = 4) -> argparse.ArgumentParser:
    parser.add_argument("--sample-frac", type=float, default=default_frac,
                        help="stratified sample of application_train (1.0 = full data)")
    parser.add_argument("--folds", type=int, nargs="+", default=list(default_folds),
                        choices=list(ALL_FOLDS), help="outer folds (1..5) to fit and pool")
    parser.add_argument("--n-jobs", type=int, default=default_n_jobs)
    parser.add_argument("--smoke", action="store_true",
                        help="force results/smoke/ even for sample_frac 1.0")
    parser.add_argument("--cache", choices=["auto", "on", "off"], default="auto",
                        help="encoded fold matrix cache (see module docstring)")
    parser.add_argument("--pooled", action="store_true",
                        help="use the pooled multi-fold mode even for a single fold")
    return parser


def normalise_folds(folds) -> list[int]:
    out = sorted({int(f) for f in folds})
    bad = [f for f in out if f not in ALL_FOLDS]
    if not out or bad:
        raise ValueError(f"folds must be a non-empty subset of {ALL_FOLDS}, got {folds}")
    return out


def run_is_official(sample_frac: float, folds, smoke: bool) -> bool:
    """Official only for full data, all five outer folds and no --smoke."""
    return is_official(sample_frac, smoke) and tuple(normalise_folds(folds)) == ALL_FOLDS


def use_pooled_mode(args) -> bool:
    """Pilot (single-fold, legacy outputs) unless several folds or --pooled are requested."""
    return bool(getattr(args, "pooled", False)) or len(normalise_folds(args.folds)) > 1


def make_context(name: str, args, extra_args: dict | None = None) -> RunContext:
    folds = normalise_folds(args.folds)
    official = run_is_official(args.sample_frac, folds, args.smoke)
    run_args = {"sample_frac": args.sample_frac, "folds": folds, "n_jobs": args.n_jobs,
                "smoke_flag": bool(args.smoke), "cache": args.cache, "official": official,
                "argv": sys.argv[1:]}
    run_args.update(extra_args or {})
    return RunContext(name, sample_frac=args.sample_frac, smoke=not official, args=run_args,
                      folds_sha256=ensure_folds_sha256(), seed=SEED)


# ----- encoded folds ------------------------------------------------------------------------

def resolve_cache(cache: str, sample_frac: float) -> str:
    """'pilot' (results/smoke/_pilot_cache), 'full' (results/runs/_cache) or 'off'."""
    if cache == "off":
        return "off"
    if float(sample_frac) >= 1.0:
        return "full" if cache == "on" else "off"
    return "pilot"


def fold_matrices(frame, y, splits, fold: int, sample_frac: float, cache: str = "auto") -> dict:
    """E2 matrices for one outer fold (encoder fitted on that fold's outer-train rows)."""
    mode = resolve_cache(cache, sample_frac)
    if mode == "pilot":
        return common.encoded_fold(frame, y, splits, fold=fold, sample_frac=sample_frac,
                                   use_cache=True)
    if mode == "off":
        return common.encoded_fold(frame, y, splits, fold=fold, sample_frac=sample_frac,
                                   use_cache=False)
    # full-data cache outside results/smoke (same key format as the pilot cache)
    train_idx, valid_idx = splits[fold - 1]
    key = f"frac{sample_frac}_fold{fold}_{ensure_folds_sha256()[:12]}"
    path = FULL_CACHE_DIR / f"{key}.npz"
    if path.exists():
        data = np.load(path, allow_pickle=False)
        return {"train": data["train"], "valid": data["valid"],
                "names": [str(n) for n in data["names"]], "train_idx": train_idx,
                "valid_idx": valid_idx, "encode_seconds": float(data["encode_seconds"])}
    enc = common.encoded_fold(frame, y, splits, fold=fold, sample_frac=sample_frac,
                              use_cache=False)
    FULL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, train=enc["train"], valid=enc["valid"],
             names=np.asarray(enc["names"], dtype=str), encode_seconds=enc["encode_seconds"])
    os.replace(tmp, path)
    return enc


# ----- pooled OOF scoring -------------------------------------------------------------------

def build_oof(frame, y, fold_outputs: dict, arms: list[str]) -> pd.DataFrame:
    """Pooled OOF table from {fold: {"valid_idx", "preds": {arm: array}}}."""
    parts = []
    for fold in sorted(fold_outputs):
        out = fold_outputs[fold]
        idx = np.asarray(out["valid_idx"])
        part = pd.DataFrame({"SK_ID_CURR": frame["SK_ID_CURR"].to_numpy()[idx],
                             "fold": fold, "TARGET": y[idx], "_row": idx})
        for arm in arms:
            part[arm] = np.asarray(out["preds"][arm], dtype=np.float64)
        parts.append(part)
    oof = pd.concat(parts, ignore_index=True)
    if oof["_row"].duplicated().any():
        raise AssertionError("a row was predicted by more than one outer fold")
    return oof


def save_oof(ctx: RunContext, oof: pd.DataFrame, name: str) -> Path:
    path = ctx.path(Path("oof") / f"{name}.csv")
    oof.drop(columns=["_row"], errors="ignore").to_csv(path, index=False)
    return path


def arm_metrics_table(oof: pd.DataFrame, arms: list[str], reference: str) -> pd.DataFrame:
    """Pooled OOF metrics per arm, DeLong vs ``reference``, and mean/std of per-fold AUROC."""
    y = oof["TARGET"].to_numpy()
    rows = []
    for arm in arms:
        p = oof[arm].to_numpy()
        m = calculate_metrics(y, p)
        per_fold = [calculate_metrics(g["TARGET"].to_numpy(), g[arm].to_numpy())["AUROC"]
                    for _, g in oof.groupby("fold")]
        row = {"arm": arm, "n": int(len(y)), "n_pos": int(y.sum()),
               **{k: m[k] for k in ("AUROC", "Gini", "PR-AUC", "Brier", "KS", "ECE")},
               "auroc_fold_mean": float(np.mean(per_fold)),
               "auroc_fold_std": float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else np.nan}
        if arm != reference:
            d = delong_test(y, p, oof[reference].to_numpy())
            row.update({"reference": reference, "delta_vs_reference": d["delta"],
                        "se": d["se"], "ci95_low": d["ci_low"], "ci95_high": d["ci_high"],
                        "p": d["p"]})
        rows.append(row)
    return pd.DataFrame(rows)


def per_fold_table(oof: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    rows = []
    for fold, g in oof.groupby("fold"):
        row = {"fold": int(fold), "n": int(len(g)), "n_pos": int(g["TARGET"].sum())}
        for arm in arms:
            row[f"auroc_{arm}"] = calculate_metrics(g["TARGET"].to_numpy(),
                                                    g[arm].to_numpy())["AUROC"]
        rows.append(row)
    return pd.DataFrame(rows)


def log_master(ctx: RunContext, oof: pd.DataFrame, arms: list[str], exp_prefix: str,
               model_of: dict, n_features_of: dict, train_time_of: dict | None = None) -> Path:
    """Per-fold and pooled ('all') rows per arm (same convention as the ablation runner)."""
    rows = []
    for arm in arms:
        groups = [(str(int(f)), g) for f, g in oof.groupby("fold")] + [("all", oof)]
        for fold, g in groups:
            m = calculate_metrics(g["TARGET"].to_numpy(), g[arm].to_numpy())
            rows.append(ctx.master_row(
                exp_id=f"{exp_prefix}_{arm}", model=model_of.get(arm, arm),
                feature_set=f"{exp_prefix}_{arm}", external_sources="internal+external",
                ablation_tag=exp_prefix, fold=fold, n_features=n_features_of.get(arm),
                train_time_s=(train_time_of or {}).get(arm) if fold == "all" else None,
                n_rows=int(len(g)), **metrics_to_master(m)))
    return ctx.log(rows)


def write_json(path: Path, payload: dict) -> Path:
    Path(path).write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return Path(path)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


# ----- driver -------------------------------------------------------------------------------

def run_findings(findings: list[str], args) -> dict:
    """Fit every requested finding on every requested fold, sharing one encoder fit per fold.

    Each finding module provides NAME, ARMS, fold_arms(enc, frame, y, raw_X, n_jobs) and
    report(ctx, oof, fold_extras, frame, y, args).
    """
    from scripts.pilots import f2_ext_source_dependence as f2
    from scripts.pilots import f4_interpretability_cost as f4
    modules = {"f2": f2, "f4": f4}
    unknown = sorted(set(findings) - set(modules))
    if unknown:
        raise ValueError(f"unknown findings {unknown}; choose from {sorted(modules)}")
    folds = normalise_folds(args.folds)
    t0 = time.perf_counter()
    contexts = {k: make_context(modules[k].POOLED_NAME, args) for k in findings}
    for k, ctx in contexts.items():
        print(f"[{k}] run_dir: {ctx.run_dir} (official={ctx.official})", flush=True)

    frame, y, splits = common.load_sample(args.sample_frac)
    load_seconds = time.perf_counter() - t0
    raw_X = None
    if "f4" in findings:
        from src.predict_kaggle import _features
        raw_X = _features(frame)
    print(f"loaded {len(frame)} rows ({load_seconds:.0f}s); folds {folds}", flush=True)

    outputs = {k: {} for k in findings}
    encode_seconds = {}
    for fold in folds:
        tf = time.perf_counter()
        enc = fold_matrices(frame, y, splits, fold, args.sample_frac, args.cache)
        encode_seconds[fold] = time.perf_counter() - tf
        print(f"fold {fold}: train {enc['train'].shape} valid {enc['valid'].shape} "
              f"(encode/load {encode_seconds[fold]:.0f}s)", flush=True)
        for k in findings:
            ts = time.perf_counter()
            res = modules[k].fold_arms(enc, frame, y, raw_X, n_jobs=args.n_jobs)
            res["valid_idx"] = enc["valid_idx"]
            res["seconds"] = time.perf_counter() - ts
            outputs[k][fold] = res
            print(f"  [{k}] fold {fold} done in {res['seconds']:.0f}s", flush=True)
        del enc

    results = {}
    for k in findings:
        mod, ctx = modules[k], contexts[k]
        oof = build_oof(frame, y, outputs[k], mod.ARMS)
        timing = {"load_seconds": load_seconds, "encode_seconds_by_fold": encode_seconds,
                  "finding_seconds_by_fold": {f: o["seconds"] for f, o in outputs[k].items()},
                  "total_seconds": time.perf_counter() - t0}
        results[k] = mod.report(ctx, oof, {f: o for f, o in outputs[k].items()}, frame, y,
                                args, timing)
        print(f"[{k}] run_dir: {ctx.run_dir}", flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--findings", nargs="+", default=["f2", "f4"], choices=["f2", "f4"])
    add_common_args(parser, default_frac=0.2, default_folds=ALL_FOLDS)
    args = parser.parse_args(argv)
    run_findings(args.findings, args)


if __name__ == "__main__":
    main()
