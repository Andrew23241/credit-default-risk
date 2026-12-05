"""Pilot F2: dependence on third-party bureau scores (EXT_SOURCE_1..3).

Single outer fold (fold 1) of a 20% stratified sample; cached E2 encoder matrices.
Variants (same LightGBM params, seed 42, fitted on fold-1 outer-train rows):
  baseline = cached E2 matrix (all columns)
  no_ext   = drop every column whose name contains 'ext_source' (case-insensitive) plus
             neighbors_target_mean_500 (its kNN space is built on EXT_SOURCE_1..3).
             Macro/occupation 'ext_*' columns (ext_cpi_*, ext_occ_*, ...) are external
             economic data, not EXT_SOURCE, and are kept.

Evaluated on the fold-1 validation rows, overall and by subgroups defined from the RAW
frame: number of missing EXT_SOURCE_1..3 (0/1/2/3), thin-file (>=2 missing), no bureau
history (bureau_credit_count missing/0 after the left merge of bureau.csv).

Single-fold 20% numbers are noisy: this is a cost/benefit pilot, not a result.

CLI (defaults reproduce the pilot exactly: --sample-frac 0.2 --folds 1 --n-jobs 4):
  --sample-frac F  --folds K [K ...]  --n-jobs N  --smoke  --cache {auto,on,off}  --pooled
With several folds (or --pooled) the pooled multi-fold mode of scripts/findings_full.py is
used: per outer fold the encoder and both LightGBMs are fitted on that fold's outer-train
rows only; validation predictions are pooled into oof/f2_oof.csv (SK_ID_CURR, fold, TARGET,
baseline, no_ext) and scored once (pooled OOF AUROC, DeLong with-minus-without EXT, the same
subgroups on the pooled OOF rows, per-fold AUROC). Full data, all 5 folds:
  python scripts/pilots/f2_ext_source_dependence.py --sample-frac 1.0 --folds 1 2 3 4 5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from scripts import findings_full as ff  # noqa: E402
from src.metrics import calculate_metrics, delong_test  # noqa: E402

N_JOBS = 4
SAMPLE_FRAC = 0.2
FOLD = 1
MIN_POS_FOR_DELONG = 10
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
POOLED_NAME = "findings_f2_ext_source_dependence"
ARMS = ["baseline", "no_ext"]


def is_ext_column(name: str) -> bool:
    return "ext_source" in name.lower() or name == "neighbors_target_mean_500"


def fit_predict(Xtr, ytr, Xva, n_jobs=N_JOBS):
    start = time.perf_counter()
    model = baseline_lgbm(n_jobs=n_jobs)
    model.fit(Xtr, ytr)
    return model.predict_proba(Xva)[:, 1], time.perf_counter() - start


def subgroup_row(name, mask, y, p_base, p_noext):
    n = int(mask.sum())
    pos = int(y[mask].sum()) if n else 0
    row = {"subgroup": name, "n": n, "n_pos": pos,
           "default_rate": float(pos / n) if n else float("nan")}
    if n == 0 or pos == 0 or pos == n:
        row["note"] = "single class or empty: AUROC undefined"
        return row
    d = delong_test(y[mask], p_base[mask], p_noext[mask])
    row.update({"auroc_with_ext": d["auc1"], "auroc_without_ext": d["auc2"],
                "delta_with_minus_without": d["delta"], "ci_low": d["ci_low"],
                "ci_high": d["ci_high"], "p": d["p"]})
    if pos < MIN_POS_FOR_DELONG or (n - pos) < MIN_POS_FOR_DELONG:
        row["note"] = f"fewer than {MIN_POS_FOR_DELONG} events in a class: DeLong unreliable"
    return row


def subgroup_masks(raw_rows):
    """Subgroups defined from RAW columns of the scored rows (no labels, no predictions)."""
    n_missing = raw_rows[EXT].isna().sum(axis=1).to_numpy()
    bureau_col = "bureau_credit_count" if "bureau_credit_count" in raw_rows.columns else None
    groups = [("all", np.ones(len(raw_rows), dtype=bool))]
    for k in range(4):
        groups.append((f"ext_missing=={k}", n_missing == k))
    groups.append(("thin_file (>=2 EXT missing)", n_missing >= 2))
    groups.append(("not_thin (<=1 EXT missing)", n_missing <= 1))
    bureau_info = {"column": bureau_col}
    if bureau_col is not None:
        bc = raw_rows[bureau_col]
        bureau_info.update({"n_nan": int(bc.isna().sum()), "n_zero": int((bc == 0).sum())})
        no_bureau = (bc.isna() | (bc == 0)).to_numpy()
        groups.append(("no_bureau_history", no_bureau))
        groups.append(("has_bureau_history", ~no_bureau))
        groups.append(("thin_file & no_bureau", no_bureau & (n_missing >= 2)))
    for k in range(3):
        groups.append((f"EXT_SOURCE_{k+1} missing", raw_rows[EXT[k]].isna().to_numpy()))
    return groups, n_missing, bureau_info


# ----- pooled multi-fold mode (scripts/findings_full.py) ------------------------------------

def fold_arms(enc, frame, y, raw_X=None, n_jobs=N_JOBS):
    """Both arms for one outer fold, fitted on that fold's outer-train rows only."""
    ytr = y[enc["train_idx"]]
    names = enc["names"]
    drop_mask = np.array([is_ext_column(n) for n in names])
    keep = ~drop_mask
    p_base, s_base = fit_predict(enc["train"], ytr, enc["valid"], n_jobs=n_jobs)
    p_noext, s_noext = fit_predict(enc["train"][:, keep], ytr, enc["valid"][:, keep],
                                   n_jobs=n_jobs)
    return {"preds": {"baseline": p_base, "no_ext": p_noext},
            "n_train": int(len(ytr)), "n_valid": int(len(enc["valid_idx"])),
            "n_features": {"baseline": int(len(names)), "no_ext": int(keep.sum())},
            "dropped_columns": [n for n, d in zip(names, drop_mask) if d],
            "fit_seconds": {"baseline": s_base, "no_ext": s_noext}}


def report(ctx, oof, fold_outputs, frame, y, args, timing):
    run_dir = Path(ctx.run_dir)
    oof_path = ff.save_oof(ctx, oof, "f2_oof")
    yo = oof["TARGET"].to_numpy()
    p_base, p_noext = oof["baseline"].to_numpy(), oof["no_ext"].to_numpy()
    raw = frame.iloc[oof["_row"].to_numpy()]
    groups, n_missing, bureau_info = subgroup_masks(raw)
    rows = [subgroup_row(g, m, yo, p_base, p_noext) for g, m in groups]
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "subgroups.csv", index=False)
    arms = ff.arm_metrics_table(oof, ARMS, reference="no_ext")
    arms.to_csv(run_dir / "metrics.csv", index=False)
    folds_tab = ff.per_fold_table(oof, ARMS)
    folds_tab["delta_baseline_minus_no_ext"] = folds_tab["auroc_baseline"] - folds_tab["auroc_no_ext"]
    folds_tab.to_csv(run_dir / "per_fold.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(folds_tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    dropped = sorted({c for o in fold_outputs.values() for c in o["dropped_columns"]})
    nfeat = {f: o["n_features"] for f, o in fold_outputs.items()}
    fit_s = {a: float(sum(o["fit_seconds"][a] for o in fold_outputs.values())) for a in ARMS}
    ff.log_master(ctx, oof, ARMS, "f2", model_of={a: "lightgbm" for a in ARMS},
                  n_features_of=next(iter(nfeat.values())), train_time_of=fit_s)
    summary = {
        "finding": "F2 EXT_SOURCE dependence (pooled OOF over outer folds)",
        "official": ctx.official, "sample_frac": args.sample_frac,
        "folds": sorted(int(f) for f in fold_outputs), "seed": SEED,
        "n_oof": int(len(oof)), "n_oof_pos": int(yo.sum()),
        "n_train_by_fold": {f: o["n_train"] for f, o in fold_outputs.items()},
        "n_features_by_fold": nfeat, "dropped_columns": dropped,
        "metrics_baseline": calculate_metrics(yo, p_base),
        "metrics_no_ext": calculate_metrics(yo, p_noext),
        "delong_overall": delong_test(yo, p_base, p_noext),
        "per_fold": folds_tab.to_dict(orient="records"),
        "subgroups": rows, "bureau_subgroup_source": bureau_info,
        "fit_seconds": fit_s, "timing": timing, "oof_csv": str(oof_path),
        "note": ("pooled OOF predictions; each fold's models fitted on its outer-train rows "
                 "only. DeLong CIs are on pooled OOF rows and ignore training variance."),
    }
    write_summary(run_dir, summary)
    return summary


# ----- single-fold pilot (default) ----------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="F2: dependence on EXT_SOURCE_1..3")
    ff.add_common_args(parser, default_frac=SAMPLE_FRAC, default_folds=(FOLD,),
                       default_n_jobs=N_JOBS)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if ff.use_pooled_mode(args):
        return ff.run_findings(["f2"], args)
    return pilot(args.sample_frac, ff.normalise_folds(args.folds)[0], args.n_jobs, args.cache)


def pilot(sample_frac=SAMPLE_FRAC, fold=FOLD, n_jobs=N_JOBS, cache="auto"):
    t0 = time.perf_counter()
    run_dir = pilot_run_dir("f2_ext_source_dependence", sample_frac=sample_frac,
                            args={"fold": fold, "n_jobs": n_jobs})
    frame, y, splits = load_sample(sample_frac)
    enc = ff.fold_matrices(frame, y, splits, fold, sample_frac, cache)
    tr_idx, va_idx = enc["train_idx"], enc["valid_idx"]
    ytr, yva = y[tr_idx], y[va_idx]
    names = enc["names"]
    drop_mask = np.array([is_ext_column(n) for n in names])
    dropped = [n for n, d in zip(names, drop_mask) if d]
    keep = ~drop_mask
    print(f"train {enc['train'].shape} valid {enc['valid'].shape}; dropping {drop_mask.sum()} cols")

    p_base, s_base = fit_predict(enc["train"], ytr, enc["valid"], n_jobs=n_jobs)
    p_noext, s_noext = fit_predict(enc["train"][:, keep], ytr, enc["valid"][:, keep],
                                   n_jobs=n_jobs)

    raw_va = frame.iloc[va_idx]
    groups, n_missing, bureau_info = subgroup_masks(raw_va)

    rows = [subgroup_row(g, m, yva, p_base, p_noext) for g, m in groups]
    table = pd.DataFrame(rows)
    table.to_csv(Path(run_dir) / "subgroups.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    summary = {
        "pilot": "F2 EXT_SOURCE dependence", "fold": fold, "sample_frac": sample_frac,
        "seed": SEED, "n_train": int(len(tr_idx)), "n_valid": int(len(va_idx)),
        "n_features_baseline": int(len(names)), "n_features_no_ext": int(keep.sum()),
        "dropped_columns": dropped,
        "metrics_baseline": calculate_metrics(yva, p_base),
        "metrics_no_ext": calculate_metrics(yva, p_noext),
        "delong_overall": delong_test(yva, p_base, p_noext),
        "subgroups": rows, "bureau_subgroup_source": bureau_info,
        "fit_seconds": {"baseline": s_base, "no_ext": s_noext},
        "total_seconds": time.perf_counter() - t0,
        "note": f"single fold of a {sample_frac:.0%} sample; noisy pilot numbers, not final results",
    }
    np.savez_compressed(Path(run_dir) / "valid_preds.npz", y=yva, baseline=p_base,
                        no_ext=p_noext, n_ext_missing=n_missing)
    write_summary(run_dir, summary)
    print("run_dir:", run_dir)


if __name__ == "__main__":
    main()
