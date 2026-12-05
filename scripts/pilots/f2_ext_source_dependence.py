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
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.metrics import calculate_metrics, delong_test  # noqa: E402

N_JOBS = 4
SAMPLE_FRAC = 0.2
FOLD = 1
MIN_POS_FOR_DELONG = 10
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def is_ext_column(name: str) -> bool:
    return "ext_source" in name.lower() or name == "neighbors_target_mean_500"


def fit_predict(Xtr, ytr, Xva):
    start = time.perf_counter()
    model = baseline_lgbm(n_jobs=N_JOBS)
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


def main():
    t0 = time.perf_counter()
    run_dir = pilot_run_dir("f2_ext_source_dependence", sample_frac=SAMPLE_FRAC,
                            args={"fold": FOLD, "n_jobs": N_JOBS})
    frame, y, splits = load_sample(SAMPLE_FRAC)
    enc = encoded_fold(frame, y, splits, fold=FOLD, sample_frac=SAMPLE_FRAC)
    tr_idx, va_idx = enc["train_idx"], enc["valid_idx"]
    ytr, yva = y[tr_idx], y[va_idx]
    names = enc["names"]
    drop_mask = np.array([is_ext_column(n) for n in names])
    dropped = [n for n, d in zip(names, drop_mask) if d]
    keep = ~drop_mask
    print(f"train {enc['train'].shape} valid {enc['valid'].shape}; dropping {drop_mask.sum()} cols")

    p_base, s_base = fit_predict(enc["train"], ytr, enc["valid"])
    p_noext, s_noext = fit_predict(enc["train"][:, keep], ytr, enc["valid"][:, keep])

    raw_va = frame.iloc[va_idx]
    n_missing = raw_va[EXT].isna().sum(axis=1).to_numpy()
    bureau_col = "bureau_credit_count" if "bureau_credit_count" in frame.columns else None
    groups = [("all", np.ones(len(yva), dtype=bool))]
    for k in range(4):
        groups.append((f"ext_missing=={k}", n_missing == k))
    groups.append(("thin_file (>=2 EXT missing)", n_missing >= 2))
    groups.append(("not_thin (<=1 EXT missing)", n_missing <= 1))
    bureau_info = {"column": bureau_col}
    if bureau_col is not None:
        bc = raw_va[bureau_col]
        bureau_info.update({"n_nan": int(bc.isna().sum()), "n_zero": int((bc == 0).sum())})
        no_bureau = (bc.isna() | (bc == 0)).to_numpy()
        groups.append(("no_bureau_history", no_bureau))
        groups.append(("has_bureau_history", ~no_bureau))
        groups.append(("thin_file & no_bureau", no_bureau & (n_missing >= 2)))
    for k in range(3):
        groups.append((f"EXT_SOURCE_{k+1} missing", raw_va[EXT[k]].isna().to_numpy()))

    rows = [subgroup_row(g, m, yva, p_base, p_noext) for g, m in groups]
    table = pd.DataFrame(rows)
    table.to_csv(Path(run_dir) / "subgroups.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    summary = {
        "pilot": "F2 EXT_SOURCE dependence", "fold": FOLD, "sample_frac": SAMPLE_FRAC,
        "seed": SEED, "n_train": int(len(tr_idx)), "n_valid": int(len(va_idx)),
        "n_features_baseline": int(len(names)), "n_features_no_ext": int(keep.sum()),
        "dropped_columns": dropped,
        "metrics_baseline": calculate_metrics(yva, p_base),
        "metrics_no_ext": calculate_metrics(yva, p_noext),
        "delong_overall": delong_test(yva, p_base, p_noext),
        "subgroups": rows, "bureau_subgroup_source": bureau_info,
        "fit_seconds": {"baseline": s_base, "no_ext": s_noext},
        "total_seconds": time.perf_counter() - t0,
        "note": "single fold of a 20% sample; noisy pilot numbers, not final results",
    }
    np.savez_compressed(Path(run_dir) / "valid_preds.npz", y=yva, baseline=p_base,
                        no_ext=p_noext, n_ext_missing=n_missing)
    write_summary(run_dir, summary)
    print("run_dir:", run_dir)


if __name__ == "__main__":
    main()
