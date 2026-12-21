"""Build the SEQ-MIL block 'nn' per outer fold (history-only neural member).

Pack (label-free, once): src/seq_pack.py -> results/push/seq_pack/ (smoke: results/push/smoke_nn/seq_pack/).
Per fold k (labels: outer-train applicants of fold k only):
  * FoldScaler (scalers / clips / categorical vocabularies) fitted on outer-train applicants' loans;
  * inner K-fold (default 3) over outer-train applicants, grouped by applicant
    (default_rng(42 + k).integers(0, K) over sorted unique ids); each inner network trains on the
    other K-1 parts with early stopping on a stratified 10 % holdout of them;
  * fit rows get the prediction of the inner network that did not see them; valid and test rows
    get the average of the K inner networks.
Writes results/push/nn/fold{k}_{fit,valid,test}.npy (rows in cache order), fold{k}_names.json,
diag_fold{k}.json. Columns: nn_logit, nn_prev, nn_bur (per-table additive parts of the logit),
nn_{prev,bur}_attmax (max gated-attention weight), nn_{prev,bur}_attrank (recency rank of the
most-attended loan).

Usage: python -m scripts.push.build_seq_nn --pack-only               (label-free pack, once)
       python -m scripts.push.build_seq_nn --folds 1 2 3 4 5 --n-jobs 8
       python -m scripts.push.build_seq_nn --smoke            (3 % of applicants, fold 1, 1 epoch)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.seq_pack import is_packed, pack  # noqa: E402
# torch / src.seq_mil are imported in main() after the pack, so the spawned pack child stays small

PUSH = ROOT / "results" / "push"
RAW = ROOT / "data" / "raw"
TABLES = PUSH / "loan_tables"


def _static_loader(name):
    def load():
        path = TABLES / f"{name}.parquet"
        if not path.exists():  # builds both loan tables (label-free) via src/loan_level.py
            from src.loan_level import load_tables
            load_tables()
        df = pd.read_parquet(path)
        for c in df.columns:
            if df[c].dtype == np.float64:
                df[c] = df[c].astype(np.float32)
        return df
    return load


def _pack_job(pack_dir, keep, chunksize):
    """Runs in a spawned child so the pandas heap of the pack goes back to the OS before
    training (the parent then only holds memory maps)."""
    pack(pack_dir, RAW, _static_loader("prev"), _static_loader("bureau"), keep_ids=keep,
         chunksize=chunksize, log=lambda s: print(s, flush=True))


def run_pack(pack_dir, keep, chunksize):
    import multiprocessing as mp
    t0 = time.perf_counter()
    proc = mp.get_context("spawn").Process(target=_pack_job, args=(str(pack_dir), keep, chunksize))
    proc.start()
    proc.join()
    if proc.exitcode != 0 or not is_packed(pack_dir):
        raise SystemExit(f"pack failed (exit code {proc.exitcode})")
    print(f"pack: {time.perf_counter() - t0:.0f}s -> {pack_dir}", flush=True)


def main(a):
    out = PUSH / ("smoke_nn" if a.smoke else "nn")
    pack_dir = Path(a.pack_dir) if a.pack_dir else (out / "seq_pack" if a.smoke else PUSH / "seq_pack")
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    y = np.asarray(m["y"], dtype=np.int32)
    train_ids = np.asarray(m["train_ids"], dtype=np.int64)
    test_ids = np.asarray(m["test_ids"], dtype=np.int64)
    keep = None
    if a.smoke:
        allid = np.sort(np.concatenate([train_ids, test_ids]))
        keep = np.sort(np.random.default_rng(0).choice(allid, int(a.smoke_frac * len(allid)),
                                                       replace=False))
    if a.repack or not is_packed(pack_dir):
        if a.repack and (pack_dir / "pack_meta.json").exists():
            (pack_dir / "pack_meta.json").unlink()
        run_pack(pack_dir, keep, a.chunksize)
    if a.pack_only:
        return
    import torch
    import torch._dynamo  # noqa: F401  (imported lazily by torch.optim; fail early if RAM is short)
    from sklearn.metrics import roc_auc_score

    from src.seq_mil import OUT_NAMES, FoldScaler, Packed, crossfit_predict
    torch.set_num_threads(a.n_jobs)
    packed = Packed(pack_dir)
    fit_kw = dict(max_epochs=a.epochs, patience=a.patience, batch=a.batch, lr=a.lr)
    if a.max_batches:
        fit_kw["max_batches"] = a.max_batches
    for k in a.folds:
        t0 = time.perf_counter()
        tr = np.asarray(m["folds"][k - 1]["train"])
        va = np.asarray(m["folds"][k - 1]["valid"])
        parts = [train_ids[tr], train_ids[va], test_ids]
        ylab = [y[tr], y[va], None]
        if keep is not None:
            sel = [np.isin(p, keep) for p in parts]
            parts = [p[s] for p, s in zip(parts, sel)]
            ylab = [yl[s] if yl is not None else None for yl, s in zip(ylab, sel)]
        scaler = FoldScaler(packed, parts[0], seed=42 + k)
        P_fit, (P_va, P_te), infos = crossfit_predict(
            packed, parts[0], ylab[0], [parts[1], parts[2]], n_inner=a.inner, seed=42 + k,
            scaler=scaler, log=lambda s: print(s, flush=True), **fit_kw)
        for p, P, ids in zip(("fit", "valid", "test"), (P_fit, P_va, P_te), parts):
            np.save(out / f"fold{k}_{p}.npy", P.astype(np.float32))
            if keep is not None:
                np.save(out / f"fold{k}_{p}_ids.npy", ids)
        (out / f"fold{k}_names.json").write_text(json.dumps(OUT_NAMES), encoding="utf-8")
        cov = {}
        for p, ids in zip(("fit", "valid", "test"), parts):
            n_prev = packed.loans("prev", ids)[2]
            n_bur = packed.loans("bur", ids)[2]
            cov[p] = {"n": int(len(ids)), "has_prev": float((n_prev > 0).mean()),
                      "has_bur": float((n_bur > 0).mean()),
                      "has_any": float(((n_prev + n_bur) > 0).mean())}
        oof_auc = float(roc_auc_score(ylab[0], P_fit[:, 0]))
        valid_auc = float(roc_auc_score(ylab[1], P_va[:, 0]))
        diag = {"fold": k, "seconds": time.perf_counter() - t0, "n_inner": a.inner,
                "fit_kw": fit_kw, "coverage": cov, "inner": infos,
                "fit_crossfit_auc": oof_auc, "valid_auc_pilot": valid_auc,
                "mean_logit": {p: float(np.nanmean(P[:, 0])) for p, P in
                               zip(("fit", "valid", "test"), (P_fit, P_va, P_te))},
                "nan_share": {p: np.isnan(P).mean(0).round(4).tolist() for p, P in
                              zip(("fit", "valid", "test"), (P_fit, P_va, P_te))},
                "smoke": bool(a.smoke)}
        (out / f"diag_fold{k}.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")
        print(f"fold {k}: inner holdout AUROC "
              f"{np.mean([i['best_holdout_auc'] for i in infos]):.4f}, fit cross-fit AUROC "
              f"{oof_auc:.4f}, valid AUROC (pilot) {valid_auc:.4f}, has_any fit/valid/test "
              f"{cov['fit']['has_any']:.3f}/{cov['valid']['has_any']:.3f}/"
              f"{cov['test']['has_any']:.3f}, {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--n-jobs", type=int, default=8, help="torch.set_num_threads")
    p.add_argument("--inner", type=int, default=3, help="inner cross-fit folds for fit rows")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--max-batches", type=int, default=0, help="cap batches per epoch (debug)")
    p.add_argument("--chunksize", type=int, default=1_000_000)
    p.add_argument("--pack-dir", default="")
    p.add_argument("--repack", action="store_true")
    p.add_argument("--pack-only", action="store_true", help="build the label-free pack and exit")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-frac", type=float, default=0.03)
    args = p.parse_args()
    if args.smoke:
        args.folds, args.epochs = [1], 1
        args.n_jobs = min(args.n_jobs, 2)
    main(args)
