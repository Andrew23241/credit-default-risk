"""Build block 'll2' (loan-level target propagation v2 on contract-sequence tables).

  ll2_card_*  credit-card contracts (credit_card_balance sequences + previous_application terms)
  ll2_inst_*  instalment / POS contracts (installments_payments + POS_CASH_balance sequences +
              terms)

Per outer fold k only the TARGET of the fold's outer-train applicants is read (copied onto
their contracts); their contracts get inner cross-fitted logits (5 applicant groups,
default_rng(42 + k)); valid / test contracts are scored by the full outer-train model. Per
applicant: mean / max / min / std / count / most recent contract logit (src/loan_level2.py).

Writes results/push/ll2/fold{k}_{fit,valid,test}.npy, fold{k}_names.json, diag_fold{k}.json.
Full builds cache the label-free contract tables in results/push/loan_tables/ll2_{card,inst}.parquet.
Smoke (--smoke): ~4% of applicants (src.crossfit.smoke_ids), fold 1, out results/push/smoke_ll2/,
no cache.

Usage: python -m scripts.push.build_ll2 --folds 1 2 3 4 5 [--n-jobs 4] [--smoke]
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

from src import loan_level2 as l2  # noqa: E402
from src.crossfit import PUSH, coverage, fold_parts, load_meta, save_block, smoke_ids  # noqa: E402

RAW = ROOT / "data" / "raw"
CACHE = PUSH / "loan_tables"


def _mem():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(mi.rss / 1e9, 2), round(getattr(mi, "peak_wset", mi.rss) / 1e9, 2)
    except Exception:  # pragma: no cover
        return None, None


def _tables(names, sample):
    terms, out = None, {}
    for n in names:
        path = CACHE / f"ll2_{n}.parquet"
        t = time.perf_counter()
        if sample is None and path.exists():
            out[n] = pd.read_parquet(path)
            src = "cache"
        else:
            if terms is None:
                terms = l2.prev_terms(RAW, sample)
            out[n] = l2.BUILDERS[n](RAW, sample, terms)
            src = "built"
            if sample is None:
                CACHE.mkdir(parents=True, exist_ok=True)
                out[n].to_parquet(path)
        rss, peak = _mem()
        print(f"{n} contract table {src}: {out[n].shape}, {out[n][l2.KEY].nunique()} applicants, "
              f"{time.perf_counter() - t:.0f}s, rss {rss} GB peak {peak} GB", flush=True)
    return out


def main(a):
    t_all = time.perf_counter()
    meta = load_meta()
    sample, folds, block = None, a.folds, "ll2"
    if a.smoke:
        sample = smoke_ids(np.concatenate([np.asarray(meta["train_ids"]),
                                           np.asarray(meta["test_ids"])]))
        folds, block = [1], "smoke_ll2"
        print(f"SMOKE: {len(sample)} applicants, fold 1 only", flush=True)
    tables = _tables(a.tables, sample)
    y = np.asarray(meta["y"], dtype=np.int32)
    train_ids = np.asarray(meta["train_ids"], dtype=np.int64)
    for k in folds:
        t0 = time.perf_counter()
        parts = fold_parts(meta, k)
        tr_idx = np.asarray(meta["folds"][k - 1]["train"], dtype=np.int64)
        y_by_id = pd.Series(y[tr_idx], index=train_ids[tr_idx])
        if sample is not None:
            parts = tuple(p[np.isin(p, sample)] for p in parts)
            y_by_id = y_by_id[y_by_id.index.isin(sample)]
        held = np.concatenate(parts[1:])
        assert not np.isin(y_by_id.index.to_numpy(), held).any()
        mats, names, diag = [[], [], []], [], {"fold": k, "smoke": bool(a.smoke), "tables": {}}
        for n, table in tables.items():
            t1 = time.perf_counter()
            F_fit, F_va, F_te, nm, d = l2.fold_features(table, n, y_by_id, *parts, seed=42 + k,
                                                        n_jobs=a.n_jobs)
            for i, F in enumerate((F_fit, F_va, F_te)):
                mats[i].append(F)
            names += nm
            d["seconds"] = round(time.perf_counter() - t1, 1)
            d["coverage"] = {p: coverage(F, nm)[nm[0]] for p, F in
                             zip(("fit", "valid", "test"), (F_fit, F_va, F_te))}
            d["contract_features"] = [c for c in table.columns if c not in (l2.KEY, "order_time")]
            diag["tables"][n] = d
            rss, peak = _mem()
            print(f"fold {k} {n}: {d['n_features']} contract features, contracts fit/valid/test "
                  f"{d['n_contracts_fit']}/{d['n_contracts_valid']}/{d['n_contracts_test']}, "
                  f"{d['seconds']:.0f}s | outer-train inner-OOF AUROC contract "
                  f"{d['inner_oof_contract_auroc']:.4f}, applicant mean "
                  f"{d['inner_oof_applicant_auroc_mean']:.4f} max "
                  f"{d['inner_oof_applicant_auroc_max']:.4f} | coverage fit/valid/test "
                  f"{d['coverage']['fit']:.3f}/{d['coverage']['valid']:.3f}/"
                  f"{d['coverage']['test']:.3f} | rss {rss} GB peak {peak} GB", flush=True)
        F = [np.hstack(m).astype(np.float32) for m in mats]
        out = save_block(block, k, *F, names)
        diag["names"], diag["shapes"] = names, [list(f.shape) for f in F]
        diag["seconds_total"] = round(time.perf_counter() - t0, 1)
        diag["rss_gb"], diag["peak_gb"] = _mem()
        diag["n_jobs"] = a.n_jobs
        (out / f"diag_fold{k}.json").write_text(json.dumps(diag, indent=1, default=float),
                                                encoding="utf-8")
        print(f"fold {k}: {len(names)} ll2 columns -> {out}, {diag['seconds_total']:.0f}s", flush=True)
    rss, peak = _mem()
    print(f"done in {time.perf_counter() - t_all:.0f}s, rss {rss} GB, peak {peak} GB", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--tables", nargs="+", default=["card", "inst"], choices=["card", "inst"])
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
