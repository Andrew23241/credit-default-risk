"""Evaluator for the LLM-evolutionary feature search (pilot, fold-1 outer-train only).

A candidate is a python file defining ``build(T) -> pandas.DataFrame`` indexed by SK_ID_CURR
(applicants of application_train + application_test), at most MAX_COLS numeric columns, label-free
and per-applicant (only the applicant's own rows are aggregated). ``T(name)`` returns a raw table
from a parquet cache (``application`` = train + test WITHOUT TARGET).

Fixed evaluation protocol (deterministic, no outer-valid rows):
  rows   = fold-1 FIT part (meta.folds[0].train), split once 80 / 20 stratified, seed 7;
  REF    = the 400 top-gain columns of the fold-1 screen model s_v2ll_lr05 (gain importance on the
           fold-1 fit part) + all lpd columns, from the cached fold-1 blocks base / v2 / ll / lpd;
  model  = LightGBM lr 0.1, num_leaves 31, colsample 0.3, subsample 0.8 (freq 1),
           min_child_samples 100, lambda_l2 5, fixed 400 rounds, seed 7;
  delta  = AUROC(REF + candidate) - AUROC(REF) on the inner-eval rows, paired DeLong.
Because the inner-eval rows are used to SELECT candidates, the outer fold-1 valid screen is the
clean confirmation of anything that survives.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PUSH = ROOT / "results" / "push"
EVO = PUSH / "evo"
RAW = ROOT / "data" / "raw"
MAX_COLS = 40
TABLES = {"bureau": "bureau.csv", "bureau_balance": "bureau_balance.csv",
          "previous_application": "previous_application.csv", "POS_CASH_balance": "POS_CASH_balance.csv",
          "installments_payments": "installments_payments.csv",
          "credit_card_balance": "credit_card_balance.csv"}
PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=31, feature_fraction=0.3,
              bagging_fraction=0.8, bagging_freq=1, min_data_in_leaf=100, lambda_l2=5.0,
              seed=7, verbosity=-1, metric="auc")
ROUNDS = 400
FORBIDDEN = ("TARGET", "folds", "application_train.csv", "meta.json", "lightgbm", "sklearn",
             "xgboost", "catboost", "torch", "evo_eval", "results/push/runs", "subprocess", "os.system")


class Tables:
    """Lazy raw-table loader backed by a parquet cache (label-free)."""

    def __init__(self):
        self.cache = EVO / "raw_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self._mem = {}

    def __call__(self, name):
        if name in self._mem:
            return self._mem[name].copy()
        f = self.cache / f"{name}.parquet"
        if not f.exists():
            if name == "application":
                tr = pd.read_csv(RAW / "application_train.csv").drop(columns=["TARGET"])
                te = pd.read_csv(RAW / "application_test.csv")
                df = pd.concat([tr, te], ignore_index=True)
            elif name in TABLES:
                df = pd.read_csv(RAW / TABLES[name])
            else:
                raise KeyError(f"unknown table {name}; use one of application, {sorted(TABLES)}")
            df.to_parquet(f)
        df = pd.read_parquet(f)
        if name in ("application", "previous_application", "bureau"):
            self._mem[name] = df
        return df


def static_check(src):
    bad = [w for w in FORBIDDEN if w in src]
    try:
        ast.parse(src)
    except SyntaxError as e:
        bad.append(f"syntax: {e}")
    return bad


def load_candidate(path):
    spec = importlib.util.spec_from_file_location(f"cand_{Path(path).stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build


def _meta():
    return json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))


def ref_setup(n_jobs=8):
    """Cached REF matrix (inner-train / inner-eval rows of fold-1 fit part) + REF predictions."""
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    EVO.mkdir(parents=True, exist_ok=True)
    f = EVO / "ref_v2.npz"  # ref.npz is an incomplete write from a disk-full error
    m = _meta()
    tr = np.asarray(m["folds"][0]["train"])
    y = np.asarray(m["y"])[tr]
    ids = np.asarray(m["train_ids"])[tr]
    if f.exists():
        try:
            z = np.load(f, allow_pickle=True)
            return dict(X=z["X"], y=y, ids=ids, it=z["it"], ie=z["ie"], ref=z["ref"],
                        names=list(z["names"]))
        except (EOFError, OSError, ValueError, KeyError):
            pass  # incomplete cache (e.g. disk full during a previous write): rebuild it
    imp = pd.read_csv(PUSH / "runs" / "s_v2ll_lr05" / "fold1_importance.csv", index_col=0).iloc[:, 0]
    top = set(imp.sort_values(ascending=False).index[:400])
    cols, names = [], []
    for d in (PUSH / "cache", None, PUSH / "loanlevel", PUSH / "lpd"):  # base, v2, ll, lpd
        if d is None:
            import pyarrow.parquet as pq
            allv2 = pq.read_schema(PUSH / "features_v2.parquet").names
            sel = [c for c in allv2 if c in top]
            v2 = pd.read_parquet(PUSH / "features_v2.parquet", columns=sel)
            cols.append(v2.reindex(ids).to_numpy(np.float32)); names += sel
            del v2
            continue
        nm = json.loads((d / "fold1_names.json").read_text(encoding="utf-8"))
        idx = [i for i, n in enumerate(nm) if n in top or n.startswith("lpd_")]
        mm = np.load(d / "fold1_fit.npy", mmap_mode="r")
        cols.append(np.asarray(mm[:, idx], dtype=np.float32)); names += [nm[i] for i in idx]
    X = np.hstack(cols)
    del cols
    it, ie = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=7)
    bst = lgb.train(dict(PARAMS, num_threads=n_jobs), lgb.Dataset(X[it], y[it]), ROUNDS)
    ref = bst.predict(X[ie])
    tmp = EVO / "ref.tmp.npz"
    np.savez(tmp, X=X, it=it, ie=ie, ref=ref, names=np.array(names, dtype=object))
    import os
    os.replace(tmp, f)
    return dict(X=X, y=y, ids=ids, it=it, ie=ie, ref=ref, names=names)


def evaluate(path, n_jobs=8, build_timeout=900):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    import sys
    sys.path.insert(0, str(ROOT))
    from src.metrics import delong_test
    src = Path(path).read_text(encoding="utf-8")
    bad = static_check(src)
    if bad:
        return {"status": "rejected", "reason": bad}
    t0 = time.perf_counter()
    try:
        build = load_candidate(path)
        F = build(Tables())
    except Exception as e:  # noqa: BLE001
        return {"status": "error", "reason": f"{type(e).__name__}: {e}"[:600]}
    build_s = time.perf_counter() - t0
    if build_s > build_timeout:
        return {"status": "error", "reason": f"build too slow ({build_s:.0f}s > {build_timeout}s)"}
    if not isinstance(F, pd.DataFrame):
        return {"status": "error", "reason": "build() must return a DataFrame"}
    if F.index.name != "SK_ID_CURR" and "SK_ID_CURR" in F.columns:
        F = F.set_index("SK_ID_CURR")
    F = F.loc[~F.index.duplicated()].select_dtypes(include=[np.number, "bool"]).astype(np.float32)
    F = F.replace([np.inf, -np.inf], np.nan)
    F = F.loc[:, F.notna().mean() > 0.005]
    F = F.loc[:, F.nunique() > 1]
    if F.shape[1] == 0:
        return {"status": "error", "reason": "no usable columns"}
    if F.shape[1] > MAX_COLS:
        return {"status": "error", "reason": f"{F.shape[1]} columns > {MAX_COLS}"}
    R = ref_setup(n_jobs)
    C = F.reindex(R["ids"]).to_numpy(np.float32)
    coverage = float(np.mean(~np.isnan(C).all(1)))
    X = np.hstack([R["X"], C])
    it, ie, y = R["it"], R["ie"], R["y"]
    t1 = time.perf_counter()
    bst = lgb.train(dict(PARAMS, num_threads=n_jobs), lgb.Dataset(X[it], y[it]), ROUNDS)
    p = bst.predict(X[ie])
    fit_s = time.perf_counter() - t1
    gain = bst.feature_importance("gain")
    d = delong_test(y[ie], p, R["ref"])
    return {"status": "ok", "n_cols": int(F.shape[1]), "cols": list(map(str, F.columns))[:MAX_COLS],
            "coverage_fit": coverage, "auc_ref": float(roc_auc_score(y[ie], R["ref"])),
            "auc_cand": float(d["auc1"]), "delta": float(d["delta"]), "p": float(d["p"]),
            "ci_low": float(d["ci_low"]), "ci_high": float(d["ci_high"]),
            "gain_share": float(gain[-C.shape[1]:].sum() / max(gain.sum(), 1e-9)),
            "build_s": build_s, "fit_s": fit_s}
