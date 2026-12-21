"""Push experiments: alternative ensemble members on the cached push fold matrices.

Same inputs and outputs as ``scripts.push.run_push`` (blocks via ``block_matrices``; outputs
``results/push/runs/<tag>/fold{k}_seed{s}_{valid,test}.npy`` + ``metrics.csv`` + ``info.json``),
so ``compare.py`` and ``make_submission.py`` work unchanged. Only the learner differs.

Protocol (U1 analogue, identical for every learner; only the fit part of outer fold k is used):
  1. inner split: ``train_test_split(arange(n_fit), test_size=0.10, stratify=y_fit,
     random_state=seed + fold)`` - exactly the U1 call, so the inner holdout of a given
     (seed, fold) is the same rows as in TunedLightGBMClassifier;
  2. train on the inner 90 %, track inner-holdout AUC every round / epoch, pick the best
     round count ``best`` (early stopping with patience; DART: full AUC curve scan, see below);
  3. refit on 100 % of the fit part with ``round(best / 0.9)`` rounds / epochs, no holdout;
  4. predict the outer valid part (and the test part with --test). The outer valid rows are
     never passed to ``fit`` (asserted at run time on the global row indices).
  TARGET is read only for the fit rows; all preprocessing (MLP quantile map, missing
  indicators, constant-column drop) is fitted on the fit part only (label-free).

Fixed hyperparameters (a-priori defaults, NOT tuned; --lr is the only override):
  xgb : xgboost ``hist`` (depthwise), max_depth 6, eta = --lr (default 0.05), subsample 0.8,
        colsample_bytree 0.3, min_child_weight 5, lambda 5, alpha 0, max_bin 256,
        eval_metric auc, early stopping patience 200, max 5000 rounds, NaN = native missing.
  cat : CatBoost Logloss, depth 6, learning_rate = --lr (default 0.05), l2_leaf_reg 5,
        rsm 0.3 (CPU column sampling), border_count 128, default CPU bootstrap,
        eval_metric AUC, od_type Iter / od_wait 200, max 5000 iterations, NaN mode Min
        (CatBoost default), thread_count = --n-jobs. Purely numeric matrix (no cat features).
  dart: LightGBM boosting='dart' with the U1 tree params (num_leaves 16, feature_fraction 0.2,
        bagging 0.8 every round, min_data_in_leaf 70, lambda_l2 5), drop_rate 0.1,
        skip_drop 0.5, max_drop 50 (LightGBM default), learning_rate = --lr (default 0.05).
        DART cannot roll back to an earlier iteration, so there is no early-stopped model:
        the inner-holdout AUC is recorded every round up to a cap of 2000 rounds and
        ``best = argmax`` of that curve. As a compute guard only, the scan stops once the
        curve has not improved for 400 rounds (the scan model is discarded anyway, so this
        changes nothing but the run time when the optimum is early). Refit with
        round(best/0.9) rounds from scratch on 100 %.
  mlp : torch CPU. Preprocessing on the fit part: +-inf -> NaN; missing-indicator columns for
        columns with > 5 % (and < 100 %) missing, de-duplicated by identical missing pattern,
        capped at 300 (kept: largest min(p, 1-p), ties by column order); constant / all-NaN
        columns dropped; per-column QuantileTransformer(output normal, n_quantiles 1000,
        fitted on a 200k-row subsample); NaN -> 0 after the transform; float32, 50k-row
        chunks. Net: 3 hidden layers 512-256-128, each Linear -> BatchNorm -> SiLU ->
        Dropout 0.3, linear logit head. AdamW lr = --lr (default 1e-3), weight_decay 1e-5,
        batch 1024 (shuffled, seed seed+fold), BCE-with-logits, early stopping on inner AUC
        patience 4, max 40 epochs, torch.set_num_threads(--n-jobs). Refit: a fresh net with
        the same seed on 100 % for round(best_epoch/0.9) epochs (protocol parity). With
        --mlp-no-refit the inner model at its best epoch (90 % of the rows) is used instead.

--smoke: fold 1 only, a seeded 3 % of the fit and valid rows (rng 0), the first 2000 test rows,
  n_jobs <= 2, patience reduced (trees 50, mlp 2) and caps reduced (xgb/cat 2000, dart 400,
  mlp 8 epochs); output tag prefixed ``smoke_``. Matrices are memory-mapped and row-sliced, so
  the full fold matrices are never loaded. Smoke outputs are NOT aligned with meta folds.

Usage:
  python -m scripts.push.run_member --learner xgb --tag f5_xgb_v2lllpd --blocks base v2 ll lpd \
      --folds 1 2 3 4 5 --seeds 42 --lr 0.02 --n-jobs 8 --test
  python -m scripts.push.run_member --learner mlp --tag mlp_try --blocks base v2 ll lpd --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.push import run_push as rp  # noqa: E402  (rp.PUSH / rp.meta / rp.block_matrices)
from src.metrics import calculate_metrics  # noqa: E402

INNER_HOLDOUT = 0.10
DEFAULT_LR = {"xgb": 0.05, "cat": 0.05, "dart": 0.05, "mlp": 1e-3}
SMOKE_FRAC, SMOKE_TEST, SMOKE_SEED = 0.03, 2000, 0
SMOKE_CAPS = {"xgb": dict(max_rounds=2000, patience=50),
              "cat": dict(max_rounds=2000, patience=50),
              "dart": dict(max_rounds=400, patience=50),
              "mlp": dict(max_epochs=8, patience=2)}


def inner_split(y, seed, fold, holdout=INNER_HOLDOUT):
    """U1 inner split (same call as TunedLightGBMClassifier): positions within the fit part."""
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(y)), test_size=holdout, stratify=y,
                            random_state=int(seed) + int(fold))


def _refit_rounds(best):
    return max(1, int(round(best / (1.0 - INNER_HOLDOUT))))


def _f32(X):
    """float32 view/copy with +-inf -> +-3e38 (xgboost/catboost reject inf; LightGBM treats it
    as a very large value, so this keeps the same ordering). Copies only if inf is present."""
    X = np.asarray(X, dtype=np.float32)
    if np.isinf(X).any():
        X = np.clip(X, -3e38, 3e38)
    return X


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


class _Member:
    """Common bookkeeping. Subclasses implement _scan(X, y, fi, ho) -> (best, curve, rounds_run)
    and _refit(X, y, n); predict(X) returns a 1-D float64 probability vector."""

    name = "?"

    def __init__(self, lr=None, seed=42, fold=1, n_jobs=8, max_rounds=5000, patience=200):
        self.lr = DEFAULT_LR[self.name] if lr is None else float(lr)
        self.seed, self.fold, self.n_jobs = int(seed), int(fold), int(n_jobs)
        self.max_rounds, self.patience = int(max_rounds), int(patience)

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.int32)
        fi, ho = inner_split(y, self.seed, self.fold)
        self.inner_fit_idx_, self.hold_idx_ = fi, ho
        t0 = time.perf_counter()
        best, curve, rounds_run = self._scan(X, y, fi, ho)
        t1 = time.perf_counter()
        self.best_ = int(best)
        self.refit_n_ = _refit_rounds(self.best_)
        self._refit(X, y, self.refit_n_)
        t2 = time.perf_counter()
        curve = np.asarray(curve, dtype=float)
        self.fit_info_ = {
            "learner": self.name, "lr": self.lr, "best": self.best_, "refit_n": self.refit_n_,
            "inner_auc_best": float(curve[self.best_ - 1]) if len(curve) >= self.best_ else None,
            "rounds_run": int(rounds_run), "scan_s": t1 - t0, "refit_s": t2 - t1,
            "scan_s_per_round": (t1 - t0) / max(1, rounds_run),
            "refit_s_per_round": (t2 - t1) / max(1, self.refit_n_),
            "inner_split_seed": self.seed + self.fold,
            "inner_fit_rows": int(len(fi)), "inner_holdout_rows": int(len(ho)),
        }
        return self

    def predict_proba(self, X):
        p = self.predict(X)
        return np.column_stack([1 - p, p])


class XGBMember(_Member):
    name = "xgb"

    def _params(self):
        return dict(objective="binary:logistic", eval_metric="auc", tree_method="hist",
                    max_depth=6, eta=self.lr, subsample=0.8, colsample_bytree=0.3,
                    min_child_weight=5, reg_lambda=5.0, reg_alpha=0.0, max_bin=256,
                    nthread=self.n_jobs, seed=self.seed, verbosity=0)

    def _scan(self, X, y, fi, ho):
        import xgboost as xgb
        Xf = _f32(X[fi])
        dtr = xgb.QuantileDMatrix(Xf, y[fi], missing=np.nan, max_bin=256)
        del Xf
        dho = xgb.QuantileDMatrix(_f32(X[ho]), y[ho], missing=np.nan,
                                  ref=dtr, max_bin=256)
        res = {}
        bst = xgb.train(self._params(), dtr, num_boost_round=self.max_rounds,
                        evals=[(dho, "hold")], early_stopping_rounds=self.patience,
                        evals_result=res, verbose_eval=False)
        curve = res["hold"]["auc"]
        return bst.best_iteration + 1, curve, len(curve)

    def _refit(self, X, y, n):
        import xgboost as xgb
        d = xgb.QuantileDMatrix(_f32(X), y, missing=np.nan, max_bin=256)
        self.model_ = xgb.train(self._params(), d, num_boost_round=n, verbose_eval=False)

    def predict(self, X):
        return np.asarray(self.model_.inplace_predict(_f32(X),
                                                      missing=np.nan), dtype=np.float64)


class CatMember(_Member):
    name = "cat"

    def _model(self, iterations, od):
        from catboost import CatBoostClassifier
        kw = dict(iterations=int(iterations), learning_rate=self.lr, depth=6, l2_leaf_reg=5.0,
                  rsm=0.3, border_count=128, loss_function="Logloss", eval_metric="AUC",
                  random_seed=self.seed, thread_count=self.n_jobs, verbose=False,
                  allow_writing_files=False)
        if od:
            kw.update(od_type="Iter", od_wait=self.patience, use_best_model=True)
        return CatBoostClassifier(**kw)

    def _scan(self, X, y, fi, ho):
        from catboost import Pool
        tr = Pool(_f32(X[fi]), y[fi])
        hv = Pool(_f32(X[ho]), y[ho])
        m = self._model(self.max_rounds, od=True)
        m.fit(tr, eval_set=hv)
        curve = m.get_evals_result()["validation"]["AUC"]
        return m.get_best_iteration() + 1, curve, len(curve)

    def _refit(self, X, y, n):
        from catboost import Pool
        self.model_ = self._model(n, od=False)
        self.model_.fit(Pool(_f32(X), y))

    def predict(self, X):
        return self.model_.predict_proba(_f32(X))[:, 1].astype(np.float64)


class DartMember(_Member):
    name = "dart"

    def __init__(self, lr=None, seed=42, fold=1, n_jobs=8, max_rounds=2000, patience=400):
        super().__init__(lr, seed, fold, n_jobs, max_rounds, patience)

    def _params(self):
        return dict(objective="binary", boosting="dart", learning_rate=self.lr, num_leaves=16,
                    max_depth=-1, feature_fraction=0.2, bagging_fraction=0.8, bagging_freq=1,
                    min_data_in_leaf=70, lambda_l2=5.0, lambda_l1=0.0, drop_rate=0.1,
                    skip_drop=0.5, max_drop=50, metric="auc", seed=self.seed,
                    num_threads=self.n_jobs, verbosity=-1)

    def _scan(self, X, y, fi, ho):
        import lightgbm as lgb
        dtr = lgb.Dataset(np.asarray(X[fi], dtype=np.float32), y[fi], free_raw_data=True)
        dho = lgb.Dataset(np.asarray(X[ho], dtype=np.float32), y[ho], reference=dtr)
        res, st = {}, {"best": -np.inf, "it": 0}
        patience = self.patience

        def guard(env):  # compute guard for the AUC-curve scan (see module docstring)
            auc = env.evaluation_result_list[0][2]
            if auc > st["best"]:
                st["best"], st["it"] = auc, env.iteration
            elif env.iteration - st["it"] >= patience:
                raise lgb.callback.EarlyStopException(st["it"], [env.evaluation_result_list[0]])
        guard.order = 40
        lgb.train(self._params(), dtr, num_boost_round=self.max_rounds, valid_sets=[dho],
                  valid_names=["hold"], callbacks=[lgb.record_evaluation(res), guard])
        curve = res["hold"]["auc"]
        return int(np.argmax(curve)) + 1, curve, len(curve)

    def _refit(self, X, y, n):
        import lightgbm as lgb
        self.model_ = lgb.train(self._params(), lgb.Dataset(np.asarray(X, dtype=np.float32), y),
                                num_boost_round=n)

    def predict(self, X):
        return np.asarray(self.model_.predict(np.asarray(X, dtype=np.float32)), dtype=np.float64)


class TabularPrep:
    """Label-free MLP preprocessing fitted on one matrix (the fit part). See module docstring."""

    CHUNK = 50_000  # multiple of 8 (bit packing)

    def __init__(self, seed=42, miss_min=0.05, max_indicators=300, n_quantiles=1000,
                 subsample=200_000):
        self.seed, self.miss_min, self.max_indicators = seed, miss_min, max_indicators
        self.n_quantiles, self.subsample = n_quantiles, subsample

    @staticmethod
    def _clean(a):
        a = np.array(a, dtype=np.float32, copy=True)
        a[~np.isfinite(a)] = np.nan
        return a

    def fit(self, X):
        from sklearn.preprocessing import QuantileTransformer
        n, d = X.shape
        nmiss = np.zeros(d, np.int64)
        lo = np.full(d, np.inf, np.float32)
        hi = np.full(d, -np.inf, np.float32)
        packed = []
        for s in range(0, n, self.CHUNK):
            c = self._clean(X[s:s + self.CHUNK])
            m = np.isnan(c)
            nmiss += m.sum(0)
            packed.append(np.packbits(m, axis=0))
            lo = np.minimum(lo, np.where(m, np.inf, c).min(0))
            hi = np.maximum(hi, np.where(m, -np.inf, c).max(0))
        rate = nmiss / n
        self.keep_ = np.flatnonzero(hi > lo)  # drops constant and all-NaN columns
        cand = np.flatnonzero((rate > self.miss_min) & (rate < 1.0))
        packed = np.concatenate(packed, 0)
        seen, uniq = set(), []
        for j in cand:
            h = hashlib.sha1(np.ascontiguousarray(packed[:, j]).tobytes()).digest()
            if h not in seen:
                seen.add(h)
                uniq.append(j)
        uniq = np.asarray(uniq, dtype=np.int64)
        if len(uniq) > self.max_indicators:
            score = np.minimum(rate[uniq], 1 - rate[uniq])
            order = np.lexsort((uniq, -score))[: self.max_indicators]
            uniq = np.sort(uniq[order])
        self.ind_ = uniq
        rng = np.random.default_rng(self.seed)
        rows = np.sort(rng.choice(n, size=min(n, self.subsample), replace=False))
        sub = self._clean(np.asarray(X[rows])[:, self.keep_])
        self.qt_ = QuantileTransformer(n_quantiles=min(self.n_quantiles, len(rows)),
                                       output_distribution="normal", subsample=self.subsample,
                                       random_state=self.seed, copy=False).fit(sub)
        del sub
        self.n_out_ = len(self.keep_) + len(self.ind_)
        return self

    def transform(self, X):
        n = X.shape[0]
        out = np.empty((n, self.n_out_), dtype=np.float32)
        k = len(self.keep_)
        for s in range(0, n, self.CHUNK):
            c = self._clean(X[s:s + self.CHUNK])
            if len(self.ind_):
                out[s:s + len(c), k:] = np.isnan(c[:, self.ind_])
            z = self.qt_.transform(c[:, self.keep_])
            out[s:s + len(c), :k] = np.nan_to_num(z, nan=0.0)
        return out


class MLPMember(_Member):
    name = "mlp"

    def __init__(self, lr=None, seed=42, fold=1, n_jobs=8, max_epochs=40, patience=4,
                 refit=True, batch=1024):
        super().__init__(lr, seed, fold, n_jobs, max_epochs, patience)
        self.refit, self.batch = bool(refit), int(batch)

    def _net(self, d):
        import torch
        from torch import nn
        torch.manual_seed(self.seed + self.fold)
        layers, w = [], d
        for h in (512, 256, 128):
            layers += [nn.Linear(w, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(0.3)]
            w = h
        layers.append(nn.Linear(w, 1))
        return nn.Sequential(*layers)

    def _epochs(self, Z, y, rows, n_epochs, hold=None):
        """Train a fresh net on Z[rows]; if hold is given, early-stop on its AUC."""
        import torch
        torch.set_num_threads(max(1, self.n_jobs if self.n_jobs > 0 else os.cpu_count()))
        net = self._net(Z.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-5)
        lossf = torch.nn.BCEWithLogitsLoss()
        Zt = torch.from_numpy(Z)
        yt = torch.from_numpy(y.astype(np.float32))
        rows_t = torch.from_numpy(np.asarray(rows, dtype=np.int64))
        g = torch.Generator().manual_seed(self.seed + self.fold)
        curve, best_state, best, bad = [], None, -np.inf, 0
        for ep in range(n_epochs):
            net.train()
            perm = rows_t[torch.randperm(len(rows_t), generator=g)]
            for s in range(0, len(perm), self.batch):
                b = perm[s:s + self.batch]
                if len(b) < 2:  # BatchNorm needs >= 2 rows
                    continue
                opt.zero_grad()
                loss = lossf(net(Zt[b]).squeeze(1), yt[b])
                loss.backward()
                opt.step()
            if hold is None:
                continue
            auc = _auc(y[hold], self._predict_net(net, Z[hold]))
            curve.append(auc)
            if auc > best:
                best, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        return net, curve

    @staticmethod
    def _predict_net(net, Z, chunk=8192):
        import torch
        net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(Z), chunk):
                out.append(torch.sigmoid(net(torch.from_numpy(Z[s:s + chunk])).squeeze(1)).numpy())
        return np.concatenate(out).astype(np.float64)

    def _scan(self, X, y, fi, ho):
        self.prep_ = TabularPrep(seed=self.seed + self.fold).fit(X)
        self._Z = self.prep_.transform(X)
        self.inner_net_, curve = self._epochs(self._Z, y, fi, self.max_rounds, hold=ho)
        return int(np.argmax(curve)) + 1, curve, len(curve)

    def _refit(self, X, y, n):
        if self.refit:
            self.net_, _ = self._epochs(self._Z, y, np.arange(len(y)), n)
        else:
            self.net_ = self.inner_net_
        del self._Z

    def fit(self, X, y):
        super().fit(X, y)
        self.fit_info_.update(refit_used=self.refit, n_inputs=self.prep_.n_out_,
                              n_kept=int(len(self.prep_.keep_)),
                              n_indicators=int(len(self.prep_.ind_)))
        if not self.refit:
            self.refit_n_ = self.best_
            self.fit_info_["refit_n"] = self.best_
        return self

    def predict(self, X):
        return self._predict_net(self.net_, self.prep_.transform(X))


LEARNERS = {"xgb": XGBMember, "cat": CatMember, "dart": DartMember, "mlp": MLPMember}


def make_learner(name, lr, seed, fold, n_jobs, smoke=False, mlp_refit=True, **over):
    kw = dict(SMOKE_CAPS[name]) if smoke else {}
    kw.update(over)
    if name == "mlp":
        kw["refit"] = mlp_refit
    return LEARNERS[name](lr=lr, seed=seed, fold=fold, n_jobs=n_jobs, **kw)


def _smoke_rows(n, frac, rng):
    return np.sort(rng.choice(n, size=max(50, int(round(frac * n))), replace=False))


def _load_rows(block, k, sel, part_ids, drop=()):
    """block_matrices analogue that memory-maps the .npy blocks and keeps only rows sel[i] of
    part i (fit/valid/test). Used for --smoke so full fold matrices are never loaded."""
    P = rp.PUSH
    if block == "v2":
        ids = np.concatenate(part_ids)
        v2 = pd.read_parquet(P / "features_v2.parquet", filters=[("SK_ID_CURR", "in", ids.tolist())])
        cols = [c for c in v2.columns if not any(c.startswith(d) for d in drop)]
        return [(v2.reindex(i)[cols].to_numpy(dtype=np.float32), cols) for i in part_ids]
    d = {"base": P / "cache", "ll": P / "loanlevel"}.get(block, P / block)
    if not (d / f"fold{k}_names.json").exists():
        raise ValueError(block)
    names = json.loads((d / f"fold{k}_names.json").read_text(encoding="utf-8"))
    return [(np.asarray(np.load(d / f"fold{k}_{p}.npy", mmap_mode="r")[s]), names)
            for p, s in zip(("fit", "valid", "test"), sel)]


def main(a):
    m = rp.meta()
    y = np.asarray(m["y"], dtype=np.int32)
    train_ids, test_ids = np.asarray(m["train_ids"]), np.asarray(m["test_ids"])
    lr = DEFAULT_LR[a.learner] if a.lr is None else a.lr
    folds, n_jobs, tag = list(a.folds), int(a.n_jobs), a.tag
    if a.smoke:
        folds, tag = [1], "smoke_" + a.tag
        n_jobs = 2 if n_jobs <= 0 else min(n_jobs, 2)
    out = rp.PUSH / "runs" / tag
    out.mkdir(parents=True, exist_ok=True)
    v2 = None
    if "v2" in a.blocks and not a.smoke:
        v2 = pd.read_parquet(rp.PUSH / "features_v2.parquet")
    rows, info = [], {"args": vars(a), "learner": a.learner, "lr": lr, "n_jobs": n_jobs,
                      "protocol": "U1 analogue: inner 10% stratified seed+fold, best/0.9 refit",
                      "folds": {}}
    for k in folds:
        tr = np.asarray(m["folds"][k - 1]["train"])
        va = np.asarray(m["folds"][k - 1]["valid"])
        assert not np.intersect1d(tr, va).size, "fit and valid rows overlap"
        t0 = time.perf_counter()
        if a.smoke:
            rng = np.random.default_rng(SMOKE_SEED)
            sel = (_smoke_rows(len(tr), a.smoke_frac, rng), _smoke_rows(len(va), a.smoke_frac, rng),
                   np.arange(min(SMOKE_TEST, len(test_ids))))
            part_ids = (train_ids[tr][sel[0]], train_ids[va][sel[1]], test_ids[sel[2]])
            mats = [_load_rows(b, k, sel, part_ids, a.drop) for b in a.blocks]
            tr_g, va_g = tr[sel[0]], va[sel[1]]
        else:
            part_ids = (train_ids[tr], train_ids[va], test_ids)
            mats = [rp.block_matrices(b, k, part_ids, v2, a.drop) for b in a.blocks]
            tr_g, va_g = tr, va
        X = [np.hstack([mb[i][0] for mb in mats]).astype(np.float32, copy=False) for i in range(3)]
        del mats
        load_s = time.perf_counter() - t0
        assert len(X[0]) == len(tr_g) and len(X[1]) == len(va_g)
        for seed in a.seeds:
            t1 = time.perf_counter()
            model = make_learner(a.learner, lr, seed, k, n_jobs, smoke=a.smoke,
                                 mlp_refit=not a.mlp_no_refit)
            model.fit(X[0], y[tr_g])
            # inner holdout rows (global train positions) must be fit rows, never valid rows
            assert not np.intersect1d(tr_g[model.hold_idx_], va_g).size
            pv = model.predict(X[1])
            np.save(out / f"fold{k}_seed{seed}_valid.npy", pv.astype(np.float64))
            if a.test:
                np.save(out / f"fold{k}_seed{seed}_test.npy", model.predict(X[2]).astype(np.float64))
            fit_s = time.perf_counter() - t1
            auc = calculate_metrics(y[va_g], pv)["AUROC"]
            rows.append({"fold": k, "seed": seed, "AUROC": auc, "n_features": X[0].shape[1],
                         "trees": model.refit_n_, "fit_s": fit_s, "load_s": load_s})
            info["folds"].setdefault(str(k), {"n_features": X[0].shape[1], "n_fit": len(X[0]),
                                              "n_valid": len(X[1]), "n_test": len(X[2])})
            info["folds"][str(k)][f"seed{seed}"] = model.fit_info_
            print(f"[{tag}] {a.learner} fold {k} seed {seed}: AUROC {auc:.5f} features "
                  f"{X[0].shape[1]} best {model.best_} refit {model.refit_n_} "
                  f"inner {model.fit_info_['inner_auc_best']:.5f} {fit_s:.0f}s", flush=True)
            del model
        if a.smoke:
            info["folds"][str(k)]["smoke_fit_rows"] = tr_g.tolist()
            info["folds"][str(k)]["smoke_valid_rows"] = va_g.tolist()
        del X
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False, mode="a",
                              header=not (out / "metrics.csv").exists())
    (out / "info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    return rows, info


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tag", required=True)
    p.add_argument("--learner", required=True, choices=sorted(LEARNERS))
    p.add_argument("--blocks", nargs="+", default=["base"])
    p.add_argument("--folds", type=int, nargs="+", default=[1])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--lr", type=float, default=None,
                   help="learning rate (default: xgb/cat/dart 0.05, mlp AdamW 1e-3)")
    p.add_argument("--drop", nargs="*", default=[], help="v2 column prefixes to drop")
    p.add_argument("--test", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-frac", type=float, default=SMOKE_FRAC, help=argparse.SUPPRESS)
    p.add_argument("--mlp-no-refit", action="store_true",
                   help="mlp: use the inner best-epoch model instead of the 100%% refit")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
