"""Push experiments: domain fine-tuning of the U1 LightGBM towards the Kaggle-test population.

Obstacle O1 (docs/plan_beyond_u1.md): the Kaggle test is 99 % cash loans and 87 % of its applicants
have bureau_balance history, against 90 % / 30 % in train, so a model fitted on all rows spends most
of its capacity on a population that is 13 % of the test. Transfer-learning recipe (pretrain on the
large source, adapt on the small target), applied to gradient boosting:

  stage A  the U1 LightGBM exactly as run_push / TunedLightGBMClassifier (all outer-train rows,
           inner 10 % stratified holdout seeded seed+fold for early stopping on AUC, refit on 100 %
           with round(best / 0.9) trees);
  stage B  continue boosting from stage A's raw score (init_score) on the TARGET-LIKE outer-train
           rows only (T = cash loan and the applicant has bureau_balance history; label-free
           covariates), learning rate ``--ft-lr`` = 0.01, same tree parameters; the number of
           stage-B trees is chosen by early stopping on the inner-holdout rows in T, continuing the
           INNER stage-A model (so the stop never sees a row its init model was refitted on), then
           stage B is refitted from the full stage-A model on all T rows with round(best_B / 0.9)
           trees. best_B = 0 means "no adaptation".
  predict  rows in T: stage A + stage B raw scores; rows outside T: stage A only.

Outer valid / test rows never enter any fit. Outputs as run_push (results/push/runs/<tag>/
fold{k}_seed{s}_{valid,test}.npy, metrics.csv, info.json), so compare / lens_compare / stack_multi
/ make_submission work unchanged. Pre-registered decision: lens_compare <tag> f5_v3 on all five
folds, test-like-2 AUROC, paired DeLong p < 0.05.

Usage: python -m scripts.push.run_domain_ft --tag f5_dft --blocks base v2 ll lpd ll2 --folds 1 2 3 4 5 --test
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

from scripts.push import run_push as rp  # noqa: E402
from scripts.push.analyze_gap import covariates  # noqa: E402
from src.metrics import calculate_metrics  # noqa: E402
from src.traditional_models import TunedLightGBMClassifier  # noqa: E402


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


class DomainFTLightGBM(TunedLightGBMClassifier):
    """TunedLightGBMClassifier + stage-B continuation on the target rows (see module docstring)."""

    def __init__(self, ft_lr=0.01, ft_max=2000, ft_patience=100, **kw):
        super().__init__(**kw)
        self.ft_lr, self.ft_max, self.ft_patience = ft_lr, ft_max, ft_patience

    def _ft_params(self):
        return dict(objective="binary", learning_rate=self.ft_lr, num_leaves=self.num_leaves,
                    feature_fraction=self.colsample_bytree, bagging_fraction=self.subsample,
                    bagging_freq=self.subsample_freq, min_data_in_leaf=self.min_child_samples,
                    lambda_l2=self.reg_lambda, lambda_l1=self.reg_alpha, max_depth=self.max_depth,
                    seed=int(self.random_state) + 1000, num_threads=self.n_jobs, metric="auc",
                    verbose=-1)

    def fit(self, X, y, target):
        import lightgbm as lgb
        from sklearn.model_selection import train_test_split

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        target = np.asarray(target, dtype=bool)
        inner_fit, inner_hold = train_test_split(np.arange(len(y)), test_size=self.inner_holdout, stratify=y,
                                                 random_state=int(self.random_state) + int(self.fold))
        es = self._booster(self.max_estimators).fit(
            X[inner_fit], y[inner_fit], eval_set=[(X[inner_hold], y[inner_hold])], eval_metric="auc",
            callbacks=[lgb.early_stopping(int(self.patience), first_metric_only=True, verbose=False)])
        best_a = int(es.best_iteration_ or len(es.evals_result_["valid_0"]["auc"]))
        self.best_iteration_ = best_a
        self.refit_n_estimators_ = max(1, int(round(best_a / (1.0 - self.inner_holdout))))
        # stage B scan: continue the inner model on inner-fit T rows, stop on inner-holdout T rows
        fT, hT = inner_fit[target[inner_fit]], inner_hold[target[inner_hold]]
        a_fT = es.predict(X[fT], raw_score=True, num_iteration=best_a)
        a_hT = es.predict(X[hT], raw_score=True, num_iteration=best_a)
        dtr = lgb.Dataset(X[fT], y[fT], init_score=a_fT, free_raw_data=True)
        dva = lgb.Dataset(X[hT], y[hT], init_score=a_hT, reference=dtr)
        ev = {}
        b = lgb.train(self._ft_params(), dtr, num_boost_round=int(self.ft_max), valid_sets=[dva],
                      valid_names=["hold_T"],
                      callbacks=[lgb.early_stopping(int(self.ft_patience), first_metric_only=True, verbose=False),
                                 lgb.record_evaluation(ev)])
        curve = np.asarray(ev["hold_T"]["auc"])
        auc0 = _auc(y[hT], a_hT)
        best_b = int(np.argmax(curve)) + 1 if len(curve) and curve.max() > auc0 else 0
        self.best_b_ = best_b
        self.refit_b_ = int(round(best_b / (1.0 - self.inner_holdout))) if best_b else 0
        # full refits
        self.model_ = self._booster(self.refit_n_estimators_).fit(X, y)
        self.classes_ = self.model_.classes_
        self.b_model_ = None
        if self.refit_b_:
            T = np.flatnonzero(target)
            a_T = self.model_.predict(X[T], raw_score=True)
            self.b_model_ = lgb.train(self._ft_params() | {"metric": "None"},
                                      lgb.Dataset(X[T], y[T], init_score=a_T, free_raw_data=True),
                                      num_boost_round=self.refit_b_)
        self.fit_info_ = {"best_iteration": best_a, "refit_n_estimators": self.refit_n_estimators_,
                          "inner_auc": _auc(y[inner_hold], es.predict(X[inner_hold], raw_score=True,
                                                                      num_iteration=best_a)),
                          "inner_hold_T_auc_stageA": auc0,
                          "inner_hold_T_auc_stageB_best": float(curve.max()) if len(curve) else None,
                          "best_b": best_b, "refit_b": self.refit_b_, "n_fit_T": int(target.sum()),
                          "n_inner_fit_T": int(len(fT)), "n_inner_hold_T": int(len(hT)),
                          "inner_split_seed": int(self.random_state) + int(self.fold)}
        return self

    def decision_function(self, X, target):
        X = np.asarray(X, dtype=np.float32)
        raw = self.model_.predict(X, raw_score=True).astype(np.float64)
        target = np.asarray(target, dtype=bool)
        if self.b_model_ is not None and target.any():
            raw[target] += self.b_model_.predict(X[target], raw_score=True)
        return raw

    def predict_proba_t(self, X, target):
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X, target)))
        return np.column_stack([1 - p, p])


def main(a):
    m = rp.meta()
    y = np.asarray(m["y"], dtype=np.int32)
    train_ids, test_ids = np.asarray(m["train_ids"]), np.asarray(m["test_ids"])
    cov, cov_te, _ = covariates(train_ids, test_ids)
    T_tr = (cov["cash"].to_numpy() & cov["bb"].to_numpy())
    T_te = (cov_te["cash"].to_numpy() & cov_te["bb"].to_numpy())
    v2 = pd.read_parquet(rp.PUSH / "features_v2.parquet") if "v2" in a.blocks else None
    out = rp.PUSH / "runs" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    rows, info = [], {"args": vars(a), "method": "domain fine-tuning (stage A U1 LightGBM + stage B on "
                                                 "cash & bureau_balance rows)", "folds": {}}
    for k in a.folds:
        tr = np.asarray(m["folds"][k - 1]["train"])
        va = np.asarray(m["folds"][k - 1]["valid"])
        assert not np.intersect1d(tr, va).size
        part_ids = (train_ids[tr], train_ids[va], test_ids)
        t0 = time.perf_counter()
        mats = [rp.block_matrices(b, k, part_ids, v2) for b in a.blocks]
        X = [np.hstack([mb[i][0] for mb in mats]).astype(np.float32) for i in range(3)]
        del mats
        for seed in a.seeds:
            t1 = time.perf_counter()
            model = DomainFTLightGBM(ft_lr=a.ft_lr, learning_rate=a.lr, random_state=seed, fold=k, n_jobs=a.n_jobs)
            model.fit(X[0], y[tr], T_tr[tr])
            pv = model.predict_proba_t(X[1], T_tr[va])[:, 1]
            np.save(out / f"fold{k}_seed{seed}_valid.npy", pv.astype(np.float64))
            if a.test:
                np.save(out / f"fold{k}_seed{seed}_test.npy", model.predict_proba_t(X[2], T_te)[:, 1].astype(np.float64))
            met = calculate_metrics(y[va], pv)
            tl_auc = _auc(y[va][T_tr[va]], pv[T_tr[va]])
            fi = model.fit_info_
            rows.append({"fold": k, "seed": seed, "AUROC": met["AUROC"], "AUROC_TL2": tl_auc,
                         "n_features": X[0].shape[1], "trees": model.refit_n_estimators_,
                         "ft_trees": model.refit_b_, "fit_s": time.perf_counter() - t1})
            info["folds"].setdefault(str(k), {})[f"seed{seed}"] = fi
            print(f"[{a.tag}] fold {k} seed {seed}: AUROC {met['AUROC']:.5f} TL2 {tl_auc:.5f} trees "
                  f"{model.refit_n_estimators_} + ft {model.refit_b_} (inner hold-T {fi['inner_hold_T_auc_stageA']:.5f}"
                  f" -> {fi['inner_hold_T_auc_stageB_best']}) {time.perf_counter() - t1:.0f}s", flush=True)
            del model
        del X
        info["folds"][str(k)]["load_s"] = time.perf_counter() - t0
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False, mode="a", header=not (out / "metrics.csv").exists())
    (out / "info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--blocks", nargs="+", default=["base", "v2", "ll", "lpd", "ll2"])
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--ft-lr", type=float, default=0.01)
    p.add_argument("--test", action="store_true")
    p.add_argument("--n-jobs", type=int, default=16)
    main(p.parse_args())
