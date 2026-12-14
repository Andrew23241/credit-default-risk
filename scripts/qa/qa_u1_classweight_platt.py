"""Q&A (questions 4 and 8): tuned U1 LightGBM + class weights + Platt scaling vs plain U1.

Question asked by the TAs: H2 (default 300-tree LightGBM) showed that class_weight='balanced'
plus Platt scaling repairs ECE (0.2939 -> 0.0022). Did we test the TUNED U1 model with class
weights + Platt instead of dropping class weights?

Protocol (seed 42 only; everything below happens inside each fixed outer fold k):
  * Rows: load_application(sample_frac) -> add_external_features -> _features, exactly as
    src/predict_kaggle_u1.py; folds from data/processed/folds.csv (get_folds, read-only).
  * Features: FoldFeatures(**_feature_params(config.yaml)) fitted on the outer-train rows only
    (identical to the U1 Kaggle path); validation rows are transformed with those maps.
  * Arm "u1": TunedLightGBMClassifier protocol with random_state=42, fold=k (inner stratified
    10% early-stopping holdout, seed 42+k, AUC-only early stopping, refit on 100% of outer-train
    with round(best/0.9) trees). Re-implemented in ``U1WithHoldout`` below by subclassing the
    src class (src/ is not edited); with class_weight=None it is the same model as U1 seed 42.
  * Arm "u1_cw": the same, with LGBMClassifier(class_weight='balanced') for both the
    early-stopping fit and the refit (eval set unweighted, so early stopping still tracks
    plain inner-holdout AUC).
  * Platt scaling (both arms): a 1-D logistic regression on logit(p) (C=1e6, like H2) fitted
    on the inner 10% early-stopping holdout rows of the OUTER-TRAIN fold, using the scores of
    the early-stopping model (trained on the other 90%, at best_iteration), then applied to
    the refit model's validation scores. The outer validation fold is never used to fit
    anything. Caveat: the calibrator is fitted on the 90%-model's scores and applied to the
    100%-refit model (more trees); any scale mismatch shows up as residual ECE.
  * Arm "u1_cw_prior": analytic prior correction with NO fitted calibrator:
    logit p' = logit p - log(n_neg / n_pos) over the outer-train rows (the balanced weight
    ratio). Shows how much of the class-weight distortion is a pure intercept shift.
Metrics on validation rows: AUROC, PR-AUC, Brier, ECE (src.metrics, 10 equal-width bins),
mean prediction; pooled OOF metrics and paired DeLong (src.metrics.delong_test) vs u1 raw.
With --sample-frac 1.0 the u1 arm is also compared with the saved U1 seed-42 OOF (parity).

Outputs: results/findings/qa_u1_classweight_platt_<tag>/20261214T000000Z/
  fold_metrics.csv, oof_predictions.csv, fit_info.csv, summary.json

Pilot (20% stratified sample, all 5 folds):
  .venv/Scripts/python.exe scripts/qa/qa_u1_classweight_platt.py --sample-frac 0.2 --tag pilot20
Full data (5 folds; expect ~4-6 h with n_jobs=4, see docs/qa/qa_classweight_platt.md):
  .venv/Scripts/python.exe scripts/qa/qa_u1_classweight_platt.py --sample-frac 1.0 --tag full
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_application  # noqa: E402
from src.external_data import add_external_features  # noqa: E402
from src.folds import get_folds  # noqa: E402
from src.metrics import calculate_metrics, delong_test  # noqa: E402
from src.predict_kaggle import FoldFeatures, _features  # noqa: E402
from src.predict_kaggle_u1 import _feature_params  # noqa: E402
from src.traditional_models import TunedLightGBMClassifier  # noqa: E402

STAMP = "20261214T000000Z"
FOLDS_CSV = ROOT / "data" / "processed" / "folds.csv"
U1_OOF = ROOT / "results" / "runs" / "20261205T174713Z_predict_kaggle_u1" / "kaggle_oof_predictions.csv"
EPS = 1e-6


class U1WithHoldout(TunedLightGBMClassifier):
    """U1 fit protocol (copied from TunedLightGBMClassifier.fit) plus optional class_weight.

    Additionally keeps the early-stopping model's scores on the inner holdout
    (``holdout_scores_``/``holdout_y_``) so a calibrator can be fitted on outer-train rows.
    """

    def __init__(self, class_weight=None, **kwargs):
        super().__init__(**kwargs)
        self.class_weight = class_weight

    def _booster(self, n_estimators):
        model = super()._booster(n_estimators)
        if self.class_weight is not None:
            model.set_params(class_weight=self.class_weight)
        return model

    def fit(self, X, y):
        import lightgbm as lgb
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        inner_fit, inner_hold = train_test_split(
            np.arange(len(y)), test_size=self.inner_holdout, stratify=y,
            random_state=int(self.random_state) + int(self.fold),
        )
        es_model = self._booster(self.max_estimators).fit(
            X[inner_fit], y[inner_fit], eval_set=[(X[inner_hold], y[inner_hold])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(int(self.patience), first_metric_only=True,
                                          verbose=False)],
        )
        best = int(es_model.best_iteration_ or len(es_model.evals_result_["valid_0"]["auc"]))
        self.best_iteration_ = best
        self.refit_n_estimators_ = max(1, int(round(best / (1.0 - self.inner_holdout))))
        self.holdout_scores_ = es_model.predict_proba(X[inner_hold], num_iteration=best)[:, 1]
        self.holdout_y_ = y[inner_hold]
        inner_auc = float(roc_auc_score(self.holdout_y_, self.holdout_scores_))
        self.model_ = self._booster(self.refit_n_estimators_).fit(X, y)
        self.classes_ = self.model_.classes_
        self.fit_info_ = {
            "best_iteration": best, "refit_n_estimators": self.refit_n_estimators_,
            "inner_auc": inner_auc, "inner_split_seed": int(self.random_state) + int(self.fold),
            "inner_fit_rows": int(len(inner_fit)), "inner_holdout_rows": int(len(inner_hold)),
            "inner_holdout_pos": int(self.holdout_y_.sum()),
        }
        return self


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def platt(scores_fit, y_fit, scores_apply):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(scores_fit).reshape(-1, 1), y_fit)
    out = lr.predict_proba(logit(scores_apply).reshape(-1, 1))[:, 1]
    return out, float(lr.coef_[0, 0]), float(lr.intercept_[0])


def metric_row(y, p):
    m = calculate_metrics(y, p)
    return {"auroc": m["AUROC"], "pr_auc": m["PR-AUC"], "brier": m["Brier"], "ece10": m["ECE"],
            "mean_pred": float(np.mean(p)), "observed_rate": float(np.mean(y))}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="pilot20")
    a = ap.parse_args(argv)
    if a.n_jobs > 4:
        raise ValueError("n_jobs must be <= 4 (shared machine)")
    t_all = time.perf_counter()
    out = ROOT / "results" / "findings" / f"qa_u1_classweight_platt_{a.tag}" / STAMP
    out.mkdir(parents=True, exist_ok=True)
    folds_sha = sha256(FOLDS_CSV)

    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    feature_params = _feature_params(config)
    frame = add_external_features(load_application(sample_frac=a.sample_frac))
    X_all = _features(frame)
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    ids = frame["SK_ID_CURR"].to_numpy()
    folds = get_folds(frame, y)
    print(f"rows {len(y)}, positives {int(y.sum())}, features {X_all.shape[1]}, out {out}", flush=True)

    cols = ["u1_raw", "u1_platt", "u1_cw_raw", "u1_cw_platt", "u1_cw_prior"]
    oof = {c: np.full(len(y), np.nan) for c in cols}
    fold_col = np.zeros(len(y), dtype=np.int32)
    fold_rows, fit_rows = [], []
    for k in a.folds:
        tr, va = folds[k - 1]
        fold_col[va] = k
        t0 = time.perf_counter()
        feats = FoldFeatures(**feature_params).fit(X_all.iloc[tr], y[tr])
        X_fit, _ = feats.transform_training(X_all.iloc[tr])
        feats.strip_training_cache()
        X_va, _ = feats.transform(X_all.iloc[va])
        feat_sec = time.perf_counter() - t0
        n_pos, n_neg = int(y[tr].sum()), int(len(tr) - y[tr].sum())
        for arm, cw in (("u1", None), ("u1_cw", "balanced")):
            t1 = time.perf_counter()
            model = U1WithHoldout(class_weight=cw, random_state=a.seed, fold=k, n_jobs=a.n_jobs)
            model.fit(X_fit, y[tr])
            fit_sec = time.perf_counter() - t1
            p_raw = model.predict_proba(X_va)[:, 1].astype(np.float64)
            p_platt, slope, intercept = platt(model.holdout_scores_, model.holdout_y_, p_raw)
            oof[f"{arm}_raw"][va] = p_raw
            oof[f"{arm}_platt"][va] = p_platt
            variants = {"raw": p_raw, "platt": p_platt}
            if cw is not None:
                p_prior = sigmoid(logit(p_raw) - np.log(n_neg / n_pos))
                oof[f"{arm}_prior"][va] = p_prior
                variants["prior"] = p_prior
            for var, p in variants.items():
                fold_rows.append({"fold": k, "arm": arm, "variant": var, "n_valid": int(len(va)),
                                  **metric_row(y[va], p)})
            fit_rows.append({"fold": k, "arm": arm, "class_weight": cw or "none",
                             "fit_seconds": fit_sec, "feature_seconds": feat_sec,
                             "platt_slope": slope, "platt_intercept": intercept,
                             "n_train": int(len(tr)), "n_train_pos": n_pos, **model.fit_info_})
            print(f"fold {k} {arm}: trees={model.refit_n_estimators_} "
                  f"AUROC={fold_rows[-len(variants)]['auroc']:.5f} "
                  f"ECE raw={fold_rows[-len(variants)]['ece10']:.4f} "
                  f"platt={fold_rows[-len(variants) + 1]['ece10']:.4f} fit={fit_sec:.0f}s "
                  f"feat={feat_sec:.0f}s", flush=True)
            del model
        pd.DataFrame(fold_rows).to_csv(out / "fold_metrics.csv", index=False)
        pd.DataFrame(fit_rows).to_csv(out / "fit_info.csv", index=False)

    done = fold_col > 0
    oof_frame = pd.DataFrame({"SK_ID_CURR": ids[done], "TARGET": y[done], "fold": fold_col[done],
                              **{c: oof[c][done] for c in cols}})
    oof_frame.to_csv(out / "oof_predictions.csv", index=False)
    yd = y[done]
    pooled = {c: metric_row(yd, oof[c][done]) for c in cols}
    delong = {}
    for c in cols[1:]:
        d = delong_test(yd, oof[c][done], oof["u1_raw"][done])
        delong[f"{c}_vs_u1_raw"] = {k2: float(d[k2]) for k2 in
                                    ("auc1", "auc2", "delta", "se", "p", "ci_low", "ci_high")}
    fm = pd.DataFrame(fold_rows)
    fold_mean = (fm.assign(key=fm["arm"] + "_" + fm["variant"])
                 .groupby("key")[["auroc", "pr_auc", "brier", "ece10", "mean_pred"]]
                 .agg(["mean", "std"]))
    fold_mean.columns = [f"{m}_{s}" for m, s in fold_mean.columns]
    # Paired per-fold ECE differences (cw_platt - u1_raw, cw_platt - u1_platt).
    piv = fm.assign(key=fm["arm"] + "_" + fm["variant"]).pivot(index="fold", columns="key", values="ece10")
    paired = {}
    for a1, a2 in (("u1_cw_platt", "u1_raw"), ("u1_cw_platt", "u1_platt"), ("u1_platt", "u1_raw")):
        diff = piv[a1] - piv[a2]
        paired[f"ece10_{a1}_minus_{a2}"] = {"per_fold": diff.round(6).tolist(),
                                            "mean": float(diff.mean()),
                                            "sd": float(diff.std(ddof=1)) if len(diff) > 1 else None,
                                            "n_folds_negative": int((diff < 0).sum())}
    summary = {
        "question": "Q4/Q8: tuned U1 + class_weight='balanced' + Platt vs plain U1 (seed 42)",
        "pilot": a.sample_frac < 1.0,
        "label": ("PILOT: stratified sample, not a final result" if a.sample_frac < 1.0
                  else "full data"),
        "inputs": {"application": "data/raw/application_train.csv (+ six relational tables via "
                                  "src.data_loader.load_application)",
                   "folds": "data/processed/folds.csv", "config": "config.yaml",
                   "u1_reference_oof": str(U1_OOF.relative_to(ROOT))},
        "method": ("Per fixed outer fold: FoldFeatures fitted on outer-train only; U1 protocol "
                   "(TunedLightGBMClassifier, seed 42, inner 10% early-stopping holdout seed 42+k, "
                   "refit round(best/0.9) trees) with class_weight None vs 'balanced'; Platt = "
                   "logistic regression on logit(p) fitted on the inner 10% holdout scores of the "
                   "early-stopping model, applied to the refit model's validation scores; "
                   "prior = analytic logit shift -log(n_neg/n_pos). Validation fold never used for fitting."),
        "sample_frac": a.sample_frac, "n": int(done.sum()), "n_pos": int(yd.sum()),
        "folds": a.folds, "seed": a.seed, "n_jobs": a.n_jobs,
        "folds_sha256": folds_sha,
        "pooled_oof": pooled, "delong_pooled": delong,
        "fold_mean_sd": fold_mean.reset_index().to_dict(orient="records"),
        "paired_fold_ece": paired,
        "trees": pd.DataFrame(fit_rows)[["fold", "arm", "best_iteration", "refit_n_estimators",
                                         "inner_auc", "platt_slope", "platt_intercept",
                                         "fit_seconds"]].to_dict(orient="records"),
    }
    if a.sample_frac >= 1.0 and U1_OOF.exists():
        ref = pd.read_csv(U1_OOF, usecols=["SK_ID_CURR", "u1_seed42"])
        m = oof_frame[["SK_ID_CURR", "u1_raw"]].merge(ref, on="SK_ID_CURR")
        summary["parity_vs_saved_u1_seed42"] = {
            "rows": int(len(m)), "max_abs_diff": float((m["u1_raw"] - m["u1_seed42"]).abs().max()),
            "pearson": float(np.corrcoef(m["u1_raw"], m["u1_seed42"])[0, 1])}
    summary["seconds"] = time.perf_counter() - t_all
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"pooled_oof": pooled, "delong_pooled": delong, "paired_fold_ece": paired},
                     indent=2, default=float))
    print(f"seconds {summary['seconds']:.0f}; wrote {out}")


if __name__ == "__main__":
    main()
