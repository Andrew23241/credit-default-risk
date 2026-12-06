"""Full post-hoc analysis of saved OOF predictions (plan section 3.5, audit R3.5-6..10).

For every model in one or more saved OOF prediction files this writes, into a fresh run
directory (``src.results_log``; sampled inputs go to ``results/smoke/``):

* ``classwise_metrics.csv`` / ``confusion_matrix.csv`` at a decision threshold that is
  never tuned on the labels being evaluated (see *Thresholds* below);
* ``calibration.csv`` (reliability bins, uniform and quantile), ``calibration_summary.csv``
  (ECE, Brier and its Murphy decomposition) and ``fig_calibration.png``;
* ``error_cases.csv``: the most confident false negatives / false positives with raw
  borrower profiles (and their top SHAP features when the row was explained);
* ``subgroup_metrics_ci.csv``: CODE_GENDER, age bands, NAME_CONTRACT_TYPE, thin file
  (>= 2 of 3 EXT_SOURCE missing) and income bands, with n, default rate (Wilson CI),
  AUROC (DeLong CI), TPR/FPR at the threshold (Wilson CIs) and mean predicted PD;
* with ``--pipelines-dir`` (predict_kaggle ``pipelines/lightgbm_fold{k}.joblib``):
  ``shap_global.csv`` + ``fig_shap_global.png`` (mean |SHAP|, top-20 plotted) and per-case
  waterfall CSV/PNG for the most confident FN/FP among the explained rows; each fold's
  pipeline explains only rows of that fold's validation part (its own OOF rows);
* ``medoid_profiles.csv``: representative borrowers. Two clearly labelled sources:
  ``dual_balanced_kmedians_nearest`` (centres of the persisted Dual-Manifold balanced
  prototype model -> nearest real outer-train borrower of the loaded rows) when
  ``dual_fold{k}.joblib`` exists, and ``flmedian_foldlocal`` (a small FL-Median fit per
  class on the fold's preprocessed outer-train rows; medoids are real rows);
* ``summary.json``.

Thresholds: if the OOF comes from ``run_experiments`` and its ``fold_metrics.csv`` holds a
per-fold threshold chosen on an inner holdout of the outer-train fold with the requested
rule, that threshold is used (``threshold_source=inner_oof_from_run``). Otherwise the
threshold for fold k is chosen with the rule on the pooled OOF rows of the other folds and
applied to fold k (``threshold_source=crossfit_other_folds``). Neither uses fold k labels.

Raw rows are read read-only from ``data/raw/application_train.csv`` with ``usecols``.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from .metrics import (_delong_components, calculate_metrics, choose_threshold,  # noqa: E402
                      expected_calibration_error)
from .results_log import RunContext, slugify  # noqa: E402

RAW_PATH = Path("data/raw/application_train.csv")
RAW_COLUMNS = [
    "SK_ID_CURR", "TARGET", "CODE_GENDER", "DAYS_BIRTH", "NAME_CONTRACT_TYPE",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_INCOME_TOTAL", "AMT_CREDIT",
    "AMT_ANNUITY", "AMT_GOODS_PRICE", "DAYS_EMPLOYED", "OCCUPATION_TYPE",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
]
PROFILE_COLUMNS = [
    "AGE_YEARS", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "EMPLOYED_YEARS",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "N_EXT_SOURCE_MISSING",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "NAME_CONTRACT_TYPE", "OCCUPATION_TYPE",
    "CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
]
NUMERIC_PROFILE = [c for c in PROFILE_COLUMNS[:11]]
ID_COLUMNS = {"SK_ID_CURR", "TARGET", "fold"}
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                 "#6a4ce2", "#ec4647"]
Z95 = float(norm.ppf(0.975))


# ----- inputs ------------------------------------------------------------------------

def _run_meta(path: Path) -> dict:
    for parent in (path.parent, path.parent.parent):
        meta = parent / "run_meta.json"
        if meta.is_file():
            try:
                return json.loads(meta.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
    return {}


def _inner_thresholds(oof_path: Path, model_slug: str, rule: str):
    """Per-fold thresholds saved by run_experiments (inner holdout of outer train), if any."""
    table_path = oof_path.parent.parent / "fold_metrics.csv"
    if oof_path.parent.name != "oof" or not table_path.is_file():
        return None
    table = pd.read_csv(table_path)
    needed = {"model", "fold", "threshold", "threshold_rule", "threshold_source"}
    if not needed.issubset(table.columns):
        return None
    rows = table[(table["model"].map(slugify) == model_slug)
                 & (table["threshold_rule"].astype(str) == rule)
                 & table["threshold_source"].astype(str).str.startswith("inner")]
    rows = rows.dropna(subset=["threshold"])
    if rows.empty or rows["fold"].duplicated().any():
        return None
    return {int(f): float(t) for f, t in zip(rows["fold"], rows["threshold"])}


def load_models(oof_paths, model_columns=None):
    """Return a list of model dicts: id, frame (SK_ID_CURR, TARGET, fold, p), source info."""
    wanted = None if not model_columns else {c.strip() for c in model_columns if c.strip()}
    models = []
    for raw_path in oof_paths:
        path = Path(raw_path)
        frame = pd.read_csv(path)
        missing = {"SK_ID_CURR", "TARGET", "fold"} - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if "PREDICTION" in frame.columns:
            columns = {"PREDICTION": slugify(path.stem)}
        else:
            columns = {c: c for c in frame.columns if c not in ID_COLUMNS}
        for column, model_id in columns.items():
            if wanted is not None and model_id not in wanted and column not in wanted:
                continue
            part = frame[["SK_ID_CURR", "TARGET", "fold"]].copy()
            part["p"] = frame[column].astype(np.float64)
            part = part.dropna(subset=["p"])
            part["TARGET"] = part["TARGET"].astype(int)
            part["fold"] = part["fold"].astype(int)
            if part["SK_ID_CURR"].duplicated().any():
                raise ValueError(f"{path}:{column} has duplicate SK_ID_CURR")
            models.append({"id": model_id, "column": column, "path": path,
                           "frame": part.reset_index(drop=True), "meta": _run_meta(path)})
    ids = [m["id"] for m in models]
    for m in models:
        if ids.count(m["id"]) > 1:
            m["id"] = f"{slugify(m['path'].parent.parent.name if m['path'].parent.name == 'oof' else m['path'].parent.name)}__{m['id']}"
    if not models:
        raise ValueError("No model columns selected from the given --oof files")
    return models


def read_raw(path=RAW_PATH, sample_frac=1.0, ids=None):
    """Read-only raw application columns (usecols); stratified sample like load_application."""
    path = Path(path)
    available = pd.read_csv(path, nrows=0).columns
    frame = pd.read_csv(path, usecols=[c for c in RAW_COLUMNS if c in available])
    if sample_frac < 1.0:
        frame = frame.groupby("TARGET", group_keys=False).sample(
            frac=sample_frac, random_state=42).reset_index(drop=True)
    if ids is not None:
        frame = frame[frame["SK_ID_CURR"].isin(ids)]
    return add_profile_columns(frame.reset_index(drop=True))


def add_profile_columns(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["AGE_YEARS"] = -raw["DAYS_BIRTH"] / 365.25 if "DAYS_BIRTH" in raw else np.nan
    if "DAYS_EMPLOYED" in raw:
        employed = raw["DAYS_EMPLOYED"].where(raw["DAYS_EMPLOYED"] != 365243)
        raw["EMPLOYED_YEARS"] = -employed / 365.25
    else:
        raw["EMPLOYED_YEARS"] = np.nan
    ext = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in raw]
    raw["N_EXT_SOURCE_MISSING"] = raw[ext].isna().sum(axis=1) + (3 - len(ext))
    income = raw.get("AMT_INCOME_TOTAL")
    if income is not None:
        safe = income.where(income > 0)
        raw["CREDIT_INCOME_RATIO"] = raw.get("AMT_CREDIT", np.nan) / safe
        raw["ANNUITY_INCOME_RATIO"] = raw.get("AMT_ANNUITY", np.nan) / safe
    for column in PROFILE_COLUMNS:
        if column not in raw:
            raw[column] = np.nan
    return raw


# ----- thresholds and threshold metrics -------------------------------------------------

def crossfit_thresholds(y, p, fold, rule="f1"):
    """Threshold for fold k chosen on the OOF rows of all other folds (never fold k)."""
    y, p, fold = np.asarray(y).astype(int), np.asarray(p, float), np.asarray(fold)
    thresholds = {}
    for k in np.unique(fold):
        other = fold != k
        thresholds[int(k)] = choose_threshold(y[other], p[other], rule=rule)
    return thresholds


def resolve_thresholds(model, rule):
    frame = model["frame"]
    inner = None
    if model["column"] == "PREDICTION":
        inner = _inner_thresholds(model["path"], model["id"].split("__")[-1], rule)
    folds = set(frame["fold"].unique().tolist())
    if inner is not None and folds.issubset(inner):
        return inner, "inner_oof_from_run"
    return crossfit_thresholds(frame["TARGET"], frame["p"], frame["fold"], rule), \
        "crossfit_other_folds"


def _wilson(k, n):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    phat = k / n
    denom = 1 + Z95 ** 2 / n
    centre = (phat + Z95 ** 2 / (2 * n)) / denom
    half = Z95 * np.sqrt(phat * (1 - phat) / n + Z95 ** 2 / (4 * n * n)) / denom
    return float(phat), float(max(0.0, centre - half)), float(min(1.0, centre + half))


def auroc_delong_ci(y, p):
    y = np.asarray(y).astype(int)
    if y.min() == y.max() or min(y.sum(), len(y) - y.sum()) < 2:
        return float("nan"), float("nan"), float("nan")
    aucs, cov = _delong_components(y, np.asarray(p, float)[None, :])
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    auc = float(aucs[0])
    return auc, max(0.0, auc - Z95 * se), min(1.0, auc + Z95 * se)


def confusion(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(bool)
    return {"TP": int(np.sum(pred & (y == 1))), "FP": int(np.sum(pred & (y == 0))),
            "TN": int(np.sum(~pred & (y == 0))), "FN": int(np.sum(~pred & (y == 1)))}


def classwise_rows(model_id, y, pred):
    c = confusion(y, pred)
    rows = []
    for label, tp, fp, fn, support in (
        (1, c["TP"], c["FP"], c["FN"], c["TP"] + c["FN"]),
        (0, c["TN"], c["FN"], c["FP"], c["TN"] + c["FP"]),
    ):
        precision = tp / (tp + fp) if tp + fp else float("nan")
        recall = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")
        rows.append({"model": model_id, "class": label,
                     "class_name": "default" if label else "repaid",
                     "precision": precision, "recall": recall, "f1": f1, "support": support})
    p1, p0 = rows
    n = len(y)
    rows.append({"model": model_id, "class": "macro_avg", "class_name": "macro_avg",
                 "precision": np.nanmean([p1["precision"], p0["precision"]]),
                 "recall": np.nanmean([p1["recall"], p0["recall"]]),
                 "f1": np.nanmean([p1["f1"], p0["f1"]]), "support": n})
    rows.append({"model": model_id, "class": "weighted_avg", "class_name": "weighted_avg",
                 **{k: np.nansum([r[k] * r["support"] / n for r in (p1, p0)])
                    for k in ("precision", "recall", "f1")}, "support": n})
    rows.append({"model": model_id, "class": "balanced_accuracy",
                 "class_name": "balanced_accuracy", "precision": float("nan"),
                 "recall": np.nanmean([p1["recall"], p0["recall"]]), "f1": float("nan"),
                 "support": n})
    return rows


# ----- calibration ---------------------------------------------------------------------

def calibration_bins(y, p, n_bins=10, binning="uniform"):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if binning == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    index = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        mask = index == b
        n = int(mask.sum())
        if n == 0:
            continue
        rate, low, high = _wilson(int(y[mask].sum()), n)
        rows.append({"binning": binning, "bin": b, "bin_low": float(edges[b]),
                     "bin_high": float(edges[b + 1]), "n": n,
                     "mean_predicted": float(p[mask].mean()), "observed_rate": rate,
                     "observed_ci_low": low, "observed_ci_high": high})
    return rows


def brier_decomposition(y, p, n_bins=10):
    """Murphy decomposition on quantile bins: Brier ~= reliability - resolution + uncertainty."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = calibration_bins(y, p, n_bins, "quantile")
    base = y.mean()
    n = len(y)
    reliability = sum(b["n"] / n * (b["mean_predicted"] - b["observed_rate"]) ** 2 for b in bins)
    resolution = sum(b["n"] / n * (b["observed_rate"] - base) ** 2 for b in bins)
    uncertainty = base * (1 - base)
    brier = float(np.mean((p - y) ** 2))
    return {"brier": brier, "reliability": float(reliability), "resolution": float(resolution),
            "uncertainty": float(uncertainty),
            "within_bin_residual": float(brier - (reliability - resolution + uncertainty)),
            "decomposition_bins": f"quantile_{n_bins}"}


def plot_calibration(calibration: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = calibration[calibration["binning"] == "quantile"]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    top = max(float(data["mean_predicted"].max()), float(data["observed_ci_high"].max()), 0.05)
    ax.plot([0, top], [0, top], color="#9c9c9c", lw=1, ls="--", label="perfect calibration")
    for i, (model, part) in enumerate(data.groupby("model", sort=False)):
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        ax.errorbar(part["mean_predicted"], part["observed_rate"],
                    yerr=[part["observed_rate"] - part["observed_ci_low"],
                          part["observed_ci_high"] - part["observed_rate"]],
                    color=color, lw=2, marker="o", ms=5, capsize=2, label=model)
    ax.set_xlabel("Mean predicted PD (quantile bin)")
    ax.set_ylabel("Observed default rate (95% Wilson CI)")
    ax.set_title("Reliability diagram, pooled OOF", loc="left", fontsize=11)
    ax.grid(color="#eeeeee", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ----- subgroups -----------------------------------------------------------------------

def subgroup_labels(raw: pd.DataFrame, income_edges=None):
    age = raw["AGE_YEARS"]
    ages = pd.cut(age, [0, 30, 40, 50, 60, 200], right=False,
                  labels=["<30", "30-39", "40-49", "50-59", "60+"])
    if income_edges is None:
        income_edges = np.unique(np.nanquantile(raw["AMT_INCOME_TOTAL"], np.linspace(0, 1, 6)))
    income_edges = np.asarray(income_edges, float).copy()
    income_edges[0], income_edges[-1] = -np.inf, np.inf
    income = pd.cut(raw["AMT_INCOME_TOTAL"], income_edges, labels=[
        f"Q{i + 1}" for i in range(len(income_edges) - 1)], include_lowest=True)
    return {
        "CODE_GENDER": raw["CODE_GENDER"].astype("string").fillna("<missing>"),
        "age_band": ages.astype("string").fillna("<missing>"),
        "NAME_CONTRACT_TYPE": raw["NAME_CONTRACT_TYPE"].astype("string").fillna("<missing>"),
        "thin_file_ge2_ext_missing": np.where(raw["N_EXT_SOURCE_MISSING"] >= 2,
                                              "thin_file", "not_thin"),
        "income_band_quintile": income.astype("string").fillna("<missing>"),
    }


def subgroup_rows(model_id, y, p, pred, groups):
    rows = []
    y, p, pred = np.asarray(y).astype(int), np.asarray(p, float), np.asarray(pred, bool)
    for variable, labels in groups.items():
        labels = np.asarray(labels, dtype=object)
        for group in sorted(set(labels.tolist()), key=str):
            mask = labels == group
            n, k = int(mask.sum()), int(y[mask].sum())
            rate, rate_low, rate_high = _wilson(k, n)
            auc, auc_low, auc_high = auroc_delong_ci(y[mask], p[mask])
            c = confusion(y[mask], pred[mask])
            tpr, tpr_low, tpr_high = _wilson(c["TP"], c["TP"] + c["FN"])
            fpr, fpr_low, fpr_high = _wilson(c["FP"], c["FP"] + c["TN"])
            flag, flag_low, flag_high = _wilson(int(pred[mask].sum()), n)
            rows.append({
                "model": model_id, "variable": variable, "group": str(group), "n": n,
                "n_default": k, "default_rate": rate, "default_rate_ci_low": rate_low,
                "default_rate_ci_high": rate_high, "mean_pd": float(p[mask].mean()) if n else np.nan,
                "auroc": auc, "auroc_ci_low": auc_low, "auroc_ci_high": auc_high,
                "auroc_ci_method": "DeLong", "tpr": tpr, "tpr_ci_low": tpr_low,
                "tpr_ci_high": tpr_high, "fpr": fpr, "fpr_ci_low": fpr_low, "fpr_ci_high": fpr_high,
                "flag_rate": flag, "flag_rate_ci_low": flag_low, "flag_rate_ci_high": flag_high,
            })
    return rows


# ----- SHAP ----------------------------------------------------------------------------

@contextmanager
def _pickled_main_classes():
    """predict_kaggle run as ``python -m`` pickles FoldPipeline as ``__main__.FoldPipeline``."""
    from . import predict_kaggle as pk
    main = sys.modules["__main__"]
    added = []
    for name in ("FoldPipeline", "FoldFeatures"):
        if not hasattr(main, name):
            setattr(main, name, getattr(pk, name))
            added.append(name)
    try:
        yield
    finally:
        for name in added:
            delattr(main, name)


def load_pipeline(path: Path, n_jobs=2):
    import joblib
    with _pickled_main_classes():
        pipeline = joblib.load(path)
    model = getattr(pipeline, "model", None)
    if model is not None and hasattr(model, "set_params"):
        try:
            model.set_params(n_jobs=n_jobs)
        except ValueError:
            pass
    return pipeline


def _model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    from .predict_kaggle import _features
    return _features(frame)


def _encoded_selected(features, X_frame, X_transformed):
    try:
        encoded = np.asarray(features.encode(X_frame), dtype=np.float64)
        selected = getattr(getattr(features, "preprocessor_", None), "selected_features_", None)
        return encoded[:, selected] if selected is not None else encoded
    except Exception:  # noqa: BLE001 - display values only
        return np.asarray(X_transformed, dtype=np.float64)


def _tree_shap(model, X):
    """Exact TreeSHAP in log-odds space; shap.TreeExplainer, else LightGBM pred_contrib."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(X)
        if isinstance(values, list):
            values = values[1]
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 3:
            values = values[:, :, 1]
        base = np.asarray(explainer.expected_value, dtype=np.float64).ravel()
        base = float(base[-1])
        method = f"shap.TreeExplainer {shap.__version__}"
    except ImportError:
        contrib = model.booster_.predict(X, pred_contrib=True, num_threads=2)
        values, base, method = contrib[:, :-1], float(contrib[0, -1]), "lightgbm pred_contrib"
    try:
        raw = np.asarray(model.predict(X, raw_score=True), dtype=np.float64).ravel()
        additivity = float(np.max(np.abs(values.sum(axis=1) + base - raw)))
    except TypeError:
        additivity = float("nan")
    return values, base, method, additivity


def run_shap(pipelines_dir, feature_frame, oof_lookup, n_rows=2000, seed=42, n_jobs=2,
             model_prefix="lightgbm"):
    """Explain each fold's LightGBM pipeline on rows of that fold only."""
    pipelines_dir = Path(pipelines_dir)
    rng = np.random.default_rng(seed)
    pooled, signed_pooled, cases, info = [], [], [], {"folds": {}}
    names = raw_names = None
    for k in range(1, 6):
        path = pipelines_dir / f"{model_prefix}_fold{k}.joblib"
        if not path.is_file():
            info["folds"][k] = "missing pipeline"
            continue
        rows = feature_frame.index[feature_frame["fold"].to_numpy() == k]
        if len(rows) == 0:
            info["folds"][k] = "no loaded rows in this fold"
            continue
        if len(rows) > n_rows:
            rows = np.sort(rng.choice(rows, size=n_rows, replace=False))
        part = feature_frame.loc[rows]
        pipeline = load_pipeline(path, n_jobs=n_jobs)
        X_frame = _model_frame(part)
        X0, mask = pipeline.features_.transform(X_frame)
        X = pipeline._model_input(X0, mask) if hasattr(pipeline, "_model_input") else X0
        prob = np.asarray(pipeline.predict_proba_matrix(X0, mask))[:, 1]
        values, base, method, additivity = _tree_shap(pipeline.model, X)
        fold_names = list(pipeline.features_.selected_feature_names_)
        raw_names = raw_names or fold_names
        names = names or _unique_names(fold_names)
        if fold_names != raw_names:
            raise ValueError("feature names differ between fold pipelines")
        display = _encoded_selected(pipeline.features_, X_frame, X)
        oof = oof_lookup.reindex(part["SK_ID_CURR"].to_numpy()).to_numpy() if oof_lookup is not None else None
        parity = float(np.nanmax(np.abs(oof - prob))) if oof is not None and np.isfinite(oof).any() else float("nan")
        info["folds"][k] = {"n_rows": int(len(rows)), "method": method, "base_value_logodds": base,
                            "additivity_max_abs_err": additivity,
                            "oof_parity_max_abs_diff": parity}
        pooled.append((k, np.abs(values)))
        signed_pooled.append((k, values))
        cases.append({"fold": k, "ids": part["SK_ID_CURR"].to_numpy(),
                      "y": part["TARGET"].to_numpy().astype(int), "p": prob,
                      "values": values, "display": display, "base": base})
    if not pooled:
        return None
    stacked = np.vstack([v for _, v in pooled])
    # Exact-duplicate encoder columns (same raw name) are merged: their signed SHAP
    # values are summed per row before taking |.|, so importance is not split.
    groups = {}
    for i, name in enumerate(raw_names):
        groups.setdefault(name, []).append(i)
    merged = [(k, np.abs(np.column_stack([v[:, idx].sum(axis=1) for idx in groups.values()])))
              for k, v in signed_pooled]
    stacked = np.vstack([v for _, v in merged])
    global_table = pd.DataFrame({"feature": list(groups), "mean_abs_shap": stacked.mean(axis=0),
                                 "n_duplicate_columns": [len(i) for i in groups.values()]})
    for k, v in merged:
        global_table[f"mean_abs_shap_fold{k}"] = v.mean(axis=0)
    global_table = global_table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    global_table.insert(0, "rank", np.arange(1, len(global_table) + 1))
    info["n_rows_total"] = int(len(stacked))
    info["duplicate_feature_names_suffixed"] = int(len(names) - len(set(raw_names)))
    info["n_features"] = len(names)
    return {"global": global_table, "cases": cases, "names": names, "info": info}


def _unique_names(names):
    seen, out = {}, []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name}#{seen[name]}")
    return out


def plot_shap_global(table: pd.DataFrame, path: Path, top=20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(data) + 1.2))
    ax.barh(data["feature"], data["mean_abs_shap"], color=SERIES_COLORS[0], height=0.7)
    ax.set_xlabel("Mean |SHAP| (log-odds), pooled over fold validation rows")
    ax.set_title(f"LightGBM global importance, top {len(data)}", loc="left", fontsize=11)
    ax.grid(axis="x", color="#eeeeee", lw=0.8)
    ax.tick_params(axis="y", labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def shap_case_table(names, values, display, base):
    table = pd.DataFrame({"feature": names, "feature_value_encoded": display,
                          "shap_logodds": values})
    table = table.reindex(table["shap_logodds"].abs().sort_values(ascending=False).index)
    table = table.reset_index(drop=True)
    table["cumulative_logodds"] = base + table["shap_logodds"].cumsum()
    return table


def plot_waterfall(table, base, title, path, top=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    head = table.head(top)
    rest = float(table["shap_logodds"].iloc[top:].sum())
    labels = [f"{(f if len(f) <= 38 else f[:35] + '...')} = {v:.3g}"
              for f, v in zip(head["feature"], head["feature_value_encoded"])]
    contributions = list(head["shap_logodds"])
    if len(table) > top:
        labels.append(f"{len(table) - top} other features")
        contributions.append(rest)
    fig, ax = plt.subplots(figsize=(9, 0.36 * len(labels) + 1.8))
    start = base
    for i, value in enumerate(contributions):
        color = SERIES_COLORS[7] if value > 0 else SERIES_COLORS[0]
        ax.barh(len(labels) - 1 - i, value, left=start, color=color, height=0.65)
        start += value
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1], fontsize=8)
    ax.axvline(base, color="#9c9c9c", lw=1, ls="--")
    ax.margins(x=0.08)
    ax.set_xlabel(f"log-odds: base {base:.2f} -> f(x) {start:.2f}"
                  "\n(red bars raise PD, blue bars lower it)")
    ax.set_title(title, loc="left", fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----- medoids ---------------------------------------------------------------------------

def _missing_aware(X, mask):
    X = np.asarray(X, dtype=np.float32).copy()
    X[np.asarray(mask) == 0] = np.nan
    return X


def medoid_profiles(pipelines_dir, feature_frame, raw, folds=(1,), max_rows_per_class=2000,
                    medoids_per_class=5, seed=42, n_jobs=2):
    """Representative borrowers from fold-local prototypes, mapped to raw profiles."""
    from .prototype_model import BalancedPrototypeClassifier, FLMedianKMedoids

    pipelines_dir = Path(pipelines_dir)
    raw_by_id = raw.set_index("SK_ID_CURR")
    rows, info = [], {}
    rng = np.random.default_rng(seed)
    for k in folds:
        base_path = pipelines_dir / f"lightgbm_fold{k}.joblib"
        dual_path = pipelines_dir / f"dual_fold{k}.joblib"
        if not base_path.is_file() and not dual_path.is_file():
            info[k] = "no pipeline"
            continue
        features_owner = load_pipeline(dual_path if dual_path.is_file() else base_path, n_jobs)
        features = features_owner.features_
        train = feature_frame[feature_frame["fold"].to_numpy() != k]
        if train.empty:
            info[k] = "no loaded outer-train rows"
            continue
        X_frame = _model_frame(train)
        X, mask = features.transform(X_frame)
        X = _missing_aware(X, mask)
        y = train["TARGET"].to_numpy().astype(int)
        ids = train["SK_ID_CURR"].to_numpy()
        weights = getattr(features, "weights_", None)
        probe = BalancedPrototypeClassifier(metric="overlap_l2", feature_weights=weights)
        fold_info = {"n_outer_train_rows_loaded": int(len(train))}

        def emit(source, label, centre_index, member_rows, nearest, distance):
            record = {"source": source, "fold": k, "class": int(label),
                      "prototype": int(centre_index), "SK_ID_CURR": int(ids[nearest]),
                      "distance_to_centre": float(distance),
                      "cluster_size_loaded": int(len(member_rows)),
                      "cluster_default_rate_loaded": float(y[member_rows].mean()) if len(member_rows) else np.nan,
                      "borrower_TARGET": int(y[nearest])}
            profile = raw_by_id.reindex([ids[nearest]])[PROFILE_COLUMNS].iloc[0].to_dict()
            record.update(profile)
            rows.append(record)

        if dual_path.is_file():
            balanced = features_owner.model.balanced_
            centres, masks = balanced.class_centers_, balanced.center_masks_
            D = balanced.distances(X, centres, masks)
            assigned = np.argmin(D, axis=1)
            for c in range(len(centres)):
                label = int(balanced.class_labels_[c])
                candidates = np.flatnonzero(y == label)
                pool = candidates if len(candidates) else np.arange(len(y))
                nearest = pool[int(np.argmin(D[pool, c]))]
                emit("dual_balanced_kmedians_nearest", label, c, np.flatnonzero(assigned == c),
                     nearest, D[nearest, c])
            fold_info["dual_centres"] = int(len(centres))
        for label in (0, 1):
            members = np.flatnonzero(y == label)
            if len(members) < 2:
                continue
            if len(members) > max_rows_per_class:
                members = np.sort(rng.choice(members, size=max_rows_per_class, replace=False))
            start = time.perf_counter()
            fl = FLMedianKMedoids(lambda_value=1.0, max_medoids=medoids_per_class,
                                  feature_weights=weights, random_state=seed).fit(X[members])
            D = probe.distances(X[members], fl.cluster_centers_, fl.center_masks_)
            for c in range(fl.n_medoids_):
                centre = fl.cluster_centers_[c]
                same = np.flatnonzero(np.all((X[members] == centre)
                                             | (np.isnan(X[members]) & np.isnan(centre)), axis=1))
                local = int(same[0]) if len(same) else int(np.argmin(D[:, c]))
                emit("flmedian_foldlocal", label, c, members[fl.labels_ == c],
                     members[local], D[local, c])
            fold_info[f"flmedian_class{label}"] = {
                "rows": int(len(members)), "medoids": int(fl.n_medoids_),
                "seconds": round(time.perf_counter() - start, 2)}
        info[k] = fold_info
    return pd.DataFrame(rows), info


# ----- engineered frame ------------------------------------------------------------------

def load_feature_frame(sample_frac):
    """Engineered training rows exactly as predict_kaggle builds them (read-only)."""
    from .data_loader import load_application
    from .external_data import add_external_features
    return add_external_features(load_application(sample_frac=sample_frac))


# ----- main ------------------------------------------------------------------------------

def run(oof_paths, model_columns=None, pipelines_dir=None, sample_frac=1.0,
        feature_sample_frac=None, threshold_rule="f1", n_error=10, n_waterfall=3,
        n_shap=2000, medoid_folds=(1,), medoid_rows=2000, medoids_per_class=5,
        n_jobs=2, raw_path=RAW_PATH, feature_frame=None, ctx=None, smoke=None, seed=42,
        shap_prefix="lightgbm"):
    started = time.perf_counter()
    models = load_models(oof_paths, model_columns)
    input_smoke = any(m["meta"].get("smoke") or "smoke" in Path(m["path"]).parts for m in models)
    smoke = bool(input_smoke or sample_frac < 1.0) if smoke is None else smoke
    if ctx is None:
        from .folds import folds_sha256
        ctx = RunContext("posthoc_full", sample_frac=sample_frac, smoke=smoke, seed=seed,
                         folds_sha256=folds_sha256(),
                         args={"oof": [str(p) for p in oof_paths], "model_column": model_columns,
                               "pipelines_dir": str(pipelines_dir) if pipelines_dir else None,
                               "sample_frac": sample_frac, "feature_sample_frac": feature_sample_frac,
                               "threshold_rule": threshold_rule, "n_shap": n_shap,
                               "shap_prefix": shap_prefix,
                               "medoid_folds": list(medoid_folds)})
    print(f"posthoc_full run directory: {ctx.run_dir}")
    all_ids = pd.unique(np.concatenate([m["frame"]["SK_ID_CURR"].to_numpy() for m in models]))
    raw = read_raw(raw_path, sample_frac=sample_frac, ids=set(all_ids.tolist()))
    income_edges = np.unique(np.nanquantile(raw["AMT_INCOME_TOTAL"], np.linspace(0, 1, 6)))
    summary = {"run_dir": ctx.run_dir.as_posix(), "threshold_rule": threshold_rule,
               "sample_frac": sample_frac, "smoke": smoke, "models": {}, "notes": [
                   "Thresholds are never tuned on the labels of the fold they are applied to.",
                   "Age bands use AGE_YEARS = -DAYS_BIRTH/365.25; income bands are quintiles "
                   "of AMT_INCOME_TOTAL over the evaluated rows (label-free).",
                   "AUROC CIs: DeLong; rate CIs: Wilson 95%.",
               ]}
    calib, calib_summary, confusions, classwise, subgroups, errors = [], [], [], [], [], []
    for m in models:
        frame = m["frame"].merge(raw.drop(columns=["TARGET"], errors="ignore"),
                                 on="SK_ID_CURR", how="inner")
        if len(frame) < len(m["frame"]):
            print(f"{m['id']}: {len(m['frame']) - len(frame):,} OOF rows not in loaded raw rows (dropped)")
        y, p, fold = frame["TARGET"].to_numpy(), frame["p"].to_numpy(), frame["fold"].to_numpy()
        thresholds, source = resolve_thresholds(m, threshold_rule)
        t = np.array([thresholds[int(k)] for k in fold])
        pred = p >= t
        metrics = calculate_metrics(y, p)
        auc, auc_low, auc_high = auroc_delong_ci(y, p)
        c = confusion(y, pred)
        confusions.append({"model": m["id"], "scope": "pooled", "fold": "all", **c,
                           "threshold_rule": threshold_rule, "threshold_source": source,
                           "threshold": float("nan")})
        for k in sorted(thresholds):
            sel = fold == k
            confusions.append({"model": m["id"], "scope": "fold", "fold": int(k),
                               **confusion(y[sel], pred[sel]), "threshold_rule": threshold_rule,
                               "threshold_source": source, "threshold": thresholds[k]})
        classwise.extend(classwise_rows(m["id"], y, pred))
        for binning in ("uniform", "quantile"):
            calib.extend({"model": m["id"], **row} for row in calibration_bins(y, p, 10, binning))
        decomposition = brier_decomposition(y, p)
        calib_summary.append({"model": m["id"], "n": int(len(y)),
                              "ece_uniform10": expected_calibration_error(y, p),
                              "mean_pd": float(p.mean()), "default_rate": float(y.mean()),
                              **decomposition})
        subgroups.extend(subgroup_rows(m["id"], y, p, pred, subgroup_labels(frame, income_edges)))
        frame = frame.assign(threshold=t, predicted=pred.astype(int))
        fn = frame[(y == 1) & ~pred].sort_values("p").head(n_error).assign(error_type="FN")
        fp = frame[(y == 0) & pred].sort_values("p", ascending=False).head(n_error).assign(error_type="FP")
        for part in (fn, fp):
            part = part.copy()
            part.insert(0, "model", m["id"])
            part.insert(2, "rank", np.arange(1, len(part) + 1))
            for column in NUMERIC_PROFILE:
                ref = frame[column].dropna().to_numpy()
                part[f"{column}_pctile"] = [
                    float((ref < v).mean() * 100) if pd.notna(v) and len(ref) else np.nan
                    for v in part[column]]
            errors.append(part)
        summary["models"][m["id"]] = {
            "source": f"{m['path']}:{m['column']}", "source_official": m["meta"].get("official"),
            "n": int(len(y)), "n_default": int(y.sum()), "auroc": auc,
            "auroc_ci_delong": [auc_low, auc_high], "pr_auc": metrics["PR-AUC"],
            "brier": metrics["Brier"], "ece_uniform10": metrics["ECE"], "ks": metrics["KS"],
            "threshold_source": source, "thresholds_by_fold": thresholds, **c,
            "brier_decomposition": decomposition,
        }

    pd.DataFrame(calib).to_csv(ctx.path("calibration.csv"), index=False)
    pd.DataFrame(calib_summary).to_csv(ctx.path("calibration_summary.csv"), index=False)
    plot_calibration(pd.DataFrame(calib), ctx.path("fig_calibration.png"))
    pd.DataFrame(confusions).to_csv(ctx.path("confusion_matrix.csv"), index=False)
    pd.DataFrame(classwise).to_csv(ctx.path("classwise_metrics.csv"), index=False)
    pd.DataFrame(subgroups).to_csv(ctx.path("subgroup_metrics_ci.csv"), index=False)
    error_table = pd.concat(errors, ignore_index=True) if errors else pd.DataFrame()

    if pipelines_dir:
        if feature_frame is None:
            frac = feature_sample_frac if feature_sample_frac is not None else sample_frac
            print(f"Loading engineered rows (sample_frac={frac}) for SHAP and medoids ...")
            feature_frame = load_feature_frame(frac)
        fold_of = pd.concat([m["frame"][["SK_ID_CURR", "fold"]] for m in models]).drop_duplicates(
            "SK_ID_CURR").set_index("SK_ID_CURR")["fold"]
        feature_frame = feature_frame[feature_frame["SK_ID_CURR"].isin(fold_of.index)].copy()
        feature_frame["fold"] = fold_of.reindex(feature_frame["SK_ID_CURR"]).to_numpy().astype(int)
        feature_frame = feature_frame.reset_index(drop=True)
        # OOF column scored by the explained pipelines (parity check): <prefix> itself
        lgbm = next((m for m in models if m["column"] == shap_prefix), None)
        lookup = lgbm["frame"].set_index("SK_ID_CURR")["p"] if lgbm is not None else None
        shap_result = run_shap(pipelines_dir, feature_frame, lookup, n_rows=n_shap,
                               seed=seed, n_jobs=n_jobs, model_prefix=shap_prefix)
        if shap_result is not None:
            shap_result["global"].to_csv(ctx.path("shap_global.csv"), index=False)
            plot_shap_global(shap_result["global"], ctx.path("fig_shap_global.png"))
            summary["shap"] = shap_result["info"]
            names = shap_result["names"]
            ids = np.concatenate([c["ids"] for c in shap_result["cases"]])
            yy = np.concatenate([c["y"] for c in shap_result["cases"]])
            pp = np.concatenate([c["p"] for c in shap_result["cases"]])
            values = np.vstack([c["values"] for c in shap_result["cases"]])
            display = np.vstack([c["display"] for c in shap_result["cases"]])
            folds_of_rows = np.concatenate([np.full(len(c["ids"]), c["fold"]) for c in shap_result["cases"]])
            bases = {c["fold"]: c["base"] for c in shap_result["cases"]}
            position = {int(i): j for j, i in enumerate(ids)}
            if not error_table.empty:
                error_table["shap_top5"] = [
                    "; ".join(f"{names[j]}:{values[position[int(i)], j]:+.3f}" for j in
                              np.argsort(-np.abs(values[position[int(i)]]))[:5])
                    if int(i) in position else "" for i in error_table["SK_ID_CURR"]]
            fn_order = [j for j in np.argsort(pp) if yy[j] == 1]
            fp_order = [j for j in np.argsort(-pp) if yy[j] == 0]
            picks, waterfall_rows = [], []
            for i in range(n_waterfall):
                source = fn_order if i % 2 == 0 else fp_order
                kind = "FN" if i % 2 == 0 else "FP"
                index = i // 2
                if index < len(source):
                    picks.append((kind, index + 1, source[index]))
            for kind, rank, j in picks:
                base = bases[int(folds_of_rows[j])]
                table = shap_case_table(names, values[j], display[j], base)
                stem = f"shap_case_{kind}{rank}_{int(ids[j])}"
                table.to_csv(ctx.path(f"shap_cases/{stem}.csv"), index=False)
                plot_waterfall(table, base, f"{kind} #{rank} (most confident among explained rows)"
                               "\n"
                               f"SK_ID_CURR {int(ids[j])}, TARGET={int(yy[j])}, PD={pp[j]:.3f}",
                               ctx.path(f"shap_cases/{stem}.png"))
                waterfall_rows.append({"case": stem, "error_type": kind, "SK_ID_CURR": int(ids[j]),
                                       "fold": int(folds_of_rows[j]), "TARGET": int(yy[j]),
                                       "pipeline_pd": float(pp[j]), "base_logodds": base,
                                       **raw.set_index("SK_ID_CURR").reindex([ids[j]])[PROFILE_COLUMNS].iloc[0].to_dict()})
            pd.DataFrame(waterfall_rows).to_csv(ctx.path("shap_cases/index.csv"), index=False)
            summary["shap"]["waterfall_cases"] = [r["case"] for r in waterfall_rows]
            summary["shap"]["case_selection"] = (
                "most confident FN (lowest PD, TARGET=1) / FP (highest PD, TARGET=0) among the "
                "explained rows (scored by their own fold's pipeline)")
        medoids, medoid_info = medoid_profiles(
            pipelines_dir, feature_frame, raw, folds=medoid_folds,
            max_rows_per_class=medoid_rows, medoids_per_class=medoids_per_class,
            seed=seed, n_jobs=n_jobs)
        medoids.to_csv(ctx.path("medoid_profiles.csv"), index=False)
        summary["medoids"] = {"folds": medoid_info, "notes": (
            "dual_balanced_kmedians_nearest: k-median centres of the persisted Dual-Manifold "
            "balanced prototype model (not real rows) mapped to the nearest loaded outer-train "
            "borrower of the same class; flmedian_foldlocal: FLMedianKMedoids fitted per class "
            "on a subsample of the fold's preprocessed outer-train rows (medoids are real "
            "borrowers). Outer-train rows are transformed with the fitted fold features' "
            "transform() (the training-time inner-OOF target-encoding cache is not persisted).")}
        summary["feature_rows_loaded"] = int(len(feature_frame))
    error_table.to_csv(ctx.path("error_cases.csv"), index=False)
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    ctx.path("summary.json").write_text(json.dumps(summary, indent=2, default=_json_default),
                                         encoding="utf-8")
    print(f"posthoc_full done in {summary['elapsed_seconds']} s -> {ctx.run_dir}")
    return ctx.run_dir


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return str(value)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--oof", nargs="+", required=True,
                        help="OOF CSVs: run_experiments <run>/oof/<id>.csv or "
                             "predict_kaggle kaggle_oof_predictions.csv")
    parser.add_argument("--model-column", default=None,
                        help="comma list of model ids/columns to keep (default: all)")
    parser.add_argument("--pipelines-dir", default=None,
                        help="predict_kaggle <run>/pipelines (enables SHAP and medoids)")
    parser.add_argument("--sample-frac", type=float, default=1.0,
                        help="fraction of raw rows (stratified, seed 42); < 1 makes a smoke run")
    parser.add_argument("--feature-sample-frac", type=float, default=None,
                        help="fraction of engineered rows loaded for SHAP/medoids only "
                             "(default = --sample-frac); does not mark the run as smoke")
    parser.add_argument("--threshold-rule", choices=("f1", "youden"), default="f1")
    parser.add_argument("--n-error", type=int, default=10)
    parser.add_argument("--n-waterfall", type=int, default=3)
    parser.add_argument("--n-shap", type=int, default=2000, help="explained rows per fold")
    parser.add_argument("--shap-prefix", default="lightgbm",
                        help="pipelines/<prefix>_fold{k}.joblib to explain (e.g. u1_seed42 for a "
                             "predict_kaggle_u1 run); loads saved pipelines, never refits")
    parser.add_argument("--medoid-folds", default="1", help="comma list of folds or 'all'")
    parser.add_argument("--medoid-rows", type=int, default=2000, help="max rows per class for FL-Median")
    parser.add_argument("--medoids-per-class", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--raw-path", default=str(RAW_PATH))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    folds = (1, 2, 3, 4, 5) if args.medoid_folds == "all" else tuple(
        int(x) for x in args.medoid_folds.split(",") if x.strip())
    run(args.oof, model_columns=args.model_column.split(",") if args.model_column else None,
        pipelines_dir=args.pipelines_dir, sample_frac=args.sample_frac,
        feature_sample_frac=args.feature_sample_frac, threshold_rule=args.threshold_rule,
        n_error=args.n_error, n_waterfall=args.n_waterfall, n_shap=args.n_shap,
        medoid_folds=folds, medoid_rows=args.medoid_rows,
        medoids_per_class=args.medoids_per_class, n_jobs=args.n_jobs, raw_path=args.raw_path,
        shap_prefix=args.shap_prefix)


if __name__ == "__main__":
    main()
