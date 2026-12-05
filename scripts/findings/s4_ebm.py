"""Idea S4: Explainable Boosting Machine (EBM, interpret.glassbox) on the top-K features.

Pilot protocol (scripts/pilots/common): stratified sample (default 20%), fixed outer fold 1,
encoder-only (E2-style) matrices fitted on outer-train rows (cached). Everything below is fitted
on outer-train rows only; the outer validation fold is only scored.

Arms (all scored on the same validation rows):
  free_lgbm    project LightGBM (baseline_lgbm) on all encoded columns   ("full baseline")
  lgbm_topK    same LightGBM restricted to the top-K columns by free_lgbm gain (train rows only)
  ebm_topK     ExplainableBoostingClassifier on the same K columns, capped pairwise interactions
  gam_topK     EBM with interactions=0 (pure additive GAM: one shape function per feature)

Paired DeLong: every arm vs free_lgbm; ebm vs lgbm_topK (same columns); ebm vs gam (value of
the interactions). Interpretability ladder: AUROC rows of the matching F4 pilot summary
(results/smoke/*pilot_f4_interpretability_cost*/summary.json with the same sample_frac and
fold) are copied next to the EBM rows; when that run's valid_predictions.npz has the identical
validation label vector, DeLong of ebm/gam vs each F4 arm is added too.

Requires `interpret` (pip install interpret-core). If missing, writes a summary saying so.

Run (pilot): .venv/Scripts/python.exe scripts/findings/s4_ebm.py
Smoke:       ... --sample-frac 0.02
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
sys.path.insert(0, str(ROOT))

from scripts.pilots.common import (SEED, baseline_lgbm, encoded_fold,  # noqa: E402
                                   load_sample, pilot_run_dir, write_summary)
from src.metrics import calculate_metrics, delong_test  # noqa: E402

try:  # optional dependency
    from interpret.glassbox import ExplainableBoostingClassifier
    import interpret
    INTERPRET_VERSION = interpret.__version__
except Exception:  # pragma: no cover - depends on environment
    ExplainableBoostingClassifier = None
    INTERPRET_VERSION = None


# ----- building blocks (unit-tested on synthetic data) -----------------------------------------

def top_k_by_gain(model, k):
    """Indices of the k columns with largest LightGBM gain (ties broken by column index)."""
    gain = model.booster_.feature_importance(importance_type="gain")
    order = np.lexsort((np.arange(len(gain)), -gain))
    return [int(j) for j in order[:k]], gain


def fit_lgbm(Xtr, ytr, Xva, n_jobs):
    t = time.perf_counter()
    m = baseline_lgbm(n_jobs=n_jobs).fit(Xtr, ytr)
    return m, m.predict_proba(Xva)[:, 1], time.perf_counter() - t


def make_ebm(names, interactions, n_jobs, outer_bags=8, max_rounds=None, random_state=SEED):
    if ExplainableBoostingClassifier is None:
        raise ImportError("interpret is not installed (pip install interpret-core)")
    kw = dict(feature_names=list(names), interactions=interactions, outer_bags=outer_bags,
              n_jobs=n_jobs, random_state=random_state)
    if max_rounds is not None:
        kw["max_rounds"] = max_rounds
    return ExplainableBoostingClassifier(**kw)


def fit_ebm(Xtr, ytr, Xva, names, interactions, n_jobs, outer_bags=8, max_rounds=None):
    t = time.perf_counter()
    m = make_ebm(names, interactions, n_jobs, outer_bags, max_rounds).fit(Xtr, ytr)
    return m, m.predict_proba(Xva)[:, 1], time.perf_counter() - t


def ebm_terms(model):
    """Term table: name, mean |score| importance, is_interaction."""
    names = list(model.term_names_)
    imp = np.asarray(model.term_importances(), dtype=float)
    feats = [len(f) for f in model.term_features_]
    df = pd.DataFrame({"term": names, "importance_mean_abs": imp, "n_features": feats,
                       "is_interaction": [n > 1 for n in feats]})
    return df.sort_values("importance_mean_abs", ascending=False).reset_index(drop=True)


def pair(y, p1, p2, name1, name2):
    d = delong_test(y, p1, p2)
    return {"arm": name1, "vs": name2, "auroc_arm": d["auc1"], "auroc_vs": d["auc2"],
            "delta": d["delta"], "se": d["se"], "ci95_low": d["ci_low"],
            "ci95_high": d["ci_high"], "z": d["z"], "p": d["p"]}


def run_arms(Xtr, ytr, Xva, yva, names, top_k=50, interactions=10, n_jobs=2,
             outer_bags=8, max_rounds=None, with_gam=True):
    """Fit all arms; return (preds dict, metrics DataFrame, delong list, extras)."""
    k = min(top_k, Xtr.shape[1])
    preds, secs, nfeat = {}, {}, {}
    free, preds["free_lgbm"], secs["free_lgbm"] = fit_lgbm(Xtr, ytr, Xva, n_jobs)
    nfeat["free_lgbm"] = Xtr.shape[1]
    top, gain = top_k_by_gain(free, k)
    top_names = [names[j] for j in top]
    tag = f"top{k}"
    _, preds[f"lgbm_{tag}"], secs[f"lgbm_{tag}"] = fit_lgbm(Xtr[:, top], ytr, Xva[:, top], n_jobs)
    ebm, preds[f"ebm_{tag}"], secs[f"ebm_{tag}"] = fit_ebm(
        Xtr[:, top], ytr, Xva[:, top], top_names, interactions, n_jobs, outer_bags, max_rounds)
    nfeat[f"lgbm_{tag}"] = nfeat[f"ebm_{tag}"] = k
    gam = None
    if with_gam:
        gam, preds[f"gam_{tag}"], secs[f"gam_{tag}"] = fit_ebm(
            Xtr[:, top], ytr, Xva[:, top], top_names, 0, n_jobs, outer_bags, max_rounds)
        nfeat[f"gam_{tag}"] = k
    rows = [{"variant": a, "n_features": nfeat[a], "fit_seconds": secs[a],
             **calculate_metrics(yva, p)} for a, p in preds.items()]
    delong = [pair(yva, p, preds["free_lgbm"], a, "free_lgbm")
              for a, p in preds.items() if a != "free_lgbm"]
    delong.append(pair(yva, preds[f"ebm_{tag}"], preds[f"lgbm_{tag}"], f"ebm_{tag}", f"lgbm_{tag}"))
    if with_gam:
        delong.append(pair(yva, preds[f"ebm_{tag}"], preds[f"gam_{tag}"], f"ebm_{tag}", f"gam_{tag}"))
    extras = {"top_cols": top, "top_names": top_names, "top_gain": [float(gain[j]) for j in top],
              "ebm": ebm, "gam": gam, "tag": tag}
    return preds, pd.DataFrame(rows), delong, extras


def find_f4_pilot(sample_frac, fold, smoke_dir=ROOT / "results" / "smoke"):
    """Latest pilot_f4 summary whose protocol string matches sample_frac and fold (or None)."""
    want = f"sample_frac={sample_frac}, outer fold {fold} only"
    for d in sorted(Path(smoke_dir).glob("*pilot_f4_interpretability_cost*"), reverse=True):
        s = d / "summary.json"
        if not s.exists():
            continue
        summ = json.loads(s.read_text(encoding="utf-8"))
        if str(summ.get("protocol", "")).startswith(want):
            return d, summ
    return None, None


def ladder(f4_dir, f4_summary, metrics, yva, preds, tag):
    """Interpretability ladder rows: F4 arms (copied from its summary) + this run's arms."""
    rows = []
    if f4_summary is not None:
        for r in f4_summary.get("metrics", []):
            rows.append({"source": f"F4 {f4_dir.name}/summary.json", "variant": r["variant"],
                         "n_features": r.get("n_features"), "AUROC": r.get("AUROC"),
                         "PR-AUC": r.get("PR-AUC"), "Brier": r.get("Brier")})
    for r in metrics.to_dict(orient="records"):
        rows.append({"source": "S4 this run", "variant": r["variant"], "n_features": r["n_features"],
                     "AUROC": r["AUROC"], "PR-AUC": r["PR-AUC"], "Brier": r["Brier"]})
    cross, note = [], "no matching F4 pilot found"
    if f4_dir is not None:
        npz = Path(f4_dir) / "valid_predictions.npz"
        note = "F4 valid_predictions.npz missing"
        if npz.exists():
            d = np.load(npz)
            if "y" in d.files and len(d["y"]) == len(yva) and np.array_equal(d["y"], yva):
                note = "F4 validation labels identical; cross-run DeLong computed"
                for mine in (f"ebm_{tag}", f"gam_{tag}"):
                    if mine not in preds:
                        continue
                    for arm in d.files:
                        if arm != "y":
                            cross.append(pair(yva, preds[mine], d[arm], mine, f"F4:{arm}"))
            else:
                note = "F4 validation labels differ from this run; ladder AUROCs only (no DeLong)"
    return pd.DataFrame(rows), cross, note


# ----- main ------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--interactions", type=int, default=10,
                    help="max pairwise interaction terms for ebm arm (modest cap)")
    ap.add_argument("--outer-bags", type=int, default=8)
    ap.add_argument("--no-gam", action="store_true", help="skip the interactions=0 GAM arm")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    run_dir = Path(pilot_run_dir("s4_ebm", a.sample_frac, vars(a)))
    if ExplainableBoostingClassifier is None:
        write_summary(run_dir, {"idea": "S4 EBM", "status": "not available",
                                "reason": "package interpret not installed"})
        return 0
    frame, y, splits = load_sample(a.sample_frac)
    enc = encoded_fold(frame, y, splits, fold=a.fold, sample_frac=a.sample_frac)
    tr, va = enc["train_idx"], enc["valid_idx"]
    ytr, yva = y[tr], y[va]
    preds, metrics, delong, ex = run_arms(
        enc["train"], ytr, enc["valid"], yva, enc["names"], top_k=a.top_k,
        interactions=a.interactions, n_jobs=a.n_jobs, outer_bags=a.outer_bags,
        with_gam=not a.no_gam)
    tag = ex["tag"]
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    pd.DataFrame(delong).to_csv(run_dir / "delong.csv", index=False)
    pd.DataFrame({"rank": np.arange(1, len(ex["top_cols"]) + 1), "column_index": ex["top_cols"],
                  "name": ex["top_names"], "free_lgbm_gain": ex["top_gain"]}).to_csv(
        run_dir / "top_features.csv", index=False)
    terms = ebm_terms(ex["ebm"])
    terms.to_csv(run_dir / "ebm_terms.csv", index=False)
    if ex["gam"] is not None:
        ebm_terms(ex["gam"]).to_csv(run_dir / "gam_terms.csv", index=False)
    np.savez_compressed(run_dir / "valid_predictions.npz", y=yva,
                        sk_id_curr=frame["SK_ID_CURR"].to_numpy()[va], **preds)
    f4_dir, f4_summ = find_f4_pilot(a.sample_frac, a.fold)
    lad, cross, note = ladder(f4_dir, f4_summ, metrics, yva, preds, tag)
    lad.to_csv(run_dir / "ladder.csv", index=False)
    if cross:
        pd.DataFrame(cross).to_csv(run_dir / "delong_vs_f4.csv", index=False)
    summary = {
        "idea": "S4 Explainable Boosting Machine on top-K features",
        "protocol": f"sample_frac={a.sample_frac}, outer fold {a.fold} only, seed {SEED}, "
                    f"n_jobs={a.n_jobs}; top-K by free_lgbm gain on outer-train rows",
        "interpret_version": INTERPRET_VERSION,
        "n_train": int(len(tr)), "n_valid": int(len(va)), "n_valid_pos": int(yva.sum()),
        "params": {"top_k": a.top_k, "interactions": a.interactions, "outer_bags": a.outer_bags},
        "metrics": metrics.to_dict(orient="records"),
        "delong": delong,
        "ebm_n_interaction_terms": int(terms["is_interaction"].sum()),
        "ebm_top10_terms": terms.head(10).to_dict(orient="records"),
        "ladder_source_f4": str(f4_dir) if f4_dir else None,
        "ladder_note": note,
        "ladder": lad.to_dict(orient="records"),
        "delong_vs_f4": cross,
        "caveats": ["pilot: one fold of a sample; not a final result",
                    "features are the pilot E2 encoder matrices, not run_experiments preprocessing",
                    "F4 ladder rows copied from its summary.json (same protocol string)"],
        "total_seconds": time.perf_counter() - t0,
    }
    write_summary(run_dir, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
