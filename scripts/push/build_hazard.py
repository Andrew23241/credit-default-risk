"""Build the HAZ block (behavioural roll-rate / discrete-time hazard, src/hazard.py) per fold.

No TARGET is read except the outer fold split itself (train / valid ids from meta.json). For
fold k the transition models are fitted on panel rows of outer-train applicants only; outer-
train applicants are scored by a 2-fold inner split grouped by SK_ID_CURR, outer-valid and
Kaggle-test applicants by the model fitted on all outer-train applicants.

Writes results/push/haz/fold{k}_{fit,valid,test}.npy (+ fold{k}_names.json, diag_fold{k}.json),
rows in the cached U1 order. --smoke: ~4 % of applicants (sampled by SK_ID_CURR), output to
results/push/smoke_haz/ (arrays keep the full row count; non-sampled applicants are NaN).

Usage: python -m scripts.push.build_hazard --folds 1 2 3 4 5 --n-jobs 8 [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import hazard  # noqa: E402

PUSH = ROOT / "results" / "push"


def _peak_rss_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2 ** 30, 2)
    except Exception:  # psutil optional
        return None


def main(a):
    out = PUSH / ("smoke_haz" if a.smoke else "haz")
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads((PUSH / "cache" / "meta.json").read_text(encoding="utf-8"))
    train_ids = np.asarray(m["train_ids"])
    test_ids = np.asarray(m["test_ids"])
    ids = None
    if a.smoke:
        a.n_jobs = min(a.n_jobs, 2)
        allid = np.sort(np.concatenate([train_ids, test_ids]))
        ids = allid[np.random.default_rng(0).random(len(allid)) < a.smoke_frac]
        print(f"smoke: {len(ids)} applicants sampled", flush=True)
    t = time.perf_counter()
    panels = hazard.load_panels(ROOT / "data" / "raw", ids,
                                log=lambda s: print(s, flush=True))
    t_load = time.perf_counter() - t
    print(f"panels built in {t_load:.0f}s, rss {_peak_rss_gb()} GB", flush=True)
    for k in a.folds:
        t0 = time.perf_counter()
        tr = np.asarray(m["folds"][k - 1]["train"])
        va = np.asarray(m["folds"][k - 1]["valid"])
        parts = (train_ids[tr], train_ids[va], test_ids)
        sub = parts if ids is None else tuple(p[np.isin(p, ids)] for p in parts)
        F, diag = hazard.fold_features(panels, *sub, seed=42 + k, n_jobs=a.n_jobs,
                                       rounds=a.rounds, bt_max=a.bt_max,
                                       log=lambda s: print(s, flush=True))
        cov = {}
        for p_name, p_ids, s_ids in zip(("fit", "valid", "test"), parts, sub):
            M = F.reindex(p_ids).to_numpy(np.float32)
            np.save(out / f"fold{k}_{p_name}.npy", M)
            Ms = F.reindex(s_ids)
            cov[p_name] = {"rows": int(len(p_ids)), "scored_rows": int(len(s_ids)),
                           "any_feature": float(Ms.notna().any(axis=1).mean()) if len(Ms) else 0.0,
                           "running_loan": float((Ms["hz_n_running"] > 0).mean()) if len(Ms) else 0.0}
        (out / f"fold{k}_names.json").write_text(json.dumps(hazard.NAMES), encoding="utf-8")
        diag.update({"fold": k, "smoke": a.smoke, "seconds": round(time.perf_counter() - t0, 1),
                     "panel_seconds": round(t_load, 1), "coverage": cov,
                     "feature_means_valid": {c: float(v) for c, v in
                                             F.reindex(sub[1]).mean().items()},
                     "rss_gb": _peak_rss_gb()})
        (out / f"diag_fold{k}.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")
        bt = diag.get("backtest_6m", {}).get("all", {})
        bc = diag.get("backtest_6m", {}).get("from_current", {})
        full = diag["models"]["full"]
        print(f"fold {k}: {len(hazard.NAMES)} haz features, {diag['seconds']:.0f}s "
              f"(fit {diag['fit_seconds']:.0f}s, score {diag['score_seconds']:.0f}s) | "
              f"transition holdout mlogloss {full.get('holdout_mlogloss', float('nan')):.4f} "
              f"@{full['best_iter']} | 6m back-test AUROC {bt.get('auroc', float('nan')):.4f} "
              f"pred {bt.get('mean_pred', float('nan')):.4f} obs {bt.get('obs_rate', float('nan')):.4f} "
              f"(from current: AUROC {bc.get('auroc', float('nan')):.4f} pred "
              f"{bc.get('mean_pred', float('nan')):.4f} obs {bc.get('obs_rate', float('nan')):.4f}) | "
              f"coverage valid any {cov['valid']['any_feature']:.3f} running "
              f"{cov['valid']['running_loan']:.3f} | rss {diag['rss_gb']} GB", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--rounds", type=int, default=hazard.ROUNDS)
    p.add_argument("--bt-max", type=int, default=30000, help="back-test loans per panel (diagnostic)")
    p.add_argument("--smoke-frac", type=float, default=0.04)
    main(p.parse_args())
