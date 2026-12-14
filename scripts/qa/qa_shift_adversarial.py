"""Q&A Q2: train/test shift - full-data adversarial validation + contract-type view of U1.

Answers the TA question about the Cash/Revolving shift (train 90.5/9.5 vs test 99.1/0.9) and
whether we used adversarial validation. Analysis only; no model selection, no Kaggle LB use.

Part A  Adversarial validation on FULL data (307,511 train + 48,744 test applicants).
        Label is_test (1 = application_test row). TARGET is never used. LightGBM
        (300 trees, lr 0.05, 31 leaves, no class weight, n_jobs 4), 5-fold StratifiedKFold
        on is_test (shuffle, seed 42). Variants:
          V1 app_raw            all raw application columns (incl. NAME_CONTRACT_TYPE)
          V2 no_contract        V1 minus NAME_CONTRACT_TYPE
          V3 no_contract_proxy  V2 minus AMT_ANNUITY, AMT_GOODS_PRICE (the columns whose
                                ratio to AMT_CREDIT identifies revolving loans)
          V4 drop_top5 / V5 drop_top10   V2 minus the top-5 / top-10 gain features of V2
          V6 app_plus_coverage  V1 + six relational-table coverage flags (has_<table>),
                                read from the H5 cache (label-free, ID columns only)
          V7 cash_only          V2 features, Cash-loan rows only on both sides
        Reports pooled OOF adversarial AUROC, per-fold AUROC, mean gain importance.
Part B  Adversarial importance weights for train rows (V1 and V6 OOF probabilities):
        w = p/(1-p) * n_train/n_test, clipped to [0.1, 10] then renormalised to mean 1 (the U2
        pilot rule), and an unclipped variant; weighted AUROC/ECE of U1 bag OOF; ESS.
Part C  U1 bag3 OOF by contract type (n, defaults, AUROC with bootstrap CI, ECE, Brier,
        mean PD) and contract-mix reweighting to the test shares
        (w_c = test_share_c / train_share_c): weighted AUROC, weighted ECE, paired bootstrap
        CI of the change, and per-fold values.
Part D  Figure: CV (pooled OOF) vs Kaggle private score per submitted model
        (tables/kaggle_submissions.csv; descriptive only).

Run:   PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/qa/qa_shift_adversarial.py
Smoke: add --sample 0.05 (writes to a _smoke run dir).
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
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import expected_calibration_error  # noqa: E402  (read-only import)

RAW = ROOT / "data" / "raw"
FOLDS = ROOT / "data" / "processed" / "folds.csv"
U1_OOF = ROOT / "results" / "runs" / "20261205T174713Z_predict_kaggle_u1" / "kaggle_oof_predictions.csv"
COV_CACHE = ROOT / "results" / "smoke" / "_pilot_cache" / "h5_coverage_flags.parquet"
KAGGLE = ROOT / "tables" / "kaggle_submissions.csv"
STAMP = "20261214T000000Z"
SEED = 42
N_JOBS = 4
CASH = "Cash loans"
COV_COLS = ["has_bureau", "has_previous_application", "has_installments", "has_pos_cash",
            "has_credit_card", "has_bureau_balance"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weighted_ece(y, p, w=None, n_bins=10):
    """Equal-width 10-bin ECE (same bins as src.metrics.expected_calibration_error), weighted."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    edges = np.linspace(0, 1, n_bins + 1)
    tot = w.sum()
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            wm = w[m]
            err += wm.sum() / tot * abs(np.average(y[m], weights=wm) - np.average(p[m], weights=wm))
    return float(err)


def ess(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum())


def adv_model():
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                          random_state=SEED, n_jobs=N_JOBS, verbose=-1)


def adversarial_cv(X, label, n_splits=5):
    oof = np.zeros(len(label))
    gain = np.zeros(X.shape[1])
    fold_auc = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr, va in skf.split(X, label):
        m = adv_model().fit(X.iloc[tr], label[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        fold_auc.append(float(roc_auc_score(label[va], oof[va])))
        gain += m.booster_.feature_importance(importance_type="gain")
    gain /= n_splits
    imp = (pd.DataFrame({"feature": list(X.columns), "gain": gain})
           .sort_values("gain", ascending=False).reset_index(drop=True))
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    return oof, float(roc_auc_score(label, oof)), fold_auc, imp


def load_pool(sample):
    tr = pd.read_csv(RAW / "application_train.csv").drop(columns=["TARGET"])
    te = pd.read_csv(RAW / "application_test.csv")
    if sample < 1.0:
        tr = tr.sample(frac=sample, random_state=SEED)
        te = te.sample(frac=sample, random_state=SEED)
    pool = pd.concat([tr.assign(_is_test=0), te.assign(_is_test=1)], ignore_index=True)
    for c in pool.columns:
        if pool[c].dtype == object:
            pool[c] = pool[c].astype("category")
    return pool


def contract_view(oof, test_cash_share, n_boot, rng):
    y = oof["TARGET"].to_numpy()
    p = oof["u1_bag3"].to_numpy()
    cash = (oof["NAME_CONTRACT_TYPE"] == CASH).to_numpy()
    train_cash_share = cash.mean()
    w = np.where(cash, test_cash_share / train_cash_share,
                 (1 - test_cash_share) / (1 - train_cash_share))
    rows = []
    for name, m in (("ALL", np.ones_like(cash)), ("Cash loans", cash), ("Revolving loans", ~cash)):
        yy, pp = y[m], p[m]
        boots = []
        idx_all = np.arange(len(yy))
        for _ in range(n_boot):
            b = rng.choice(idx_all, len(idx_all), replace=True)
            boots.append(roc_auc_score(yy[b], pp[b]))
        rows.append({"segment": name, "n": int(m.sum()), "defaults": int(yy.sum()),
                     "default_rate": float(yy.mean()), "mean_pd": float(pp.mean()),
                     "auroc": float(roc_auc_score(yy, pp)),
                     "auroc_boot_ci_low": float(np.percentile(boots, 2.5)),
                     "auroc_boot_ci_high": float(np.percentile(boots, 97.5)),
                     "ece10": expected_calibration_error(yy, pp),
                     "brier": float(np.mean((pp - yy) ** 2))})
    auc_u = roc_auc_score(y, p)
    auc_w = roc_auc_score(y, p, sample_weight=w)
    diffs = []
    idx = np.arange(len(y))
    for _ in range(n_boot):
        b = rng.choice(idx, len(idx), replace=True)
        diffs.append(roc_auc_score(y[b], p[b], sample_weight=w[b]) - roc_auc_score(y[b], p[b]))
    per_fold = []
    for f in sorted(oof["fold"].unique()):
        m = (oof["fold"] == f).to_numpy()
        per_fold.append({"fold": int(f), "auroc": float(roc_auc_score(y[m], p[m])),
                         "auroc_contract_mix_weighted": float(roc_auc_score(y[m], p[m], sample_weight=w[m]))})
    mix = {"train_cash_share": float(train_cash_share), "test_cash_share": float(test_cash_share),
           "weight_cash": float(w[cash][0]), "weight_revolving": float(w[~cash][0]),
           "auroc_unweighted": float(auc_u), "auroc_contract_mix_weighted": float(auc_w),
           "delta": float(auc_w - auc_u),
           "delta_boot_ci_low": float(np.percentile(diffs, 2.5)),
           "delta_boot_ci_high": float(np.percentile(diffs, 97.5)),
           "ece10_unweighted": weighted_ece(y, p), "ece10_contract_mix_weighted": weighted_ece(y, p, w),
           "default_rate_weighted": float(np.average(y, weights=w)),
           "mean_pd_weighted": float(np.average(p, weights=w)),
           "ess": ess(w), "per_fold": per_fold, "n_boot": n_boot}
    return pd.DataFrame(rows), mix


def adv_weighted(oof_u1, adv_p_train, n_train, n_test, label):
    y = oof_u1["TARGET"].to_numpy()
    p = oof_u1["u1_bag3"].to_numpy()
    pa = np.clip(adv_p_train, 1e-6, 1 - 1e-6)
    raw = pa / (1 - pa) * (n_train / n_test)
    out = {}
    for name, w in (("unclipped", raw / raw.mean()),
                    ("clip_0.1_10", (lambda c: c / c.mean())(np.clip(raw, 0.1, 10.0)))):
        out[name] = {"auroc_weighted": float(roc_auc_score(y, p, sample_weight=w)),
                     "ece10_weighted": weighted_ece(y, p, w),
                     "default_rate_weighted": float(np.average(y, weights=w)),
                     "mean_pd_weighted": float(np.average(p, weights=w)),
                     "ess": ess(w), "ess_fraction": ess(w) / len(w),
                     "w_p50": float(np.median(w)), "w_p99": float(np.percentile(w, 99)),
                     "w_max": float(w.max())}
    out["auroc_unweighted"] = float(roc_auc_score(y, p))
    out["source_variant"] = label
    return out


def make_figure(out_png, out_csv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = pd.read_csv(KAGGLE)
    k = k.dropna(subset=["cv_auroc_oof", "private_lb"]).copy()
    k["label"] = k["model"] + np.where(k["submission_stage"] == "pre-audit", " (pre-audit)", "")
    k[["model", "submission_stage", "cv_auroc_oof", "public_lb", "private_lb"]].assign(
        private_minus_cv=k["private_lb"] - k["cv_auroc_oof"]).to_csv(out_csv, index=False)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    lo, hi = 0.68, 0.80
    ax.plot([lo, hi], [lo, hi], color="#666666", lw=1, ls="--", zorder=1)
    ax.text(0.722, 0.7245, "private = CV", color="#666666", fontsize=8, rotation=38, ha="center")
    styles = {"pre-audit": ("#f47230", "s", "pre-audit submission"),
              "post-fix": ("#257de0", "o", "post-fix submission")}
    for stage, (col, mk, lab) in styles.items():
        s = k[k["submission_stage"] == stage]
        ax.scatter(s["cv_auroc_oof"], s["private_lb"], s=55, c=col, marker=mk, label=lab,
                   edgecolors="white", linewidths=1.5, zorder=3)
    offsets = {"Dual-Manifold prototype": (6, -2), "Hybrid prototype-GBDT": (6, -4),
               "CatBoost": (6, -6), "LightGBM (pre-audit)": (6, -6)}
    cluster = {"XGBoost", "Stacked L2 logit"} | {"LightGBM"}
    gb = k[(k["submission_stage"] == "post-fix") & k["model"].isin(cluster)]
    ax.annotate("XGBoost / Stacked L2 /\nLightGBM default", (gb["cv_auroc_oof"].min(), gb["private_lb"].mean()),
                xytext=(-80, -4), textcoords="offset points", fontsize=8, color="#191919", ha="right",
                va="center", arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.6})
    for _, r in k.iterrows():
        if r["model"].startswith("LightGBM tuned U1") and "bag" not in r["model"]:
            continue
        if r["submission_stage"] == "post-fix" and r["model"] in cluster:
            continue
        name = "U1 bag (final) + 3 single seeds" if "bag" in r["model"] else r["label"]
        dx, dy = offsets.get(r["label"], (-6, 6))
        ax.annotate(name, (r["cv_auroc_oof"], r["private_lb"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8, color="#191919",
                    ha="left" if dx > 0 else "right")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("5-fold pooled OOF AUROC (train, CV)")
    ax.set_ylabel("Kaggle private AUROC (shifted test set)")
    from scipy.stats import spearmanr
    post = k[k["submission_stage"] == "post-fix"]
    gap = float((post["private_lb"] - post["cv_auroc_oof"]).abs().max())
    distinct = post[~post["model"].str.contains("seed")]
    rho_d = float(spearmanr(distinct["cv_auroc_oof"], distinct["private_lb"]).statistic)
    ax.set_title(f"Private AUROC stays within {gap:.4f} of CV for every post-fix submission\n"
                 f"(descriptive only; Spearman rho = {rho_d:.2f} over {len(distinct)} distinct "
                 f"post-fix models, U1 seed variants excluded)", fontsize=9.5)
    ax.grid(color="#e6e6e6", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=1.0)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--skip-adv", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    smoke = args.sample < 1.0
    out = ROOT / "results" / "findings" / ("qa_shift_adversarial" + ("_smoke" if smoke else "")) / STAMP
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    summary = {"question": "Q2 train/test shift and adversarial validation",
               "sample_frac": args.sample, "smoke": smoke, "seed": SEED, "n_jobs": N_JOBS,
               "inputs": {"application_train": "data/raw/application_train.csv (TARGET dropped for Part A)",
                          "application_test": "data/raw/application_test.csv",
                          "coverage_flags": str(COV_CACHE.relative_to(ROOT)),
                          "u1_oof": str(U1_OOF.relative_to(ROOT)), "kaggle": str(KAGGLE.relative_to(ROOT)),
                          "folds": "data/processed/folds.csv (only to verify the OOF fold column)"},
               "folds_sha256": sha256(FOLDS)}

    # ---------------- Part C first (cheap) ----------------
    t = time.perf_counter()
    ct = pd.concat([pd.read_csv(RAW / "application_train.csv", usecols=["SK_ID_CURR", "NAME_CONTRACT_TYPE"]),
                    ])
    ct_test = pd.read_csv(RAW / "application_test.csv", usecols=["SK_ID_CURR", "NAME_CONTRACT_TYPE"])
    test_cash_share = float((ct_test["NAME_CONTRACT_TYPE"] == CASH).mean())
    oof = pd.read_csv(U1_OOF).merge(ct, on="SK_ID_CURR", how="left", validate="one_to_one")
    folds = pd.read_csv(FOLDS)
    chk = oof[["SK_ID_CURR", "fold"]].merge(folds, on="SK_ID_CURR", suffixes=("", "_csv"))
    summary["oof_fold_matches_folds_csv"] = bool((chk["fold"] == chk["fold_csv"]).all()) and len(chk) == len(oof)
    if smoke:
        oof = oof.sample(frac=args.sample, random_state=SEED).reset_index(drop=True)
    seg, mix = contract_view(oof, test_cash_share, args.n_boot, rng)
    seg.to_csv(out / "u1_bag3_by_contract_type.csv", index=False)
    summary["partC_contract"] = {"segments": seg.to_dict(orient="records"), "contract_mix_reweighting": mix,
                                 "n_test_cash": int((ct_test["NAME_CONTRACT_TYPE"] == CASH).sum()),
                                 "n_test_revolving": int((ct_test["NAME_CONTRACT_TYPE"] != CASH).sum()),
                                 "seconds": time.perf_counter() - t}
    print(seg.to_string(), "\n", json.dumps({k: v for k, v in mix.items() if k != "per_fold"}, indent=1), flush=True)

    # ---------------- Part D figure ----------------
    figdir = ROOT / "docs" / "qa" / "figs"
    figdir.mkdir(parents=True, exist_ok=True)
    if not smoke:
        make_figure(figdir / "qa_shift_cv_vs_private.png", out / "cv_vs_private.csv")

    # ---------------- Part A adversarial ----------------
    if not args.skip_adv:
        t = time.perf_counter()
        pool = load_pool(args.sample)
        label = pool.pop("_is_test").to_numpy()
        ids = pool.pop("SK_ID_CURR")
        n_train, n_test = int((label == 0).sum()), int((label == 1).sum())
        cov = pd.read_parquet(COV_CACHE)[COV_COLS].astype(np.int8)
        variants = {}
        results = {}
        oofs = {}

        def run(name, X, lab=label, note=""):
            ts = time.perf_counter()
            o, auc, fa, imp = adversarial_cv(X, lab)
            imp.to_csv(out / f"adv_gain_{name}.csv", index=False)
            results[name] = {"n_features": int(X.shape[1]), "n_rows": int(len(lab)),
                             "n_test_rows": int(lab.sum()), "auroc": auc, "fold_auroc": fa,
                             "fold_auroc_sd": float(np.std(fa, ddof=1)),
                             "top15_gain": imp.head(15).to_dict(orient="records"), "note": note,
                             "seconds": time.perf_counter() - ts}
            oofs[name] = o
            print(f"{name}: AUROC={auc:.4f} folds={np.round(fa, 4)} ({time.perf_counter() - ts:.0f}s)", flush=True)
            print(imp.head(15).to_string(), flush=True)
            return imp

        base_cols = list(pool.columns)
        run("V1_app_raw", pool[base_cols], note="all raw application columns incl. NAME_CONTRACT_TYPE")
        v2 = [c for c in base_cols if c != "NAME_CONTRACT_TYPE"]
        imp2 = run("V2_no_contract", pool[v2], note="V1 minus NAME_CONTRACT_TYPE")
        v3 = [c for c in v2 if c not in ("AMT_ANNUITY", "AMT_GOODS_PRICE")]
        run("V3_no_contract_proxy", pool[v3], note="V2 minus AMT_ANNUITY, AMT_GOODS_PRICE")
        top5 = imp2["feature"].head(5).tolist()
        top10 = imp2["feature"].head(10).tolist()
        run("V4_drop_top5", pool[[c for c in v2 if c not in top5]], note=f"V2 minus top-5 of V2: {top5}")
        run("V5_drop_top10", pool[[c for c in v2 if c not in top10]], note=f"V2 minus top-10 of V2: {top10}")
        Xc = pool[base_cols].copy()
        cv_aligned = cov.reindex(ids.to_numpy())
        for c in COV_COLS:
            Xc[c] = cv_aligned[c].to_numpy()
        results_cov_missing = int(cv_aligned.isna().any(axis=1).sum())
        run("V6_app_plus_coverage", Xc, note="V1 + six has_<table> coverage flags (H5 cache)")
        cash_m = (pool["NAME_CONTRACT_TYPE"].astype(str) == CASH).to_numpy()
        run("V7_cash_only", pool.loc[cash_m, v2].reset_index(drop=True), lab=label[cash_m],
            note="Cash-loan rows only on both sides; V2 features")
        summary["partA_adversarial"] = {"n_train": n_train, "n_test": n_test, "variants": results,
                                        "coverage_rows_missing": results_cov_missing,
                                        "model": "LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, no class weight)",
                                        "cv": "StratifiedKFold(5, shuffle=True, random_state=42) on is_test",
                                        "seconds": time.perf_counter() - t}
        # ---------------- Part B adversarial weights on U1 OOF ----------------
        if not smoke:
            tr_ids = ids[label == 0].to_numpy()
            pos = pd.Series(np.arange(len(tr_ids)), index=tr_ids)
            o_u1 = pd.read_csv(U1_OOF)
            order = pos.reindex(o_u1["SK_ID_CURR"].to_numpy()).to_numpy()
            summary["partB_adv_weights"] = {
                v: adv_weighted(o_u1, oofs[v][label == 0][order], n_train, n_test, v)
                for v in ("V1_app_raw", "V6_app_plus_coverage")}
            print(json.dumps(summary["partB_adv_weights"], indent=1), flush=True)

    summary["method"] = __doc__
    summary["seconds"] = time.perf_counter() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("wrote", out / "summary.json", f"{summary['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
