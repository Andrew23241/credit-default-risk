"""Finding U6 (idea 5): rough AUROC ceiling from label noise among same-borrower pairs.

ASSUMPTION-LADEN ESTIMATE. Repeat applicants (F1 exact-key identity match on raw
application_train columns, no DAYS_* -> date conversion) are treated as repeat Bernoulli draws
from one person-level default probability p. From within-group label concordance we get
m = E[p] and E[p^2] (method of moments: sum k(k-1) / sum n(n-1)), fit p ~ Beta(a, b), and
compute the AUROC of a scorer that knows p exactly:
    AUC* = P(p_i > p_j | y_i = 1, y_j = 0), densities p f(p)/m and (1-p) f(p)/(1-m).
Caveats: repeat loans differ in time, amount and circumstances (inflates noise -> ceiling too
low) and repeat applicants are a selected population; Beta shape is an assumption.
CI: bootstrap over groups. Reference AUROCs are computed from existing OOF files.

Run: .venv/Scripts/python.exe scripts/findings/u6_noise_ceiling.py [--n-boot 2000] [--oof-files ...] [--kaggle-oof f]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.pilots.common import ROOT, SEED, pilot_run_dir, write_summary  # noqa: E402
from scripts.pilots.f1_same_borrower import KEYS, make_key  # noqa: E402

RAW = ROOT / "data" / "raw"
# Full-data R1 OOFs (official run). Explicit file list: the R1 oof/ dir may still receive
# files from later tiers, so we do not glob it. predict_kaggle OOF (R6) not used until finished.
R1_OOF_DIR = ROOT / "results/runs/20261205T113854Z_run_experiments_baselines/oof"
R1_OOF_NAMES = ["lightgbm_tuned_u1_all_features", "lightgbm_all_features", "xgboost_all_features",
                "catboost_all_features", "logistic_regression_all_features"]
OOF_FILES = {
    "predict_kaggle_oof": None,
    "baselines_oof_files": [R1_OOF_DIR / f"{n}.csv" for n in R1_OOF_NAMES],
}
TEAMMATE = ROOT / "tables/teammate_stage1_4/summary_key_columns.csv"


def group_counts(train, cols):
    key = make_key(train, cols)
    g = train.groupby(key)["TARGET"].agg(n="size", k="sum")
    return g[g["n"] > 1]


def moments(n, k):
    m = k.sum() / n.sum()
    ep2 = (k * (k - 1)).sum() / (n * (n - 1)).sum()
    return float(m), float(ep2)


def beta_from_moments(m, ep2):
    var = ep2 - m * m
    if var <= 0 or var >= m * (1 - m):
        return None
    s = m * (1 - m) / var - 1
    return m * s, (1 - m) * s


def auc_true_p(a, b, grid=20001):
    """AUROC of the true probability under p ~ Beta(a, b) (numerical, midpoint grid)."""
    if a is None:
        return 0.5
    # quantile grid gives equal-mass cells, robust for small a
    u = (np.arange(grid) + 0.5) / grid
    p = stats.beta.ppf(u, a, b)
    w1, w0 = p / p.sum(), (1 - p) / (1 - p).sum()  # p sorted ascending
    cum0 = np.cumsum(w0) - w0  # mass of negatives with strictly smaller p
    return float((w1 * (cum0 + 0.5 * w0)).sum())


def ceiling(n, k):
    m, ep2 = moments(n, k)
    ab = beta_from_moments(m, ep2)
    a, b = ab if ab else (None, None)
    return {"m": m, "E_p2": ep2, "var_p": ep2 - m * m, "icc": (ep2 - m * m) / (m * (1 - m)),
            "beta_a": a, "beta_b": b, "auc_ceiling": auc_true_p(a, b)}


def bootstrap(n, k, n_boot, rng):
    out = []
    idx_all = np.arange(len(n))
    for _ in range(n_boot):
        i = rng.choice(idx_all, len(idx_all), replace=True)
        out.append(ceiling(n[i], k[i])["auc_ceiling"])
    return np.asarray(out)


def reference_aurocs():
    ref = {}
    f = OOF_FILES["predict_kaggle_oof"]
    if f is not None and f.exists():
        df = pd.read_csv(f)
        for c in ["lightgbm", "dual", "hybrid", "stacked"]:
            if c in df:
                ref[f"{f.relative_to(ROOT).as_posix()}::{c}"] = {
                    "auroc": float(roc_auc_score(df["TARGET"], df[c])), "n_rows": int(len(df))}
    for f in OOF_FILES["baselines_oof_files"]:
        if not f.exists():
            print("missing OOF, skipped:", f)
            continue
        df = pd.read_csv(f)
        ref[f"{f.relative_to(ROOT).as_posix()}::PREDICTION"] = {
            "auroc": float(roc_auc_score(df["TARGET"], df["PREDICTION"])), "n_rows": int(len(df))}
    if TEAMMATE.exists():
        t = pd.read_csv(TEAMMATE)
        r = t.loc[t["oof_roc_auc"].idxmax()]
        ref[f"{TEAMMATE.relative_to(ROOT).as_posix()}::oof_roc_auc (max, row {int(r['row'])}: {r['experiment']})"] = {
            "auroc": float(r["oof_roc_auc"]), "n_rows": None}
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--oof-files", nargs="*", default=None,
                    help="override reference OOF csvs (cols TARGET, PREDICTION); default = R1 full OOFs")
    ap.add_argument("--kaggle-oof", default=None, help="optional predict_kaggle OOF csv")
    args = ap.parse_args()
    if args.oof_files:
        OOF_FILES["baselines_oof_files"] = [Path(x) if Path(x).is_absolute() else ROOT / x
                                            for x in args.oof_files]
    if args.kaggle_oof:
        OOF_FILES["predict_kaggle_oof"] = (Path(args.kaggle_oof) if Path(args.kaggle_oof).is_absolute()
                                       else ROOT / args.kaggle_oof)
    run_dir = pilot_run_dir("findings_u6_noise_ceiling", sample_frac=1.0, args=vars(args))
    cols = sorted({c for v in KEYS.values() for c in v})
    train = pd.read_csv(RAW / "application_train.csv", usecols=["TARGET"] + cols)
    rng = np.random.default_rng(SEED)
    res = {"finding": "U6 AUROC ceiling from same-borrower label noise (assumption-laden)",
           "base_rate_all": float(train["TARGET"].mean()), "keys": {}}
    rows = []
    for name in ["main", "strict", "loose"]:
        g = group_counts(train, KEYS[name])
        n, k = g["n"].to_numpy(float), g["k"].to_numpy(float)
        point = ceiling(n, k)
        boot = bootstrap(n, k, args.n_boot, rng)
        pairs = n * (n - 1) / 2
        agree = (k * (k - 1) / 2 + (n - k) * (n - k - 1) / 2).sum() / pairs.sum()
        point.update({"key_cols": KEYS[name], "groups": int(len(g)), "rows": int(n.sum()),
                      "pairs": int(pairs.sum()), "pair_label_agreement": float(agree),
                      "chance_agreement_m": point["m"] ** 2 + (1 - point["m"]) ** 2,
                      "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                      "boot_share_no_heterogeneity": float((boot == 0.5).mean())})
        res["keys"][name] = point
        rows.append({"key": name, **{c: point[c] for c in ["groups", "pairs", "pair_label_agreement",
                     "m", "icc", "auc_ceiling"]}, "ci_lo": point["ci95"][0], "ci_hi": point["ci95"][1]})
        np.save(run_dir / f"boot_{name}.npy", boot)
    res["reference_oof_auroc"] = reference_aurocs()
    res["caveats"] = [
        "Repeat loans of one person differ in time/amount/circumstances: within-person label "
        "disagreement includes real change, so this is not a strict upper bound.",
        "Repeat applicants are a selected subpopulation; ceiling applies to them, not all borrowers.",
        "Beta shape for p is assumed; only first two moments are identified from pairs.",
        "Small number of pairs -> wide CI; the exact-key match may include rare chance collisions (F1).",
    ]
    pd.DataFrame(rows).to_csv(run_dir / "ceiling_by_key.csv", index=False)
    write_summary(run_dir, res)
    print("run_dir:", run_dir)


if __name__ == "__main__":
    main()
