"""D1: seed-only Rashomon effect of the final model (U1 tuned LightGBM, seeds 42 / 1 / 2).

Analysis only, no training. Input: the official U1 Kaggle-run OOF file
results/runs/20261205T174713Z_predict_kaggle_u1/kaggle_oof_predictions.csv
(SK_ID_CURR, TARGET, fold, u1_seed42, u1_seed1, u1_seed2, u1_bag3).

Question: the C3 Rashomon analysis showed that four different GBM families within 0.011 AUROC
disagree on 8.5% of applicants at 80% approval. How much of that is already there when only the
random seed of ONE configuration changes (same features, same hyper-parameters, same folds)?

Method (identical to C3 part A so the numbers are comparable; functions imported read-only from
scripts/findings/c3_rashomon.py):
  * each seed approves ~``--approve`` (default 80%) of applicants; the threshold for the rows of
    fold k is the ``approve`` quantile of that seed's OOF predictions on the OTHER 4 folds
    (cross-fitted, label-free); approve if p <= threshold;
  * ambiguity = share of applicants whose decision is not identical across the 3 seeds;
    pairwise disagreement, discrepancy, percentile-rank SD; by subgroup (CODE_GENDER, age band
    from DAYS_BIRTH as a duration, NAME_CONTRACT_TYPE, thin file = >= 2 EXT_SOURCE missing);
  * the 3-seed bag (u1_bag3) vs each single seed (how many decisions bagging changes);
  * equal-size comparison with C3: ambiguity of every 3-model subset of the 4 C3 GBMs, computed
    from C3's saved per-applicant decisions (c3_full_per_applicant.csv, approve__<model>), plus
    C3's own gbm_only (4 models) and pair rows read from c3_full_sets.csv / c3_full_subgroups.csv;
  * sanity check: seed-42 decisions here vs C3's approve__lightgbm_tuned_u1_all_features
    (R1 U1 = U1 seed 42, max |diff| 6e-8 per the U1 run summary.json parity_vs_r1).

Fold labels are checked against data/processed/folds.csv (src.folds.fold_assignment, read
only). data/raw is read only (usecols). No calendar dates. No Kaggle leaderboard.
Output: results/findings/d1_seed_rashomon_full/<UTC stamp>/ (new dir, never results/runs).

Run:
  .venv/Scripts/python.exe scripts/findings/d1_seed_rashomon_full.py
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.findings import c3_rashomon as c3  # noqa: E402  (read-only reuse)

U1_RUN = ROOT / "results/runs/20261205T174713Z_predict_kaggle_u1"
U1_OOF = U1_RUN / "kaggle_oof_predictions.csv"
C3_DIR = ROOT / "results/findings/c3_rashomon_full/20261205T164228Z"
SEEDS = ("u1_seed42", "u1_seed1", "u1_seed2")
BAG = "u1_bag3"
C3_U1 = "lightgbm_tuned_u1_all_features"


def peak_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss)) / 2**20
    except Exception:  # pragma: no cover
        return float("nan")


def check_folds(df):
    """Fold column must equal the fixed split in data/processed/folds.csv."""
    from src.folds import fold_assignment
    expected = fold_assignment(df[["SK_ID_CURR"]])
    bad = int((expected != df["fold"].to_numpy()).sum())
    if bad:
        raise ValueError(f"{bad} rows have a fold different from folds.csv")
    return True


def load_inputs(oof_path, raw_path, check=True):
    oof = pd.read_csv(oof_path)
    need = ["SK_ID_CURR", "TARGET", "fold", *SEEDS, BAG]
    missing = [c for c in need if c not in oof.columns]
    if missing:
        raise KeyError(f"missing columns {missing} in {oof_path}")
    oof = oof[need]
    if check:
        check_folds(oof)
    raw = pd.read_csv(raw_path, usecols=c3.GROUP_RAW_COLS)
    oof = oof.merge(raw, on="SK_ID_CURR", how="left", validate="one_to_one")
    if oof["DAYS_BIRTH"].isna().any():
        raise ValueError("OOF ids missing from application_train")
    return oof


def decisions(P, fold, approve):
    return np.column_stack([c3.crossfit_approve(P[:, k], fold, approve)[0]
                            for k in range(P.shape[1])])


def bag_vs_seeds(D_seeds, d_bag, names, y):
    rows = []
    for k, n in enumerate(names):
        diff = D_seeds[:, k] != d_bag
        rows.append({"seed": n, "disagreement_with_bag": float(diff.mean()),
                     "n_disagree": int(diff.sum()),
                     "bag_approves_seed_rejects": int((d_bag & ~D_seeds[:, k]).sum()),
                     "seed_approves_bag_rejects": int((~d_bag & D_seeds[:, k]).sum()),
                     "default_rate_in_flipped": (float(np.asarray(y)[diff].mean())
                                                 if diff.any() else np.nan)})
    return pd.DataFrame(rows)


def subset_ambiguity(pa, models, k=3):
    """{set label: per-row ambiguity} for every k-subset of ``models`` (approve__<m> columns)."""
    out = {}
    for sub in itertools.combinations(models, k):
        D = pa[[f"approve__{m}" for m in sub]].to_numpy(dtype=bool)
        n_app = D.sum(axis=1)
        out["c3_gbm_" + "+".join(m.replace("_all_features", "") for m in sub)] = (
            (n_app > 0) & (n_app < D.shape[1]))
    return out


def c3_equal_size(c3_dir, k=3):
    """Ambiguity of every k-subset of C3's 4 GBMs from C3's saved per-applicant decisions."""
    path = Path(c3_dir) / "c3_full_per_applicant.csv"
    cols = [f"approve__{m}" for m in c3.GBM_MODELS]
    pa = pd.read_csv(path, usecols=["SK_ID_CURR", *cols])
    amb = subset_ambiguity(pa, c3.GBM_MODELS, k)
    rows = [{"set": lab, "n_models": k, "ambiguity": float(a.mean())} for lab, a in amb.items()]
    return pd.DataFrame(rows), pa, amb


def run(args):
    t0 = time.perf_counter()
    oof = load_inputs(args.oof, args.raw, check=not args.skip_fold_check)
    y = oof["TARGET"].to_numpy().astype(int)
    fold = oof["fold"].to_numpy()
    groups = c3.subgroups(oof)
    names = list(SEEDS)
    P = oof[names].to_numpy(dtype=float)
    aucs = {n: float(roc_auc_score(y, oof[n])) for n in [*names, BAG]}
    D = decisions(P, fold, args.approve)
    d_bag = c3.crossfit_approve(oof[BAG].to_numpy(float), fold, args.approve)[0]

    sets = {"u1_3seeds": names}
    for a, b in itertools.combinations(names, 2):
        sets[f"pair__{a}__vs__{b}"] = [a, b]
    summaries, pws, sgs = [], [], []
    amb_3 = rsd_3 = None
    for label, members in sets.items():
        cols = [names.index(m) for m in members]
        s, pw, sg, amb, rsd = c3.analyse_set(label, D[:, cols], P[:, cols], y, members,
                                             groups, aucs)
        summaries.append(s)
        pws.append(pw)
        sgs.append(sg)
        if label == "u1_3seeds":
            amb_3, rsd_3 = amb, rsd
    sets_df = pd.DataFrame(summaries)
    sub_df = pd.concat(sgs, ignore_index=True)
    bag_df = bag_vs_seeds(D, d_bag, names, y)

    # ---------------- comparison with C3 (read-only inputs)
    comp = {}
    c3_dir = Path(args.c3_dir)
    if (c3_dir / "c3_full_sets.csv").exists():
        c3_sets = pd.read_csv(c3_dir / "c3_full_sets.csv")
        c3_sub = pd.read_csv(c3_dir / "c3_full_subgroups.csv")
        eq, pa, eq_amb = c3_equal_size(c3_dir)
        keep = c3_sets[c3_sets["set"].isin(["gbm_only", "rashomon_eps", "rashomon_eps_tight"])
                       | c3_sets["set"].str.startswith("pair__")]
        comparison = pd.concat([
            sets_df[["set", "n_models", "ambiguity", "mean_pairwise_disagreement",
                     "rank_sd_mean"]].assign(source="d1_u1_seeds"),
            keep[["set", "n_models", "ambiguity", "mean_pairwise_disagreement",
                  "rank_sd_mean"]].assign(source=str(c3_dir / "c3_full_sets.csv")),
            eq.assign(source=str(c3_dir / "c3_full_per_applicant.csv") + " (recomputed)"),
        ], ignore_index=True)
        comparison.to_csv(Path(args.out) / "d1_vs_c3_sets.csv", index=False)
        g4 = c3_sub[c3_sub["set"] == "gbm_only"][["attribute", "group", "ambiguity",
                                                  "ambiguity_ratio"]]
        mine = sub_df[sub_df["set"] == "u1_3seeds"][["attribute", "group", "n", "default_rate",
                                                     "ambiguity", "ambiguity_ratio"]]
        sub_comp = mine.merge(g4, on=["attribute", "group"], how="left",
                              suffixes=("_u1_seeds", "_c3_gbm4"))
        sub_comp["ratio_u1seeds3_over_c3gbm4_unequal_size"] = (sub_comp["ambiguity_u1_seeds"]
                                                  / sub_comp["ambiguity_c3_gbm4"])
        # equal-size subgroup comparison: mean over the 3-model subsets of the C3 GBMs
        al = oof[["SK_ID_CURR"]].merge(pa[["SK_ID_CURR"]].assign(_r=np.arange(len(pa))),
                                       on="SK_ID_CURR", how="left")
        if al["_r"].isna().any():
            raise ValueError("C3 per-applicant file does not cover all OOF rows")
        r = al["_r"].to_numpy(dtype=int)
        eq_rows = []
        for col in groups.columns:
            vals = groups[col].to_numpy()
            for g in sorted(set(vals)):
                msk = vals == g
                eq_rows.append({"attribute": col, "group": str(g), "ambiguity_c3_gbm3_mean":
                                float(np.mean([a[r][msk].mean() for a in eq_amb.values()]))})
        sub_comp = sub_comp.merge(pd.DataFrame(eq_rows), on=["attribute", "group"], how="left")
        sub_comp["ratio_u1seeds3_over_c3gbm3_equal_size"] = (
            sub_comp["ambiguity_u1_seeds"] / sub_comp["ambiguity_c3_gbm3_mean"])
        sub_comp.to_csv(Path(args.out) / "d1_vs_c3_subgroups.csv", index=False)
        # sanity: seed 42 decisions vs C3's U1 decisions (R1 U1 == U1 seed 42)
        m = oof[["SK_ID_CURR"]].assign(d42=D[:, 0]).merge(
            pa[["SK_ID_CURR", f"approve__{C3_U1}"]], on="SK_ID_CURR", how="inner")
        comp = {"c3_dir": str(c3_dir),
                "seed42_vs_c3_u1_decision_mismatch": int(
                    (m["d42"] != m[f"approve__{C3_U1}"].astype(bool)).sum()),
                "c3_gbm4_ambiguity": float(c3_sets.loc[c3_sets["set"] == "gbm_only",
                                                       "ambiguity"].iloc[0]),
                "c3_gbm_3subset_ambiguity_min": float(eq["ambiguity"].min()),
                "c3_gbm_3subset_ambiguity_max": float(eq["ambiguity"].max()),
                "c3_gbm_3subset_ambiguity_mean": float(eq["ambiguity"].mean())}
        comp["u1_3seed_ambiguity_over_c3_gbm3_mean"] = (
            float(amb_3.mean()) / comp["c3_gbm_3subset_ambiguity_mean"])

    out = Path(args.out)
    sets_df.to_csv(out / "d1_sets.csv", index=False)
    pd.concat(pws, ignore_index=True).to_csv(out / "d1_pairwise.csv", index=False)
    sub_df.to_csv(out / "d1_subgroups.csv", index=False)
    bag_df.to_csv(out / "d1_bag_vs_seeds.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": oof["SK_ID_CURR"], "TARGET": y, "fold": fold,
                  **{f"approve__{n}": D[:, k] for k, n in enumerate(names)},
                  f"approve__{BAG}": d_bag, "ambiguous__u1_3seeds": amb_3,
                  "rank_sd__u1_3seeds": rsd_3}).to_csv(out / "d1_per_applicant.csv", index=False)
    s3 = sets_df.iloc[0].to_dict()
    summary = {
        "experiment": "D1 seed-only Rashomon (analysis only, no training)",
        "oof_file": str(args.oof), "approve": args.approve, "n": int(len(y)),
        "pooled_auroc": aucs, "approval_rate_by_seed": {n: float(D[:, k].mean())
                                                        for k, n in enumerate(names)},
        "approval_rate_bag": float(d_bag.mean()),
        "u1_3seeds": s3, "bag_vs_seeds": bag_df.to_dict(orient="records"),
        "comparison_with_c3": comp,
        "threshold": "cross-fitted per outer fold: approve-quantile of the other 4 folds' "
                     "predictions of the same seed (label-free)",
        "caveats": [
            "Seed variation only: same features, hyper-parameters and folds; this is a lower "
            "bound on multiplicity for the U1 config, not the full Rashomon set.",
            "Ambiguity grows with the number of models; compare the 3-seed set with the "
            "3-model subsets of the C3 GBMs (d1_vs_c3_sets.csv), not with the 4-GBM set alone.",
            "Subgroup ambiguity partly reflects how many applicants sit near the cut-off in each "
            "group (e.g. young applicants have higher PDs), not only model instability."],
        "total_seconds": time.perf_counter() - t0, "peak_memory_mb": peak_mb(),
        "out": str(out)}
    c3.write_json(out / "summary.json", summary)
    print(sets_df[["set", "n_models", "ambiguity", "mean_pairwise_disagreement",
                   "rank_sd_mean"]].to_string())
    print(bag_df.to_string())
    print(comp)
    print("out:", out)
    return out, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", default=str(U1_OOF))
    ap.add_argument("--raw", default=str(c3.RAW))
    ap.add_argument("--c3-dir", default=str(C3_DIR))
    ap.add_argument("--approve", type=float, default=0.8)
    ap.add_argument("--out", default=None, help="output dir (default: new findings dir)")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "findings"))
    ap.add_argument("--skip-fold-check", action="store_true", help="tests only")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = str(c3.findings_dir("d1_seed_rashomon_full", args.out_root))
    else:
        Path(args.out).mkdir(parents=True, exist_ok=True)
    return run(args)


if __name__ == "__main__":
    main()
