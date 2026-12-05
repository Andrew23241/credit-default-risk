"""N3: profile of unpredictable defaults on saved OOF predictions (analysis only, no training).

Question: which defaulters can the model NOT catch? For each OOF score column, all rows are
ranked by predicted risk. Two cohorts of *defaulters* (TARGET=1) are compared:
  * hidden   = defaulters whose score falls in the safest ``--quantile`` (default 20%) of rows;
  * caught   = defaulters whose score falls in the riskiest ``--quantile`` of rows.
A second contrast puts the hidden defaulters next to their look-alikes:
  * lookalike = NON-defaulters in the same safest quantile (what, if anything, separates them).

Raw applicant profile (read-only from data/raw; usecols only; no calendar dates derived):
  contract type, age in years (-DAYS_BIRTH/365.25), income, credit/income, employment years
  (-DAYS_EMPLOYED/365.25; the 365243 placeholder -> NaN plus a flag), EXT_SOURCE missing count
  and mean of available EXT_SOURCE_*, bureau coverage + count, previous-application coverage +
  count, occupation, education.
Numeric variables: means per cohort and standardized mean difference
  SMD = (mean_a - mean_b) / sqrt((var_a + var_b) / 2)  (pairwise-complete per variable).
Categorical variables: one indicator per level (missing -> "<missing>"), same SMD formula.
95% CIs: percentile bootstrap, cohorts resampled independently (``--n-boot``, default 500).
Level shares with fewer than ``--min-cell`` (default 5) members or non-members in either cohort
(e.g. a level no hidden defaulter has) get a degenerate bootstrap (zero variance in that cohort,
CI collapses around the observed value): they are flagged ``ci_reliable=False`` and never count
as ``ci_excludes_0``.

Default input: the official full-data R1 OOF (U1-tuned LightGBM, plus untuned LightGBM).
Row selection: rows of the OOF file restricted to the stratified application_train sample of
``--sample-frac`` (same groupby(TARGET).sample(frac, random_state=42) as src.data_loader, so the
5% smoke sample is nested in the 20% one) and to outer fold ``--fold`` (0 = all folds). Quantile
cut-offs are computed on the selected rows. The Kaggle leaderboard is not used.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "pilots"))

SEED = 42
# Official full-data OOF of R1 (run_experiments baselines): U1-tuned LightGBM (primary) and the
# untuned LightGBM for comparison. Columns SK_ID_CURR, TARGET, PREDICTION, fold.
R1_OOF_DIR = "results/runs/20261205T113854Z_run_experiments_baselines/oof"
DEFAULT_OOFS = (
    f"{R1_OOF_DIR}/lightgbm_tuned_u1_all_features.csv:PREDICTION",
    f"{R1_OOF_DIR}/lightgbm_all_features.csv:PREDICTION",
)
APP_COLS = ["SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE", "DAYS_BIRTH", "AMT_INCOME_TOTAL",
            "AMT_CREDIT", "DAYS_EMPLOYED", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
            "OCCUPATION_TYPE", "NAME_EDUCATION_TYPE"]
NUMERIC = ["age_years", "income", "credit_income_ratio", "employment_years",
           "employment_placeholder", "ext_source_missing_count", "ext_source_mean",
           "has_bureau", "bureau_count", "has_previous", "previous_count"]
CATEGORICAL = ["NAME_CONTRACT_TYPE", "OCCUPATION_TYPE", "NAME_EDUCATION_TYPE"]
DAYS_EMPLOYED_PLACEHOLDER = 365243


# ----------------------------------------------------------------------------- profile
def build_profile(app, bureau_ids=None, previous_ids=None):
    """Raw profile per SK_ID_CURR. ``*_ids`` are the SK_ID_CURR columns of bureau/previous."""
    out = pd.DataFrame({"SK_ID_CURR": app["SK_ID_CURR"].astype(np.int64).to_numpy()})
    out["age_years"] = -app["DAYS_BIRTH"].astype(float).to_numpy() / 365.25
    out["income"] = app["AMT_INCOME_TOTAL"].astype(float).to_numpy()
    income = app["AMT_INCOME_TOTAL"].astype(float).where(lambda s: s > 0)
    out["credit_income_ratio"] = (app["AMT_CREDIT"].astype(float) / income).to_numpy()
    emp = app["DAYS_EMPLOYED"].astype(float)
    placeholder = emp == DAYS_EMPLOYED_PLACEHOLDER
    out["employment_years"] = (-emp.where(~placeholder) / 365.25).to_numpy()
    out["employment_placeholder"] = placeholder.astype(float).to_numpy()
    ext = app[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].astype(float)
    out["ext_source_missing_count"] = ext.isna().sum(axis=1).astype(float).to_numpy()
    out["ext_source_mean"] = ext.mean(axis=1, skipna=True).to_numpy()
    for name, ids in (("bureau", bureau_ids), ("previous", previous_ids)):
        if ids is None:
            out[f"has_{name}"] = np.nan
            out[f"{name}_count"] = np.nan
            continue
        counts = pd.Series(np.asarray(ids, dtype=np.int64)).value_counts()
        c = out["SK_ID_CURR"].map(counts).fillna(0).astype(float)
        out[f"has_{name}"] = (c > 0).astype(float)
        out[f"{name}_count"] = c
    for col in CATEGORICAL:
        out[col] = app[col].fillna("<missing>").astype(str).to_numpy()
    return out


def stratified_ids(app_ids_target, sample_frac):
    """Same stratified sample as src.data_loader.load_application (row order of the CSV)."""
    if sample_frac >= 1.0:
        return set(app_ids_target["SK_ID_CURR"].astype(np.int64))
    s = app_ids_target.groupby("TARGET", group_keys=False).sample(frac=sample_frac, random_state=42)
    return set(s["SK_ID_CURR"].astype(np.int64))


# ----------------------------------------------------------------------------- cohorts
def assign_cohorts(y, p, quantile=0.2):
    """Return array of cohort labels: hidden / caught / lookalike / '' (other)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    lo = np.quantile(p, quantile)
    hi = np.quantile(p, 1.0 - quantile)
    safe, risky = p <= lo, p >= hi
    lab = np.full(len(y), "", dtype=object)
    lab[safe & (y == 1)] = "hidden"
    lab[risky & (y == 1)] = "caught"
    lab[safe & (y == 0)] = "lookalike"
    return lab, float(lo), float(hi)


def smd(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    diff = a.mean() - b.mean()
    if pooled == 0:
        return 0.0 if diff == 0 else np.nan
    return float(diff / pooled)


def bootstrap_smd(a, b, n_boot=500, seed=SEED):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2 or n_boot <= 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        vals[i] = smd(rng.choice(a, len(a)), rng.choice(b, len(b)))
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def variable_columns(profile, min_level_n=1):
    """Numeric variables + one 0/1 indicator per categorical level -> dict name -> values."""
    cols = {v: profile[v].to_numpy(dtype=float) for v in NUMERIC if v in profile}
    for c in CATEGORICAL:
        values = profile[c].astype(str)
        for level, n in values.value_counts().items():
            if n >= min_level_n:
                cols[f"{c}={level}"] = (values == level).to_numpy(dtype=float)
    return cols


def compare(profile, cohorts, a, b, n_boot=500, seed=SEED, min_level_n=1, min_cell=5):
    ma, mb = cohorts == a, cohorts == b
    rows = []
    for k, (name, x) in enumerate(variable_columns(profile[ma | mb], min_level_n).items()):
        sub = cohorts[ma | mb]
        xa, xb = x[sub == a], x[sub == b]
        lo, hi = bootstrap_smd(xa, xb, n_boot, seed + k)
        is_level = name not in NUMERIC
        fa, fb = xa[np.isfinite(xa)], xb[np.isfinite(xb)]
        cells = (fa.sum(), len(fa) - fa.sum(), fb.sum(), len(fb) - fb.sum())
        reliable = (min(cells) >= min_cell) if is_level else True
        rows.append({
            "contrast": f"{a}_vs_{b}", "variable": name,
            "kind": "numeric" if name in NUMERIC else "level_share",
            f"n_{a}": int(np.isfinite(xa).sum()), f"n_{b}": int(np.isfinite(xb).sum()),
            f"mean_{a}": float(np.nanmean(xa)) if np.isfinite(xa).any() else np.nan,
            f"mean_{b}": float(np.nanmean(xb)) if np.isfinite(xb).any() else np.nan,
            f"k_{a}": int(fa.sum()) if is_level else np.nan,
            f"k_{b}": int(fb.sum()) if is_level else np.nan,
            "smd": smd(xa, xb), "smd_ci_low": lo, "smd_ci_high": hi, "ci_reliable": bool(reliable),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["ci_excludes_0"] = ((df["smd_ci_low"] > 0) | (df["smd_ci_high"] < 0)) & df["ci_reliable"]
        df["abs_smd"] = df["smd"].abs()
        df = df.sort_values("abs_smd", ascending=False).drop(columns="abs_smd")
    return df.reset_index(drop=True)


def analyse(frame, p_col, quantile=0.2, n_boot=500, min_level_n=20, min_cell=5):
    """``frame`` = profile merged with TARGET and the score column. Returns (table, info)."""
    cohorts, lo, hi = assign_cohorts(frame["TARGET"], frame[p_col], quantile)
    tables = []
    for a, b in (("hidden", "caught"), ("hidden", "lookalike")):
        t = compare(frame, cohorts, a, b, n_boot, SEED, min_level_n, min_cell)
        t = t.rename(columns={f"n_{a}": "n_a", f"n_{b}": "n_b", f"k_{a}": "k_a", f"k_{b}": "k_b",
                              f"mean_{a}": "mean_a", f"mean_{b}": "mean_b"})
        tables.append(t)
    y = frame["TARGET"].to_numpy(dtype=int)
    info = {"score_col": p_col, "n_rows": int(len(frame)), "n_defaulters": int(y.sum()),
            "safe_cutoff": lo, "risky_cutoff": hi,
            "n_hidden": int((cohorts == "hidden").sum()),
            "n_caught": int((cohorts == "caught").sum()),
            "n_lookalike": int((cohorts == "lookalike").sum()),
            "share_defaulters_hidden": float((cohorts == "hidden").sum() / max(y.sum(), 1)),
            "share_defaulters_caught": float((cohorts == "caught").sum() / max(y.sum(), 1))}
    return pd.concat(tables, ignore_index=True), info


# ----------------------------------------------------------------------------- io
def parse_oof_spec(spec):
    path, _, col = spec.rpartition(":")
    if not path or len(col) == 0 or ("/" in col or "\\" in col):
        return spec, "PREDICTION"
    return path, col


def load_score(spec):
    path, col = parse_oof_spec(spec)
    path = Path(path) if Path(path).is_absolute() else ROOT / path
    df = pd.read_csv(path, usecols=lambda c: c in ("SK_ID_CURR", "TARGET", "fold", col))
    if col not in df:
        raise KeyError(f"{col} not in {path}")
    df["SK_ID_CURR"] = df["SK_ID_CURR"].astype(np.int64)
    df["TARGET"] = df["TARGET"].astype(int)
    if df["SK_ID_CURR"].duplicated().any():
        raise ValueError(f"duplicate SK_ID_CURR in {path}")
    run = path.parent.parent.name if path.parent.name == "oof" else path.parent.name
    label = f"{run}:{path.stem}:{col}"
    return df.rename(columns={col: "score"}), label


def read_ids(path):
    path = Path(path)
    if not path.is_file():
        return None
    return pd.read_csv(path, usecols=["SK_ID_CURR"])["SK_ID_CURR"].to_numpy(dtype=np.int64)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", action="append", default=None,
                    help="path[:score_col] (repeatable); default: R1 full-data OOF of the "
                         "U1-tuned LightGBM + untuned LightGBM (all_features)")
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1, help="outer fold to keep; 0 = all folds")
    ap.add_argument("--n-jobs", type=int, default=2, help="unused (analysis only); kept for CLI parity")
    ap.add_argument("--quantile", type=float, default=0.2)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--min-level-n", type=int, default=20,
                    help="categorical levels with fewer rows (in the two cohorts) are dropped")
    ap.add_argument("--min-cell", type=int, default=5,
                    help="level shares need >= this many members and non-members per cohort for a "
                         "reliable CI (else ci_reliable=False, ci_excludes_0=False)")
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    args = ap.parse_args(argv)
    specs = args.oof or list(DEFAULT_OOFS)

    import common  # scripts/pilots/common.py
    run_dir = Path(common.pilot_run_dir("n3_hard_defaults", sample_frac=args.sample_frac, args=vars(args)))

    raw = Path(args.raw_dir)
    app = pd.read_csv(raw / "application_train.csv", usecols=APP_COLS)
    keep_ids = stratified_ids(app[["SK_ID_CURR", "TARGET"]], args.sample_frac)
    profile = build_profile(app, read_ids(raw / "bureau.csv"), read_ids(raw / "previous_application.csv"))
    profile = profile.set_index("SK_ID_CURR")
    raw_target = app.set_index("SK_ID_CURR")["TARGET"].astype(int)

    all_tables, infos = [], []
    for spec in specs:
        scores, label = load_score(spec)
        if not (scores["TARGET"].to_numpy() == raw_target.reindex(scores["SK_ID_CURR"]).to_numpy()).all():
            raise ValueError(f"TARGET mismatch vs application_train for {label}")
        sel = scores[scores["SK_ID_CURR"].isin(keep_ids)]
        if args.fold and "fold" in sel:
            sel = sel[sel["fold"] == args.fold]
        frame = sel.join(profile, on="SK_ID_CURR", how="left")
        if len(frame) == 0:
            raise ValueError(f"no rows left for {label} (sample_frac={args.sample_frac}, fold={args.fold})")
        table, info = analyse(frame, "score", args.quantile, args.n_boot, args.min_level_n,
                              args.min_cell)
        table.insert(0, "oof", label)
        info["oof"] = label
        info["n_rows_in_oof_file"] = int(len(scores))
        all_tables.append(table)
        infos.append(info)
        print(f"\n== {label}: {info}")
        top = table[table["contrast"] == "hidden_vs_caught"].head(12)
        print(top[["variable", "mean_a", "mean_b", "smd", "smd_ci_low", "smd_ci_high"]].to_string(index=False))

    out = pd.concat(all_tables, ignore_index=True)
    out.to_csv(run_dir / "n3_smd_table.csv", index=False)
    common.write_summary(run_dir, {
        "idea": "n3_hard_defaults", "sample_frac": args.sample_frac, "fold": args.fold,
        "quantile": args.quantile, "n_boot": args.n_boot, "min_level_n": args.min_level_n,
        "min_cell": args.min_cell,
        "smd_definition": "(mean_a - mean_b)/sqrt((var_a+var_b)/2); a=hidden; b=caught or lookalike",
        "cohorts": infos, "table": "n3_smd_table.csv"})
    print("run_dir:", run_dir)


if __name__ == "__main__":
    main()
