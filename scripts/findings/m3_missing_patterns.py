"""Finding M3: joint missingness patterns (building-info block and overall), analysis only.

Data: the RAW application tables (data/raw/application_train.csv, application_test.csv; read
only, no loader transforms, so DAYS_EMPLOYED == 365243 is NOT turned into NaN here and no
engineered columns inherit missingness). Only application-table columns are analysed; the
relational aggregates are out of scope. No model is trained or scored.

Building block = every application column ending in _AVG, _MODE or _MEDI (47 columns on the
Home Credit data: 14 numeric housing measures x 3 statistics + TOTALAREA_MODE and the 4
categorical *_MODE columns FONDKAPREMONT/HOUSETYPE/WALLSMATERIAL/EMERGENCYSTATE).

Outputs (``--out``, default results/findings/m3_missing_patterns_full/):
  * column_missing_rates.csv  - per column: train/test missing share, diff, default rate when
                                missing vs observed (train), in_building_block.
  * building_patterns.csv     - distinct joint missing patterns of the block (bit string over
                                building_columns.json order): n_missing, train count/share,
                                defaults, default rate + Wilson 95% CI, test count/share.
  * overall_patterns.csv      - same over every application column with any missing value in
                                train or test.
  * group_patterns.csv        - same at column-GROUP level (block / EXT_SOURCE_1..3 / bureau
                                enquiry counts / social circle / OWN_CAR_AGE / OCCUPATION_TYPE /
                                other); a group counts as missing only if ALL its columns are.
  * block_status.csv          - block collapsed to none / partial / full missing: counts and
                                default rates (train), shares (test).
  * full_missing_by_<cat>.csv - full-block-missing share and default rate (full vs not) per
                                level of NAME_HOUSING_TYPE, NAME_CONTRACT_TYPE, NAME_INCOME_TYPE,
                                FLAG_OWN_REALTY; chi-square + Cramer's V in summary.json.
  * full_missing_by_fold.csv  - default rate of full vs not-full rows per fixed fold
                                (data/processed/folds.csv), a stability check.
  * summary.json              - headline numbers and tests.

Train vs test shift: total variation distance (TVD = 0.5 * sum |p_train - p_test|) over pattern
shares, and a chi-square test of homogeneity on a 2 x K table in which patterns with fewer than
``--min-count`` rows in train+test are pooled into "other". With ~300k + ~49k rows the
chi-square p-value is sensitive to tiny differences; read TVD for the size of the shift.

Run: .venv/Scripts/python.exe scripts/findings/m3_missing_patterns.py [--out DIR] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
FOLDS_CSV = ROOT / "data" / "processed" / "folds.csv"
DEFAULT_OUT = ROOT / "results" / "findings" / "m3_missing_patterns_full"
Z95 = float(norm.ppf(0.975))
BLOCK_SUFFIXES = ("_AVG", "_MODE", "_MEDI")
CROSS_CATS = ("NAME_HOUSING_TYPE", "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "FLAG_OWN_REALTY")
ID_COLS = ("SK_ID_CURR", "TARGET")


def building_columns(columns) -> list[str]:
    return [c for c in columns if str(c).endswith(BLOCK_SUFFIXES)]


def column_groups(columns) -> dict[str, list[str]]:
    """Map group name -> columns, for columns that are passed in (only missing-capable ones)."""
    cols = list(columns)
    groups: dict[str, list[str]] = {}
    block = building_columns(cols)
    if block:
        groups["building_block"] = block
    for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "OWN_CAR_AGE", "OCCUPATION_TYPE"):
        if c in cols:
            groups[c] = [c]
    bureau = [c for c in cols if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    if bureau:
        groups["AMT_REQ_CREDIT_BUREAU_*"] = bureau
    social = [c for c in cols if "_SOCIAL_CIRCLE" in c]
    if social:
        groups["SOCIAL_CIRCLE_*"] = social
    used = {c for v in groups.values() for c in v}
    other = [c for c in cols if c not in used]
    if other:
        groups["other"] = other
    return groups


def wilson(k, n):
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(n > 0, k / n, np.nan)
        den = 1 + Z95 ** 2 / n
        centre = (p + Z95 ** 2 / (2 * n)) / den
        half = Z95 * np.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n ** 2)) / den
    return p, centre - half, centre + half


def pattern_keys(M: np.ndarray) -> np.ndarray:
    """Row-wise '0'/'1' bit strings of a boolean matrix (1 = missing)."""
    if M.shape[1] == 0:
        return np.full(M.shape[0], "", dtype=object)
    chars = np.where(M, "1", "0").astype("U1")
    return np.array(["".join(r) for r in chars], dtype=object)


def pattern_table(train_keys, y, test_keys, n_missing_of=None) -> pd.DataFrame:
    """Per distinct pattern: train count/share/defaults/default rate (+Wilson CI), test share."""
    tr = pd.DataFrame({"pattern": train_keys, "y": np.asarray(y, int)})
    g = tr.groupby("pattern")["y"].agg(train_n="size", train_defaults="sum")
    te = pd.Series(test_keys, name="pattern").value_counts().rename("test_n")
    t = g.join(te, how="outer").fillna(0)
    t[["train_n", "train_defaults", "test_n"]] = t[["train_n", "train_defaults", "test_n"]].astype(int)
    t["train_share"] = t["train_n"] / max(len(train_keys), 1)
    t["test_share"] = t["test_n"] / max(len(test_keys), 1)
    t["share_diff_test_minus_train"] = t["test_share"] - t["train_share"]
    p, lo, hi = wilson(t["train_defaults"], t["train_n"])
    t["default_rate"], t["dr_ci_low"], t["dr_ci_high"] = p, lo, hi
    t = t.reset_index()
    t["n_missing"] = t["pattern"].map(lambda s: s.count("1") if n_missing_of is None
                                      else n_missing_of(s))
    t = t.sort_values(["train_n", "test_n"], ascending=False).reset_index(drop=True)
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    return t


def shift_tests(table: pd.DataFrame, min_count: int = 50) -> dict:
    """TVD over pattern shares and chi-square homogeneity (rare patterns pooled to 'other')."""
    tvd = 0.5 * float(np.abs(table["train_share"] - table["test_share"]).sum())
    tot = table["train_n"] + table["test_n"]
    big = table[tot >= min_count]
    small = table[tot < min_count]
    rows = [big["train_n"].to_numpy(), big["test_n"].to_numpy()]
    if len(small):
        rows = [np.append(rows[0], small["train_n"].sum()), np.append(rows[1], small["test_n"].sum())]
    obs = np.vstack(rows)
    obs = obs[:, obs.sum(axis=0) > 0]
    if obs.shape[1] < 2:
        chi2, p, dof = 0.0, 1.0, 0
    else:
        chi2, p, dof, _ = chi2_contingency(obs)
    n = obs.sum()
    cramer = float(np.sqrt(chi2 / n)) if n else float("nan")  # 2-row table: V = sqrt(chi2/n)
    return {"tvd": tvd, "chi2": float(chi2), "dof": int(dof), "p_value": float(p),
            "cramers_v": cramer, "n_categories_tested": int(obs.shape[1]),
            "n_rare_pooled": int(len(small)), "min_count": int(min_count)}


def default_rate_test(flag, y) -> dict:
    """Default rate for flag==1 vs flag==0 rows, 2x2 chi-square, Wilson CIs."""
    flag, y = np.asarray(flag, bool), np.asarray(y, int)
    out = {}
    for name, m in (("flag", flag), ("not_flag", ~flag)):
        k, n = int(y[m].sum()), int(m.sum())
        p, lo, hi = wilson(k, n)
        out[name] = {"n": n, "defaults": k, "default_rate": float(p), "ci_low": float(lo),
                     "ci_high": float(hi)}
    tab = np.array([[np.sum(flag & (y == 1)), np.sum(flag & (y == 0))],
                    [np.sum(~flag & (y == 1)), np.sum(~flag & (y == 0))]])
    if (tab.sum(axis=0) > 0).all() and (tab.sum(axis=1) > 0).all():
        chi2, p, _, _ = chi2_contingency(tab, correction=False)
    else:
        chi2, p = 0.0, 1.0
    out["rate_ratio"] = (out["flag"]["default_rate"] / out["not_flag"]["default_rate"]
                         if out["not_flag"]["default_rate"] else float("nan"))
    out["chi2"], out["p_value"] = float(chi2), float(p)
    return out


def crosstab_full_missing(cat: pd.Series, full: np.ndarray, y=None) -> tuple[pd.DataFrame, dict]:
    """Full-block-missing share per category level (+ default rates if y given); chi-square/V."""
    cat = cat.astype(object).where(cat.notna(), "<NA>").astype(str).to_numpy()
    full = np.asarray(full, bool)
    df = pd.DataFrame({"level": cat, "full": full})
    if y is not None:
        df["y"] = np.asarray(y, int)
    g = df.groupby("level")
    t = pd.DataFrame({"n": g.size(), "n_full_missing": g["full"].sum().astype(int)})
    t["full_missing_share"] = t["n_full_missing"] / t["n"]
    t["level_share"] = t["n"] / len(df)
    if y is not None:
        for name, m in (("full", df["full"]), ("not_full", ~df["full"])):
            sub = df[m].groupby("level")["y"].agg(["size", "sum"])
            sub = sub.reindex(t.index).fillna(0)
            p, lo, hi = wilson(sub["sum"], sub["size"])
            t[f"default_rate_{name}"] = p
            t[f"dr_{name}_ci_low"], t[f"dr_{name}_ci_high"] = lo, hi
    t = t.sort_values("n", ascending=False).reset_index()
    obs = np.vstack([t["n_full_missing"], t["n"] - t["n_full_missing"]])
    obs = obs[:, obs.sum(axis=0) > 0]
    obs = obs[obs.sum(axis=1) > 0]
    if obs.shape[0] < 2 or obs.shape[1] < 2:
        chi2, p, dof = 0.0, 1.0, 0
    else:
        chi2, p, dof, _ = chi2_contingency(obs, correction=False)
    n = obs.sum()
    k = min(obs.shape) - 1
    cramer = float(np.sqrt(chi2 / (n * k))) if n and k > 0 else float("nan")
    return t, {"chi2": float(chi2), "dof": int(dof), "p_value": float(p), "cramers_v": cramer}


def analyse(train: pd.DataFrame, test: pd.DataFrame, folds: pd.DataFrame | None = None,
            min_count: int = 50, top_k: int = 15) -> tuple[dict, dict[str, pd.DataFrame]]:
    y = train["TARGET"].to_numpy(int)
    feat_cols = [c for c in train.columns if c not in ID_COLS and c in test.columns]
    miss_cols = [c for c in feat_cols if train[c].isna().any() or test[c].isna().any()]
    block = building_columns(miss_cols)
    block_all = building_columns(feat_cols)
    tables: dict[str, pd.DataFrame] = {}

    # per column
    Mtr = train[miss_cols].isna().to_numpy()
    Mte = test[miss_cols].isna().to_numpy()
    rows = []
    for j, c in enumerate(miss_cols):
        m = Mtr[:, j]
        rows.append({"column": c, "in_building_block": c in block,
                     "train_missing_share": float(m.mean()),
                     "test_missing_share": float(Mte[:, j].mean()),
                     "default_rate_missing": float(y[m].mean()) if m.any() else np.nan,
                     "default_rate_observed": float(y[~m].mean()) if (~m).any() else np.nan})
    cr = pd.DataFrame(rows)
    cr["diff_test_minus_train"] = cr["test_missing_share"] - cr["train_missing_share"]
    tables["column_missing_rates"] = cr.sort_values("train_missing_share", ascending=False)

    summary: dict = {"n_train": int(len(train)), "n_test": int(len(test)),
                     "train_default_rate": float(y.mean()),
                     "n_feature_columns": len(feat_cols),
                     "n_columns_with_missing": len(miss_cols),
                     "n_building_columns": len(block_all),
                     "n_building_columns_with_missing": len(block)}

    # building block patterns
    bi = [miss_cols.index(c) for c in block]
    Btr, Bte = Mtr[:, bi], Mte[:, bi]
    bt = pattern_table(pattern_keys(Btr), y, pattern_keys(Bte))
    tables["building_patterns"] = bt
    nb = len(block)

    def block_summary(t):
        top = t.head(top_k)
        return [{"rank": int(r.rank), "n_missing": int(r.n_missing), "train_n": int(r.train_n),
                 "train_share": float(r.train_share), "test_share": float(r.test_share),
                 "default_rate": float(r.default_rate)} for r in top.itertuples()]

    cnt_tr, cnt_te = Btr.sum(axis=1), Bte.sum(axis=1)
    status_tr = np.select([cnt_tr == 0, cnt_tr == nb], ["none", "full"], "partial")
    status_te = np.select([cnt_te == 0, cnt_te == nb], ["none", "full"], "partial")
    st = pattern_table(status_tr, y, status_te, n_missing_of=lambda s: np.nan)
    st = st.rename(columns={"pattern": "block_status"}).drop(columns="n_missing")
    tables["block_status"] = st
    cover = lambda k: float(bt.head(k)["train_n"].sum() / len(train))  # noqa: E731
    summary["building_block"] = {
        "columns": block,
        "n_distinct_patterns_train": int((bt["train_n"] > 0).sum()),
        "n_distinct_patterns_test": int((bt["test_n"] > 0).sum()),
        "n_distinct_patterns_union": int(len(bt)),
        "n_patterns_test_only": int(((bt["train_n"] == 0) & (bt["test_n"] > 0)).sum()),
        "train_share_covered_top1": cover(1), "train_share_covered_top5": cover(5),
        "train_share_covered_top10": cover(10),
        "status": {r.block_status: {"train_n": int(r.train_n), "train_share": float(r.train_share),
                                    "test_share": float(r.test_share),
                                    "default_rate": float(r.default_rate),
                                    "dr_ci": [float(r.dr_ci_low), float(r.dr_ci_high)]}
                   for r in st.itertuples()},
        "top_patterns": block_summary(bt),
        "shift_patterns": shift_tests(bt, min_count),
        "shift_status": shift_tests(st, min_count),
        "full_missing_vs_rest_default": default_rate_test(cnt_tr == nb, y),
        "any_missing_vs_none_default": default_rate_test(cnt_tr > 0, y),
    }

    # overall patterns (raw columns)
    ot = pattern_table(pattern_keys(Mtr), y, pattern_keys(Mte))
    tables["overall_patterns"] = ot
    summary["overall"] = {
        "columns": miss_cols,
        "n_distinct_patterns_train": int((ot["train_n"] > 0).sum()),
        "n_distinct_patterns_test": int((ot["test_n"] > 0).sum()),
        "n_patterns_test_only": int(((ot["train_n"] == 0) & (ot["test_n"] > 0)).sum()),
        "n_singleton_patterns_train": int((ot["train_n"] == 1).sum()),
        "train_share_covered_top10": float(ot.head(10)["train_n"].sum() / len(train)),
        "top_patterns": block_summary(ot),
        "shift_patterns": shift_tests(ot, min_count),
    }

    # group-level patterns
    groups = column_groups(miss_cols)
    names = list(groups)
    G_tr = np.column_stack([train[groups[g]].isna().all(axis=1).to_numpy() for g in names])
    G_te = np.column_stack([test[groups[g]].isna().all(axis=1).to_numpy() for g in names])
    gt = pattern_table(pattern_keys(G_tr), y, pattern_keys(G_te))
    gt.insert(2, "missing_groups", gt["pattern"].map(
        lambda s: "+".join(n for n, b in zip(names, s) if b == "1") or "(none)"))
    tables["group_patterns"] = gt
    summary["groups"] = {
        "group_order": names, "group_sizes": {g: len(groups[g]) for g in names},
        "n_distinct_patterns_train": int((gt["train_n"] > 0).sum()),
        "top_patterns": [{"missing_groups": r.missing_groups, "train_n": int(r.train_n),
                          "train_share": float(r.train_share), "test_share": float(r.test_share),
                          "default_rate": float(r.default_rate)} for r in gt.head(top_k).itertuples()],
        "shift_patterns": shift_tests(gt, min_count),
    }

    # full-block-missing vs categorical covariates
    full_tr, full_te = cnt_tr == nb, cnt_te == nb
    summary["full_missing_by_category"] = {}
    for c in CROSS_CATS:
        if c not in train.columns:
            continue
        t, test_res = crosstab_full_missing(train[c], full_tr, y)
        tables[f"full_missing_by_{c}"] = t
        t_te, _ = crosstab_full_missing(test[c], full_te) if c in test.columns else (None, None)
        if t_te is not None:
            t["test_n"] = t["level"].map(t_te.set_index("level")["n"]).fillna(0).astype(int)
            t["test_full_missing_share"] = t["level"].map(
                t_te.set_index("level")["full_missing_share"])
        summary["full_missing_by_category"][c] = {
            **test_res,
            "levels": {r.level: {"n": int(r.n), "full_missing_share": float(r.full_missing_share),
                                 **({"default_rate_full": float(r.default_rate_full),
                                     "default_rate_not_full": float(r.default_rate_not_full)}
                                    if hasattr(r, "default_rate_full") else {})}
                       for r in t.itertuples()}}

    # does the full-missing default gap survive within housing x contract strata?
    if {"NAME_HOUSING_TYPE", "NAME_CONTRACT_TYPE"} <= set(train.columns):
        strata = (train["NAME_HOUSING_TYPE"].astype(str) + " | "
                  + train["NAME_CONTRACT_TYPE"].astype(str)).to_numpy()
        srows = []
        for s in pd.unique(strata):
            m = strata == s
            r = default_rate_test(full_tr[m], y[m])
            srows.append({"stratum": s, "n": int(m.sum()),
                          "full_missing_share": float(full_tr[m].mean()),
                          "default_rate_full": r["flag"]["default_rate"],
                          "default_rate_not_full": r["not_flag"]["default_rate"],
                          "n_full": r["flag"]["n"], "p_value": r["p_value"]})
        sdf = pd.DataFrame(srows).sort_values("n", ascending=False)
        tables["full_missing_by_housing_x_contract"] = sdf
        # Mantel-Haenszel pooled odds ratio of default (full vs not) across strata
        num = den = 0.0
        for s in pd.unique(strata):
            m = strata == s
            a = np.sum(full_tr[m] & (y[m] == 1)); b = np.sum(full_tr[m] & (y[m] == 0))
            c_ = np.sum(~full_tr[m] & (y[m] == 1)); d = np.sum(~full_tr[m] & (y[m] == 0))
            n = a + b + c_ + d
            if n:
                num += a * d / n; den += b * c_ / n
        a = np.sum(full_tr & (y == 1)); b = np.sum(full_tr & (y == 0))
        c_ = np.sum(~full_tr & (y == 1)); d = np.sum(~full_tr & (y == 0))
        summary["full_missing_odds_ratio"] = {
            "crude": float(a * d / (b * c_)) if b * c_ else float("nan"),
            "mantel_haenszel_housing_x_contract": float(num / den) if den else float("nan")}

    # stability across fixed folds
    if folds is not None and "SK_ID_CURR" in train.columns:
        f = train[["SK_ID_CURR"]].merge(folds, on="SK_ID_CURR", how="left")["fold"].to_numpy()
        frows = []
        for k in sorted(pd.unique(f[~pd.isna(f)])):
            m = f == k
            r = default_rate_test(full_tr[m], y[m])
            frows.append({"fold": int(k), "n": int(m.sum()),
                          "full_missing_share": float(full_tr[m].mean()),
                          "default_rate_full": r["flag"]["default_rate"],
                          "default_rate_not_full": r["not_flag"]["default_rate"],
                          "rate_ratio": r["rate_ratio"]})
        tables["full_missing_by_fold"] = pd.DataFrame(frows)
        summary["n_rows_without_fold"] = int(pd.isna(f).sum())
    return summary, tables


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", default=str(RAW))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--min-count", type=int, default=50)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out} is not empty (pass --overwrite)")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    raw = Path(args.raw_dir)
    train = pd.read_csv(raw / "application_train.csv")
    test = pd.read_csv(raw / "application_test.csv")
    folds = pd.read_csv(FOLDS_CSV) if FOLDS_CSV.exists() else None
    summary, tables = analyse(train, test, folds, args.min_count, args.top_k)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    (out / "building_columns.json").write_text(json.dumps(summary["building_block"]["columns"],
                                                          indent=1), encoding="utf-8")
    summary["meta"] = {"script": "scripts/findings/m3_missing_patterns.py",
                       "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "args": vars(args), "runtime_s": round(time.time() - t0, 1),
                       "data": "raw application_train/test CSVs, no loader transforms"}
    summary["caveats"] = [
        "Raw CSVs: DAYS_EMPLOYED==365243 sentinel is not counted as missing here.",
        "Application-table columns only; relational aggregates excluded.",
        "Chi-square p-values at n~300k flag tiny differences; use TVD / Cramer's V for size.",
        "Associations only: missingness patterns are not causal and may proxy housing/product.",
    ]
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                      encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_train", "n_test", "n_building_columns")}))
    print(f"wrote {out} in {summary['meta']['runtime_s']}s")


if __name__ == "__main__":
    main()
