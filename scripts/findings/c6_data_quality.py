"""C6: data-quality audit of application_train/test and how much the model relies on each artefact.

Three parts (``--parts``, default all three):

audit  (full data, read-only, no training)
    On the raw official application_train.csv and application_test.csv, one row per artefact:
    count and share in train and test, train default rate inside vs outside the artefact.
    Artefacts: DAYS_EMPLOYED = 365243 placeholder (+ cross-tab with NAME_INCOME_TYPE),
    other positive DAYS_* values, CODE_GENDER = XNA, NAME_FAMILY_STATUS = Unknown,
    ORGANIZATION_TYPE = XNA, monetary AMT_* (income, credit, annuity, goods price) <= 0,
    AMT_INCOME_TOTAL above ``--income-extreme`` (default 1e7) and the
    top incomes, DAYS_LAST_PHONE_CHANGE = 0, OBS_*_CNT_SOCIAL_CIRCLE above
    ``--social-extreme`` (default 100), DEF_* > OBS_* (inconsistent social circle), CNT_CHILDREN
    >= 10, exact duplicate rows (all columns except SK_ID_CURR/TARGET) within train, within test
    and across train/test, and duplicates with conflicting TARGET. DAYS_* are only used as
    durations / raw values; no calendar dates are derived.

oof    (full data, analysis only, official R1 OOF; default U1-tuned LightGBM)
    For every artefact flag: pooled AUROC (DeLong 95% CI) inside the artefact group vs outside,
    mean prediction vs observed default rate in each group (calibration in the group).

pilot  (training: stratified ``--sample-frac`` sample, outer fold ``--fold``, LightGBM,
        n_jobs <= 2, encoded E2-style matrices from scripts/pilots/common.encoded_fold)
    The project pipeline already turns the placeholder into NaN + ``is_unemployed_pensioner``.
    Variants on the encoded matrices (fitted thresholds from outer-train rows only):
      sentinel_flags_removed  drop is_unemployed_pensioner and is_missing_* flags of the
                              DAYS_EMPLOYED family (NaN in DAYS_EMPLOYED itself remains);
      sentinel_masked         + placeholder rows get the outer-train median of non-placeholder
                              rows in every DAYS_EMPLOYED-family column. NOTE: this does NOT hide
                              the placeholder from the model: on full train ORGANIZATION_TYPE=XNA
                              marks exactly the same rows, FLAG_EMP_PHONE=0 and NAME_INCOME_TYPE in
                              {Pensioner, Unemployed} almost exactly (see sentinel_proxies.csv). It
                              only measures reliance on the DAYS_EMPLOYED-family columns;
      income_winsorized       income-family columns clipped at outer-train [q, 1-q] quantiles;
      phone_change_zero_nan   DAYS_LAST_PHONE_CHANGE == 0 -> NaN (family columns, flag = 1).
                              Re-labelling, not removal: a tree can still isolate the NaN
                              bucket. Its predict_time row is not interpretable (see caveats);
      social_circle_clipped   *_CNT_SOCIAL_CIRCLE clipped at outer-train 99.9% quantile;
      xna_gender_rows_dropped outer-train rows with CODE_GENDER = XNA removed;
      all_neutralised         all of the above.
    Each variant: (a) retrained LightGBM evaluated on the (equally neutralised) validation rows,
    paired DeLong vs the baseline; (b) the baseline model scored on neutralised validation rows
    ("does the fitted model use it"), paired DeLong vs baseline. AUROC inside the placeholder
    group is reported for each. Outputs: results/smoke/<stamp>_pilot_c6_data_quality/.

The Kaggle leaderboard is never used.

Run:
  .venv/Scripts/python.exe scripts/findings/c6_data_quality.py --parts audit,oof
  .venv/Scripts/python.exe scripts/findings/c6_data_quality.py --parts pilot --sample-frac 0.2 --fold 1 --n-jobs 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import _delong_components, delong_test  # noqa: E402

SEED = 42
SENTINEL = 365243
# monetary amounts only (AMT_REQ_CREDIT_BUREAU_* are counts where 0 is normal)
MONEY_COLS = ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE")
RAW = ROOT / "data" / "raw"
R1_OOF = ROOT / "results/runs/20261205T113854Z_run_experiments_baselines/oof/lightgbm_tuned_u1_all_features.csv"
FULL_OUT = ROOT / "results" / "findings" / "c6_data_quality_full"

# ----------------------------------------------------------------------------- audit flags


def artefact_flags(app, income_extreme=1e7, social_extreme=100):
    """Boolean artefact indicators per row of a raw application frame (train or test)."""
    f = {}
    col = lambda c: app[c] if c in app else pd.Series(np.nan, index=app.index)  # noqa: E731
    emp = pd.to_numeric(col("DAYS_EMPLOYED"), errors="coerce")
    f["days_employed_sentinel"] = emp.eq(SENTINEL)
    days_cols = [c for c in app.columns if c.startswith("DAYS_")]
    pos = pd.Series(False, index=app.index)
    for c in days_cols:
        v = pd.to_numeric(app[c], errors="coerce")
        pos |= (v > 0) & ~(v.eq(SENTINEL) & (c == "DAYS_EMPLOYED"))
    f["days_positive_non_sentinel"] = pos
    f["code_gender_xna"] = col("CODE_GENDER").astype("string").eq("XNA").fillna(False)
    f["family_status_unknown"] = col("NAME_FAMILY_STATUS").astype("string").eq("Unknown").fillna(False)
    f["organization_type_xna"] = col("ORGANIZATION_TYPE").astype("string").eq("XNA").fillna(False)
    income = pd.to_numeric(col("AMT_INCOME_TOTAL"), errors="coerce")
    f["income_extreme"] = income > income_extreme
    amt = pd.Series(False, index=app.index)
    for c in [c for c in MONEY_COLS if c in app.columns]:
        amt |= pd.to_numeric(app[c], errors="coerce") <= 0
    f["amt_nonpositive"] = amt
    f["phone_change_zero"] = pd.to_numeric(col("DAYS_LAST_PHONE_CHANGE"), errors="coerce").eq(0)
    obs = [pd.to_numeric(col(f"OBS_{d}_CNT_SOCIAL_CIRCLE"), errors="coerce") for d in (30, 60)]
    dfl = [pd.to_numeric(col(f"DEF_{d}_CNT_SOCIAL_CIRCLE"), errors="coerce") for d in (30, 60)]
    f["social_circle_extreme"] = (obs[0] > social_extreme) | (obs[1] > social_extreme)
    f["social_def_gt_obs"] = (dfl[0] > obs[0]) | (dfl[1] > obs[1])
    f["children_ge_10"] = pd.to_numeric(col("CNT_CHILDREN"), errors="coerce") >= 10
    out = pd.DataFrame({k: v.fillna(False).astype(bool).to_numpy() for k, v in f.items()})
    out["any_artefact"] = out.any(axis=1)
    return out


def duplicate_info(train, test):
    """Exact duplicates over all columns except SK_ID_CURR / TARGET."""
    cols = [c for c in train.columns if c not in ("SK_ID_CURR", "TARGET") and c in test.columns]
    tr = pd.util.hash_pandas_object(train[cols], index=False)
    te = pd.util.hash_pandas_object(test[cols], index=False)
    tr_dup = tr.duplicated(keep=False)
    conflict = 0
    if tr_dup.any():
        g = pd.DataFrame({"h": tr[tr_dup].to_numpy(), "y": train.loc[tr_dup.to_numpy(), "TARGET"].to_numpy()})
        conflict = int((g.groupby("h")["y"].nunique() > 1).sum())
    return {"n_columns_compared": len(cols),
            "train_rows_in_duplicate_groups": int(tr_dup.sum()),
            "test_rows_in_duplicate_groups": int(te.duplicated(keep=False).sum()),
            "test_rows_matching_a_train_row": int(te.isin(set(tr)).sum()),
            "train_duplicate_groups_with_conflicting_target": conflict}


def audit_table(train, test, income_extreme=1e7, social_extreme=100):
    ftr = artefact_flags(train, income_extreme, social_extreme)
    fte = artefact_flags(test, income_extreme, social_extreme)
    y = train["TARGET"].to_numpy(dtype=int)
    rows = []
    for name in ftr.columns:
        a, b = ftr[name].to_numpy(), fte[name].to_numpy()
        rows.append({"artefact": name,
                     "train_n": int(a.sum()), "train_share": float(a.mean()),
                     "test_n": int(b.sum()), "test_share": float(b.mean()),
                     "test_minus_train_share": float(b.mean() - a.mean()),
                     "train_default_rate_in": float(y[a].mean()) if a.any() else np.nan,
                     "train_default_rate_out": float(y[~a].mean()) if (~a).any() else np.nan})
    return pd.DataFrame(rows), ftr, fte


def sentinel_crosstab(train, test):
    out = []
    for split, df in (("train", train), ("test", test)):
        s = df["DAYS_EMPLOYED"].eq(SENTINEL)
        t = df.assign(sentinel=s).groupby(df["NAME_INCOME_TYPE"].fillna("<missing>"))["sentinel"]
        tab = pd.DataFrame({"n_rows": t.size(), "n_sentinel": t.sum()}).reset_index()
        tab["split"] = split
        out.append(tab)
    tab = pd.concat(out, ignore_index=True)
    tab["share_of_type_with_sentinel"] = tab["n_sentinel"] / tab["n_rows"]
    return tab[["split", "NAME_INCOME_TYPE", "n_rows", "n_sentinel", "share_of_type_with_sentinel"]]


def sentinel_proxies(train):
    """How exactly other raw columns reproduce the DAYS_EMPLOYED placeholder (train only)."""
    s = train["DAYS_EMPLOYED"].eq(SENTINEL).to_numpy()
    cand = {}
    if "ORGANIZATION_TYPE" in train:
        cand["ORGANIZATION_TYPE == XNA"] = train["ORGANIZATION_TYPE"].astype("string").eq("XNA")
    if "FLAG_EMP_PHONE" in train:
        cand["FLAG_EMP_PHONE == 0"] = pd.to_numeric(train["FLAG_EMP_PHONE"], errors="coerce").eq(0)
    if "NAME_INCOME_TYPE" in train:
        cand["NAME_INCOME_TYPE in {Pensioner, Unemployed}"] =             train["NAME_INCOME_TYPE"].astype("string").isin(["Pensioner", "Unemployed"])
    rows = []
    for name, v in cand.items():
        v = v.fillna(False).to_numpy(bool)
        rows.append({"proxy": name, "n_proxy": int(v.sum()), "n_sentinel": int(s.sum()),
                     "n_both": int((v & s).sum()), "n_sentinel_not_proxy": int((s & ~v).sum()),
                     "n_proxy_not_sentinel": int((v & ~s).sum()),
                     "row_agreement": float((v == s).mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- oof analysis


def auc_ci(y, p):
    y = np.asarray(y).astype(int)
    if y.min() == y.max() or len(y) < 2:
        return np.nan, np.nan, np.nan
    aucs, cov = _delong_components(y, np.asarray(p, float)[None, :])
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    return float(aucs[0]), float(aucs[0] - 1.96 * se), float(aucs[0] + 1.96 * se)


def group_auc_table(y, p, flags, min_pos=10):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    rows = []
    for name in flags.columns:
        m = flags[name].to_numpy(bool)
        for label, mask in (("in", m), ("out", ~m)):
            n_pos = int(y[mask].sum())
            ok = n_pos >= min_pos and int(mask.sum() - n_pos) >= min_pos
            auc, lo, hi = auc_ci(y[mask], p[mask]) if ok else (np.nan,) * 3
            rows.append({"artefact": name, "group": label, "n": int(mask.sum()), "n_pos": n_pos,
                         "auroc": auc, "auroc_ci_low": lo, "auroc_ci_high": hi,
                         "default_rate": float(y[mask].mean()) if mask.any() else np.nan,
                         "mean_prediction": float(p[mask].mean()) if mask.any() else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- neutralisers
# Each takes (train, valid, names, ctx) float matrices and returns new (train, valid, names).
# Thresholds are fitted on the train matrix only.

EMP_FAMILY = ("DAYS_EMPLOYED", "days_employed_to_birth")
EMP_FLAGS = ("is_unemployed_pensioner", "is_missing_is_unemployed_pensioner",
             "is_missing_DAYS_EMPLOYED", "is_missing_days_employed_to_birth")


def _family(names, bases):
    """Columns that are a base column or one of its derived transforms (base__*)."""
    return [i for i, n in enumerate(names)
            if any(n == b or n.startswith(b + "__") for b in bases)]


def _drop(train, valid, names, idx):
    keep = [i for i in range(len(names)) if i not in set(idx)]
    return train[:, keep], valid[:, keep], [names[i] for i in keep]


def sentinel_flags_removed(train, valid, names, ctx=None):
    return _drop(train, valid, names, [i for i, n in enumerate(names) if n in EMP_FLAGS])


def sentinel_masked(train, valid, names, ctx=None):
    names = list(names)
    flag = names.index("is_unemployed_pensioner")
    st, sv = train[:, flag] == 1, valid[:, flag] == 1
    train, valid = train.copy(), valid.copy()
    for j in _family(names, EMP_FAMILY):
        med = np.nanmedian(train[~st, j]) if (~st).any() else 0.0
        train[st, j] = med
        valid[sv, j] = med
    return sentinel_flags_removed(train, valid, names)


def _income_cols(names):
    return [i for i, n in enumerate(names)
            if ("INCOME" in n or "income" in n) and not n.startswith("is_missing_")
            and "__target_mean" not in n and "__frequency" not in n]


def income_winsorized(train, valid, names, ctx=None):
    q = (ctx or {}).get("winsor_q", 0.01)
    train, valid = train.copy(), valid.copy()
    for j in _income_cols(names):
        col = train[:, j]
        if not np.isfinite(col).any():
            continue
        lo, hi = np.nanquantile(col, [q, 1 - q])
        train[:, j] = np.where(np.isnan(col), np.nan, np.clip(col, lo, hi))
        valid[:, j] = np.where(np.isnan(valid[:, j]), np.nan, np.clip(valid[:, j], lo, hi))
    return train, valid, list(names)


def phone_change_zero_nan(train, valid, names, ctx=None):
    names = list(names)
    if "DAYS_LAST_PHONE_CHANGE" not in names:
        return train, valid, names
    base = names.index("DAYS_LAST_PHONE_CHANGE")
    fam = _family(names, ("DAYS_LAST_PHONE_CHANGE",))
    flag = names.index("is_missing_DAYS_LAST_PHONE_CHANGE") if "is_missing_DAYS_LAST_PHONE_CHANGE" in names else None
    out = []
    for m in (train, valid):
        m = m.copy()
        z = m[:, base] == 0
        for j in fam:
            m[z, j] = np.nan
        if flag is not None:
            m[z, flag] = 1.0
        out.append(m)
    return out[0], out[1], names


def social_circle_clipped(train, valid, names, ctx=None):
    q = (ctx or {}).get("social_q", 0.999)
    train, valid = train.copy(), valid.copy()
    for j, n in enumerate(names):
        if n.endswith("_CNT_SOCIAL_CIRCLE") and not n.startswith("is_missing_"):
            col = train[:, j]
            if not np.isfinite(col).any():
                continue
            hi = np.nanquantile(col, q)
            train[:, j] = np.where(np.isnan(col), np.nan, np.minimum(col, hi))
            valid[:, j] = np.where(np.isnan(valid[:, j]), np.nan, np.minimum(valid[:, j], hi))
    return train, valid, list(names)


# Row filters on the training part only (None = keep all).
def xna_gender_rows_dropped(train, valid, names, ctx=None):
    return train, valid, list(names)


VARIANTS = {
    "sentinel_flags_removed": [sentinel_flags_removed],
    "sentinel_masked": [sentinel_masked],
    "income_winsorized": [income_winsorized],
    "phone_change_zero_nan": [phone_change_zero_nan],
    "social_circle_clipped": [social_circle_clipped],
    "xna_gender_rows_dropped": [xna_gender_rows_dropped],
    "all_neutralised": [sentinel_masked, income_winsorized, phone_change_zero_nan,
                        social_circle_clipped],
}
ROW_DROP = {"xna_gender_rows_dropped", "all_neutralised"}


def apply_variant(name, train, valid, names, ctx=None):
    for fn in VARIANTS[name]:
        train, valid, names = fn(train, valid, names, ctx)
    return train, valid, names


def align_valid(valid_new, names_new, names_base):
    """Matrix in ``names_base`` column order for scoring the baseline model on neutralised rows.

    Dropped columns are filled with NaN. Caveat: LightGBM converts NaN to 0 for a feature
    that had no NaN in its training data (missing_type None), and otherwise sends NaN along
    the learned default direction; so for 0/1 flags this equals setting the flag to 0."""
    pos = {n: i for i, n in enumerate(names_new)}
    out = np.full((valid_new.shape[0], len(names_base)), np.nan, dtype=valid_new.dtype)
    for j, n in enumerate(names_base):
        if n in pos:
            out[:, j] = valid_new[:, pos[n]]
    return out


def run_variants(train, valid, names, y_tr, y_va, make_model, variants, train_keep=None,
                 sentinel_valid=None, ctx=None, log=print):
    """Returns DataFrame with retrain and predict-time results per variant (incl. baseline)."""
    names = list(names)
    t0 = time.perf_counter()
    base = make_model().fit(train, y_tr)
    p_base = base.predict_proba(valid)[:, 1]
    log(f"baseline fitted in {time.perf_counter() - t0:.1f}s")
    rows = [{"variant": "baseline", "mode": "baseline", "n_features": len(names),
             "n_train": int(len(y_tr)), **_scores(y_va, p_base, p_base, sentinel_valid)}]
    for v in variants:
        t0 = time.perf_counter()
        tr, va, nm = apply_variant(v, train, valid, names, ctx)
        ytr = y_tr
        if v in ROW_DROP and train_keep is not None:
            tr, ytr = tr[train_keep], y_tr[train_keep]
        model = make_model().fit(tr, ytr)
        p_re = model.predict_proba(va)[:, 1]
        p_pt = base.predict_proba(align_valid(va, nm, names))[:, 1]
        for mode, p in (("retrain", p_re), ("predict_time", p_pt)):
            rows.append({"variant": v, "mode": mode, "n_features": len(nm), "n_train": int(len(ytr)),
                         **_scores(y_va, p, p_base, sentinel_valid)})
        log(f"{v}: retrain AUROC {rows[-2]['auroc']:.5f} / predict-time {rows[-1]['auroc']:.5f} "
            f"({time.perf_counter() - t0:.1f}s)")
    return pd.DataFrame(rows)


def _scores(y, p, p_base, sentinel=None):
    d = delong_test(y, p, p_base)
    out = {"auroc": d["auc1"], "delta_vs_baseline": d["delta"], "delong_se": d["se"],
           "delong_p": d["p"], "delta_ci_low": d["ci_low"], "delta_ci_high": d["ci_high"],
           "max_abs_pred_change": float(np.max(np.abs(np.asarray(p) - np.asarray(p_base))))}
    if sentinel is not None:
        s = np.asarray(sentinel, bool)
        for lab, m in (("sentinel", s), ("non_sentinel", ~s)):
            ok = m.sum() > 1 and len(np.unique(np.asarray(y)[m])) == 2
            out[f"auroc_{lab}"] = float(roc_auc_score(np.asarray(y)[m], np.asarray(p)[m])) if ok else np.nan
    return out


# ----------------------------------------------------------------------------- drivers


def read_raw():
    train = pd.read_csv(RAW / "application_train.csv")
    test = pd.read_csv(RAW / "application_test.csv")
    return train, test


def part_audit_oof(args, parts, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test = read_raw()
    summary = {"n_train": int(len(train)), "n_test": int(len(test))}
    table, ftr, _ = audit_table(train, test, args.income_extreme, args.social_extreme)
    if "audit" in parts:
        table.to_csv(out_dir / "audit_artefacts.csv", index=False)
        sentinel_crosstab(train, test).to_csv(out_dir / "sentinel_by_income_type.csv", index=False)
        prox = sentinel_proxies(train)
        prox.to_csv(out_dir / "sentinel_proxies.csv", index=False)
        summary["sentinel_proxies"] = prox.to_dict(orient="records")
        summary["note_redundant_artefacts"] = (
            "organization_type_xna flags exactly the same train/test rows as "
            "days_employed_sentinel when n_both == n_sentinel == n_proxy in sentinel_proxies.csv; "
            "do not count them as two independent artefacts.")
        inc = train["AMT_INCOME_TOTAL"]
        top = train.loc[inc.nlargest(args.top_n).index, ["SK_ID_CURR", "TARGET", "AMT_INCOME_TOTAL",
                                                         "AMT_CREDIT", "NAME_INCOME_TYPE"]]
        top.to_csv(out_dir / "top_incomes_train.csv", index=False)
        summary["income_quantiles_train"] = {str(q): float(inc.quantile(q)) for q in (0.5, 0.99, 0.999, 1.0)}
        summary["duplicates"] = duplicate_info(train, test)
        summary["audit"] = table.to_dict(orient="records")
    if "oof" in parts:
        oof = pd.read_csv(args.oof)
        flags = ftr.assign(SK_ID_CURR=train["SK_ID_CURR"].to_numpy())
        m = oof.merge(flags, on="SK_ID_CURR", how="inner", validate="one_to_one")
        if len(m) != len(oof):
            raise ValueError("OOF rows not all found in application_train")
        g = group_auc_table(m["TARGET"], m["PREDICTION"], m[ftr.columns], args.min_pos)
        g.insert(0, "oof_file", Path(args.oof).name)
        g.to_csv(out_dir / "oof_auroc_by_artefact.csv", index=False)
        summary["oof_file"] = str(args.oof)
        summary["oof_pooled_auroc"] = float(roc_auc_score(m["TARGET"], m["PREDICTION"]))
        summary["oof_by_artefact"] = g.to_dict(orient="records")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(table.to_string(index=False))
    return summary


def load_pilot_matrices(sample_frac, fold):
    """Encoded fold matrices + raw CODE_GENDER for train rows.

    If the encoded cache exists, only a light stratified read of application_train is done (same
    sampling as src.data_loader) and row alignment is verified on the placeholder flag; otherwise
    the full pilot loader is used."""
    sys.path.insert(0, str(ROOT / "scripts" / "pilots"))
    from scripts.pilots.common import CACHE_DIR, encoded_fold, load_sample  # noqa: E402
    from src.folds import ensure_folds_sha256, get_folds  # noqa: E402
    key = f"frac{sample_frac}_fold{fold}_{ensure_folds_sha256()[:12]}"
    if (CACHE_DIR / f"{key}.npz").exists():
        light = pd.read_csv(RAW / "application_train.csv",
                            usecols=["SK_ID_CURR", "TARGET", "DAYS_EMPLOYED", "CODE_GENDER"])
        if sample_frac < 1.0:
            light = light.groupby("TARGET", group_keys=False).sample(
                frac=sample_frac, random_state=42).reset_index(drop=True)
        frame = light
    else:
        frame, _, _ = load_sample(sample_frac)
    y = frame["TARGET"].to_numpy(dtype=np.int32)
    splits = get_folds(frame, y)
    enc = encoded_fold(frame, y, splits, fold=fold, sample_frac=sample_frac)
    names = enc["names"]
    tr_idx, va_idx = enc["train_idx"], enc["valid_idx"]
    if "DAYS_EMPLOYED" in frame and "is_unemployed_pensioner" in names:
        j = names.index("is_unemployed_pensioner")
        raw_s = frame["DAYS_EMPLOYED"].eq(SENTINEL).to_numpy() if frame["DAYS_EMPLOYED"].max() == SENTINEL \
            else None
        if raw_s is not None:
            if not (np.array_equal(enc["train"][:, j] == 1, raw_s[tr_idx])
                    and np.array_equal(enc["valid"][:, j] == 1, raw_s[va_idx])):
                raise AssertionError("row alignment check failed (placeholder flag mismatch)")
    gender = frame["CODE_GENDER"].astype("string").fillna("")
    keep = ~gender.iloc[tr_idx].eq("XNA").to_numpy()
    return enc, y[tr_idx], y[va_idx], keep


def part_pilot(args):
    from scripts.pilots.common import baseline_lgbm, pilot_run_dir, write_summary  # noqa: E402
    t0 = time.perf_counter()
    enc, y_tr, y_va, keep = load_pilot_matrices(args.sample_frac, args.fold)
    names = enc["names"]
    sv = enc["valid"][:, names.index("is_unemployed_pensioner")] == 1
    run_dir = pilot_run_dir("c6_data_quality", args.sample_frac, vars(args))
    variants = args.variants.split(",") if args.variants else list(VARIANTS)
    table = run_variants(enc["train"], enc["valid"], names, y_tr, y_va,
                         lambda: baseline_lgbm(n_jobs=args.n_jobs), variants, keep, sv,
                         {"winsor_q": args.winsor_q, "social_q": args.social_q})
    table.to_csv(Path(run_dir) / "pilot_variants.csv", index=False)
    j_phone = names.index("DAYS_LAST_PHONE_CHANGE") if "DAYS_LAST_PHONE_CHANGE" in names else None
    n_nan_phone = int(np.isnan(enc["train"][:, j_phone]).sum()) if j_phone is not None else None
    caveats = {
        "sentinel_*": "placeholder rows stay identifiable via ORGANIZATION_TYPE (XNA), "
                      "FLAG_EMP_PHONE and NAME_INCOME_TYPE; variants measure reliance on the "
                      "DAYS_EMPLOYED-family columns/flags only, not on the placeholder information.",
        "phone_change_zero_nan/predict_time": (
            f"outer-train DAYS_LAST_PHONE_CHANGE has {n_nan_phone} NaN; LightGBM maps NaN to 0 "
            "when a feature had no NaN in training, else routes it by a default direction learned "
            "from those few rows, so this row is not a test of reliance on the zero value."),
        "dropped columns at predict_time": "filled with NaN, which LightGBM treats as 0 for "
                                           "features without NaN in training (flag set to 0).",
        "income_winsorized": f"clips {args.winsor_q:.0%} per tail of every income-family column "
                             "(incl. ratios), much broader than the few extreme incomes in the audit.",
        "xna_gender_rows_dropped": "a no-op when the sample has no XNA rows (see n_train_xna_dropped).",
    }
    write_summary(run_dir, {
        "caveats": caveats, "n_train_nan_DAYS_LAST_PHONE_CHANGE": n_nan_phone,
        "sample_frac": args.sample_frac, "fold": args.fold, "n_train": int(len(y_tr)),
        "n_valid": int(len(y_va)), "n_valid_sentinel": int(sv.sum()),
        "n_train_xna_dropped": int((~keep).sum()), "seconds": time.perf_counter() - t0,
        "results": table.to_dict(orient="records")})
    return run_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--parts", default="audit,oof,pilot", help="comma list of audit,oof,pilot")
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--variants", default="", help=f"comma list from {list(VARIANTS)} (default all)")
    ap.add_argument("--winsor-q", type=float, default=0.01)
    ap.add_argument("--social-q", type=float, default=0.999)
    ap.add_argument("--income-extreme", type=float, default=1e7)
    ap.add_argument("--social-extreme", type=float, default=100)
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--min-pos", type=int, default=10)
    ap.add_argument("--oof", default=str(R1_OOF))
    ap.add_argument("--out-dir", default=str(FULL_OUT), help="audit/oof output dir (full data)")
    args = ap.parse_args(argv)
    if args.n_jobs > 2:
        raise SystemExit("--n-jobs must be <= 2 (other jobs are running)")
    parts = {p.strip() for p in args.parts.split(",") if p.strip()}
    if parts - {"audit", "oof", "pilot"}:
        raise SystemExit(f"unknown parts: {parts - {'audit', 'oof', 'pilot'}}")
    if parts & {"audit", "oof"}:
        part_audit_oof(args, parts, Path(args.out_dir))
    if "pilot" in parts:
        part_pilot(args)


if __name__ == "__main__":
    main()
