"""Broad, label-free applicant-level features from the raw Home Credit tables (push to 0.81).

Every feature is computed from one applicant's own rows (no labels, no cross-applicant
statistics), so it can be built once for train and test without leakage.
DAYS_* columns are used only as relative offsets/durations and ratios, never converted to
calendar dates. The placeholder 365243 in previous-application DAYS_* columns is NaN.

Families (column prefixes):
  b2_   bureau: all numeric columns (mean/max/min/sum), category shares, active/closed splits,
        bureau_balance status history per bureau loan, aggregated to the applicant.
  p2_   previous_application: all numeric columns + derived ratios, approved/refused splits,
        category shares, obligations of still-running approved loans.
  pos2_ POS_CASH_balance: numeric aggregates, status shares, per-loan last state.
  ins2_ installments_payments: row-level payment behaviour and per-loan aggregates.
  cc2_  credit_card_balance: all numeric columns + ratios, status shares.
  a2_   application: ratios and EXT_SOURCE combinations.

Usage: python -m src.features_v2  -> results/push/features_v2.parquet
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("results/push/features_v2.parquet")
KEY = "SK_ID_CURR"


def _read(name, usecols=None):
    return pd.read_csv(RAW / f"{name}.csv", usecols=usecols)


def _downcast(frame):
    for c in frame.columns:
        if frame[c].dtype == np.float64:
            frame[c] = frame[c].astype(np.float32)
    return frame


def _agg(df, key, prefix, cols, funcs):
    g = df.groupby(key, sort=False)[cols].agg(funcs)
    g.columns = [f"{prefix}_{c}_{f}" for c, f in g.columns]
    return g


def _cat_share(df, key, prefix, cats, max_levels=30):
    parts = []
    for c in cats:
        top = df[c].astype(str).value_counts().index[:max_levels]
        col = df[c].astype(str).where(df[c].astype(str).isin(top), "OTHER")
        d = pd.get_dummies(col, prefix=f"{prefix}_{c}", dtype=np.float32)
        d[key] = df[key].to_numpy()
        parts.append(d.groupby(key, sort=False).mean())
    return pd.concat(parts, axis=1)


def _safe_div(a, b):
    b = b.replace(0, np.nan) if isinstance(b, pd.Series) else b
    return a / b


# ---------------------------------------------------------------------------- bureau
def bureau_features():
    b = _read("bureau")
    bb = _read("bureau_balance")
    bb["dpd"] = bb["STATUS"].astype(str).isin(list("12345")).astype(np.float32)
    bb["dpd2"] = bb["STATUS"].astype(str).isin(list("2345")).astype(np.float32)
    bb["st_c"] = bb["STATUS"].astype(str).eq("C").astype(np.float32)
    bb["st_x"] = bb["STATUS"].astype(str).eq("X").astype(np.float32)
    bb["worst"] = pd.to_numeric(bb["STATUS"].astype(str).where(
        bb["STATUS"].astype(str).isin(list("012345"))), errors="coerce")
    bb12 = bb[bb["MONTHS_BALANCE"] >= -12]
    per = bb.groupby("SK_ID_BUREAU").agg(bb_months=("MONTHS_BALANCE", "size"),
                                         bb_first=("MONTHS_BALANCE", "min"),
                                         bb_dpd_share=("dpd", "mean"),
                                         bb_dpd2_share=("dpd2", "mean"),
                                         bb_c_share=("st_c", "mean"),
                                         bb_x_share=("st_x", "mean"),
                                         bb_worst=("worst", "max"))
    per12 = bb12.groupby("SK_ID_BUREAU").agg(bb_dpd_share_12m=("dpd", "mean"),
                                             bb_worst_12m=("worst", "max"))
    b = b.merge(per.join(per12, how="left"), left_on="SK_ID_BUREAU", right_index=True,
                how="left")
    b["debt_credit_ratio"] = _safe_div(b["AMT_CREDIT_SUM_DEBT"], b["AMT_CREDIT_SUM"])
    b["overdue_credit_ratio"] = _safe_div(b["AMT_CREDIT_SUM_OVERDUE"], b["AMT_CREDIT_SUM"])
    b["duration"] = b["DAYS_CREDIT_ENDDATE"] - b["DAYS_CREDIT"]
    b["enddate_gap"] = b["DAYS_ENDDATE_FACT"] - b["DAYS_CREDIT_ENDDATE"]
    b["annuity_credit_ratio"] = _safe_div(b["AMT_ANNUITY"], b["AMT_CREDIT_SUM"])
    num = ["DAYS_CREDIT", "CREDIT_DAY_OVERDUE", "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT",
           "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM",
           "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_LIMIT", "AMT_CREDIT_SUM_OVERDUE",
           "DAYS_CREDIT_UPDATE", "AMT_ANNUITY", "bb_months", "bb_first", "bb_dpd_share",
           "bb_dpd2_share", "bb_c_share", "bb_x_share", "bb_worst", "bb_dpd_share_12m",
           "bb_worst_12m", "debt_credit_ratio", "overdue_credit_ratio", "duration",
           "enddate_gap", "annuity_credit_ratio"]
    out = [_agg(b, KEY, "b2", num, ["mean", "max", "min", "sum"]),
           _cat_share(b, KEY, "b2", ["CREDIT_ACTIVE", "CREDIT_TYPE", "CREDIT_CURRENCY"])]
    key_num = ["DAYS_CREDIT", "DAYS_CREDIT_ENDDATE", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
               "AMT_CREDIT_SUM_OVERDUE", "AMT_ANNUITY", "bb_dpd_share", "bb_worst",
               "debt_credit_ratio", "CREDIT_DAY_OVERDUE"]
    for lab, sel in (("active", b["CREDIT_ACTIVE"].eq("Active")),
                     ("closed", b["CREDIT_ACTIVE"].eq("Closed"))):
        out.append(_agg(b[sel], KEY, f"b2_{lab}", key_num, ["mean", "max", "sum"]))
        out.append(b[sel].groupby(KEY).size().rename(f"b2_{lab}_count"))
    for days in (365, 730):
        sel = b["DAYS_CREDIT"] >= -days
        out.append(_agg(b[sel], KEY, f"b2_{days}d", ["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
                                                     "bb_dpd_share"], ["mean", "sum"]))
        out.append(b[sel].groupby(KEY).size().rename(f"b2_{days}d_count"))
    f = pd.concat(out, axis=1)
    f["b2_count"] = b.groupby(KEY).size()
    f["b2_active_share"] = _safe_div(f["b2_active_count"], f["b2_count"])
    return f


# ------------------------------------------------------------------- previous_application
def previous_features():
    p = _read("previous_application")
    for c in ("DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
              "DAYS_LAST_DUE", "DAYS_TERMINATION"):
        p.loc[p[c] == 365243, c] = np.nan
    p["app_credit_ratio"] = _safe_div(p["AMT_APPLICATION"], p["AMT_CREDIT"])
    p["credit_goods_ratio"] = _safe_div(p["AMT_CREDIT"], p["AMT_GOODS_PRICE"])
    p["simple_rate"] = _safe_div(p["AMT_ANNUITY"] * p["CNT_PAYMENT"], p["AMT_CREDIT"]) - 1
    p["annuity_credit_ratio"] = _safe_div(p["AMT_ANNUITY"], p["AMT_CREDIT"])
    p["down_goods_ratio"] = _safe_div(p["AMT_DOWN_PAYMENT"], p["AMT_GOODS_PRICE"])
    p["last_due_shift"] = p["DAYS_LAST_DUE"] - p["DAYS_LAST_DUE_1ST_VERSION"]
    p["termination_shift"] = p["DAYS_TERMINATION"] - p["DAYS_LAST_DUE_1ST_VERSION"]
    p["planned_months"] = (p["DAYS_LAST_DUE_1ST_VERSION"] - p["DAYS_FIRST_DUE"]) / 30.4375
    num = ["AMT_ANNUITY", "AMT_APPLICATION", "AMT_CREDIT", "AMT_DOWN_PAYMENT",
           "AMT_GOODS_PRICE", "HOUR_APPR_PROCESS_START", "RATE_DOWN_PAYMENT", "DAYS_DECISION",
           "CNT_PAYMENT", "DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
           "DAYS_LAST_DUE", "DAYS_TERMINATION", "NFLAG_INSURED_ON_APPROVAL",
           "SELLERPLACE_AREA", "app_credit_ratio", "credit_goods_ratio", "simple_rate",
           "annuity_credit_ratio", "down_goods_ratio", "last_due_shift", "termination_shift",
           "planned_months"]
    cats = ["NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS", "NAME_PAYMENT_TYPE",
            "CODE_REJECT_REASON", "NAME_CLIENT_TYPE", "NAME_GOODS_CATEGORY", "NAME_PORTFOLIO",
            "NAME_PRODUCT_TYPE", "CHANNEL_TYPE", "NAME_SELLER_INDUSTRY", "NAME_YIELD_GROUP",
            "PRODUCT_COMBINATION", "NAME_CASH_LOAN_PURPOSE", "NAME_TYPE_SUITE"]
    out = [_agg(p, KEY, "p2", num, ["mean", "max", "min", "sum"]),
           _cat_share(p, KEY, "p2", cats)]
    key_num = ["AMT_ANNUITY", "AMT_CREDIT", "AMT_APPLICATION", "CNT_PAYMENT", "DAYS_DECISION",
               "app_credit_ratio", "simple_rate", "RATE_DOWN_PAYMENT", "last_due_shift"]
    for lab, sel in (("approved", p["NAME_CONTRACT_STATUS"].eq("Approved")),
                     ("refused", p["NAME_CONTRACT_STATUS"].eq("Refused"))):
        out.append(_agg(p[sel], KEY, f"p2_{lab}", key_num, ["mean", "max", "min"]))
    # obligations of approved loans still running at the application (relative days > 0)
    run = p[p["NAME_CONTRACT_STATUS"].eq("Approved") & (p["DAYS_LAST_DUE_1ST_VERSION"] > 0)].copy()
    run["remaining_months"] = run["DAYS_LAST_DUE_1ST_VERSION"] / 30.4375
    run["remaining_amount"] = run["remaining_months"] * run["AMT_ANNUITY"]
    o = run.groupby(KEY).agg(p2_running_count=("SK_ID_PREV", "size"),
                             p2_running_annuity_sum=("AMT_ANNUITY", "sum"),
                             p2_running_remaining_amount_sum=("remaining_amount", "sum"),
                             p2_running_remaining_months_max=("remaining_months", "max"),
                             p2_running_credit_sum=("AMT_CREDIT", "sum"))
    out.append(o)
    last = p.sort_values([KEY, "DAYS_DECISION"]).groupby(KEY).tail(1).set_index(KEY)
    out.append(last[["AMT_CREDIT", "AMT_ANNUITY", "CNT_PAYMENT", "simple_rate", "DAYS_DECISION",
                     "app_credit_ratio"]].add_prefix("p2_last_"))
    out.append((last["NAME_CONTRACT_STATUS"] == "Refused").astype(np.float32).rename("p2_last_refused"))
    f = pd.concat(out, axis=1)
    f["p2_count"] = p.groupby(KEY).size()
    return f


# ------------------------------------------------------------------------------- POS
def pos_features():
    s = _read("POS_CASH_balance")
    s["dpd_pos"] = (s["SK_DPD"] > 0).astype(np.float32)
    s["dpd_def_pos"] = (s["SK_DPD_DEF"] > 0).astype(np.float32)
    s["future_share"] = _safe_div(s["CNT_INSTALMENT_FUTURE"], s["CNT_INSTALMENT"])
    num = ["MONTHS_BALANCE", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE", "SK_DPD", "SK_DPD_DEF",
           "dpd_pos", "dpd_def_pos", "future_share"]
    out = [_agg(s, KEY, "pos2", num, ["mean", "max", "min", "sum"]),
           _cat_share(s, KEY, "pos2", ["NAME_CONTRACT_STATUS"])]
    last = s.sort_values(["SK_ID_PREV", "MONTHS_BALANCE"]).groupby("SK_ID_PREV").tail(1)
    last = last.assign(active=last["NAME_CONTRACT_STATUS"].eq("Active").astype(np.float32))
    out.append(_agg(last, KEY, "pos2_loanlast", ["CNT_INSTALMENT_FUTURE", "future_share",
                                                 "SK_DPD", "active", "MONTHS_BALANCE"],
                    ["mean", "max", "sum"]))
    f = pd.concat(out, axis=1)
    f["pos2_loans"] = s.groupby(KEY)["SK_ID_PREV"].nunique()
    return f


# ----------------------------------------------------------------------- installments
def installments_features():
    i = _read("installments_payments")
    i["pay_ratio"] = _safe_div(i["AMT_PAYMENT"], i["AMT_INSTALMENT"])
    i["pay_diff"] = i["AMT_INSTALMENT"] - i["AMT_PAYMENT"]
    i["dpd"] = (i["DAYS_ENTRY_PAYMENT"] - i["DAYS_INSTALMENT"]).clip(lower=0)
    i["dbd"] = (i["DAYS_INSTALMENT"] - i["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    i["late"] = (i["dpd"] > 0).astype(np.float32)
    i["late30"] = (i["dpd"] > 30).astype(np.float32)
    i["under"] = (i["pay_diff"] > 1).astype(np.float32)
    num = ["NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT", "AMT_INSTALMENT",
           "AMT_PAYMENT", "pay_ratio", "pay_diff", "dpd", "dbd", "late", "late30", "under"]
    out = [_agg(i, KEY, "ins2", num, ["mean", "max", "min", "sum"]),
           _agg(i, KEY, "ins2", ["pay_ratio", "dpd", "pay_diff"], ["var"])]
    for days in (365, 730):
        sel = i["DAYS_INSTALMENT"] >= -days
        out.append(_agg(i[sel], KEY, f"ins2_{days}d", ["late", "late30", "under", "dpd",
                                                        "pay_ratio"], ["mean", "max"]))
    loan = i.groupby(["SK_ID_PREV", KEY], sort=False).agg(
        paid=("AMT_PAYMENT", "sum"), due=("AMT_INSTALMENT", "sum"), dpd_max=("dpd", "max"),
        late_share=("late", "mean"), n=("NUM_INSTALMENT_NUMBER", "max"),
        versions=("NUM_INSTALMENT_VERSION", "nunique")).reset_index()
    loan["paid_due"] = _safe_div(loan["paid"], loan["due"])
    out.append(_agg(loan, KEY, "ins2_loan", ["paid_due", "dpd_max", "late_share", "n",
                                             "versions"], ["mean", "max", "min"]))
    return pd.concat(out, axis=1)


# ------------------------------------------------------------------------ credit card
def card_features():
    c = _read("credit_card_balance")
    c["util"] = _safe_div(c["AMT_BALANCE"], c["AMT_CREDIT_LIMIT_ACTUAL"])
    c["pay_min_ratio"] = _safe_div(c["AMT_PAYMENT_CURRENT"], c["AMT_INST_MIN_REGULARITY"])
    c["draw_limit_ratio"] = _safe_div(c["AMT_DRAWINGS_CURRENT"], c["AMT_CREDIT_LIMIT_ACTUAL"])
    c["receivable_limit_ratio"] = _safe_div(c["AMT_TOTAL_RECEIVABLE"], c["AMT_CREDIT_LIMIT_ACTUAL"])
    c["dpd_pos"] = (c["SK_DPD"] > 0).astype(np.float32)
    num = [x for x in c.columns if x not in ("SK_ID_PREV", KEY, "NAME_CONTRACT_STATUS")]
    out = [_agg(c, KEY, "cc2", num, ["mean", "max", "min", "sum"]),
           _agg(c, KEY, "cc2", ["util", "AMT_BALANCE"], ["var"]),
           _cat_share(c, KEY, "cc2", ["NAME_CONTRACT_STATUS"])]
    for months in (6, 12):
        sel = c["MONTHS_BALANCE"] >= -months
        out.append(_agg(c[sel], KEY, f"cc2_{months}m", ["util", "pay_min_ratio",
                                                       "draw_limit_ratio", "dpd_pos"], ["mean", "max"]))
    f = pd.concat(out, axis=1)
    f["cc2_rows"] = c.groupby(KEY).size()
    return f


# ------------------------------------------------------------------------ application
def application_features():
    cols = ["SK_ID_CURR", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
            "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH",
            "DAYS_LAST_PHONE_CHANGE", "CNT_FAM_MEMBERS", "CNT_CHILDREN", "OWN_CAR_AGE",
            "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    a = pd.concat([_read("application_train", cols), _read("application_test", cols)])
    a.loc[a["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan
    ext = a[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    f = pd.DataFrame(index=a[KEY].to_numpy())
    v = lambda c: a[c].to_numpy(dtype=np.float64)  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        f["a2_credit_annuity"] = v("AMT_CREDIT") / v("AMT_ANNUITY")
        f["a2_credit_goods"] = v("AMT_CREDIT") / v("AMT_GOODS_PRICE")
        f["a2_annuity_income"] = v("AMT_ANNUITY") / v("AMT_INCOME_TOTAL")
        f["a2_credit_income"] = v("AMT_CREDIT") / v("AMT_INCOME_TOTAL")
        f["a2_income_per_member"] = v("AMT_INCOME_TOTAL") / v("CNT_FAM_MEMBERS")
        f["a2_employed_birth"] = v("DAYS_EMPLOYED") / v("DAYS_BIRTH")
        f["a2_phone_birth"] = v("DAYS_LAST_PHONE_CHANGE") / v("DAYS_BIRTH")
        f["a2_id_birth"] = v("DAYS_ID_PUBLISH") / v("DAYS_BIRTH")
        f["a2_registration_birth"] = v("DAYS_REGISTRATION") / v("DAYS_BIRTH")
        f["a2_car_birth"] = v("OWN_CAR_AGE") / (-v("DAYS_BIRTH") / 365.25)
        f["a2_children_ratio"] = v("CNT_CHILDREN") / v("CNT_FAM_MEMBERS")
    f["a2_ext_prod"] = ext.prod(axis=1, min_count=3).to_numpy()
    f["a2_ext_min"] = ext.min(axis=1).to_numpy()
    f["a2_ext_max"] = ext.max(axis=1).to_numpy()
    f["a2_ext_std"] = ext.std(axis=1).to_numpy()
    f["a2_ext_nan"] = ext.isna().sum(axis=1).to_numpy()
    f["a2_ext_weighted"] = (2 * a["EXT_SOURCE_1"].fillna(a["EXT_SOURCE_2"]) + 3 * a["EXT_SOURCE_2"]
                            + 4 * a["EXT_SOURCE_3"].fillna(a["EXT_SOURCE_2"])).to_numpy() / 9
    f.index.name = KEY
    return f


def build():
    t0 = time.perf_counter()
    parts = []
    for fn in (application_features, bureau_features, previous_features, pos_features,
               installments_features, card_features):
        t = time.perf_counter()
        part = _downcast(fn())
        part.index = part.index.astype(np.int64)
        parts.append(part)
        print(f"{fn.__name__}: {part.shape[1]} columns, {time.perf_counter() - t:.0f}s", flush=True)
    f = parts[0].join(parts[1:], how="left")
    f = f.replace([np.inf, -np.inf], np.nan)
    f.columns = [str(c).replace(" ", "_").replace(",", "").replace(":", "")
                 .replace("/", "_").replace('"', "") for c in f.columns]
    f = f.loc[:, ~f.columns.duplicated()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    f.to_parquet(OUT)
    print(f"features_v2: {f.shape} -> {OUT} ({time.perf_counter() - t0:.0f}s)")
    return f


if __name__ == "__main__":
    build()
