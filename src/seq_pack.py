"""Label-free packing of per-loan monthly grids for the SEQ-MIL member.

Two loan tables, each keeps at most ``MAX_LOANS`` loans per applicant (most recent first):

  prev: previous_application loans. Monthly grid over MONTHS_BALANCE -24..-1 (t = m + 24) with
        POS_CASH (status one-hot, dpd, remaining share), instalments bucketed by
        floor(DAYS_INSTALMENT / 30.44) (a relative offset; due, paid/due, max dpd, late and
        underpaid counts) and credit-card balance (utilisation, drawings / limit,
        payment / minimum, dpd, balance). Each source has an ``*_obs`` channel.
  bur:  bureau loans. Monthly grid over bureau_balance MONTHS_BALANCE -23..0 (t = m + 23),
        STATUS one-hot plus an ``obs`` channel.

Static loan vectors come from the prebuilt loan tables (results/push/loan_tables, row-aligned
with the raw CSVs): DAYS_* converted to years (relative offsets only, no calendar dates), all
other numeric fields signed-log1p; NaN kept (missing flags are added at batch time).
Categorical codes are stored shifted by +1 (0 = missing).

Nothing here uses TARGET or fits anything: per-fold scalers / vocabularies are fitted later in
src/seq_mil.py on outer-train applicants only.

Output directory layout (``<tab>`` in prev, bur):
  <tab>_ids.npy, <tab>_start.npy, <tab>_count.npy   applicant index (sorted SK_ID_CURR)
  <tab>_static.npy  float16 [n_loans, S]     <tab>_cat.npy  int16 [n_loans, n_cat]
  <tab>_seqrow.npy  int32 [n_loans] (-1 = no monthly data in the window)
  <tab>_seq.npy     float16 [n_seq, T, C]   (open with mmap_mode="r")
  pack_meta.json    channel / static / categorical names, cardinalities, sizes
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

T = 24
MAX_LOANS = 32
KEY = "SK_ID_CURR"

PREV_CH = ["pos_obs", "pos_st_active", "pos_st_completed", "pos_st_other", "pos_dpd",
           "pos_dpd_def", "pos_remain",
           "ins_obs", "ins_due", "ins_paid_due", "ins_dpd_max", "ins_late", "ins_under",
           "cc_obs", "cc_util", "cc_draw_limit", "cc_pay_min", "cc_dpd", "cc_balance"]
BB_STATUS = ["0", "1", "2", "3", "4", "5", "C", "X"]
BUR_CH = ["bb_obs"] + [f"bb_st_{s}" for s in BB_STATUS]
# binary channels are not standardised at batch time
BINARY_CH = {"pos_obs", "pos_st_active", "pos_st_completed", "pos_st_other", "ins_obs",
             "cc_obs", *BUR_CH}

PREV_CATS = ["NAME_CONTRACT_TYPE", "WEEKDAY_APPR_PROCESS_START", "FLAG_LAST_APPL_PER_CONTRACT",
             "NAME_CASH_LOAN_PURPOSE", "NAME_CONTRACT_STATUS", "NAME_PAYMENT_TYPE",
             "CODE_REJECT_REASON", "NAME_TYPE_SUITE", "NAME_CLIENT_TYPE", "NAME_GOODS_CATEGORY",
             "NAME_PORTFOLIO", "NAME_PRODUCT_TYPE", "CHANNEL_TYPE", "NAME_SELLER_INDUSTRY",
             "NAME_YIELD_GROUP", "PRODUCT_COMBINATION"]
BUR_CATS = ["CREDIT_ACTIVE", "CREDIT_CURRENCY", "CREDIT_TYPE"]
# static columns that are day / month offsets -> years
YEAR_DAYS = {"i_last"}
YEAR_MONTHS = {"s_last_month", "bb_first"}
DROP_STATIC = {KEY, "order_time"}


def source_obs_index(channels):
    """For each channel the index of its source's observation channel."""
    obs = {c.split("_")[0]: i for i, c in enumerate(channels) if c.endswith("_obs")}
    return np.array([obs[c.split("_")[0]] for c in channels], dtype=np.int64)


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def order_loans(curr_ids, order_time, keep_ids=None, max_loans=MAX_LOANS):
    """Raw row positions of the kept loans, sorted by applicant then most recent first."""
    df = pd.DataFrame({"c": np.asarray(curr_ids), "t": np.asarray(order_time, dtype=np.float64),
                       "r": np.arange(len(curr_ids))})
    if keep_ids is not None:
        df = df[df["c"].isin(np.asarray(keep_ids))]
    df = df.sort_values(["c", "t", "r"], ascending=[True, False, True], kind="mergesort")
    rank = df.groupby("c", sort=False).cumcount().to_numpy()
    df = df[rank < max_loans]
    return df["r"].to_numpy(np.int64), df["c"].to_numpy(np.int64)


def _static_matrix(static, rows, cats):
    num = [c for c in static.columns if c not in DROP_STATIC and c not in cats]
    X = np.empty((len(rows), len(num)), dtype=np.float16)
    for j, c in enumerate(num):
        v = static[c].to_numpy(dtype=np.float64)[rows]
        v = np.where(np.isfinite(v), v, np.nan)
        if c.startswith("DAYS_") or c in YEAR_DAYS:
            v = np.where(v >= 365000, np.nan, v) / 365.25  # 365243 = "not applicable"
        elif c in YEAR_MONTHS:
            v = v / 12.0
        else:
            v = _signed_log1p(v)
        X[:, j] = np.clip(v, -6e4, 6e4)
    C = np.zeros((len(rows), len(cats)), dtype=np.int16)
    cards = []
    for j, c in enumerate(cats):
        v = static[c]
        if v.dtype == object or str(v.dtype) == "category":
            v = v.astype("category").cat.codes
        v = np.asarray(v, dtype=np.float64)[rows]
        v = np.where(np.isfinite(v) & (v >= 0), v + 1, 0).astype(np.int16)
        C[:, j] = v
        cards.append(int(v.max()) + 1 if len(v) else 1)
    return X, num, C, cards


def _scan(path, usecols, key, loan_index, chunksize, prep, dtype=None):
    """Read a monthly table in chunks, keep window rows of kept loans; adds column 'loan'."""
    parts = []
    for ch in pd.read_csv(path, usecols=usecols, chunksize=chunksize, dtype=dtype):
        ch = prep(ch)
        if not len(ch):
            continue
        li = loan_index.get_indexer(ch[key].to_numpy())
        ch = ch.loc[li >= 0].drop(columns=key)
        ch["loan"] = li[li >= 0].astype(np.int32)
        parts.append(ch)
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def _stack(cols):
    """Column-stack into float32 one column at a time (avoids float64 temporaries)."""
    n = len(cols[0])
    out = np.empty((n, len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        out[:, j] = np.asarray(c, dtype=np.float32)
    return out


def _write_seq(path, frames, n_loans, n_ch):
    """frames: list of (loan, t, channel_slice_start, values[n, k]). Returns seqrow array."""
    loans = [f[0] for f in frames if f is not None and len(f[0])]
    have = np.unique(np.concatenate(loans)) if loans else np.array([], dtype=np.int64)
    seqrow = np.full(n_loans, -1, dtype=np.int32)
    seqrow[have] = np.arange(len(have), dtype=np.int32)
    if len(have) == 0:
        np.save(path, np.zeros((0, T, n_ch), dtype=np.float16))
        return seqrow
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(have), T, n_ch))
    arr[:] = 0
    for f in frames:
        if f is None or not len(f[0]):
            continue
        loan, t, c0, vals = f
        r = seqrow[loan]
        vals = np.nan_to_num(np.asarray(vals, dtype=np.float32), copy=False, nan=0.0, posinf=0.0,
                             neginf=0.0)
        for j in range(vals.shape[1]):
            arr[r, t, c0 + j] = vals[:, j]
    arr.flush()
    del arr
    return seqrow


def _pos(raw, loan_index, chunksize):
    def prep(ch):
        ch = ch[(ch["MONTHS_BALANCE"] >= -T) & (ch["MONTHS_BALANCE"] <= -1)]
        return ch
    d = _scan(raw / "POS_CASH_balance.csv",
              ["SK_ID_PREV", "MONTHS_BALANCE", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE",
               "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF"], "SK_ID_PREV", loan_index,
              chunksize, prep, dtype={"CNT_INSTALMENT": np.float32,
                                      "CNT_INSTALMENT_FUTURE": np.float32,
                                      "NAME_CONTRACT_STATUS": "category"})
    if d is None:
        return None
    d["t"] = (d["MONTHS_BALANCE"] + T).astype(np.int64)
    d = d.drop_duplicates(["loan", "t"], keep="last")
    st = d["NAME_CONTRACT_STATUS"].astype(str).to_numpy()
    remain = (d["CNT_INSTALMENT_FUTURE"] / d["CNT_INSTALMENT"].where(d["CNT_INSTALMENT"] > 0))
    vals = _stack([
        np.ones(len(d)), st == "Active", st == "Completed",
        ~np.isin(st, ["Active", "Completed"]),
        np.log1p(d["SK_DPD"].clip(lower=0).to_numpy()),
        np.log1p(d["SK_DPD_DEF"].clip(lower=0).to_numpy()),
        remain.clip(0, 1).to_numpy()])
    return d["loan"].to_numpy(), d["t"].to_numpy(), 0, vals


def _ins(raw, loan_index, chunksize):
    def prep(ch):
        m = np.floor(ch["DAYS_INSTALMENT"] / 30.44)
        ch = ch[(m >= -T) & (m <= -1)].copy()
        ch["t"] = (np.floor(ch["DAYS_INSTALMENT"] / 30.44) + T).astype(np.int8)
        return ch
    f32 = np.float32
    d = _scan(raw / "installments_payments.csv",
              ["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT",
               "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"], "SK_ID_PREV", loan_index,
              chunksize, prep, dtype={"NUM_INSTALMENT_VERSION": f32, "DAYS_INSTALMENT": f32,
                                      "DAYS_ENTRY_PAYMENT": f32, "AMT_INSTALMENT": f32,
                                      "AMT_PAYMENT": f32})
    if d is None:
        return None
    d["dpd"] = (d["DAYS_ENTRY_PAYMENT"] - d["DAYS_INSTALMENT"]).clip(lower=0)
    # one row per scheduled instalment (partial payments are split over several rows)
    g = d.groupby(["loan", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT"],
                  sort=False, dropna=False).agg(t=("t", "first"), due=("AMT_INSTALMENT", "max"),
                                                paid=("AMT_PAYMENT", "sum"), dpd=("dpd", "max"))
    g = g.reset_index()
    g["late"] = (g["dpd"] > 0).astype(np.float32)
    g["under"] = ((g["due"] - g["paid"]) > 1).astype(np.float32)
    m = g.groupby(["loan", "t"], sort=False).agg(due=("due", "sum"), paid=("paid", "sum"),
                                                 dpd=("dpd", "max"), late=("late", "sum"),
                                                 under=("under", "sum")).reset_index()
    ratio = (m["paid"] / m["due"].where(m["due"] > 0)).clip(0, 2)
    vals = _stack([np.ones(len(m)), np.log1p(m["due"].clip(lower=0)), ratio.fillna(1.0),
                            np.log1p(m["dpd"].fillna(0)), np.log1p(m["late"]),
                            np.log1p(m["under"])])
    return m["loan"].to_numpy(), m["t"].to_numpy().astype(np.int64), 7, vals


def _cc(raw, loan_index, chunksize):
    def prep(ch):
        return ch[(ch["MONTHS_BALANCE"] >= -T) & (ch["MONTHS_BALANCE"] <= -1)]
    cols = ["SK_ID_PREV", "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
            "AMT_DRAWINGS_CURRENT", "AMT_INST_MIN_REGULARITY", "AMT_PAYMENT_TOTAL_CURRENT",
            "SK_DPD"]
    d = _scan(raw / "credit_card_balance.csv", cols, "SK_ID_PREV", loan_index, chunksize, prep,
              dtype={c: np.float32 for c in cols[2:7]})
    if d is None:
        return None
    d["t"] = (d["MONTHS_BALANCE"] + T).astype(np.int64)
    d = d.drop_duplicates(["loan", "t"], keep="last")
    lim = d["AMT_CREDIT_LIMIT_ACTUAL"].where(d["AMT_CREDIT_LIMIT_ACTUAL"] > 0)
    mn = d["AMT_INST_MIN_REGULARITY"].where(d["AMT_INST_MIN_REGULARITY"] > 0)
    vals = _stack([
        np.ones(len(d)), (d["AMT_BALANCE"] / lim).clip(0, 2).fillna(0),
        (d["AMT_DRAWINGS_CURRENT"] / lim).clip(0, 2).fillna(0),
        np.log1p((d["AMT_PAYMENT_TOTAL_CURRENT"] / mn).clip(0, 20).fillna(0)),
        np.log1p(d["SK_DPD"].clip(lower=0)), _signed_log1p(d["AMT_BALANCE"].fillna(0))])
    return d["loan"].to_numpy(), d["t"].to_numpy(), 13, vals


def _bb(raw, loan_index, chunksize):
    def prep(ch):
        return ch[(ch["MONTHS_BALANCE"] >= -(T - 1)) & (ch["MONTHS_BALANCE"] <= 0)]
    d = _scan(raw / "bureau_balance.csv", ["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
              "SK_ID_BUREAU", loan_index, chunksize, prep, dtype={"STATUS": "category"})
    if d is None:
        return None
    d["t"] = (d["MONTHS_BALANCE"] + T - 1).astype(np.int64)
    d = d.drop_duplicates(["loan", "t"], keep="last")
    st = d["STATUS"].astype(str).to_numpy()
    vals = _stack([np.ones(len(d))] + [st == s for s in BB_STATUS])
    return d["loan"].to_numpy(), d["t"].to_numpy(), 0, vals


def _index(curr_sorted):
    ids, start, count = np.unique(curr_sorted, return_index=True, return_counts=True)
    return ids.astype(np.int64), start.astype(np.int64), count.astype(np.int32)


def pack(out_dir, raw_dir, prev_static, bur_static, keep_ids=None, chunksize=1_000_000,
         log=print):
    """Pack both loan tables. ``prev_static`` / ``bur_static`` (DataFrames, or callables
    returning them) are row-aligned with previous_application.csv / bureau.csv (the
    loan_tables parquet files). ``keep_ids`` restricts the pack to those applicants."""
    out, raw = Path(out_dir), Path(raw_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"T": T, "max_loans": MAX_LOANS, "tables": {}}
    specs = (
        ("prev", "previous_application.csv", "SK_ID_PREV", "DAYS_DECISION", prev_static,
         PREV_CATS, PREV_CH, (_pos, _ins, _cc)),
        ("bur", "bureau.csv", "SK_ID_BUREAU", "DAYS_CREDIT", bur_static, BUR_CATS, BUR_CH,
         (_bb,)),
    )
    for tab, fname, lkey, tkey, static, cats, chans, sources in specs:
        t0 = time.perf_counter()
        if callable(static):  # lazy loader keeps only one loan table in memory
            static = static()
        base = pd.read_csv(raw / fname, usecols=[lkey, KEY, tkey])
        if len(static) != len(base) or not np.array_equal(static[KEY].to_numpy(),
                                                          base[KEY].to_numpy()):
            raise ValueError(f"{tab}: static table is not row-aligned with {fname}")
        rows, curr = order_loans(base[KEY].to_numpy(), base[tkey].to_numpy(), keep_ids)
        loan_index = pd.Index(base[lkey].to_numpy()[rows])
        del base
        cats = [c for c in cats if c in static.columns]
        X, num, C, cards = _static_matrix(static, rows, cats)
        ids, start, count = _index(curr)
        frames = [src(raw, loan_index, chunksize) for src in sources]
        seqrow = _write_seq(out / f"{tab}_seq.npy", frames, len(rows), len(chans))
        for name, arr in (("ids", ids), ("start", start), ("count", count), ("static", X),
                          ("cat", C), ("seqrow", seqrow)):
            np.save(out / f"{tab}_{name}.npy", arr)
        meta["tables"][tab] = {"channels": chans, "static_names": num, "cats": cats, "cards": cards,
                               "n_loans": int(len(rows)), "n_applicants": int(len(ids)),
                               "n_seq": int((seqrow >= 0).sum())}
        log(f"packed {tab}: {len(ids)} applicants, {len(rows)} loans, "
            f"{int((seqrow >= 0).sum())} with monthly data, {time.perf_counter() - t0:.0f}s")
        del X, C, frames, static
    (out / "pack_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def is_packed(out_dir):
    return (Path(out_dir) / "pack_meta.json").exists()
