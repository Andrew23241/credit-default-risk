"""Arm 'aff' of LPD: affordability / debt service at the current application (no TARGET).

Monthly obligations already running when the applicant applies:
  * Home Credit instalment loans: the last scheduled AMT_INSTALMENT of every SK_ID_PREV whose
    last POS_CASH row is Active with CNT_INSTALMENT_FUTURE > 0 and is recent
    (MONTHS_BALANCE >= RECENT; older 'Active' last rows are stale, truncated records);
  * Home Credit cards: AMT_INST_MIN_REGULARITY at MONTHS_BALANCE = -1;
  * active bureau loans: observed AMT_ANNUITY, otherwise an amortisation-imputed payment
    on the remaining debt with a per-CREDIT_TYPE median monthly rate (and median term when
    the remaining term is unknown) fitted on outer-train applicants' bureau rows only.
Units: annuities / instalments are monthly (previous_application: median
AMT_ANNUITY * CNT_PAYMENT / AMT_CREDIT = 1.26). AMT_INCOME_TOTAL is used AS IS, i.e. on the
same per-period scale as AMT_ANNUITY: application_train has median AMT_ANNUITY /
AMT_INCOME_TOTAL = 0.163 and only 0.01% of rows above 1, which is impossible if income were
annual and annuity monthly (DSR ~ 2 for the median applicant).
Bureau AMT_ANNUITY is noisy (annuity * term / credit spans 0.46 .. 8.6 at the 10th / 90th
percentile), so the per-type rate fit keeps only plausibly priced rows (term 3..360 months,
1 < annuity * term / credit <= MAX_MULT).
DAYS_* only as durations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.crossfit import annuity_payment, solve_rate

KEY = "SK_ID_CURR"
RECENT = -4
MONTH = 30.4375
MIN_TYPE_N = 30
MAX_MULT = 3.0  # total repaid / principal of a plausible bureau instalment loan
NAMES = ["aff_hc_pay", "aff_card_pay", "aff_bur_pay", "aff_oblig", "aff_dsr_ex", "aff_dsr_in",
         "aff_pay_shock", "aff_resid_pc", "aff_rem_debt_inc", "aff_imp_share", "aff_n_oblig",
         "aff_hc_max_future"]


def _chunks(path, cols, ids=None, chunksize=2_000_000, dtype=None):
    keep = None if ids is None else set(np.asarray(ids).tolist())
    for c in pd.read_csv(path, usecols=cols, chunksize=chunksize, dtype=dtype):
        yield c if keep is None else c[c[KEY].isin(keep)]


def _last_by(df, key, order):
    return df.sort_values([key, order], kind="mergesort").drop_duplicates(key, keep="last")


def running_hc_loans(raw="data/raw", ids=None, recent=RECENT):
    """Running Home Credit instalment loans: KEY, SK_ID_PREV, pay, future (one row per loan)."""
    raw = Path(raw)
    cols = ["SK_ID_PREV", KEY, "MONTHS_BALANCE", "CNT_INSTALMENT_FUTURE", "NAME_CONTRACT_STATUS"]
    dt = {"SK_ID_PREV": np.int32, KEY: np.int32, "MONTHS_BALANCE": np.int16,
          "CNT_INSTALMENT_FUTURE": np.float32, "NAME_CONTRACT_STATUS": "category"}
    parts = [_last_by(c, "SK_ID_PREV", "MONTHS_BALANCE")
             for c in _chunks(raw / "POS_CASH_balance.csv", cols, ids, dtype=dt)]
    last = _last_by(pd.concat(parts, ignore_index=True), "SK_ID_PREV", "MONTHS_BALANCE")
    run = last[(last["NAME_CONTRACT_STATUS"].astype(str) == "Active")
               & (last["CNT_INSTALMENT_FUTURE"] > 0) & (last["MONTHS_BALANCE"] >= recent)]
    prev_ids = set(run["SK_ID_PREV"].tolist())
    icols = ["SK_ID_PREV", KEY, "DAYS_INSTALMENT", "AMT_INSTALMENT"]
    idt = {"SK_ID_PREV": np.int32, KEY: np.int32, "DAYS_INSTALMENT": np.float32,
           "AMT_INSTALMENT": np.float64}
    ip = []
    for c in _chunks(raw / "installments_payments.csv", icols, ids, dtype=idt):
        c = c[c["SK_ID_PREV"].isin(prev_ids)]
        # ties on the last due date (split payments of one instalment): largest amount
        c = c.sort_values(["SK_ID_PREV", "DAYS_INSTALMENT", "AMT_INSTALMENT"], kind="mergesort")
        ip.append(c.drop_duplicates("SK_ID_PREV", keep="last"))
    inst = pd.concat(ip, ignore_index=True)
    inst = inst.sort_values(["SK_ID_PREV", "DAYS_INSTALMENT", "AMT_INSTALMENT"], kind="mergesort")
    inst = inst.drop_duplicates("SK_ID_PREV", keep="last")
    out = run[["SK_ID_PREV", KEY, "CNT_INSTALMENT_FUTURE"]].merge(
        inst[["SK_ID_PREV", "AMT_INSTALMENT"]], on="SK_ID_PREV", how="inner")
    return out.rename(columns={"CNT_INSTALMENT_FUTURE": "future", "AMT_INSTALMENT": "pay"})


def card_payments(raw="data/raw", ids=None):
    """Per applicant: minimum card payment and card balance at MONTHS_BALANCE = -1."""
    cols = [KEY, "MONTHS_BALANCE", "AMT_INST_MIN_REGULARITY", "AMT_BALANCE"]
    parts = [c[c["MONTHS_BALANCE"] == -1]
             for c in _chunks(Path(raw) / "credit_card_balance.csv", cols, ids)]
    c = pd.concat(parts, ignore_index=True)
    return c.groupby(KEY).agg(card_pay=("AMT_INST_MIN_REGULARITY", "sum"),
                              card_bal=("AMT_BALANCE", "sum"), n_card=("AMT_BALANCE", "size"))


def load_bureau(raw="data/raw", ids=None):
    cols = [KEY, "CREDIT_ACTIVE", "CREDIT_TYPE", "DAYS_CREDIT", "DAYS_CREDIT_ENDDATE",
            "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_ANNUITY"]
    b = pd.concat(list(_chunks(Path(raw) / "bureau.csv", cols, ids)), ignore_index=True)
    b["CREDIT_TYPE"] = b["CREDIT_TYPE"].astype("category")
    b["n_orig"] = (b["DAYS_CREDIT_ENDDATE"] - b["DAYS_CREDIT"]) / MONTH
    b["n_rem"] = b["DAYS_CREDIT_ENDDATE"] / MONTH
    return b


def fit_bureau_rates(b, train_ids):
    """Per-CREDIT_TYPE median monthly rate and original term from outer-train rows."""
    t = b[b[KEY].isin(np.asarray(train_ids)).to_numpy()]
    n = np.round(t["n_orig"].to_numpy())
    C, A = t["AMT_CREDIT_SUM"].to_numpy(np.float64), t["AMT_ANNUITY"].to_numpy(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mult = A * n / C
    ok = (n >= 3) & (n <= 360) & (mult > 1) & (mult <= MAX_MULT)
    r = np.where(ok, solve_rate(C, A, n), np.nan)
    d = pd.DataFrame({"type": t["CREDIT_TYPE"].astype(str).to_numpy(), "r": r,
                      "n": np.where(n >= 1, n, np.nan)})
    g = d.groupby("type").agg(r=("r", "median"), r_n=("r", "count"), n=("n", "median"),
                              n_n=("n", "count"))
    glob_r, glob_n = float(np.nanmedian(d["r"])), float(np.nanmedian(d["n"]))
    rates = {k: float(v.r) if v.r_n >= MIN_TYPE_N else glob_r for k, v in g.iterrows()}
    terms = {k: float(v.n) if v.n_n >= MIN_TYPE_N else glob_n for k, v in g.iterrows()}
    return {"rate": rates, "term": terms, "global_rate": glob_r, "global_term": glob_n,
            "n_rate_rows": int(np.isfinite(r).sum())}


def bureau_obligations(b, fit):
    """Per applicant: observed / imputed monthly payments and remaining debt of active loans."""
    a = b[b["CREDIT_ACTIVE"] == "Active"]
    typ = a["CREDIT_TYPE"].astype(str)
    r = typ.map(fit["rate"]).fillna(fit["global_rate"]).to_numpy(np.float64)
    nt = typ.map(fit["term"]).fillna(fit["global_term"]).to_numpy(np.float64)
    debt = a["AMT_CREDIT_SUM_DEBT"].to_numpy(np.float64)
    debt = np.where(np.isfinite(debt), debt, a["AMT_CREDIT_SUM"].to_numpy(np.float64))
    debt = np.clip(np.nan_to_num(debt), 0, None)
    n_rem = a["n_rem"].to_numpy(np.float64)
    n_rem = np.where(np.isfinite(n_rem) & (n_rem > 0), np.maximum(n_rem, 1.0), nt)
    obs = a["AMT_ANNUITY"].to_numpy(np.float64)
    has = np.isfinite(obs) & (obs > 0)
    imp = np.where(has, 0.0, np.nan_to_num(annuity_payment(debt, r, n_rem)))
    imp = np.where(debt > 0, imp, 0.0)
    d = pd.DataFrame({KEY: a[KEY].to_numpy(), "obs": np.where(has, obs, 0.0), "imp": imp,
                      "debt": debt, "one": 1.0})
    return d.groupby(KEY).agg(bur_obs=("obs", "sum"), bur_imp=("imp", "sum"),
                              bur_debt=("debt", "sum"), n_bur=("one", "sum"))


def hc_obligations(hc):
    d = hc.assign(rem=hc["pay"] * hc["future"], one=1.0)
    return d.groupby(KEY).agg(hc_pay=("pay", "sum"), hc_rem=("rem", "sum"),
                              hc_max_future=("future", "max"), n_hc=("one", "sum"))


def load_income(raw="data/raw", ids=None):
    cols = [KEY, "AMT_INCOME_TOTAL", "AMT_ANNUITY", "CNT_FAM_MEMBERS"]
    raw = Path(raw)
    a = pd.concat([pd.concat(list(_chunks(raw / f, cols, ids)), ignore_index=True)
                   for f in ("application_train.csv", "application_test.csv")], ignore_index=True)
    return a.set_index(KEY)


def affordability_features(apps, hc_agg, card, bur_agg):
    """apps: income frame indexed by KEY. Missing sources count as zero obligations."""
    f = apps.join(hc_agg, how="left").join(card, how="left").join(bur_agg, how="left")
    z = lambda c: f[c].fillna(0.0).to_numpy(np.float64)  # noqa: E731
    hc_pay, card_pay = z("hc_pay"), z("card_pay")
    bur_pay = z("bur_obs") + z("bur_imp")
    oblig = hc_pay + card_pay + bur_pay
    inc_m = f["AMT_INCOME_TOTAL"].to_numpy(np.float64)  # same per-period scale as AMT_ANNUITY
    inc_m = np.where(inc_m > 0, inc_m, np.nan)
    ann = f["AMT_ANNUITY"].to_numpy(np.float64)
    fam = f["CNT_FAM_MEMBERS"].to_numpy(np.float64)
    fam = np.where(np.isfinite(fam) & (fam >= 1), fam, 1.0)
    rem = z("hc_rem") + np.clip(z("card_bal"), 0, None) + z("bur_debt")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"aff_hc_pay": hc_pay, "aff_card_pay": card_pay, "aff_bur_pay": bur_pay,
               "aff_oblig": oblig, "aff_dsr_ex": oblig / inc_m,
               "aff_dsr_in": (oblig + ann) / inc_m,
               "aff_pay_shock": np.log1p(np.clip(ann, 0, None)) - np.log1p(oblig),
               "aff_resid_pc": (inc_m - oblig - ann) / fam,
               "aff_rem_debt_inc": rem / (inc_m * 12.0),
               "aff_imp_share": np.where(oblig > 0, z("bur_imp") / oblig, np.nan),
               "aff_n_oblig": z("n_hc") + z("n_card") + z("n_bur"),
               "aff_hc_max_future": f["hc_max_future"].to_numpy(np.float64)}
    return pd.DataFrame(out, index=f.index)[NAMES].astype(np.float32)
