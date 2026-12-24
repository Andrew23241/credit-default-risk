"""Probabilistic person matching (Fellegi-Sunter record linkage) for the Kaggle-only track.

The same person can appear as several application rows (train and test). Rows carry no person id,
so pairs are scored on four channels, all built from durations or amounts (no calendar dates):
  key     age at ID issue (DAYS_BIRTH - DAYS_ID_PUBLISH) and age at registration
          (DAYS_BIRTH - DAYS_REGISTRATION): unchanged across one person's applications.
  direct  the later row's previous_application holds a contract that IS the earlier row's
          application: same gender, AMT_CREDIT, age in days at that decision = age at the earlier
          application; strong if goods price, weekday and hour also agree.
  prev    shared previous applications: (gender, AMT_APPLICATION, AMT_CREDIT, weekday, hour) at
          the same age in days of the applicant.
  bureau  shared bureau credits: (gender, AMT_CREDIT_SUM, CREDIT_TYPE) at the same age in days.
plus comparison-only fields (age at employment start / last phone change, lag bucket, education,
family status, children, occupation, region, EXT_SOURCE_1, income).

Non-match distribution: a DECOY copy of the table in which every person-anchored duration is moved
by delta days (the person "born delta days earlier"). Decoy candidates are produced by the same
blocking rules, so they are chance agreements only; they give (a) the non-match pattern
distribution inside the candidate set and (b) the expected number of false matches above any
posterior threshold (target-decoy estimate). Match distribution: EM with conditional independence
across fields (Fellegi & Sunter 1969; Winkler 1988), the non-match side held fixed.

Feature block (time-directed, Kaggle setting): for each row, its EARLIER partners (and same-day
duplicates) only; partner TARGET from a supplied label pool. Later partners are left out: hardly any
test row has one (they would raise OOF without a Kaggle counterpart).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW = "data/raw/"
PENSION = 365243
CAP = 60                     # key groups above this size need a second duration to agree
LAG_EDGES = [0, 30, 180, 365, 730, 3650]
A_COLS = ["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION", "DAYS_EMPLOYED",
          "DAYS_LAST_PHONE_CHANGE", "AMT_CREDIT", "AMT_GOODS_PRICE", "AMT_INCOME_TOTAL",
          "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
          "CNT_CHILDREN", "OCCUPATION_TYPE", "REGION_POPULATION_RELATIVE", "EXT_SOURCE_1"]
BLOCK_FIELDS = ["k1", "k2", "prev", "bur", "dir"]
OTHER_FIELDS = ["k3", "k4", "lag", "edu", "fam", "child", "occ", "reg", "ext1", "inc"]
FIELDS = BLOCK_FIELDS + OTHER_FIELDS


# ----------------------------------------------------------------------------- loading
def _hash(df):
    return pd.util.hash_pandas_object(df, index=False).to_numpy(np.uint64)


def load(raw=RAW, app=None, prev=None, bureau=None):
    """Returns dict of numpy-friendly tables (rows of `a` are positions 0..N-1)."""
    if app is None:
        tr = pd.read_csv(raw + "application_train.csv", usecols=A_COLS)
        te = pd.read_csv(raw + "application_test.csv", usecols=A_COLS)
        app = pd.concat([tr, te], ignore_index=True)
    a = pd.DataFrame({"id": app.SK_ID_CURR.to_numpy(np.int64)})
    a["g"] = pd.factorize(app.CODE_GENDER)[0]
    a["birth"] = app.DAYS_BIRTH.to_numpy(np.int64)
    a["k1"] = (app.DAYS_BIRTH - app.DAYS_ID_PUBLISH).astype(float)
    a["k2"] = (app.DAYS_BIRTH - app.DAYS_REGISTRATION).round().astype(float)
    a["k3"] = np.where(app.DAYS_EMPLOYED == PENSION, np.nan, app.DAYS_BIRTH - app.DAYS_EMPLOYED).astype(float)
    a["k4"] = (app.DAYS_BIRTH - app.DAYS_LAST_PHONE_CHANGE).astype(float)
    a["credit"] = app.AMT_CREDIT.to_numpy(float)
    a["goods"] = app.AMT_GOODS_PRICE.to_numpy(float)
    a["hour"] = app.HOUR_APPR_PROCESS_START.to_numpy(int)      # raw hour (direct channel)
    for c, s in [("wk", "WEEKDAY_APPR_PROCESS_START"), ("hr", "HOUR_APPR_PROCESS_START"), ("edu", "NAME_EDUCATION_TYPE"),
                 ("fam", "NAME_FAMILY_STATUS"), ("child", "CNT_CHILDREN"), ("occ", "OCCUPATION_TYPE"),
                 ("reg", "REGION_POPULATION_RELATIVE"), ("ext1", "EXT_SOURCE_1"), ("inc", "AMT_INCOME_TOTAL")]:
        a[c] = pd.factorize(app[s])[0]          # NaN -> -1
    pos = pd.Series(np.arange(len(a)), index=a.id)
    wk_codes = dict(zip(app.WEEKDAY_APPR_PROCESS_START, a.wk))
    if prev is None:
        prev = pd.read_csv(raw + "previous_application.csv",
                           usecols=["SK_ID_CURR", "DAYS_DECISION", "AMT_APPLICATION", "AMT_CREDIT", "AMT_GOODS_PRICE",
                                    "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START"])
    p = prev[prev.SK_ID_CURR.isin(pos.index)]
    r = pos.loc[p.SK_ID_CURR].to_numpy()
    age = p.DAYS_DECISION.to_numpy(np.int64) - a.birth.to_numpy()[r]
    fp = _hash(pd.DataFrame({"g": a.g.to_numpy()[r], "app": p.AMT_APPLICATION.round(1).to_numpy(),
                             "cr": p.AMT_CREDIT.round(1).to_numpy(), "wk": p.WEEKDAY_APPR_PROCESS_START.to_numpy(),
                             "hr": p.HOUR_APPR_PROCESS_START.to_numpy()}))
    hp = pd.DataFrame({"r": r, "fp": fp, "age": age}).drop_duplicates()
    ok = (p.AMT_CREDIT > 0).to_numpy()
    con = pd.DataFrame({"r": r[ok], "g": a.g.to_numpy()[r[ok]], "age": age[ok], "credit": p.AMT_CREDIT.to_numpy(float)[ok],
                        "goods": p.AMT_GOODS_PRICE.to_numpy(float)[ok],
                        "wk": p.WEEKDAY_APPR_PROCESS_START.map(wk_codes).fillna(-2).to_numpy(int)[ok],
                        "hr": p.HOUR_APPR_PROCESS_START.to_numpy(int)[ok]})
    if bureau is None:
        bureau = pd.read_csv(raw + "bureau.csv", usecols=["SK_ID_CURR", "DAYS_CREDIT", "AMT_CREDIT_SUM", "CREDIT_TYPE"])
    b = bureau[bureau.SK_ID_CURR.isin(pos.index) & (bureau.AMT_CREDIT_SUM > 0)]
    rb = pos.loc[b.SK_ID_CURR].to_numpy()
    hb = pd.DataFrame({"r": rb, "fp": _hash(pd.DataFrame({"g": a.g.to_numpy()[rb], "s": b.AMT_CREDIT_SUM.round(1).to_numpy(),
                                                          "t": b.CREDIT_TYPE.to_numpy()})),
                       "age": b.DAYS_CREDIT.to_numpy(np.int64) - a.birth.to_numpy()[rb]}).drop_duplicates()
    a["has_prev"] = np.isin(np.arange(len(a)), hp.r.unique())
    a["has_bur"] = np.isin(np.arange(len(a)), hb.r.unique())
    return {"a": a, "hp": hp, "hb": hb, "con": con}


# ----------------------------------------------------------------------------- candidates
def _shifted(t, delta):
    """View B: every person-anchored duration of the copy moved as if born `delta` days earlier."""
    a = t["a"].copy()
    a["birth"] = a.birth - delta
    for k in ("k1", "k2", "k3", "k4"):
        a[k] = a[k] - delta
    return {"a": a, "hp": t["hp"].assign(age=t["hp"].age + delta), "hb": t["hb"].assign(age=t["hb"].age + delta),
            "con": t["con"].assign(age=t["con"].age + delta)}


def _pairs(left, right, on):
    m = left.merge(right, on=on, suffixes=("_l", "_r"))
    return m[["r_l", "r_r"]].to_numpy(np.int64)


def _key_pairs(A, B, key, cap=CAP, left=None):
    """(g, key) join; groups larger than `cap` (sized on all of side A) also need k2/k3/k4 (or k1)
    to agree. `left`: optional boolean mask restricting the side-A rows (chunked decoys)."""
    a, b = A["a"], B["a"]
    la = a[["g", key]].assign(r=np.arange(len(a))).dropna()
    lb = b[["g", key]].assign(r=np.arange(len(b))).dropna()
    size = la.groupby(["g", key]).size().rename("n")
    na = la.join(size, on=["g", key]).n.to_numpy()
    nb = lb.join(size, on=["g", key]).n.fillna(0).to_numpy()
    if left is not None:
        keep = left[la.r.to_numpy()]
        la, na = la[keep], na[keep]
    out = [_pairs(la[na <= cap], lb[nb <= cap], ["g", key])]
    others = [k for k in ("k1", "k2", "k3", "k4") if k != key]
    ha, hb = la[na > cap].r.to_numpy(), lb[nb > cap].r.to_numpy()
    for k2 in others:
        xa = a.iloc[ha][["g", key, k2]].assign(r=ha).dropna()
        xb = b.iloc[hb][["g", key, k2]].assign(r=hb).dropna()
        out.append(_pairs(xa, xb, ["g", key, k2]))
    return np.concatenate(out)


def _shared(HA, HB):
    m = HA.merge(HB, on=["fp", "age"], suffixes=("_l", "_r"))
    return m.groupby(["r_l", "r_r"]).size().rename("n").reset_index()


def _direct(conA, aB):
    """Contracts of side-A rows that are side-B applications: (later = A row, earlier = B row, level)."""
    app = pd.DataFrame({"r": np.arange(len(aB)), "g": aB.g.to_numpy(), "age": -aB.birth.to_numpy(),
                        "credit": aB.credit.to_numpy(), "goods": aB.goods.to_numpy(), "wk": aB.wk.to_numpy(),
                        "hr": aB.hour.to_numpy()})
    m = conA.merge(app, on=["g", "age", "credit"], suffixes=("_l", "_r"))
    strong = np.isclose(m.goods_l, m.goods_r) & (m.wk_l == m.wk_r) & (m.hr_l == m.hr_r)
    d = pd.DataFrame({"r_l": m.r_l.to_numpy(), "r_r": m.r_r.to_numpy(), "lvl": np.where(strong, 2, 1)})
    return d.groupby(["r_l", "r_r"]).lvl.max().reset_index()


def candidates(t, delta=0, cap=CAP, left=None):
    """Candidate pairs (l from A, r from view B) with channel evidence. delta = 0: unordered, l < r.
    `left` (decoys only): boolean mask over side-A rows; every ordered decoy pair has one left row,
    so chunks over `left` partition the decoy exactly."""
    same = delta == 0
    assert left is None or not same
    B = t if same else _shifted(t, delta)

    def lf(df, col="r"):
        return df if left is None else df[left[df[col].to_numpy()]]

    key = np.concatenate([_key_pairs(t, B, "k1", cap, left), _key_pairs(t, B, "k2", cap, left)])
    sp, sb = _shared(lf(t["hp"]), B["hp"]), _shared(lf(t["hb"]), B["hb"])
    d1 = _direct(lf(t["con"]), B["a"])
    # unordered real pairs: one join covers both directions; ordered decoy pairs need both
    d2 = d1.iloc[:0] if same else lf(_direct(B["con"], t["a"]).rename(columns={"r_l": "r_r", "r_r": "r_l"}), "r_l")
    parts = [pd.DataFrame({"r_l": key[:, 0], "r_r": key[:, 1]}), sp[["r_l", "r_r"]], sb[["r_l", "r_r"]],
             d1[["r_l", "r_r"]], d2[["r_l", "r_r"]]]
    c = pd.concat(parts, ignore_index=True)

    def norm(df):
        if same:
            lo, hi = np.minimum(df.r_l, df.r_r), np.maximum(df.r_l, df.r_r)
            df = df.assign(r_l=lo, r_r=hi)
            df = df[df.r_l != df.r_r]
        else:
            df = df[df.r_l != df.r_r]
        return df

    c = norm(c).drop_duplicates(["r_l", "r_r"]).reset_index(drop=True)
    sp, sb = norm(sp).groupby(["r_l", "r_r"]).n.max(), norm(sb).groupby(["r_l", "r_r"]).n.max()
    dd = norm(pd.concat([d1, d2], ignore_index=True)).groupby(["r_l", "r_r"]).lvl.max()
    ix = pd.MultiIndex.from_arrays([c.r_l, c.r_r])
    c["n_prev"] = sp.reindex(ix).fillna(0).to_numpy(int)
    c["n_bur"] = sb.reindex(ix).fillna(0).to_numpy(int)
    c["dir"] = dd.reindex(ix).fillna(0).to_numpy(int)
    return compare(c, t["a"], B["a"])


def _eq(x, y, na=None):
    out = (x == y).astype(np.int8)
    if na is not None:
        out[na] = 2
    return out


def compare(c, aA, aB):
    """Comparison vector (small-int levels; the last level of a field means 'not observed')."""
    l, r = c.r_l.to_numpy(), c.r_r.to_numpy()
    A = {k: aA[k].to_numpy() for k in aA.columns}
    B = {k: aB[k].to_numpy() for k in aB.columns}
    f = pd.DataFrame({"r_l": l, "r_r": r})
    f["k1"] = (A["k1"][l] == B["k1"][r]).astype(np.int8)
    f["k2"] = (A["k2"][l] == B["k2"][r]).astype(np.int8)
    for k in ("k3", "k4"):
        f[k] = _eq(A[k][l], B[k][r], np.isnan(A[k][l]) | np.isnan(B[k][r]))
    hp = A["has_prev"][l] & B["has_prev"][r]
    hb = A["has_bur"][l] & B["has_bur"][r]
    f["prev"] = np.where(hp, np.minimum(c.n_prev.to_numpy(), 2), 3).astype(np.int8)
    f["bur"] = np.where(hb, np.minimum(c.n_bur.to_numpy(), 2), 3).astype(np.int8)
    f["dir"] = np.where(A["has_prev"][l] | B["has_prev"][r], c.dir.to_numpy(), 3).astype(np.int8)
    lag = A["birth"][l] - B["birth"][r]          # > 0: r applied later (older at application)
    f["lag_signed"] = lag
    f["lag"] = np.searchsorted(LAG_EDGES, np.abs(lag), side="left").astype(np.int8)
    for k in ("edu", "fam", "child", "reg", "inc"):
        f[k] = (A[k][l] == B[k][r]).astype(np.int8)
    for k in ("occ", "ext1"):
        f[k] = _eq(A[k][l], B[k][r], (A[k][l] < 0) | (B[k][r] < 0))
    return f


# ----------------------------------------------------------------------------- Fellegi-Sunter
N_LEVELS = {"k1": 2, "k2": 2, "k3": 3, "k4": 3, "prev": 4, "bur": 4, "dir": 4, "lag": len(LAG_EDGES) + 1,
            "edu": 2, "fam": 2, "child": 2, "occ": 3, "reg": 2, "ext1": 3, "inc": 2}


def _patterns(f):
    """Pattern counts; `f` is either one row per pair or already counts (column n)."""
    if "n" in f.columns:
        return f.groupby(FIELDS, sort=False).n.sum().reset_index()
    return f.groupby(FIELDS, sort=False).size().rename("n").reset_index()


def decoy_patterns(t, deltas, chunks=4, cap=CAP):
    """Decoy comparison-pattern counts, built in `chunks` left-row chunks per delta (low memory)."""
    import gc
    out = []
    r = np.arange(len(t["a"]))
    for d in deltas:
        for c in range(chunks):
            f = candidates(t, d, cap, left=(r % chunks) == c)
            out.append(_patterns(f))
            del f
            gc.collect()
    return _patterns(pd.concat(out, ignore_index=True))


def fit_fs(real, decoy, decoy_scale, n_iter=1000, tol=1e-10, smooth=0.5, pi0=0.003):
    """EM for the match distribution m (product over fields) and the match share pi; the
    non-match distribution u is the decoy's: joint over the blocking fields times the product of
    the other fields' marginals. (The decoy COUNT is too coarse to fix pi: matches are ~0.3 % of
    candidates and the decoy over-counts chance agreements by about that much; it is reported as
    pi_decoy.)"""
    P = _patterns(real)
    D = _patterns(decoy)
    nd = D.n.sum() * decoy_scale
    pi_decoy = float(1 - nd / P.n.sum())
    pi = pi0
    ub = D.groupby(BLOCK_FIELDS).n.sum()
    kb = ub.reindex(pd.MultiIndex.from_frame(P[BLOCK_FIELDS])).fillna(0).to_numpy()
    nb_levels = int(np.prod([N_LEVELS[k] for k in BLOCK_FIELDS]))
    log_u = np.log((kb + smooth) / (ub.sum() + smooth * nb_levels))
    u_marg = {}
    for k in OTHER_FIELDS:
        cnt = D.groupby(k).n.sum().reindex(range(N_LEVELS[k])).fillna(0).to_numpy()
        u_marg[k] = (cnt + smooth) / (cnt.sum() + smooth * N_LEVELS[k])
        log_u = log_u + np.log(u_marg[k][P[k].to_numpy()])
    lv = {k: P[k].to_numpy() for k in FIELDS}
    m = {}
    for k in FIELDS:                                 # start: agreement likely, NA as observed
        p0 = np.full(N_LEVELS[k], 1.0)
        if k in ("k1", "k2", "edu", "fam", "child", "reg", "inc"):
            p0[1] = 9.0
        if k in ("k3", "k4", "occ", "ext1"):
            p0[1] = 9.0
        if k in ("prev", "bur", "dir"):
            p0[2] = 9.0
        if k == "lag":
            p0[1:4] = 9.0
        m[k] = p0 / p0.sum()
    n = P.n.to_numpy(float)
    prev_ll = -np.inf
    for it in range(n_iter):
        log_m = sum(np.log(m[k][lv[k]]) for k in FIELDS)
        a1 = np.log(pi) + log_m
        a0 = np.log(1 - pi) + log_u
        mx = np.maximum(a1, a0)
        ll = float((n * (mx + np.log(np.exp(a1 - mx) + np.exp(a0 - mx)))).sum())
        w = 1 / (1 + np.exp(a0 - a1))
        pi = float(np.clip((n * w).sum() / n.sum(), 1e-7, 0.5))
        for k in FIELDS:
            cnt = np.bincount(lv[k], weights=n * w, minlength=N_LEVELS[k])
            m[k] = (cnt + 1e-3) / (cnt.sum() + 1e-3 * N_LEVELS[k])
        if abs(ll - prev_ll) < tol * abs(ll):
            break
        prev_ll = ll
    model = {"m": m, "u_block": ub, "u_marg": u_marg, "pi": pi, "pi_decoy": pi_decoy, "smooth": smooth,
             "nb_levels": nb_levels, "iters": it + 1, "loglik": ll}
    return model


def posterior(model, f):
    lv = {k: f[k].to_numpy() for k in FIELDS}
    ub = model["u_block"]
    kb = ub.reindex(pd.MultiIndex.from_frame(f[BLOCK_FIELDS])).fillna(0).to_numpy()
    log_u = np.log((kb + model["smooth"]) / (ub.sum() + model["smooth"] * model["nb_levels"]))
    for k in OTHER_FIELDS:
        log_u = log_u + np.log(model["u_marg"][k][lv[k]])
    log_m = sum(np.log(model["m"][k][lv[k]]) for k in FIELDS)
    pi = model["pi"]
    return 1 / (1 + np.exp(np.log(1 - pi) + log_u - np.log(pi) - log_m))


# ----------------------------------------------------------------------------- features
PM_NAMES = ["pm_n", "pm_wmax", "pm_lag_near", "pm_dup", "pm_y", "pm_yw", "pm_y_near", "pm_y_near_lag",
            "pm_y_short", "pm_y_long"]


def directed(pairs):
    """pairs: ids (id_l, id_r), w, lag_signed (birth_l - birth_r; > 0: r later). Returns rows
    (tgt = later row, src = earlier partner, w, lag >= 0); same-day pairs in both directions."""
    lag = pairs.lag_signed.to_numpy()
    l, r, w = pairs.id_l.to_numpy(), pairs.id_r.to_numpy(), pairs.w.to_numpy()
    z = lag == 0
    # lag > 0: r is later (target), l earlier (source); lag < 0: the reverse; lag = 0: both ways
    tgt = np.concatenate([np.where(lag > 0, r, l), r[z]])
    src = np.concatenate([np.where(lag > 0, l, r), l[z]])
    return pd.DataFrame({"tgt": tgt, "src": src, "w": np.concatenate([w, w[z]]),
                         "lag": np.concatenate([np.abs(lag), np.abs(lag[z])])})


def features(d, y_pool, min_w=0.5):
    """d from directed(); y_pool: Series TARGET indexed by SK_ID_CURR (labels allowed here).
    A row's own label never enters its features (src != tgt by construction)."""
    f = pd.DataFrame(index=pd.Index(d.tgt.unique(), name="SK_ID_CURR"))
    g = d.groupby("tgt")
    f["pm_n"] = g.w.sum()
    f["pm_wmax"] = g.w.max()
    s = d[(d.w >= min_w) & (d.lag > 0)]
    f["pm_lag_near"] = s.groupby("tgt").lag.min()
    f["pm_dup"] = d[d.lag == 0].groupby("tgt").w.sum()
    f["pm_dup"] = f.pm_dup.fillna(0)
    q = d.assign(y=d.src.map(y_pool)).dropna(subset=["y"])
    q = q.assign(wy=q.w * q.y)
    gq = q.groupby("tgt")
    f["pm_yw"] = gq.w.sum()
    f["pm_y"] = gq.wy.sum() / f.pm_yw
    near = q[q.w >= min_w].sort_values(["tgt", "lag", "w"], ascending=[True, True, False]).drop_duplicates("tgt").set_index("tgt")
    f["pm_y_near"] = near.y
    f["pm_y_near_lag"] = near.lag
    for name, mk in (("pm_y_short", q.lag <= 180), ("pm_y_long", q.lag > 180)):
        h = q[mk].groupby("tgt")
        f[name] = h.wy.sum() / h.w.sum()
    f["pm_yw"] = f.pm_yw.fillna(0)
    return f[PM_NAMES]
