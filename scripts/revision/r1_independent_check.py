"""R1 independent check: recomputes every field of tables/external_per_source.csv from the saved fold predictions.

Written by the R1 verification reviewer on 2026-12-25, after the R1 run, and committed unchanged apart from paths
and the TL2 block (merged from the reviewer's TL2 check). It does NOT import scripts/revision/r1_external_ablation.py
or src.metrics: own midrank AUROC (Mann-Whitney), own paired DeLong (Sun & Xu 2014), own Holm, own labels from the
config's labels section. The TL2 mask is rebuilt from the raw CSVs (cash loans with any bureau record that has
bureau_balance rows) and compared with scripts.push.analyze_gap.covariates and results/push/analysis/tl2_mask.npz;
the independent mask is the one used. Read-only on everything except its output directory.

Run (about 2-3 min):
  .venv/Scripts/python.exe -B -W ignore scripts/revision/r1_independent_check.py > results/revision/r1_followup/independent/check.log 2>&1
Outputs (results/revision/r1_followup/independent/): tl2_check.json, recomputed_rows.csv, comparison_all_fields.csv,
extras.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from scipy.stats import t as tdist

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "revision" / "r1_followup" / "independent"
OUT.mkdir(parents=True, exist_ok=True)
EXT = REPO / "results" / "external_v2"
RAW = REPO / "data" / "raw"

cfg = yaml.safe_load((REPO / "configs" / "external_equivalence.yaml").read_text(encoding="utf-8"))
DELTA = float(cfg["margin"]["delta_auroc"])
ALPHA = float(cfg["margin"]["alpha"])
SEEDS = [int(s) for s in cfg["learner_main"]["seeds"]]
ARMS = {k: list(v) for k, v in cfg["arms"].items() if k != "notes"}
ARM_ORDER = ["B_legacy", "B_rebuilt", "C_legacy", "C_rebuilt", "All_legacy", "All_rebuilt"]
assert set(ARM_ORDER) | {"I"} == set(ARMS), ARMS.keys()
print("config: delta", DELTA, "alpha", ALPHA, "seeds", SEEDS)


# ------------------------------------------------------------------ own statistics
def midrank(x):
    """1-based midranks, vectorised (tie groups share the mean of their ranks)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    new = np.empty(n, dtype=bool)
    new[0] = True
    new[1:] = xs[1:] != xs[:-1]
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], n)
    avg = 0.5 * (starts + 1 + ends)
    r = np.empty(n, dtype=np.float64)
    r[order] = np.repeat(avg, ends - starts)
    return r


def placements(y, s):
    """Structural components: per positive P(neg < pos)+.5P(tie); per negative P(pos > neg)+.5P(tie)."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    pos, neg = s[y], s[~y]
    m, n = pos.size, neg.size
    tz = midrank(np.concatenate([pos, neg]))
    v_pos = (tz[:m] - midrank(pos)) / n
    v_neg = 1.0 - (tz[m:] - midrank(neg)) / m
    return v_pos, v_neg


def auc_mw(y, s):
    """AUROC = Mann-Whitney U / (m n) with midranks."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    m = int(y.sum())
    n = y.size - m
    r = midrank(s)
    return float((r[y].sum() - m * (m + 1) / 2.0) / (m * float(n)))


def delong(y, a, b):
    """Paired DeLong for AUC(a) - AUC(b)."""
    pa, na = placements(y, a)
    pb, nb = placements(y, b)
    m, n = pa.size, na.size
    auc_a, auc_b = float(pa.mean()), float(pb.mean())
    d = auc_a - auc_b
    var = np.var(pa - pb, ddof=1) / m + np.var(na - nb, ddof=1) / n
    se = float(math.sqrt(var))
    z = d / se
    p = float(2.0 * norm.sf(abs(z)))
    z95, z90 = float(norm.ppf(0.975)), float(norm.ppf(0.95))
    p_tost = float(max(norm.sf((d + DELTA) / se), norm.cdf((d - DELTA) / se)))
    return {"auc_a": auc_a, "auc_b": auc_b, "delta": d, "se": se, "p": p,
            "ci95": (d - z95 * se, d + z95 * se), "ci90": (d - z90 * se, d + z90 * se), "p_tost": p_tost}


def holm(p, m):
    p = np.asarray(p, dtype=np.float64)
    assert m >= p.size
    order = np.argsort(p, kind="mergesort")
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def t_ci(x, level):
    x = np.asarray(x, dtype=np.float64)
    k = x.size
    h = tdist.ppf(0.5 + level / 2.0, k - 1) * x.std(ddof=1) / math.sqrt(k)
    return float(x.mean() - h), float(x.mean() + h)


# ------------------------------------------------------------------ data
ids = np.load(EXT / "ids.npy")
y = np.load(EXT / "y.npy").astype(np.int64)
N = y.size
preds, fold_of, seen = {}, np.zeros(N, np.int64), np.zeros(N, np.int64)
for k in range(1, 6):
    z = np.load(EXT / f"fold{k}_preds.npz")
    va = z["valid_idx"]
    fold_of[va] = k
    seen[va] += 1
    for key in z.files:
        if key == "valid_idx":
            continue
        preds.setdefault(key, np.full(N, np.nan))[va] = z[key]
assert (seen == 1).all(), "every row exactly once over the 5 folds"
for key, v in preds.items():
    assert np.isfinite(v).all(), key
print("rows", N, "positives", int(y.sum()), "keys", len(preds))

# TL2: independent rebuild from the raw CSVs, compared with covariates() and the saved npz
t0 = time.time()
app = pd.read_csv(RAW / "application_train.csv", usecols=["SK_ID_CURR", "NAME_CONTRACT_TYPE"]).set_index("SK_ID_CURR")
assert app.index.is_unique
cash_mine = (app.loc[ids, "NAME_CONTRACT_TYPE"] == "Cash loans").to_numpy()
bur = pd.read_csv(RAW / "bureau.csv", usecols=["SK_ID_CURR", "SK_ID_BUREAU"])
bb_bureau_ids = pd.read_csv(RAW / "bureau_balance.csv", usecols=["SK_ID_BUREAU"])["SK_ID_BUREAU"].unique()
curr_with_bb = np.unique(bur.loc[bur["SK_ID_BUREAU"].isin(bb_bureau_ids), "SK_ID_CURR"].to_numpy())
bb_mine = np.isin(ids, curr_with_bb)
TL2 = cash_mine & bb_mine
print(f"TL2 independent: cash {cash_mine.sum()} bb {bb_mine.sum()} tl2 {TL2.sum()} ({time.time() - t0:.1f}s)", flush=True)
sys.path.insert(0, str(REPO))
from scripts.push.analyze_gap import covariates  # noqa: E402

_meta = json.loads((REPO / "results" / "push" / "cache" / "meta.json").read_text(encoding="utf-8"))
_cov, _, _ = covariates(ids, np.asarray(_meta["test_ids"]))
tl2_cov = _cov["cash"].to_numpy() & _cov["bb"].to_numpy()
_z = np.load(REPO / "results" / "push" / "analysis" / "tl2_mask.npz")
_s = pd.Series(_z["tl2"], index=_z["ids"])
assert _s.index.is_unique
tl2_npz = np.asarray(_s.reindex(ids).to_numpy(), bool)
tl2_res = {"n_tl2_independent": int(TL2.sum()), "n_tl2_covariates": int(tl2_cov.sum()), "n_tl2_npz": int(tl2_npz.sum()),
           "independent_eq_covariates": bool((TL2 == tl2_cov).all()), "independent_eq_npz": bool((TL2 == tl2_npz).all()),
           "covariates_eq_npz": bool((tl2_cov == tl2_npz).all()), "n_cash": int(cash_mine.sum()),
           "n_bb": int(bb_mine.sum()), "cash_eq_cov": bool((cash_mine == _cov["cash"].to_numpy()).all()),
           "bb_eq_cov": bool((bb_mine == _cov["bb"].to_numpy()).all())}
print(json.dumps(tl2_res, indent=1))
(OUT / "tl2_check.json").write_text(json.dumps(tl2_res, indent=1), encoding="utf-8")
print("TL2 rows", int(TL2.sum()))

meta = json.loads((REPO / "results" / "push" / "cache" / "meta.json").read_text(encoding="utf-8"))
train_ids = np.asarray(meta["train_ids"], dtype=np.int64)


def stack_scores(name):
    zz = np.load(REPO / "results" / "push" / "stack" / name / "oof_combiners.npz")
    s = pd.Series(np.asarray(zz["c_lr"], dtype=np.float64), index=train_ids[np.asarray(zz["rows"])])
    assert s.index.is_unique
    out = s.reindex(ids).to_numpy()
    assert np.isfinite(out).all(), name
    return out


STK = {n: stack_scores(n) for n in ("st7", "st7ctl", "st7x2add", "st7x2rep")}


def fold_mean(p):
    return float(np.mean([auc_mw(y[fold_of == k], p[fold_of == k]) for k in range(1, 6)]))


# ------------------------------------------------------------------ arm rows
auc = {a: {s: auc_mw(y, preds[f"{a}|{s}"]) for s in SEEDS} for a in ARMS}
fm = {a: {s: fold_mean(preds[f"{a}|{s}"]) for s in SEEDS} for a in ARMS}
pbar = {a: np.mean(np.vstack([preds[f"{a}|{s}"] for s in SEEDS]), axis=0) for a in ARMS}
tl2_seedmean = {a: float(np.mean([auc_mw(y[TL2], preds[f"{a}|{s}"][TL2]) for s in SEEDS])) for a in ARMS}
fm_pbar = {a: fold_mean(pbar[a]) for a in ARMS}

recs = []
for a in ARM_ORDER:
    dl = delong(y, pbar[a], pbar["I"])
    dt = delong(y[TL2], pbar[a][TL2], pbar["I"][TL2])
    dlt = np.array([auc[a][s] - auc["I"][s] for s in SEEDS])
    s95, s90 = t_ci(dlt, 0.95), t_ci(dlt, 0.90)
    recs.append({
        "key": f"{a} vs I", "family": "arms", "n_rows": N, "n_seeds": len(SEEDS), "n_raw_external": len(ARMS[a]),
        "auroc_mean": float(np.mean([auc[a][s] for s in SEEDS])),
        "auroc_seed_sd": float(np.std([auc[a][s] for s in SEEDS], ddof=1)),
        "auroc_ref_mean": float(np.mean([auc["I"][s] for s in SEEDS])),
        "auroc_ref_seed_sd": float(np.std([auc["I"][s] for s in SEEDS], ddof=1)),
        "auroc_foldmean": float(np.mean([fm[a][s] for s in SEEDS])),
        "auroc_foldmean_ref": float(np.mean([fm["I"][s] for s in SEEDS])),
        "delta_foldmean": float(np.mean([fm[a][s] - fm["I"][s] for s in SEEDS])),
        "delta_seed_mean": float(dlt.mean()), "delta_seed_sd": float(dlt.std(ddof=1)),
        "seed_ci95_low": s95[0], "seed_ci95_high": s95[1], "seed_ci90_low": s90[0], "seed_ci90_high": s90[1],
        "delong_auroc": dl["auc_a"], "delong_auroc_ref": dl["auc_b"], "delong_delta": dl["delta"],
        "delong_se": dl["se"], "delong_ci95_low": dl["ci95"][0], "delong_ci95_high": dl["ci95"][1],
        "delong_ci90_low": dl["ci90"][0], "delong_ci90_high": dl["ci90"][1], "delong_p": dl["p"],
        "p_tost": dl["p_tost"], "tl2_auroc": dt["auc_a"], "tl2_auroc_ref": dt["auc_b"], "tl2_delta": dt["delta"],
        "tl2_p": dt["p"],
        # alternates (not table columns): for diagnosis only
        "_tl2_auroc_seedmean": tl2_seedmean[a], "_tl2_auroc_ref_seedmean": tl2_seedmean["I"],
        "_foldmean_of_pbar": fm_pbar[a], "_foldmean_of_pbar_ref": fm_pbar["I"],
    })

# ------------------------------------------------------------------ single-run rows
SINGLES = [  # key, family, arm-score, ref-score, n_raw_external
    ("woe_a|All_rebuilt vs woe|I", "learners", preds["woe_a|All_rebuilt"], preds["woe|I"], len(ARMS["All_rebuilt"])),
    ("woe_b|All_rebuilt vs woe|I", "learners", preds["woe_b|All_rebuilt"], preds["woe|I"], len(ARMS["All_rebuilt"])),
    ("logistic|All_rebuilt vs logistic|I", "learners", preds["logistic|All_rebuilt"], preds["logistic|I"],
     len(ARMS["All_rebuilt"])),
    ("u1|All_rebuilt vs u1|I", "learners", preds["u1|All_rebuilt"], preds["u1|I"], len(ARMS["All_rebuilt"])),
    ("st7x2rep vs st7", "learners", STK["st7x2rep"], STK["st7"], len(ARMS["All_rebuilt"])),
    ("st7x2add vs st7ctl", "learners", STK["st7x2add"], STK["st7ctl"], len(ARMS["All_rebuilt"])),
    ("st7x2add vs st7", "descriptive", STK["st7x2add"], STK["st7"], len(ARMS["All_rebuilt"])),
    ("st7ctl vs st7", "descriptive", STK["st7ctl"], STK["st7"], 0),
]
nan = float("nan")
for key, fam, pa, pr, nre in SINGLES:
    dl = delong(y, pa, pr)
    dt = delong(y[TL2], pa[TL2], pr[TL2])
    fa, fr = fold_mean(pa), fold_mean(pr)
    recs.append({
        "key": key, "family": fam, "n_rows": N, "n_seeds": 1, "n_raw_external": nre,
        "auroc_mean": auc_mw(y, pa), "auroc_seed_sd": nan, "auroc_ref_mean": auc_mw(y, pr), "auroc_ref_seed_sd": nan,
        "auroc_foldmean": fa, "auroc_foldmean_ref": fr, "delta_foldmean": fa - fr,
        "delta_seed_mean": nan, "delta_seed_sd": nan,
        "seed_ci95_low": nan, "seed_ci95_high": nan, "seed_ci90_low": nan, "seed_ci90_high": nan,
        "delong_auroc": dl["auc_a"], "delong_auroc_ref": dl["auc_b"], "delong_delta": dl["delta"],
        "delong_se": dl["se"], "delong_ci95_low": dl["ci95"][0], "delong_ci95_high": dl["ci95"][1],
        "delong_ci90_low": dl["ci90"][0], "delong_ci90_high": dl["ci90"][1], "delong_p": dl["p"],
        "p_tost": dl["p_tost"], "tl2_auroc": dt["auc_a"], "tl2_auroc_ref": dt["auc_b"], "tl2_delta": dt["delta"],
        "tl2_p": dt["p"],
    })

# ------------------------------------------------------------------ Holm (m = 6 per tested family) and labels
for fam in ("arms", "learners"):
    sub = [r for r in recs if r["family"] == fam]
    assert len(sub) == 6, (fam, len(sub))
    for r, h in zip(sub, holm([r["delong_p"] for r in sub], 6)):
        r["holm_m"], r["holm_p"] = 6, float(h)
for r in recs:
    if r["family"] == "descriptive":
        r["holm_m"], r["holm_p"], r["label"] = 0, nan, "descriptive"
    else:
        ci90_in = (r["delong_ci90_low"] > -DELTA) and (r["delong_ci90_high"] < DELTA)
        eq = r["p_tost"] < ALPHA
        r["_eq_via_ci90_matches_ptost"] = bool(ci90_in == eq)
        sig = r["holm_p"] < 0.05
        lab = ("helps" if r["delong_delta"] > 0 else "hurts") if sig else None
        if lab and eq:
            lab = lab + ", < delta"
        r["label"] = lab or ("equivalent" if eq else "inconclusive")
    if r["n_seeds"] > 1:
        seed_in = (r["seed_ci90_low"] > -DELTA) and (r["seed_ci90_high"] < DELTA)
        dl_in = (r["delong_ci90_low"] > -DELTA) and (r["delong_ci90_high"] < DELTA)
        r["seed_check"] = "seed-unstable" if (dl_in and not seed_in) else "ok"

mine = pd.DataFrame(recs)
mine.to_csv(OUT / "recomputed_rows.csv", index=False)

# ------------------------------------------------------------------ compare with the table
tab = pd.read_csv(REPO / "tables" / "external_per_source.csv", float_precision="round_trip")
assert len(tab) == 14
ROW_MAP = []  # table row index -> my key, by the table's arm/reference/learner text
for i, r in tab.iterrows():
    L = r["learner"]
    if L.startswith("LightGBM default"):
        assert r["reference"] == "I"
        k = f"{r['arm']} vs I"
    elif L.startswith("WoE scorecard (a)"):
        k = "woe_a|All_rebuilt vs woe|I"
    elif L.startswith("WoE scorecard (b)"):
        k = "woe_b|All_rebuilt vs woe|I"
    elif L.startswith("Logistic"):
        k = "logistic|All_rebuilt vs logistic|I"
    elif L.startswith("U1"):
        k = "u1|All_rebuilt vs u1|I"
    elif "replaced" in L:
        k = "st7x2rep vs st7"
    elif "control member)" in L and r["reference"] == "st7ctl":
        k = "st7x2add vs st7ctl"
    elif "raw" in L and r["reference"] == "st7":
        k = "st7x2add vs st7"
    elif "st7ctl vs st7" in L:
        k = "st7ctl vs st7"
    else:
        raise ValueError(L)
    ROW_MAP.append(k)
assert len(set(ROW_MAP)) == 14

INT_FIELDS = ["n_rows", "n_seeds", "n_raw_external", "holm_m"]
P_FIELDS = ["delong_p", "p_tost", "holm_p", "tl2_p"]
ABS_FIELDS = ["auroc_mean", "auroc_seed_sd", "auroc_ref_mean", "auroc_ref_seed_sd", "auroc_foldmean",
              "auroc_foldmean_ref", "delta_foldmean", "delta_seed_mean", "delta_seed_sd", "seed_ci95_low",
              "seed_ci95_high", "seed_ci90_low", "seed_ci90_high", "delong_auroc", "delong_auroc_ref",
              "delong_delta", "delong_se", "delong_ci95_low", "delong_ci95_high", "delong_ci90_low",
              "delong_ci90_high", "tl2_auroc", "tl2_auroc_ref", "tl2_delta"]
TEXT_FIELDS = ["label", "seed_check"]
by_key = {r["key"]: r for r in recs}
SEED_CHECK_SINGLE = {"woe_a|All_rebuilt vs woe|I": "single run (selection: seed-42 gain)",
                     "woe_b|All_rebuilt vs woe|I": "single run (selection: seed-42 gain)"}

cmp_rows = []
for i, k in enumerate(ROW_MAP):
    t, mrow = tab.iloc[i], by_key[k]
    for f in INT_FIELDS + ABS_FIELDS + P_FIELDS + TEXT_FIELDS:
        tv = t[f]
        mv = mrow.get(f, None)
        if f == "seed_check" and mrow["n_seeds"] == 1:
            mv = SEED_CHECK_SINGLE.get(k, "single run")
            kind = "text (fixed text for single runs)"
        if f in INT_FIELDS:
            kind = "int exact"
            ok = int(tv) == int(mv)
            ad = abs(float(tv) - float(mv))
            rd = nan
        elif f in TEXT_FIELDS:
            kind = kind if (f == "seed_check" and mrow["n_seeds"] == 1) else "text"
            ok = str(tv) == str(mv)
            ad = rd = nan
        else:
            tvf, mvf = float(tv), float(mv)
            if math.isnan(tvf) or math.isnan(mvf):
                ok = math.isnan(tvf) and math.isnan(mvf)
                ad = rd = nan
                kind = "nan expected" if math.isnan(mvf) else ("abs<=1e-9" if f in ABS_FIELDS else "rel<=1e-6")
            else:
                ad = abs(tvf - mvf)
                den = max(abs(tvf), abs(mvf))
                rd = ad / den if den > 0 else 0.0
                if f in ABS_FIELDS:
                    kind = "abs<=1e-9"
                    ok = ad <= 1e-9
                else:
                    if min(abs(tvf), abs(mvf)) > 1e-300:
                        kind = "rel<=1e-6"
                        ok = rd <= 1e-6
                    else:
                        kind = "p<=1e-300 (abs)"
                        ok = ad <= 1e-300
        cmp_rows.append({"table_row": i, "row": k, "field": f, "table": tv, "mine": mv, "abs_diff": ad,
                         "rel_diff": rd, "rule": kind, "agree": bool(ok)})
cmp = pd.DataFrame(cmp_rows)
cmp.to_csv(OUT / "comparison_all_fields.csv", index=False)
print("fields compared:", len(cmp), " disagreements:", int((~cmp.agree).sum()))
num = cmp[cmp.rule.isin(["abs<=1e-9"])]
print("max abs diff over abs-rule fields:", float(num.abs_diff.max()))
pv = cmp[cmp.rule.isin(["rel<=1e-6"])]
print("max rel diff over p-value fields:", float(pv.rel_diff.max()))
print(cmp[~cmp.agree].to_string())

# per-field summary of max diffs
summ = cmp.groupby("field").agg(n=("agree", "size"), n_agree=("agree", "sum"), max_abs=("abs_diff", "max"),
                                max_rel=("rel_diff", "max"))
print(summ.to_string())

# ------------------------------------------------------------------ extras
extras = {}
# per-seed AUROC and fold-mean AUROC in summary.json
sj = json.loads((EXT / "summary.json").read_text(encoding="utf-8"))
mx_seed = max(abs(sj["auroc_per_seed"][a][str(s)] - auc[a][s]) for a in ARMS for s in SEEDS)
mx_fm = max(abs(sj["fold_mean_auroc_per_seed"][a][str(s)] - fm[a][s]) for a in ARMS for s in SEEDS)
extras["summary_auroc_per_seed_max_abs_diff"] = mx_seed
extras["summary_fold_mean_auroc_per_seed_max_abs_diff"] = mx_fm
extras["n_tl2"] = int(TL2.sum())
extras["summary_n_tl2"] = sj["n_tl2"]
# alternate TL2 / fold-mean definitions for the arm rows (diagnostic)
alt = []
for i, k in enumerate(ROW_MAP[:6]):
    r = by_key[k]
    alt.append({"row": k,
                "tl2_auroc_table_minus_seedavgpred": float(tab.iloc[i]["tl2_auroc"]) - r["tl2_auroc"],
                "tl2_auroc_table_minus_meanofseedTL2": float(tab.iloc[i]["tl2_auroc"]) - r["_tl2_auroc_seedmean"],
                "foldmean_table_minus_meanofseed": float(tab.iloc[i]["auroc_foldmean"]) - r["auroc_foldmean"],
                "foldmean_table_minus_foldmean_of_pbar": float(tab.iloc[i]["auroc_foldmean"]) - r["_foldmean_of_pbar"]})
extras["alt_definitions_arm_rows"] = alt
# z90 sensitivity: literal 1.6449 and 1.645 instead of norm.ppf(0.95)
z90 = float(norm.ppf(0.95))
sens = {}
for zlit in (1.6449, 1.645):
    mxd = 0.0
    for i, k in enumerate(ROW_MAP):
        r = by_key[k]
        lo = r["delong_delta"] - zlit * r["delong_se"]
        mxd = max(mxd, abs(lo - float(tab.iloc[i]["delong_ci90_low"])))
    sens[str(zlit)] = mxd
extras["z90_exact"] = z90
extras["ci90_low_maxabsdiff_if_literal_z"] = sens
# AUROC cross-check against sklearn (third-party) for every per-seed AUROC
from sklearn.metrics import roc_auc_score  # noqa: E402
extras["own_auc_vs_sklearn_max_abs"] = max(
    max(abs(roc_auc_score(y, preds[f"{a}|{s}"]) - auc[a][s]) for a in ARMS for s in SEEDS),
    max(abs(roc_auc_score(y, v) - auc_mw(y, v)) for v in list(STK.values()) +
        [preds[x] for x in ("woe_a|All_rebuilt", "woe_b|All_rebuilt", "woe|I", "logistic|I",
                            "logistic|All_rebuilt", "u1|I", "u1|All_rebuilt")]))
# the ci90 / p_tost equivalence used by the labels
extras["eq_ci90_vs_ptost_consistent_all_rows"] = all(r.get("_eq_via_ci90_matches_ptost", True) for r in recs)
# n ties in woe scores (to document tie handling)
extras["distinct_scores"] = {x: int(np.unique(preds[x]).size) for x in ("woe_a|All_rebuilt", "woe_b|All_rebuilt",
                                                                       "woe|I", "logistic|I", "u1|I")}
extras["distinct_scores"].update({f"pbar_{a}": int(np.unique(pbar[a]).size) for a in ARMS})
extras["distinct_scores"].update({n: int(np.unique(v).size) for n, v in STK.items()})
# Holm details
extras["holm"] = {r["key"]: {"p": r["delong_p"], "holm_p": r["holm_p"]} for r in recs if r["family"] != "descriptive"}
# parity vs R3 arm I
r3 = pd.read_csv(REPO / "results" / "runs" / "20261205T105017Z_external_legacy_vs_rebuilt" / "oof_predictions.csv",
                 usecols=["SK_ID_CURR", "oof_I"])
r3s = r3.set_index("SK_ID_CURR")["oof_I"]
assert r3s.index.is_unique and len(r3s) == N
ref = r3s.reindex(ids).to_numpy()
assert np.isfinite(ref).all()
par = {}
for kk in ("I_r3exact|42", "I|42"):
    dif = np.abs(preds[kk] - ref)
    par[kk] = {"max_abs_diff": float(dif.max()), "n_exact_equal": int((dif == 0).sum()),
               "auroc": auc_mw(y, preds[kk]), "r3_auroc": auc_mw(y, ref)}
par["I_r3exact|42 vs I|42 max_abs"] = float(np.abs(preds["I_r3exact|42"] - preds["I|42"]).max())
extras["parity"] = par
extras["summary_parity"] = sj["parity"]
print(json.dumps(extras, indent=1, default=float))
(OUT / "extras.json").write_text(json.dumps(extras, indent=1, default=float), encoding="utf-8")
