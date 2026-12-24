"""Phase R2 (docs/CLAUDE_CODE_REVISION_PLAN.md): where and why external data could matter.

The pre-registration configs/external_r2.yaml is read at start and is the single source of fractions,
subsamples, arms, variants and labels. Data loading, the encoder call, the learner and constant dropping are
imported from the R1 runner, so arm I here is R1's arm I (checked: full-data I|42 vs R1's I|42).

Stages
  subsets  R2.2 label-free subset flags for the training rows -> <out>/subsets.parquet
  lc       R2.1 learning curve. Per outer fold k, fraction f and subsample s, the encoder and the learner are
           fitted on a stratified f-subsample of fold k's training rows and score every valid row of fold k.
           Arms I, R (All_rebuilt, re-encoded), R_app (I + appended block), T (external TE prior).
           -> <out>/lc_fold{k}.npz (resumable) and <out>/fits.jsonl. With --ceiling-h, the stage stops after
           the first fold if the projected total exceeds the ceiling (exit code 3).
  full     R2.3 full-data T (the 10 R1 seeds) and the R2.4 placebo variants (seed 42, appended protocol) from
           one arm-I encoding per fold; parity of I|42 with R1 -> <out>/full_fold{k}.npz (resumable).
  analyse  tables/external_learning_curve.csv, tables/external_subgroups.csv, tables/external_placebo.csv,
           figures/external_learning_curve.{pdf,png}, figures/external_placebo.{pdf,png}, <out>/summary.json.
           Parts whose inputs do not exist yet are skipped with a message.
Usage
  .venv/Scripts/python.exe scripts/revision/r2_external_where.py --stage lc --n-jobs 16 --ceiling-h 6
  .venv/Scripts/python.exe scripts/revision/r2_external_where.py --stage full --n-jobs 16
  .venv/Scripts/python.exe scripts/revision/r2_external_where.py --stage analyse
  smoke (code path only; 2 % rows, fold 1, 2 fractions x 2 subsamples, 2 seeds, 3 permutations;
  everything under results/smoke/r2_smoke):
  .venv/Scripts/python.exe scripts/revision/r2_external_where.py --stage all --smoke --n-jobs 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from scipy.stats import t as tdist
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "revision"))

import r1_external_ablation as r1  # noqa: E402
from src.folds import ensure_folds_sha256  # noqa: E402
from src.metrics import _delong_components, delong_test  # noqa: E402
from src.predict_kaggle import _features  # noqa: E402
from src.results_log import make_run_dir  # noqa: E402
from src.traditional_models import lightgbm  # noqa: E402

CFG_PATH = ROOT / "configs" / "external_r2.yaml"
OCC_WAGES = ROOT / "data" / "external" / "occupation_wages" / "processed" / "home_credit_occupation_wages.csv"
ISCO_MAP = ROOT / "data" / "external" / "occupation_mapping" / "mappings" / "home_credit_to_isco08.csv"
COUNTRY_BENCH = ROOT / "results" / "revision" / "r2_country_benchmarks.csv"   # scripts/revision/r2_fetch_ilostat.py
THIN = ROOT / "scripts" / "qa"
R1_OUT = ROOT / "results" / "external_v2"
TE_COL = "OCCUPATION_TYPE__target_mean"
ALPHA = 20.0                       # FoldCategoricalEncoder smoothing
LC_ARMS = ("I", "T", "R_app", "R")
B_COLS = ["ext2_occ_wage_rel_cze", "ext2_occ_wage_rel_logchange_cze", "ext2_occ_emp_share_cze",
          "ext2_occ_wage_rel_us", "ext2_log_income_minus_log_occ_wage_rel_cze"]
WAGE, RATIO = B_COLS[0], B_COLS[4]
OCC_TABLE_COLS = {"ext2_occ_wage_rel_cze": "isco_wage_rel_mean_2014_2018",
                  "ext2_occ_wage_rel_logchange_cze": "isco_wage_rel_logchange_2014_2018",
                  "ext2_occ_emp_share_cze": "isco_employment_share_mean_2014_2018",
                  "ext2_occ_wage_rel_us": "us_wage_rel_2023"}
INK, INK2, GRID, AXIS, BAND, SLOT1, SLOT2 = r1.INK, r1.INK2, r1.GRID, r1.AXIS, r1.BAND, r1.SLOT1, r1.SLOT2


def load_cfg():
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    _, arms1 = r1.load_cfg()
    return cfg, arms1


# ----------------------------------------------------------------------------- data

def load(frac, arms1):
    d = r1.load_data(frac, {"All_rebuilt": arms1["All_rebuilt"], "B_rebuilt": arms1["B_rebuilt"]})
    d["X"] = _features(d.pop("frame_i"))
    d["occ"] = d["X"]["OCCUPATION_TYPE"].fillna("__MISSING__").astype(str)   # exactly as the encoder
    return d


def occ_table():
    t = pd.read_csv(OCC_WAGES)
    t = t[t["home_credit_occupation"] != "(missing)"].set_index("home_credit_occupation")
    return t.sort_index()


def occ_logwage():
    """occupation -> log(CZE relative wage), the x of the external TE prior (r23_te_prior.prior)."""
    t = occ_table()
    return {o: float(np.log(v)) for o, v in t["isco_wage_rel_mean_2014_2018"].items()}


def subsample(tr, y, f, k, i, s):
    rng = np.random.default_rng(20261224 + 1000 * k + 100 * i + s)
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    a = rng.choice(pos, size=int(round(f * len(pos))), replace=False)
    b = rng.choice(neg, size=int(round(f * len(neg))), replace=False)
    return np.sort(np.concatenate([a, b]))


# ----------------------------------------------------------------------------- R2.3 external TE prior

def _logit_map(x, n, s):
    """Unpenalised logistic regression of the default rate on x from grouped counts (Newton-Raphson)."""
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([np.log(s.sum() / (n.sum() - s.sum())), 0.0])
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-(X @ beta)))
        g = X.T @ (s - n * p)
        h = (X * (n * p * (1.0 - p))[:, None]).T @ X
        step = np.linalg.solve(h, g)
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            return beta
    raise RuntimeError("logistic map did not converge")


def te_columns(v_tr, y_tr, v_va, xmap, mode):
    """OCCUPATION_TYPE target encoding computed as FoldCategoricalEncoder does (alpha 20; training rows out of
    fold over StratifiedKFold(5, shuffle, random_state 42), the encoder's own call), with the prior either kept
    at the training mean (mode 'mean': the check against the encoder) or replaced by the external logistic map
    p_ext(v) = sigmoid(a + b * xmap[v]) fitted on the same training rows (mode 'ext'). Categories without a
    benchmark (missing occupation) keep the training-mean prior; unseen benchmarked categories get p_ext(v)."""
    y_tr = np.asarray(y_tr, dtype=np.float32)

    def prior(vals, yy):
        base = float(yy.mean())
        if mode == "mean":
            return base, None
        x = vals.map(xmap)
        m = x.notna().to_numpy()
        g = pd.DataFrame({"x": x[m].to_numpy(np.float64), "y": yy[m].astype(np.float64)}).groupby("x")["y"]
        g = g.agg(["sum", "count"])
        a, b = _logit_map(g.index.to_numpy(np.float64), g["count"].to_numpy(np.float64),
                          g["sum"].to_numpy(np.float64))
        return base, {o: float(1.0 / (1.0 + np.exp(-(a + b * xv)))) for o, xv in xmap.items()}

    def tmap(vals, yy, base, pv):
        st = pd.DataFrame({"category": vals.to_numpy(), "target": yy}).groupby("category", sort=False)["target"]
        st = st.agg(["sum", "count"])
        if pv is None:                                   # the encoder's _target_map, operation for operation
            sm = (st["sum"] + ALPHA * base) / (st["count"] + ALPHA)
        else:
            pr = pd.Series([pv.get(c, base) for c in st.index], index=st.index, dtype=np.float64)
            sm = (st["sum"] + ALPHA * pr) / (st["count"] + ALPHA)
        return sm.to_dict()

    counts = np.bincount(y_tr.astype(np.int32), minlength=2)
    n_splits = min(5, int(counts.min()))
    out_tr = np.full(len(v_tr), float(y_tr.mean()), dtype=np.float32)
    for tri, hoi in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(
            np.zeros(len(y_tr)), y_tr):
        base, pv = prior(v_tr.iloc[tri], y_tr[tri])
        col = v_tr.iloc[hoi].map(tmap(v_tr.iloc[tri], y_tr[tri], base, pv))
        if pv is not None:
            col = col.fillna(v_tr.iloc[hoi].map(pv))
        out_tr[hoi] = col.fillna(base).to_numpy(dtype=np.float32)
    base, pv = prior(v_tr, y_tr)
    mp = tmap(v_tr, y_tr, base, pv)
    pv = pv or {}
    out_va = np.fromiter((mp.get(v, pv.get(v, base)) for v in v_va.to_numpy(dtype=object)),
                         dtype=np.float32, count=len(v_va))
    return out_tr, out_va


def with_te(xt, xv, names, occ, idx, va, ytr, xmap):
    """Arm T matrices (copies) plus the check of mode 'mean' against the encoder's column."""
    j = names.index(TE_COL)
    m_tr, m_va = te_columns(occ.iloc[idx], ytr, occ.iloc[va], xmap, "mean")
    chk = float(max(np.nanmax(np.abs(m_tr - xt[:, j])), np.nanmax(np.abs(m_va - xv[:, j]))))
    if chk > 1e-6:
        raise RuntimeError(f"TE check failed: max |diff| {chk:.3g} vs the encoder's {TE_COL}")
    e_tr, e_va = te_columns(occ.iloc[idx], ytr, occ.iloc[va], xmap, "ext")
    xt2, xv2 = xt.copy(), xv.copy()
    xt2[:, j], xv2[:, j] = e_tr, e_va
    return xt2, xv2, chk


# ----------------------------------------------------------------------------- appended blocks, variants

def append_block(xt, xv, cols_tr, cols_va):
    """Appended protocol: raw float32 value then is_missing per column, after the internal columns."""
    vt = [np.asarray(c, dtype=np.float32)[:, None] for c in cols_tr]
    vv = [np.asarray(c, dtype=np.float32)[:, None] for c in cols_va]
    mt = [np.isnan(c).astype(np.float32) for c in vt]
    mv = [np.isnan(c).astype(np.float32) for c in vv]
    return np.hstack([xt, *vt, *mt]), np.hstack([xv, *vv, *mv])


def country_wages():
    """{country: {occupation: relative wage}} from the major-group benchmarks (r24_placebo.variants.country)."""
    if not COUNTRY_BENCH.exists():
        return {}, {}
    cb = pd.read_csv(COUNTRY_BENCH)
    mp = pd.read_csv(ISCO_MAP)
    mp = mp[mp["code"].astype(str).str.isdigit()].copy()          # drops the "(missing)" row
    mp["major"] = mp["code"].astype(str).str[0].astype(int)
    out, major = {}, {}
    for c, g in cb.groupby("country"):
        rel = dict(zip(g["major_group"].astype(int), g["wage_rel"].astype(float)))
        major[c] = rel
        w = {}
        for o, gg in mp.groupby("home_credit_occupation"):
            ok = gg["major"].map(rel).notna()
            if ok.all():
                w[o] = float((gg["weight"] * gg["major"].map(rel)).sum() / gg["weight"].sum())
        out[c] = w
    return out, major


def variant_blocks(d, cfg, smoke):
    """R2.4 variants as (key, [columns over all rows]) in the order of r24_placebo.variants."""
    ext, occ = d["ext"], d["X"]["OCCUPATION_TYPE"]
    t = occ_table()
    names = list(t.index)                                   # 18 occupations, sorted by name
    real = [ext[c].astype(np.float64) for c in B_COLS]
    lw_real = np.log(real[0])
    out = [("B_app", real)]

    def by_occ(values):                                     # occupation -> value, NaN for missing occupation
        return occ.map(values).astype("float64").to_numpy()

    n_perm = 3 if smoke else 20
    for j in range(1, n_perm + 1):
        pi = np.random.default_rng(1000 + j).permutation(len(names))
        cols = [by_occ({names[i]: t.loc[names[pi[i]], OCC_TABLE_COLS[c]] for i in range(len(names))})
                for c in B_COLS[:4]]
        cols.append(real[4] + lw_real - np.log(cols[0]))    # log(income) - log(permuted CZE wage)
        out.append((f"perm{j}", cols))
    cw, major = country_wages()
    wanted = ["CZE", "USA"] + [c for c in ("RUS", "KAZ", "SVK", "POL") if c in cw][:2]
    for c in wanted:
        if c == "USA":
            w = real[3]
        elif c in cw and len(cw[c]) == len(names):
            w = by_occ(cw[c])
        else:
            print(f"[full] country {c}: benchmark not available, skipped", flush=True)
            continue
        out.append((f"country_{c}", [w, real[4] + lw_real - np.log(w)]))
    if "CZE" in major:
        for j in range(1, 6):
            g = np.random.default_rng(2000 + j).integers(1, 10, size=len(names))
            w = by_occ({names[i]: major["CZE"][int(g[i])] for i in range(len(names))})
            out.append((f"randmap{j}", [w, real[4] + lw_real - np.log(w)]))
    else:
        print("[full] random mapping skipped: no CZE major-group benchmark", flush=True)
    levels = sorted(d["occ"].unique())                       # 19 levels, "__MISSING__" included
    for j in range(1, 6):
        u = np.random.default_rng(3000 + j).uniform(size=len(levels))
        out.append((f"noise{j}", [d["occ"].map(dict(zip(levels, u))).to_numpy(np.float64)]))
    return out


# ----------------------------------------------------------------------------- fitting

def fit_predict(m_t, ytr, m_v, seed, n_jobs):
    keep = r1.nonconstant(m_t)
    model = lightgbm(seed)
    model.set_params(n_jobs=n_jobs)
    t1 = time.perf_counter()
    model.fit(m_t[:, keep], ytr)
    t2 = time.perf_counter()
    return model.predict_proba(m_v[:, keep])[:, 1], int(keep.sum()), round(t2 - t1, 2)


class Recorder:
    def __init__(self, out, stage, k, y, va):
        self.log = (out / "fits.jsonl").open("a", encoding="utf-8")
        self.stage, self.k, self.yv = stage, k, y[va]

    def __call__(self, done, key, p, **extra):
        done[key] = np.asarray(p, dtype=np.float64)
        rec = {"stage": self.stage, "fold": self.k, "key": key, **extra,
               "fold_auroc": float(roc_auc_score(self.yv, done[key]))}
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        print(f"[{self.stage}] fold {self.k} {key}: " + ", ".join(f"{a} {b}" for a, b in extra.items())
              + f", AUROC {rec['fold_auroc']:.5f}", flush=True)


def stage_lc(d, cfg, arms1, folds, n_jobs, out, smoke, ceiling_h):
    lc = cfg["r21_learning_curve"]
    fracs = list(lc["fractions"])
    fr_idx = [3, 5] if smoke else list(range(len(fracs)))
    subs = [0, 1] if smoke else list(range(int(lc["subsamples_per_fraction"])))
    y, X, ext, occ = d["y"], d["X"], d["ext"], d["occ"]
    xmap = occ_logwage()
    allr = arms1["All_rebuilt"]
    t_start, first_complete = time.perf_counter(), True
    for k in folds:
        tr, va = d["splits"][k - 1]
        pf = out / f"lc_fold{k}.npz"
        done = {kk: v for kk, v in np.load(pf).items()} if pf.exists() else {}
        done["valid_idx"] = np.asarray(va, dtype=np.int64)
        rec = Recorder(out, "lc", k, y, va)
        for i in fr_idx:
            for s in subs:
                keys = [f"{a}|{i}|{s}" for a in LC_ARMS]
                if all(kk in done for kk in keys):
                    first_complete = first_complete and k != folds[0]
                    continue
                idx = subsample(tr, y, fracs[i], k, i, s)
                ytr = y[idx]
                info = {"fraction": fracs[i], "subsample": s, "n_train": int(len(idx)), "n_pos": int(ytr.sum())}
                t0 = time.perf_counter()
                xt, xv, names = r1.encode(X, y, idx, va)
                e_i = round(time.perf_counter() - t0, 1)
                p, nf, fs = fit_predict(xt, ytr, xv, 42, n_jobs)
                xt2, xv2, chk = with_te(xt, xv, names, occ, idx, va, ytr, xmap)
                rec(done, keys[0], p, **info, n_features=nf, fit_s=fs, encoder_s=e_i, te_check=chk)
                p, nf, fs = fit_predict(xt2, ytr, xv2, 42, n_jobs)
                rec(done, keys[1], p, **info, n_features=nf, fit_s=fs)
                del xt2, xv2
                raw = [c for c in allr if r1.varies(ext[c][idx])]
                at, av = append_block(xt, xv, [ext[c][idx] for c in raw], [ext[c][va] for c in raw])
                p, nf, fs = fit_predict(at, ytr, av, 42, n_jobs)
                rec(done, keys[2], p, **info, n_features=nf, fit_s=fs, n_raw_external=len(raw))
                del at, av, xt, xv
                t0 = time.perf_counter()
                xt, xv, _ = r1.encode(X.assign(**{c: ext[c] for c in raw}) if raw else X, y, idx, va)
                e_r = round(time.perf_counter() - t0, 1)
                p, nf, fs = fit_predict(xt, ytr, xv, 42, n_jobs)
                rec(done, keys[3], p, **info, n_features=nf, fit_s=fs, encoder_s=e_r, n_raw_external=len(raw))
                del xt, xv
                np.savez(pf, **done)
        rec.log.close()
        if k == folds[0] and ceiling_h and first_complete and len(folds) > 1:
            fold_s = time.perf_counter() - t_start
            proj_h = fold_s * len(folds) / 3600
            gate = {"fold1_s": round(fold_s, 1), "projected_h": round(proj_h, 2), "ceiling_h": ceiling_h,
                    "decision": "continue" if proj_h <= ceiling_h else "stop"}
            (out / "lc_gate.json").write_text(json.dumps(gate, indent=1), encoding="utf-8")
            print(f"[lc] gate after fold {k}: {gate}", flush=True)
            if proj_h > ceiling_h:
                return 3
    return 0


def stage_full(d, cfg, folds, n_jobs, out, seeds, smoke):
    y, X, occ = d["y"], d["X"], d["occ"]
    xmap = occ_logwage()
    variants = variant_blocks(d, cfg, smoke)
    for k in folds:
        tr, va = d["splits"][k - 1]
        ytr = y[tr]
        pf = out / f"full_fold{k}.npz"
        done = {kk: v for kk, v in np.load(pf).items()} if pf.exists() else {}
        want = ["I|42"] + [f"T|{s}" for s in seeds] + [f"{v}|42" for v, _ in variants]
        if all(w in done for w in want):
            print(f"[full] fold {k}: complete, skipped", flush=True)
            continue
        done["valid_idx"] = np.asarray(va, dtype=np.int64)
        rec = Recorder(out, "full", k, y, va)
        t0 = time.perf_counter()
        xt, xv, names = r1.encode(X, y, tr, va)
        enc_s = round(time.perf_counter() - t0, 1)
        if "I|42" not in done:
            p, nf, fs = fit_predict(xt, ytr, xv, 42, n_jobs)
            r1p = R1_OUT / f"fold{k}_preds.npz"
            par = None
            if not smoke and r1p.exists():
                z = np.load(r1p)
                if "I|42" in z.files:
                    par = float(np.max(np.abs(z["I|42"] - p)))
            rec(done, "I|42", p, n_features=nf, fit_s=fs, encoder_s=enc_s, parity_vs_r1_max_abs_diff=par)
        if any(f"T|{s}" not in done for s in seeds):
            xt2, xv2, chk = with_te(xt, xv, names, occ, tr, va, ytr, xmap)
            for s in seeds:
                if f"T|{s}" not in done:
                    p, nf, fs = fit_predict(xt2, ytr, xv2, s, n_jobs)
                    rec(done, f"T|{s}", p, seed=s, n_features=nf, fit_s=fs, te_check=chk)
            del xt2, xv2
            np.savez(pf, **done)
        for v, cols in variants:
            if f"{v}|42" in done:
                continue
            at, av = append_block(xt, xv, [c[tr] for c in cols], [c[va] for c in cols])
            p, nf, fs = fit_predict(at, ytr, av, 42, n_jobs)
            rec(done, f"{v}|42", p, n_features=nf, fit_s=fs, n_block=len(cols))
            del at, av
            np.savez(pf, **done)
        rec.log.close()
        del xt, xv
    return 0


# ----------------------------------------------------------------------------- R2.2 subsets

def stage_subsets(out, smoke):
    sys.path.insert(0, str(THIN.parent))
    from qa.thin_file import history_table          # ID columns of the six relational tables only
    app = pd.read_csv(ROOT / "data" / "raw" / "application_train.csv",
                      usecols=["SK_ID_CURR", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "NAME_INCOME_TYPE",
                               "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]).set_index("SK_ID_CURR")
    n = len(app)
    share = app["OCCUPATION_TYPE"].value_counts() / n
    org = app["ORGANIZATION_TYPE"].value_counts()
    miss = app["OCCUPATION_TYPE"].isna()
    h, groups = history_table()                     # the Q&A definitions, unchanged
    hist = pd.DataFrame({g: groups[g] for g in ("no_history", "thin_1_2")}, index=h.index)
    hist = hist[(h["split"] == "train").to_numpy()].reindex(app.index)
    if hist.isna().any().any():
        raise ValueError("history table does not cover every training applicant")
    s = pd.DataFrame(index=app.index)
    s["rare_occupation"] = app["OCCUPATION_TYPE"].isin(share[share < 0.01].index)
    s["rare_organization"] = app["ORGANIZATION_TYPE"].isin(org[org < 500].index)
    s["occ_missing_pensioner"] = miss & (app["NAME_INCOME_TYPE"] == "Pensioner")
    s["occ_missing_unreported"] = miss & (app["NAME_INCOME_TYPE"] != "Pensioner")
    s["no_history"] = hist["no_history"].astype(bool)
    s["thin_1_2"] = hist["thin_1_2"].astype(bool)
    s["thin_ext"] = app[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].isna().sum(axis=1) >= 2
    s = s.reset_index()
    s.to_parquet(out / "subsets.parquet", index=False)
    print("[subsets] rows: " + ", ".join(f"{c} {int(s[c].sum())}" for c in s.columns if c != "SK_ID_CURR"),
          flush=True)
    return s


# ----------------------------------------------------------------------------- analyse

def pooled(npz_paths, key, n):
    """Pooled OOF vector for one key over the folds present (NaN where a fold is missing)."""
    v = np.full(n, np.nan)
    for p in npz_paths:
        z = np.load(p)
        if key in z.files:
            v[z["valid_idx"]] = z[key]
    return v


def contrast_se(y, mats_a, mats_b):
    """DeLong SE of mean_s[AUC(A_s) - AUC(B_s)] from the joint covariance of all vectors on the same rows."""
    sc = np.vstack(mats_a + mats_b)
    aucs, cov = _delong_components(y, sc)
    S = len(mats_a)
    L = np.r_[np.full(S, 1.0 / S), np.full(S, -1.0 / S)]
    return float(np.sqrt(max(L @ cov @ L, 0.0))), aucs


def analyse_lc(cfg, out, tables_dir, smoke):
    lc = cfg["r21_learning_curve"]
    fracs = list(lc["fractions"])
    files = sorted(out.glob("lc_fold*.npz"))
    if not files:
        print("[analyse] no learning-curve predictions yet, skipped", flush=True)
        return None
    y_all = np.load(out / "y.npy") if (out / "y.npy").exists() else np.load(R1_OUT / "y.npy")
    n = len(y_all)
    rows = []
    comps = [("R", "I", "primary")] + [(c.split(" - ")[0], c.split(" - ")[1], "secondary")
                                        for c in lc["comparisons"]["secondary"]]
    for i, f in enumerate(fracs):
        vec = {a: [] for a in LC_ARMS}
        for s in range(int(lc["subsamples_per_fraction"])):
            for a in LC_ARMS:
                vec[a].append(pooled(files, f"{a}|{i}|{s}", n))
        cover = np.isfinite(vec["I"][0])                 # rows of the folds present (all rows when complete)
        ok = [s for s in range(len(vec["I"])) if all(np.isfinite(vec[a][s][cover]).all()
                                                       and np.isfinite(vec[a][s]).sum() == cover.sum()
                                                       for a in LC_ARMS)]
        if not ok or not cover.any():
            continue
        y = y_all[cover]
        for a, b, role in comps:
            A, B = [vec[a][s][cover] for s in ok], [vec[b][s][cover] for s in ok]
            dl = np.array([roc_auc_score(y, A[j]) - roc_auc_score(y, B[j]) for j in range(len(ok))])
            se_d, aucs = contrast_se(y, A, B)
            S = len(ok)
            sd = float(dl.std(ddof=1)) if S > 1 else float("nan")
            se_c = float(np.sqrt((sd ** 2 if S > 1 else 0.0) / S + se_d ** 2))
            df = max(S - 1, 1)
            tq = float(tdist.ppf(0.975, df))
            p = float(2 * tdist.sf(abs(dl.mean() / se_c), df)) if se_c > 0 else float("nan")
            lo_t, hi_t = r1._t_ci(dl, 0.95)
            rows.append({"comparison": f"{a} - {b}", "role": role, "fraction": f, "n_subsamples": S,
                         "auroc_a_mean": float(np.mean(aucs[:S])), "auroc_b_mean": float(np.mean(aucs[S:])),
                         "delta_mean": float(dl.mean()), "delta_sd": sd, "t_ci_low": lo_t, "t_ci_high": hi_t,
                         "se_delong": se_d, "se_combined": se_c, "ci_low": float(dl.mean() - tq * se_c),
                         "ci_high": float(dl.mean() + tq * se_c), "p": p, "n_rows": int(cover.sum())})
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    df["p_holm"] = np.nan
    for c, g in df.groupby("comparison"):
        df.loc[g.index, "p_holm"] = r1._holm(g["p"].to_numpy())
    df["label"] = np.where(df["p_holm"] < 0.05, np.where(df["delta_mean"] > 0, "helps", "hurts"),
                           "not significant")
    df["n_folds"] = len(files)
    r1f = [] if smoke else sorted(R1_OUT.glob("fold*_preds.npz"))
    a42, i42 = pooled(r1f, "All_rebuilt|42", n), pooled(r1f, "I|42", n)
    if r1f and np.isfinite(a42).all() and np.isfinite(i42).all():
        r = delong_test(y_all, a42, i42)            # reference_full_data: reported next to the curve, no Holm
        df = pd.concat([df, pd.DataFrame([{
            "comparison": "R - I", "role": "reference (R1, full data, seed 42)", "fraction": 1.0,
            "n_subsamples": 1, "auroc_a_mean": r["auc1"], "auroc_b_mean": r["auc2"], "delta_mean": r["delta"],
            "se_delong": r["se"], "se_combined": r["se"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "p": r["p"], "n_rows": n, "label": "reference"}])], ignore_index=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / "external_learning_curve.csv", index=False)
    print(df[["comparison", "fraction", "delta_mean", "ci_low", "ci_high", "p_holm", "label"]].round(5)
          .to_string(index=False), flush=True)
    return df


def _r1_seedavg(arm, seeds, n):
    files = sorted(R1_OUT.glob("fold*_preds.npz"))
    vs = [pooled(files, f"{arm}|{s}", n) for s in seeds]
    return np.mean(vs, axis=0) if vs else None


def analyse_subgroups(cfg, out, tables_dir, seeds, smoke):
    sp = out / "subsets.parquet"
    if smoke or not sp.exists() or not (R1_OUT / "ids.npy").exists():
        print("[analyse] subgroups skipped (needs subsets.parquet and the full R1 predictions)", flush=True)
        return None
    ids, y = np.load(R1_OUT / "ids.npy"), np.load(R1_OUT / "y.npy")
    sub = pd.read_parquet(sp).set_index("SK_ID_CURR").reindex(ids)
    n = len(y)
    _, arms1 = r1.load_cfg()
    ref = _r1_seedavg("I", seeds, n)
    comps = {a: _r1_seedavg(a, seeds, n) for a in arms1 if a != "I"}
    full = sorted(out.glob("full_fold*.npz"))
    if full:
        comps["T"] = np.mean([pooled(full, f"T|{s}", n) for s in seeds], axis=0)
    primary = set(x.split(" - ")[0] for x in cfg["r22_subgroups"]["primary_comparisons"])
    pairs = [(a, p, ref, f"{a} - I") for a, p in comps.items()]
    r1files = sorted(R1_OUT.glob("fold*_preds.npz"))
    for lab, ka, kb in (("logistic", "logistic|All_rebuilt", "logistic|I"), ("u1", "u1|All_rebuilt", "u1|I"),
                        ("woe_a", "woe_a|All_rebuilt", "woe|I"), ("woe_b", "woe_b|All_rebuilt", "woe|I")):
        pairs.append((f"R1.4 {lab}", pooled(r1files, ka, n), pooled(r1files, kb, n),
                      f"R1.4 {lab}: All_rebuilt - I"))       # single runs, descriptive
    rows = []
    for a, p, ref_p, comp in pairs:
        if p is None or not np.isfinite(p).all() or not np.isfinite(ref_p).all():
            print(f"[analyse] subgroups: {comp} incomplete, skipped", flush=True)
            continue
        for s_name in sub.columns:
            m = sub[s_name].to_numpy(bool)
            r = delong_test(y[m], p[m], ref_p[m])
            rows.append({"comparison": comp, "primary": a in primary, "subset": s_name, "n": int(m.sum()),
                         "n_default": int(y[m].sum()), "auroc_arm": r["auc1"], "auroc_I": r["auc2"],
                         "delta": r["delta"], "se": r["se"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                         "p": r["p"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    df["p_holm"] = np.nan
    for c, g in df.groupby("comparison"):
        df.loc[g.index, "p_holm"] = r1._holm(g["p"].to_numpy())
    df["label"] = np.where(df["p_holm"] < 0.05, np.where(df["delta"] > 0, "helps", "hurts"), "not significant")
    df.to_csv(tables_dir / "external_subgroups.csv", index=False)
    print(df[df["primary"]][["comparison", "subset", "n", "delta", "ci_low", "ci_high", "p_holm", "label"]]
          .round(5).to_string(index=False), flush=True)
    return df


def analyse_full(cfg, out, tables_dir, seeds, smoke):
    files = sorted(out.glob("full_fold*.npz"))
    if not files:
        print("[analyse] no full-data predictions yet, skipped", flush=True)
        return None, None
    y = np.load(out / "y.npy") if (out / "y.npy").exists() else np.load(R1_OUT / "y.npy")
    n = len(y)
    keys = set(np.load(files[0]).files) - {"valid_idx"}
    ref = pooled(files, "I|42", n)
    ok = np.isfinite(ref)
    yy = y[ok]
    res = {"n_folds": len(files), "rows": int(ok.sum())}
    # R2.3: T vs I, seed-averaged (R1's arm-I seeds when complete), seed-paired
    t_seeds = [s for s in seeds if f"T|{s}" in keys]
    if t_seeds:
        T = [pooled(files, f"T|{s}", n)[ok] for s in t_seeds]
        I_src = "r2"
        I = [ref[ok]]
        if not smoke and (R1_OUT / "ids.npy").exists():
            r1v = [pooled(sorted(R1_OUT.glob("fold*_preds.npz")), f"I|{s}", n)[ok] for s in t_seeds]
            if all(np.isfinite(v).all() for v in r1v):
                I, I_src = r1v, "r1"
        dl = delong_test(yy, np.mean(T, axis=0), np.mean(I, axis=0))
        delta_m = float(cfg_margin())
        p_tost = float(max(1 - norm.cdf((dl["delta"] + delta_m) / dl["se"]),
                           norm.cdf((dl["delta"] - delta_m) / dl["se"]))) if dl["se"] > 0 else float("nan")
        paired = ([roc_auc_score(yy, T[j]) - roc_auc_score(yy, I[j]) for j in range(len(t_seeds))]
                  if len(I) == len(T) else [])
        lo, hi = r1._t_ci(paired, 0.95) if paired else (float("nan"), float("nan"))
        res["te_prior"] = {"seeds": t_seeds, "arm_I_source": I_src, **dl,
                           "ci90_low": dl["delta"] - 1.645 * dl["se"], "ci90_high": dl["delta"] + 1.645 * dl["se"],
                           "p_tost": p_tost, "seed_paired_mean": float(np.mean(paired)) if paired else None,
                           "seed_paired_ci95": [lo, hi]}
    # R2.4: placebo variants (seed 42, appended) vs I|42
    rows = []
    for key in sorted(k for k in keys if k.endswith("|42") and k != "I|42" and not k.startswith("T|")):
        v = pooled(files, key, n)[ok]
        dl = delong_test(yy, v, ref[ok])
        name = key.split("|")[0]
        kind = ("real" if name == "B_app" else "permutation" if name.startswith("perm") else
                "country" if name.startswith("country_") else "random_mapping" if name.startswith("randmap")
                else "noise")
        rows.append({"variant": name, "kind": kind, "auroc": dl["auc1"], "auroc_I": dl["auc2"],
                     "delta": dl["delta"], "se": dl["se"], "ci_low": dl["ci_low"], "ci_high": dl["ci_high"],
                     "p": dl["p"]})
    pl = pd.DataFrame(rows)
    if not pl.empty and (pl["kind"] == "real").any():
        real = float(pl.loc[pl["kind"] == "real", "delta"].iloc[0])
        perm = pl.loc[pl["kind"] == "permutation", "delta"].to_numpy()
        res["placebo"] = {"delta_real": real, "n_perm": int(len(perm)),
                          "perm_p_one_sided": float((1 + (perm >= real).sum()) / (1 + len(perm))),
                          "perm_delta_mean": float(perm.mean()) if len(perm) else None,
                          "perm_delta_sd": float(perm.std(ddof=1)) if len(perm) > 1 else None}
        if not smoke:
            r1v = pooled(sorted(R1_OUT.glob("fold*_preds.npz")), "B_rebuilt|42", n)[ok]
            if np.isfinite(r1v).all():
                b = pooled(files, "B_app|42", n)[ok]
                res["protocol_check"] = delong_test(yy, b, r1v)
        tables_dir.mkdir(parents=True, exist_ok=True)
        pl.to_csv(tables_dir / "external_placebo.csv", index=False)
        print(pl.round(5).to_string(index=False), flush=True)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1, default=float), flush=True)
    return res, pl


def cfg_margin():
    return yaml.safe_load(r1.CFG_PATH.read_text(encoding="utf-8"))["margin"]["delta_auroc"]


def plot_lc(df, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK})
    comps = [("R - I", "All rebuilt, re-encoded (R) vs I", SLOT1, "o"),
             ("T - I", "External TE prior (T) vs I", SLOT2, "D"),
             ("R_app - I", "All rebuilt, appended (R_app) vs I", INK2, "s")]
    from matplotlib.ticker import FixedLocator, NullLocator
    ref = df[df["role"].astype(str).str.startswith("reference")]
    df = df[~df["role"].astype(str).str.startswith("reference")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
    a0, a1 = axes
    g = df[df["comparison"] == "R - I"]
    a0.plot(g["fraction"] * 100, g["auroc_b_mean"], color=INK, marker="o", ms=4, lw=1.5)
    a0.set_xscale("log")
    a0.set_xlabel("training rows used (% of the outer-training fold)")
    a0.set_ylabel("pooled OOF AUROC, arm I (mean of subsamples)")
    a0.set_title("(a) internal-only model vs training size", fontsize=9, loc="left")
    for j, (c, lab, col, mk) in enumerate(comps):
        g = df[df["comparison"] == c].sort_values("fraction")
        if g.empty:
            continue
        x = g["fraction"].to_numpy() * 100 * (1 + 0.06 * (j - 1))
        a1.errorbar(x, g["delta_mean"], yerr=[g["delta_mean"] - g["ci_low"], g["ci_high"] - g["delta_mean"]],
                    color=col, marker=mk, ms=5, lw=0, elinewidth=1.4, capsize=0, label=lab, zorder=3)
        a1.plot(x, g["delta_mean"], color=col, lw=1, alpha=0.6, zorder=2)
    if not ref.empty:
        r = ref.iloc[0]
        a1.errorbar([100.0], [r["delta_mean"]], yerr=[[r["delta_mean"] - r["ci_low"]], [r["ci_high"] - r["delta_mean"]]],
                    color=SLOT1, marker="o", mfc="white", ms=5, lw=0, elinewidth=1.4, capsize=0, zorder=3,
                    label="R vs I at 100 % (R1, seed 42, DeLong)")
        a0.plot([100.0], [r["auroc_b_mean"]], color=INK, marker="o", mfc="white", ms=4, lw=0)
    a1.axhline(0, color=AXIS, lw=1, zorder=1)
    a1.set_xscale("log")
    a1.set_xlabel("training rows used (% of the outer-training fold)")
    a1.set_ylabel("ΔAUROC vs I (mean of 5 subsamples)")
    a1.set_title("(b) external arms minus I, 95 % CI (subsample + DeLong)", fontsize=9, loc="left")
    h, lab = a1.get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    ticks = [0.5, 1, 2, 5, 10, 25] + ([100] if not ref.empty else [])
    for ax in axes:
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"external_learning_curve.{ext}", dpi=200)
    plt.close(fig)


def plot_placebo(pl, res, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK})
    groups = [("real", "real benchmark (B rebuilt)"), ("permutation", "permuted across occupations"),
              ("country", "other country / source"), ("random_mapping", "random ISCO mapping"),
              ("noise", "random 19-level code")]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for yi, (kind, lab) in enumerate(groups):
        g = pl[pl["kind"] == kind]
        if g.empty:
            continue
        yy = np.full(len(g), -yi) + (np.linspace(-0.18, 0.18, len(g)) if len(g) > 1 else 0)
        col = SLOT1 if kind == "real" else INK2
        if kind in ("real", "country"):
            ax.errorbar(g["delta"], yy, xerr=[g["delta"] - g["ci_low"], g["ci_high"] - g["delta"]], fmt="o",
                        color=col, ms=5, elinewidth=1.2, capsize=0, zorder=3)
            if kind == "country":
                for xv, yv, nm in zip(g["ci_high"], yy, g["variant"]):
                    ax.annotate(nm.replace("country_", ""), (xv, yv), xytext=(4, -3), textcoords="offset points",
                                fontsize=7, color=INK2)
        else:
            ax.scatter(g["delta"], yy, s=18, color=col, alpha=0.8, zorder=3, edgecolors="white", linewidths=0.5)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks([-i for i in range(len(groups))])
    ax.set_yticklabels([lab for _, lab in groups])
    ax.set_xlabel("ΔAUROC vs I (seed 42, full data, appended block; DeLong 95 % CI)")
    if res and "placebo" in res:
        p = res["placebo"]
        ax.set_title(f"Permutation placebo: one-sided p = {p['perm_p_one_sided']:.3f} "
                     f"({p['n_perm']} permutations)", fontsize=9, loc="left")
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"external_placebo.{ext}", dpi=200)
    plt.close(fig)


def analyse(cfg, out, tables_dir, fig_dir, seeds, smoke):
    lc = analyse_lc(cfg, out, tables_dir, smoke)
    if lc is not None:
        plot_lc(lc, fig_dir)
    sg = analyse_subgroups(cfg, out, tables_dir, seeds, smoke)
    res, pl = analyse_full(cfg, out, tables_dir, seeds, smoke)
    if pl is not None and not pl.empty:
        plot_placebo(pl, res, fig_dir)
    summary = {"config": str(CFG_PATH.relative_to(ROOT)), "amendments": len(cfg.get("amendments") or []),
               "learning_curve_rows": None if lc is None else int(len(lc)),
               "subgroup_rows": None if sg is None else int(len(sg)), "full": res}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    return 0


# ----------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["subsets", "lc", "full", "analyse", "all"], default="all")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--ceiling-h", type=float, default=None, help="R2.1 time gate after fold 1 (hours)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    cfg, arms1 = load_cfg()
    cfg1, _ = r1.load_cfg()
    seeds = list(cfg1["learner_main"]["seeds"])
    if a.smoke:
        frac, folds, seeds = 0.02, [1], seeds[:2]
        out = ROOT / "results" / "smoke" / "r2_smoke"
        tables_dir, fig_dir = out / "tables", out / "figures"
    else:
        frac, folds = 1.0, a.folds or [1, 2, 3, 4, 5]
        out = ROOT / "results" / "revision" / "r2"
        tables_dir, fig_dir = ROOT / "tables", ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    rc = 0
    if a.stage in ("subsets", "all") and not a.smoke:
        stage_subsets(out, a.smoke)
    if a.stage in ("lc", "full", "all"):
        run_dir = make_run_dir(f"r2_external_{a.stage}", sample_frac=frac, smoke=a.smoke,
                               args={**vars(a), "config": str(CFG_PATH.relative_to(ROOT))},
                               folds_sha256=ensure_folds_sha256(), seed=42)
        with (out / "runs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"run_dir": str(run_dir), "stage": a.stage, "n_jobs": a.n_jobs, "folds": folds,
                                 "ceiling_h": a.ceiling_h, "amendments": len(cfg.get("amendments") or [])}) + "\n")
        t0 = time.perf_counter()
        d = load(frac, arms1)
        np.save(out / "y.npy", d["y"])
        np.save(out / "ids.npy", d["ids"])
        print(f"data loaded in {time.perf_counter() - t0:.0f}s; rows {len(d['y'])}", flush=True)
        if a.stage in ("lc", "all"):
            rc = stage_lc(d, cfg, arms1, folds, a.n_jobs, out, a.smoke, a.ceiling_h)
        if a.stage in ("full", "all") and rc == 0:
            rc = stage_full(d, cfg, folds, a.n_jobs, out, seeds, a.smoke)
    if a.stage in ("analyse", "all") and rc == 0:
        analyse(cfg, out, tables_dir, fig_dir, seeds, a.smoke)
    return rc


if __name__ == "__main__":
    sys.exit(main())
