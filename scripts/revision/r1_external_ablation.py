"""Phase R1 (docs/CLAUDE_CODE_REVISION_PLAN.md): external-data ablation with seed replication and TOST.

The pre-registration in configs/external_equivalence.yaml is read at start and is the single source of
arms, seeds, margin and labels; nothing here overrides it.

Stages
  fit      per outer fold and arm (amendment 1 of the config): the arm frame (arm I frame + the arm's raw
           external columns that are not fully constant on the fold's fit rows) is encoded in full with the
           R3 encoder, in memory (no disk cache: C: is nearly full); encoded columns with < 2 distinct finite
           values on fit rows are dropped; then every seed is fitted with the R3 learner on that encoding.
           Also one R3-exact fit per fold (arm I, seed 42, no constant dropping) as a parity check against
           R3. On the first fold, each arm's encoding is compared with arm I's (internal columns bit for bit,
           external columns against the raw values) -> <out>/encoding_diff_fold1.json (informational).
           R1.4 (learner_dependence, arms I and All_rebuilt, from the same encoding): logistic regression,
           WoE scorecard (a) and (b), U1 seed 42 on the E2 matrix (--dep all | fast (no U1) | none).
           Predictions go to <out>/fold{k}_preds.npz after every arm (resumable); fits.jsonl logs times.
  analyse  pooled OOF AUROC per arm and seed; seed-paired and DeLong (seed-averaged) differences vs I;
           Holm over arms; TOST with the configured margin; labels; TL2 and fold-mean AUROC (descriptive).
           R1.4 rows in capacity order; stacks per amendment 3 (st7x2rep vs st7, st7x2add vs the control
           stack st7ctl, two descriptive stack rows). On real data it stops (exit 2) unless every fold and
           prediction key is present. Writes tables/external_per_source.csv, tables/external_tost.csv,
           figures/external_forest_plot.{pdf,png} and <out>/summary.json.
Usage
  .venv/Scripts/python.exe scripts/revision/r1_external_ablation.py --stage all --n-jobs 16
  smoke (code path only; 2 % rows, fold 1, seeds 42 and 1; everything under results/smoke/external_v2_smoke):
  .venv/Scripts/python.exe scripts/revision/r1_external_ablation.py --stage all --smoke --n-jobs 2
  labelled partial analysis of incomplete output (writes only under <out>/partial):
  .venv/Scripts/python.exe scripts/revision/r1_external_ablation.py --stage analyse --out DIR --allow-partial
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from scipy.stats import t as tdist
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_application  # noqa: E402
from src.external_data import add_external_features  # noqa: E402
from src.folds import ensure_folds_sha256, get_folds  # noqa: E402
from src.metrics import delong_test  # noqa: E402
from src.predict_kaggle import _features  # noqa: E402
from src.preprocessing import FoldCategoricalEncoder  # noqa: E402
from src.results_log import make_run_dir  # noqa: E402
from src.traditional_models import lightgbm  # noqa: E402

CFG_PATH = ROOT / "configs" / "external_equivalence.yaml"
EXT2 = ROOT / "data" / "external" / "features" / "external_features_train.parquet"
R3_OOF = ROOT / "results" / "runs" / "20261205T105017Z_external_legacy_vs_rebuilt" / "oof_predictions.csv"
ENC_SEED = 42
R3_KEY = "I_r3exact|42"

# chart inks and slots (dataviz reference palette, light surface)
INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
SLOT1, SLOT2 = "#257de0", "#f47230"
ARM_LABEL = {"B_legacy": "B legacy: ILOSTAT, 3 skill buckets",
             "B_rebuilt": "B rebuilt: ILOSTAT CZE + BLS, per occupation",
             "C_legacy": "C legacy: OECD scalar (income transforms)",
             "C_rebuilt": "C rebuilt: regional proxy (= region rating)",
             "All_legacy": "All legacy (A + B + C)",
             "All_rebuilt": "All rebuilt (B + C)"}


def load_cfg():
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    arms = {k: list(v) for k, v in cfg["arms"].items() if k != "notes"}
    assert "I" in arms and arms["I"] == []
    return cfg, arms


# ----------------------------------------------------------------------------- data

def load_data(frac, arms):
    base = load_application(sample_frac=frac)
    y = base["TARGET"].to_numpy(dtype=np.int32)
    splits = get_folds(base, y)
    ids = base["SK_ID_CURR"].to_numpy(dtype=np.int64)
    frame_i = add_external_features(base.copy(), sources=())
    legacy = add_external_features(base.copy(), sources=("A", "B", "C"))
    rebuilt = base[["SK_ID_CURR"]].merge(pd.read_parquet(EXT2), on="SK_ID_CURR", how="left",
                                         validate="one_to_one")
    if not (rebuilt["SK_ID_CURR"].to_numpy() == ids).all():
        raise ValueError("ext2 merge changed row order")
    cols = sorted({c for v in arms.values() for c in v})
    ext = {}
    for c in cols:
        src = legacy if c in legacy.columns else rebuilt
        if c not in src.columns:
            raise KeyError(f"external column {c} not found")
        v = pd.to_numeric(src[c], errors="coerce").to_numpy(dtype=np.float64)
        v[~np.isfinite(v)] = np.nan
        ext[c] = v.astype(np.float32)
    return {"y": y, "splits": splits, "ids": ids, "frame_i": frame_i, "ext": ext}


def encode(X, y, tr, va):
    enc = FoldCategoricalEncoder(n_splits=5, random_state=ENC_SEED).fit(X.iloc[tr], y[tr])
    xt = enc.transform_training(X.iloc[tr]).astype(np.float32)
    xv = enc.transform(X.iloc[va]).astype(np.float32)
    xt[~np.isfinite(xt)] = np.nan
    xv[~np.isfinite(xv)] = np.nan
    return xt, xv, list(enc.feature_names_out_)


def varies(v):
    """True unless every value is the same (NaN counted as a value): such a raw column carries nothing."""
    return pd.Series(v).nunique(dropna=False) >= 2


def nonconstant(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanmin(x, axis=0), np.nanmax(x, axis=0)
    return np.isfinite(lo) & (hi > lo)


def _occurrences(names):
    seen, out = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append((n, seen[n]))
    return out


# ----------------------------------------------------------------------------- encoding diagnostic

def encoding_diff(ref, cur, raw, ext, tr, va):
    """Arm encoding vs arm I encoding on one fold (informational): internal columns bit for bit (matched by
    name and occurrence), external columns against the raw float32 value and its is_missing flag."""
    rt, rv, rn = ref
    ct, cv, cn = cur
    key_r = {kk: j for j, kk in enumerate(_occurrences(rn))}
    expected = {}
    for c in raw:
        expected[c] = (ext[c][tr], ext[c][va])
        expected[f"is_missing_{c}"] = (np.isnan(ext[c][tr]).astype(np.float32),
                                      np.isnan(ext[c][va]).astype(np.float32))
    n_int = n_same = n_ext_ok = 0
    differing, unmatched = [], []
    for j, kk in enumerate(_occurrences(cn)):
        if kk[0] in expected:
            et, ev = expected[kk[0]]
            n_ext_ok += int(np.array_equal(ct[:, j], et, equal_nan=True)
                            and np.array_equal(cv[:, j], ev, equal_nan=True))
            continue
        n_int += 1
        jj = key_r.get(kk)
        if jj is None:
            unmatched.append(kk[0])
            continue
        same = (np.array_equal(ct[:, j], rt[:, jj], equal_nan=True)
                and np.array_equal(cv[:, j], rv[:, jj], equal_nan=True))
        n_same += int(same)
        if not same:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                diff = np.nanmax(np.abs(np.r_[ct[:, j] - rt[:, jj], cv[:, j] - rv[:, jj]]))
            differing.append({"column": kk[0], "max_abs_diff": float(diff)})
    return {"encoded_columns": len(cn), "arm_I_columns": len(rn), "internal_columns": n_int,
            "internal_identical": n_same, "internal_differing": differing, "internal_unmatched": unmatched,
            "external_columns": len(expected), "external_equal_raw": n_ext_ok}


# ----------------------------------------------------------------------------- R1.4 learners

DEP_ARMS = ("I", "All_rebuilt")       # learner_dependence in the config: I vs All_rebuilt only
WOE_TOP_K = 30
DEP_LEARNERS = [                      # (table label, All_rebuilt key, I key), capacity order (amendment 3)
    ("WoE scorecard (a): top-30 by gain, external in pool", "woe_a|All_rebuilt", "woe|I"),
    ("WoE scorecard (b): arm-I top-30 + external forced in", "woe_b|All_rebuilt", "woe|I"),
    ("Logistic regression (E2 matrix)", "logistic|All_rebuilt", "logistic|I"),
    ("U1 tuned LightGBM, seed 42", "u1|All_rebuilt", "u1|I"),
]


def e2_matrix(xt, ytr, xv, names):
    """E2 matrix (config amendment 2): the full encoder output passed through LeakFreePreprocessor with
    the config.yaml settings (winsorisation [1 %, 99 %], median imputation, robust scaling, importance
    weights), fitted on fit rows only, as FoldFeatures does for U1 and the report's logistic baseline."""
    from src.preprocessing import LeakFreePreprocessor
    t0 = time.perf_counter()
    lfp = LeakFreePreprocessor(scaling="robust", feature_selection="importance_weighted", top_k=40,
                               winsor_limits=(0.01, 0.99), feature_names=names).fit(xt, ytr)
    et = lfp.transform_with_mask(xt)[0].astype(np.float32)
    ev = lfp.transform_with_mask(xv)[0].astype(np.float32)
    return et, ev, round(time.perf_counter() - t0, 1)


def fit_logistic(et, ytr, ev):
    """src.traditional_models.logistic on the E2 matrix (amendment 2)."""
    from src.traditional_models import logistic
    if not (np.isfinite(et).all() and np.isfinite(ev).all()):
        raise ValueError("E2 matrix has non-finite values")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = logistic(ENC_SEED).fit(et, ytr)
    conv = not any("converge" in str(w.message).lower() for w in caught)
    return m.predict_proba(ev)[:, 1], {"n_iter": int(np.max(m.n_iter_)), "converged": bool(conv)}


def fit_woe(Xtr, ytr, Xva, names, cols, raw_tr, raw_va):
    """The woe_oof scorecard of scripts/pilots/f4_interpretability_cost.py on the given column indices:
    <= 10 quantile bins on fit rows (raw categories behind encoded categoricals; missing = own bin),
    Laplace-smoothed WoE, fit-row WoE from 5 inner folds, L2 logistic regression on it."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from scripts.pilots.f4_interpretability_cost import INNER_FOLDS, LR_C, Binner, raw_source, woe_map
    specs, seen = [], set()
    for j in cols:
        base = raw_source(names[j], raw_tr)
        if base is not None:
            if base in seen:
                continue
            seen.add(base)
            specs.append((names[j], raw_tr[base].to_numpy(), raw_va[base].to_numpy(), True))
        else:
            specs.append((names[j], Xtr[:, j], Xva[:, j], False))
    btr, bva, nb = [], [], []
    for _, vt, vv, cat in specs:
        b = Binner(vt, cat)
        btr.append(b.transform(vt))
        bva.append(b.transform(vv))
        nb.append(b.n_bins)
    btr, bva = np.column_stack(btr), np.column_stack(bva)
    w_va, w_oof = np.empty(bva.shape), np.empty(btr.shape)
    for c, n in enumerate(nb):
        w_va[:, c] = woe_map(btr[:, c], ytr, n)[bva[:, c]]
    for fi, hi in StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=ENC_SEED).split(btr, ytr):
        for c, n in enumerate(nb):
            w_oof[hi, c] = woe_map(btr[fi, c], ytr[fi], n)[btr[hi, c]]
    lr = LogisticRegression(C=LR_C, penalty="l2", max_iter=2000, solver="lbfgs").fit(w_oof, ytr)
    return lr.predict_proba(w_va)[:, 1], [s[0] for s in specs]


def fit_u1(et, ytr, ev, k, n_jobs, smoke):
    """U1 (TunedLightGBMClassifier defaults, seed 42, inner split seed 42 + fold) on the E2 matrix."""
    from src.traditional_models import TunedLightGBMClassifier
    t1 = time.perf_counter()
    m = TunedLightGBMClassifier(random_state=ENC_SEED, fold=k, n_jobs=n_jobs)
    if smoke:
        m.set_params(max_estimators=400, patience=50)
    m.fit(et, ytr)
    t2 = time.perf_counter()
    p = m.predict_proba(ev)[:, 1]
    fi = m.fit_info_
    return p, {"best_iteration": fi["best_iteration"], "refit_n_estimators": fi["refit_n_estimators"],
               "inner_auc": round(fi["inner_auc"], 5), "u1_fit_s": round(t2 - t1, 1)}


def _match(names_from, cols_from, names_to):
    """Column indices in names_to with the same (name, occurrence) as names_from[cols_from]."""
    occ_from, key_to = _occurrences(names_from), {kk: j for j, kk in enumerate(_occurrences(names_to))}
    return [key_to[occ_from[j]] for j in cols_from if occ_from[j] in key_to]


# ----------------------------------------------------------------------------- fit

def dep_keys(arm, dep):
    """Prediction keys of the R1.4 learners for one arm (dep: 'all' | 'fast' (no U1) | 'none')."""
    if dep == "none" or arm not in DEP_ARMS:
        return []
    keys = [f"logistic|{arm}"] + (["woe|I"] if arm == "I" else ["woe_a|All_rebuilt", "woe_b|All_rebuilt"])
    return keys + ([f"u1|{arm}"] if dep == "all" else [])


def fit(d, arms, seeds, folds, n_jobs, out, smoke=False, dep="all"):
    """Amended protocol (configs amendment 1): every arm is encoded in full per fold, as in R3, because
    the encoder's out-of-fold EXT_SOURCE imputers take every numeric column (external ones included) as
    input. Raw external columns that are fully constant on the fold's fit rows are left out of the frame.
    R1.4 learners (logistic, WoE scorecard (a)/(b), U1) run on arms I and All_rebuilt from the same encoding."""
    y, ext = d["y"], d["ext"]
    np.save(out / "ids.npy", d["ids"])
    np.save(out / "y.npy", y)
    X_i = _features(d.pop("frame_i"))
    log = (out / "fits.jsonl").open("a", encoding="utf-8")
    diag_path = out / "encoding_diff_fold1.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else {}
    for k in folds:
        tr, va = d["splits"][k - 1]
        ytr = y[tr]
        pf = out / f"fold{k}_preds.npz"
        done = {kk: v for kk, v in np.load(pf).items()} if pf.exists() else {}
        top_path = out / f"woe_top{WOE_TOP_K}_fold{k}.json"
        tops = json.loads(top_path.read_text(encoding="utf-8")) if top_path.exists() else {}
        want = [f"{a}|{s}" for a in arms for s in seeds] + [R3_KEY] + [x for a in arms for x in dep_keys(a, dep)]
        if all(w in done for w in want):
            print(f"[fit] fold {k}: complete, skipped", flush=True)
            continue
        done["valid_idx"] = np.asarray(va, dtype=np.int64)
        enc_s = 0.0

        def record(key, p, **extra):
            done[key] = np.asarray(p, dtype=np.float64)
            rec = {"fold": k, "key": key, **extra, "encoder_s": round(enc_s, 1),
                   "fold_auroc": float(roc_auc_score(y[va], done[key]))}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"[fit] fold {k} {key}: " + ", ".join(f"{kk} {v}" for kk, v in extra.items())
                  + f", AUROC {rec['fold_auroc']:.5f}", flush=True)

        def run(arm, s, m_t, m_v, n_ext):
            key = f"{arm}|{s}"
            if key in done:
                return None
            model = lightgbm(s)
            model.set_params(n_jobs=n_jobs)
            t1 = time.perf_counter()
            model.fit(m_t, ytr)
            t2 = time.perf_counter()
            p = model.predict_proba(m_v)[:, 1]
            record(key, p, arm=arm, seed=s, n_features=int(m_t.shape[1]), n_external_encoded=int(n_ext),
                   fit_s=round(t2 - t1, 2), predict_s=round(time.perf_counter() - t2, 2))
            return model

        ref = None              # arm I encoding of the first fold, kept for the encoding diagnostic
        for a, cols in arms.items():
            if (all(f"{a}|{s}" in done for s in seeds) and (a != "I" or R3_KEY in done)
                    and all(x in done for x in dep_keys(a, dep))):
                continue
            raw = [c for c in cols if varies(ext[c][tr])]
            X_a = X_i.assign(**{c: ext[c] for c in raw}) if raw else X_i
            t0 = time.perf_counter()
            xt, xv, names = encode(X_a, y, tr, va)
            enc_s = time.perf_counter() - t0
            if a == "I":
                run("I_r3exact", 42, xt, xv, 0)      # R3-exact parity fit: all columns, no constant dropping
                if k == folds[0] and k == 1:
                    ref = (xt, xv, names)
            elif ref is not None:
                diag[a] = {"raw_external_in_frame": raw, "raw_external_dropped_constant":
                           [c for c in cols if c not in raw], **encoding_diff(ref, (xt, xv, names), raw, ext, tr, va)}
                diag_path.write_text(json.dumps(diag, indent=1), encoding="utf-8")
            keep = nonconstant(xt)
            ext_names = set(raw) | {f"is_missing_{c}" for c in raw}
            n_ext = int(sum(1 for n, kp in zip(names, keep) if kp and n in ext_names))
            print(f"[fit] fold {k} arm {a}: {len(raw)} raw external of {len(cols)}; encoded {xt.shape[1]} cols, "
                  f"{int(keep.sum())} non-constant ({n_ext} external) in {enc_s:.0f}s", flush=True)
            need_e2 = [x for x in dep_keys(a, dep) if x.split("|")[0] in ("u1", "logistic") and x not in done]
            if need_e2:                              # E2 matrix once, for U1 and logistic (amendment 2)
                et, ev, e2_s = e2_matrix(xt, ytr, xv, names)
                if f"u1|{a}" in need_e2:
                    p, info = fit_u1(et, ytr, ev, k, n_jobs, smoke)
                    record(f"u1|{a}", p, arm=a, learner="u1_seed42", n_features=int(et.shape[1]),
                           e2_s=e2_s, **info)
                if f"logistic|{a}" in need_e2:
                    t1 = time.perf_counter()
                    p, info = fit_logistic(et, ytr, ev)
                    record(f"logistic|{a}", p, arm=a, learner="logistic_e2", n_features=int(et.shape[1]),
                           e2_s=e2_s, fit_s=round(time.perf_counter() - t1, 1), **info)
                del et, ev
                np.savez(pf, **done)
            a_t, a_v = xt[:, keep], xv[:, keep]
            kept = [n for n, kp in zip(names, keep) if kp]
            del xt, xv
            models = {}
            for s in seeds:
                models[s] = run(a, s, a_t, a_v, n_ext)
            np.savez(pf, **done)
            if dep != "none" and a in DEP_ARMS:
                if a not in tops:                    # top-30 by free-LightGBM (seed 42) gain, fit rows only
                    m42 = models.get(42) or run(f"{a}_gainrefit", 42, a_t, a_v, n_ext)
                    gain = m42.booster_.feature_importance(importance_type="gain")
                    occ = _occurrences(kept)
                    tops[a] = [list(occ[j]) for j in np.argsort(-gain, kind="stable")[:WOE_TOP_K]]
                    top_path.write_text(json.dumps(tops, indent=1), encoding="utf-8")
                key_kept = {kk: j for j, kk in enumerate(_occurrences(kept))}
                raw_tr, raw_va = X_i.iloc[tr], X_i.iloc[va]
                woe_jobs = ([("woe|I", tops["I"], [])] if a == "I" else
                            [("woe_a|All_rebuilt", tops[a], []),
                             ("woe_b|All_rebuilt", tops.get("I"), [j for j, n in enumerate(kept) if n in raw])])
                for key, top, forced in woe_jobs:
                    if key in done:
                        continue
                    if top is None:
                        print(f"[fit] fold {k} {key}: arm-I top-{WOE_TOP_K} missing, skipped", flush=True)
                        continue
                    cols_w = [key_kept[tuple(t)] for t in top if tuple(t) in key_kept] + forced
                    t1 = time.perf_counter()
                    p, used = fit_woe(a_t, ytr, a_v, kept, cols_w, raw_tr, raw_va)
                    record(key, p, arm=a, learner=key.split("|")[0], n_variables=len(used),
                           n_forced_external=len(forced), fit_s=round(time.perf_counter() - t1, 1))
                np.savez(pf, **done)
            del a_t, a_v, X_a, models
        ref = None
    log.close()


# ----------------------------------------------------------------------------- analyse

def _tl2_mask(ids):
    sys.path.insert(0, str(ROOT))
    from scripts.push.analyze_gap import covariates
    meta = json.loads((ROOT / "results" / "push" / "cache" / "meta.json").read_text(encoding="utf-8"))
    cov, _, _ = covariates(ids, np.asarray(meta["test_ids"]))
    return cov["cash"].to_numpy() & cov["bb"].to_numpy()


FAM_ARMS, FAM_DEP, FAM_DESC = "arms (LightGBM default)", "learners (R1.4)", "stack contrasts (descriptive)"
# Amendment 3: (table label, stack, reference stack, family); results/push/stack/<name>, cross-fitted c_lr OOF.
# st7ctl = st7's members + f5_v3haz (f5_v3 inputs + the haz block), the same member count as st7x2add.
STACKS = [
    ("Stack: f5_v3 replaced by f5_v3 + All rebuilt (vs st7)", "st7x2rep", "st7", FAM_DEP),
    ("Stack: + f5_v3 with All rebuilt (vs + control member)", "st7x2add", "st7ctl", FAM_DEP),
    ("Stack: + f5_v3 with All rebuilt (vs st7, raw)", "st7x2add", "st7", FAM_DESC),
    ("Stack: + control member (st7ctl vs st7)", "st7ctl", "st7", FAM_DESC),
]
STACK_NOTE = ("reference contains the 10 legacy external columns (f5_v3 inputs, push base cache); the All_rebuilt "
              "block is appended to the cached encoding: direct channel only, EXT_SOURCE imputers not refitted")
CTL_NOTE = "st7ctl = st7 members + f5_v3haz (f5_v3 inputs + haz block; haz not kept by its screen)"
HOLM_M_DEP = len(DEP_LEARNERS) + sum(1 for st in STACKS if st[3] == FAM_DEP)   # pre-registered: 4 + 2
TABLE_COLS = ["learner", "arm", "reference", "holm_family", "n_rows", "n_seeds", "n_raw_external", "capacity",
              "auroc_mean", "auroc_seed_sd", "auroc_ref_mean", "auroc_ref_seed_sd",
              "auroc_foldmean", "auroc_foldmean_ref", "delta_foldmean",
              "delta_seed_mean", "delta_seed_sd", "seed_ci95_low", "seed_ci95_high", "seed_ci90_low",
              "seed_ci90_high", "delong_auroc", "delong_auroc_ref", "delong_delta", "delong_se",
              "delong_ci95_low", "delong_ci95_high", "delong_ci90_low", "delong_ci90_high", "delong_p", "p_tost",
              "holm_m", "holm_p", "label", "seed_check", "tl2_auroc", "tl2_auroc_ref", "tl2_delta", "tl2_p", "note"]


def _stack_scores(name, ids):
    """Cross-fitted c_lr OOF scores of a push stack, aligned to ids (None if the stack does not exist)."""
    p = ROOT / "results" / "push" / "stack" / name / "oof_combiners.npz"
    if not p.exists():
        return None
    z = np.load(p)
    meta = json.loads((ROOT / "results" / "push" / "cache" / "meta.json").read_text(encoding="utf-8"))
    s = pd.Series(np.asarray(z["c_lr"], dtype=np.float64),
                  index=np.asarray(meta["train_ids"], dtype=np.int64)[np.asarray(z["rows"])])
    return s.reindex(ids).to_numpy()


def _stack_info(name):
    """Members and chosen combiner of a push stack (from its summary.json), None if absent."""
    p = ROOT / "results" / "push" / "stack" / name / "summary.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text(encoding="utf-8"))
    return {"members": list(s.get("members") or []), "chosen": s.get("chosen"), "n_rows": s.get("n_rows")}


def _holm(p, m=None):
    """Step-down Holm over a family of size m (default len(p)). Comparisons of the family that could not be
    computed count as p = 1: they sort last, so the others keep their pre-registered multipliers."""
    p = np.asarray(p, float)
    m = len(p) if m is None else int(m)
    if m < len(p):
        raise ValueError(f"Holm family size {m} < {len(p)} p-values")
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def _t_ci(x, level):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = tdist.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def _sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")


def _fold_mean(yv, p, fold_of):
    """Mean of the per-fold AUROC over the outer folds present (secondary metric, descriptive)."""
    return float(np.mean([roc_auc_score(yv[fold_of == k], p[fold_of == k]) for k in np.unique(fold_of)]))


def _delong_fields(yy, tl, pa, pr, delta_m):
    """Paired DeLong of pa vs pr on all rows (95 % and 90 % CI, p, TOST) and on TL2 rows (descriptive)."""
    dl = delong_test(yy, pa, pr)
    d, se = float(dl["delta"]), float(dl["se"])
    dtl = delong_test(yy[tl], pa[tl], pr[tl])
    z90 = float(norm.ppf(0.95))
    # config formula max(1 - Phi((D + d)/SE), Phi((D - d)/SE)); 1 - Phi via the survival function (amendment 3)
    p_tost = max(norm.sf((d + delta_m) / se), norm.cdf((d - delta_m) / se)) if se > 0 else float("nan")
    return {"delong_auroc": float(dl["auc1"]), "delong_auroc_ref": float(dl["auc2"]),
            "delong_delta": d, "delong_se": se,
            "delong_ci95_low": float(dl["ci_low"]), "delong_ci95_high": float(dl["ci_high"]),
            "delong_ci90_low": d - z90 * se, "delong_ci90_high": d + z90 * se,
            "delong_p": float(dl["p"]), "p_tost": float(p_tost),
            "tl2_auroc": float(dtl["auc1"]), "tl2_auroc_ref": float(dtl["auc2"]),
            "tl2_delta": float(dtl["delta"]), "tl2_p": float(dtl["p"])}


def _fits(out, folds):
    """fits.jsonl of the given folds grouped by key, last record per (fold, key) (a resumed fit can log a key
    twice)."""
    last = {}
    p = out / "fits.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if "key" in r and "fold" in r and int(r["fold"]) in folds:   # early smoke logs have no key
                    last[(int(r["fold"]), r["key"])] = r
    by_key = {}
    for (_, key), r in sorted(last.items()):
        by_key.setdefault(key, []).append(r)
    return by_key


def _span(vals):
    v = sorted({int(x) for x in vals if x is not None})
    return "n/a" if not v else (f"{v[0]:,}" if len(v) == 1 else f"{v[0]:,}-{v[-1]:,}")


def _capacity(fits, key):
    """Model size from fits.jsonl, over the outer folds (range if it varies)."""
    rr = fits.get(key, [])
    if key.startswith("woe"):
        return f"{_span(r.get('n_variables') for r in rr)} binned variables"
    if key.startswith("logistic"):
        return f"linear on {_span(r.get('n_features') for r in rr)} E2 columns"
    if key.startswith("u1"):
        return (f"{_span(r.get('refit_n_estimators') for r in rr)} trees on "
                f"{_span(r.get('n_features') for r in rr)} E2 columns")
    return f"300 trees on {_span(r.get('n_features') for r in rr)} columns"


def _woe_selection(out, arms):
    """WoE scorecard (a) disclosure (amendment 3): per fold, All_rebuilt's top-30 vs arm I's
    (woe_top30_fold{k}.json): external columns selected, columns that left or entered, OCCUPATION_TYPE__* lost."""
    ext = set(arms.get("All_rebuilt", []))
    ext |= {f"is_missing_{c}" for c in ext}
    per = {}
    for p in sorted(out.glob(f"woe_top{WOE_TOP_K}_fold*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        if "I" not in t or "All_rebuilt" not in t:
            continue
        n_i, n_a = [x[0] for x in t["I"]], [x[0] for x in t["All_rebuilt"]]
        per[int(p.stem.rsplit("fold", 1)[1])] = {
            "external_selected": [n for n in n_a if n in ext],
            "left_vs_I": [n for n in n_i if n not in n_a], "entered_vs_I": [n for n in n_a if n not in n_i],
            "occupation_left": [n for n in n_i if n.startswith("OCCUPATION_TYPE") and n not in n_a]}
    if not per:
        return per, ""
    ks = sorted(per)
    note = (f"top-{WOE_TOP_K} vs arm I, folds {','.join(map(str, ks))}: external columns selected "
            f"{','.join(str(len(per[k]['external_selected'])) for k in ks)}; an OCCUPATION_TYPE__* column left "
            f"the list in {sum(bool(per[k]['occupation_left']) for k in ks)}/{len(ks)} folds")
    return per, note


def analyse(cfg, arms, seeds, out, tables_dir, fig_dir, require_complete=True, summary_path=None):
    """Pre-registered analysis (configs/external_equivalence.yaml, amendments 1-3). Returns the summary, or
    None if require_complete and the fit output is incomplete (nothing is written to tables/ or figures/)."""
    ids, y = np.load(out / "ids.npy"), np.load(out / "y.npy")
    preds, covered, fold_of = {}, np.zeros(len(y), bool), np.zeros(len(y), np.int64)
    for pf in sorted(out.glob("fold*_preds.npz")):
        dd = np.load(pf)
        va = dd["valid_idx"]
        covered[va] = True
        fold_of[va] = int(pf.stem.split("_")[0][4:])
        for key in dd.files:
            if key != "valid_idx":
                preds.setdefault(key, np.full(len(y), np.nan))[va] = dd[key]
    expected = ([f"{a}|{s}" for a in arms for s in seeds] + [R3_KEY]
                + [x for a in arms for x in dep_keys(a, "all")])
    missing = [x for x in expected if x not in preds]
    partial = [x for x in expected if x in preds and not np.isfinite(preds[x][covered]).all()]
    complete = bool(covered.all()) and not missing and not partial
    coverage = {"complete": complete, "folds_present": sorted(int(k) for k in np.unique(fold_of[covered])),
                "n_rows_covered": int(covered.sum()), "n_rows_total": int(len(y)),
                "missing_keys": missing, "partial_keys": partial}
    if not complete:
        print(f"PARTIAL: folds {coverage['folds_present']}, {coverage['n_rows_covered']}/{len(y)} rows; "
              f"missing keys {missing}; partial keys {partial}", flush=True)
        if require_complete:
            (out / "coverage_failure.json").write_text(json.dumps(coverage, indent=1), encoding="utf-8")
            print("analyse stopped: incomplete fit output, no table or figure written (rerun the fit stage, "
                  "or use --allow-partial for a labelled partial analysis)", flush=True)
            return None
    rows = covered.copy()                    # partial runs: rows where every prediction present is finite
    for x in expected:
        if x in preds:
            rows &= np.isfinite(preds[x])
    seeds = [s for s in seeds if all(f"{a}|{s}" in preds for a in arms)]
    yy, fo, n_rows = y[rows], fold_of[rows], int(rows.sum())
    tl = _tl2_mask(ids)[rows]
    delta_m = float(cfg["margin"]["delta_auroc"])
    fits = _fits(out, set(int(k) for k in np.unique(fo)))
    learner = f"LightGBM default (300 trees), {len(seeds)} seeds"
    nan = float("nan")
    auc = {a: {s: float(roc_auc_score(yy, preds[f"{a}|{s}"][rows])) for s in seeds} for a in arms}
    fmean = {a: {s: _fold_mean(yy, preds[f"{a}|{s}"][rows], fo) for s in seeds} for a in arms}
    pbar = {a: np.mean([preds[f"{a}|{s}"][rows] for s in seeds], axis=0) for a in arms}
    recs, skipped = [], []
    for a in arms:
        if a == "I":
            continue
        dlt = np.array([auc[a][s] - auc["I"][s] for s in seeds])
        s95, s90 = _t_ci(dlt, 0.95), _t_ci(dlt, 0.90)
        recs.append({"learner": learner, "arm": a, "reference": "I", "holm_family": FAM_ARMS, "n_rows": n_rows,
                     "n_seeds": len(seeds), "n_raw_external": len(arms[a]), "capacity": _capacity(fits, f"{a}|42"),
                     "auroc_mean": float(np.mean(list(auc[a].values()))), "auroc_seed_sd": _sd(list(auc[a].values())),
                     "auroc_ref_mean": float(np.mean(list(auc["I"].values()))),
                     "auroc_ref_seed_sd": _sd(list(auc["I"].values())),
                     "auroc_foldmean": float(np.mean(list(fmean[a].values()))),
                     "auroc_foldmean_ref": float(np.mean(list(fmean["I"].values()))),
                     "delta_foldmean": float(np.mean([fmean[a][s] - fmean["I"][s] for s in seeds])),
                     "delta_seed_mean": float(dlt.mean()), "delta_seed_sd": _sd(dlt),
                     "seed_ci95_low": s95[0], "seed_ci95_high": s95[1],
                     "seed_ci90_low": s90[0], "seed_ci90_high": s90[1],
                     **_delong_fields(yy, tl, pbar[a], pbar["I"], delta_m), "note": ""})
    # R1.4 learner dependence, one run per learner (amendment 2), in capacity order; then the stacks
    singles = []   # (label, arm, reference, family, scores, reference scores, capacity, note, seed_check)
    woe_sel, woe_note = _woe_selection(out, arms)
    for lab_, k_arm, k_ref in DEP_LEARNERS:
        gone = [k for k in (k_arm, k_ref) if k not in preds]
        if gone:
            skipped.append({"comparison": lab_, "family": FAM_DEP, "reason": f"prediction keys missing: {gone}"})
            continue
        singles.append((lab_, "All_rebuilt", "I (same learner)", FAM_DEP, preds[k_arm][rows], preds[k_ref][rows],
                        f"{_capacity(fits, k_arm)} (I: {_capacity(fits, k_ref)})",
                        woe_note if k_arm.startswith("woe_a") else "",
                        "single run (selection: seed-42 gain)" if k_arm.startswith("woe") else "single run"))
    names = list(dict.fromkeys(n for _, s, r, _ in STACKS for n in (s, r)))
    scores = {n: _stack_scores(n, ids[rows]) for n in names}
    stack_info = {n: _stack_info(n) for n in names}
    for lab_, s, r, fam in STACKS:
        bad = [n for n in (s, r) if scores[n] is None or not np.isfinite(scores[n]).all()]
        if bad:
            skipped.append({"comparison": lab_, "family": fam, "reason": f"stack missing or incomplete: {bad}"})
            continue
        size = {n: len(stack_info[n]["members"]) if stack_info[n] else "n/a" for n in (s, r)}
        note = CTL_NOTE if s == "st7ctl" else STACK_NOTE + ("; " + CTL_NOTE if r == "st7ctl" else "")
        singles.append((lab_, "none (control)" if s == "st7ctl" else "All_rebuilt", r, fam, scores[s], scores[r],
                        f"{size[s]} members ({r}: {size[r]})", note, "single run"))
    for lab_, arm, ref, fam, pa, pr, cap, note, chk in singles:
        fa, fr = _fold_mean(yy, pa, fo), _fold_mean(yy, pr, fo)
        recs.append({"learner": lab_, "arm": arm, "reference": ref, "holm_family": fam, "n_rows": n_rows,
                     "n_seeds": 1, "n_raw_external": len(arms["All_rebuilt"]) if arm == "All_rebuilt" else 0,
                     "capacity": cap, "auroc_mean": float(roc_auc_score(yy, pa)), "auroc_seed_sd": nan,
                     "auroc_ref_mean": float(roc_auc_score(yy, pr)), "auroc_ref_seed_sd": nan,
                     "auroc_foldmean": fa, "auroc_foldmean_ref": fr, "delta_foldmean": fa - fr,
                     "delta_seed_mean": nan, "delta_seed_sd": nan, "seed_ci95_low": nan, "seed_ci95_high": nan,
                     "seed_ci90_low": nan, "seed_ci90_high": nan,
                     **_delong_fields(yy, tl, pa, pr, delta_m), "note": note, "seed_check": chk})
    holm_m = {FAM_ARMS: len(arms) - 1, FAM_DEP: HOLM_M_DEP}
    for fam, m in holm_m.items():
        sub = [r for r in recs if r["holm_family"] == fam]
        for r, h in zip(sub, _holm([r["delong_p"] for r in sub], m) if sub else []):
            r["holm_m"], r["holm_p"] = m, float(h)
    for r in recs:
        if r["holm_family"] == FAM_DESC:
            r["holm_m"], r["holm_p"], r["label"] = 0, nan, "descriptive"
            continue
        eq = r["p_tost"] < cfg["margin"]["alpha"]
        lab = ("helps" if r["delong_delta"] > 0 else "hurts") if r["holm_p"] < 0.05 else None
        if lab and eq:
            lab = f"{lab}, < delta"
        r["label"] = lab or ("equivalent" if eq else "inconclusive")
        if r["n_seeds"] > 1:
            seed_in = (r["seed_ci90_low"] > -delta_m) and (r["seed_ci90_high"] < delta_m)
            r["seed_check"] = "seed-unstable" if (eq and not seed_in) else "ok"
    tables_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(recs)
    df = df[[c for c in TABLE_COLS if c in df.columns] + [c for c in df.columns if c not in TABLE_COLS]]
    df.to_csv(tables_dir / "external_per_source.csv", index=False)
    df[["learner", "arm", "reference", "n_rows", "delong_delta", "delong_ci90_low", "delong_ci90_high",
        "seed_ci90_low", "seed_ci90_high", "p_tost", "holm_family", "holm_m", "holm_p", "label",
        "seed_check"]].assign(delta_margin=delta_m).to_csv(tables_dir / "external_tost.csv", index=False)
    parity = {}
    if R3_KEY in preds and R3_OOF.exists() and rows.all():
        r3 = pd.read_csv(R3_OOF, usecols=["SK_ID_CURR", "oof_I"]).set_index("SK_ID_CURR")["oof_I"]
        ref = r3.reindex(ids).to_numpy()
        for key in (R3_KEY, "I|42"):
            if key in preds:
                parity[key] = {"max_abs_diff_vs_r3_arm_I": float(np.nanmax(np.abs(preds[key] - ref))),
                               "auroc": float(roc_auc_score(y, preds[key])),
                               "r3_auroc": float(roc_auc_score(y, ref))}
    summary = {"config": str(CFG_PATH.relative_to(ROOT)), "amendments": len(cfg.get("amendments") or []),
               "complete": complete, "coverage": coverage, "n_rows": n_rows, "n_tl2": int(tl.sum()),
               "seeds": seeds, "delta_margin": delta_m, "holm_family_size": holm_m,
               "auroc_per_seed": auc, "fold_mean_auroc_per_seed": fmean, "comparisons": recs,
               "skipped": skipped, "woe_a_selection": woe_sel, "stacks": stack_info, "parity": parity}
    sp = summary_path or out / "summary.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    forest_plot(df, delta_m, fig_dir, holm_m)
    for r in recs:
        print(f"{r['learner'][:52]:52s} {r['arm'][:14]:14s} vs {r['reference'][:16]:16s} delta "
              f"{r['delong_delta']:+.5f} 90% [{r['delong_ci90_low']:+.5f}, {r['delong_ci90_high']:+.5f}] "
              f"p {r['delong_p']:.3g} holm {r['holm_p']:.3g} TOST {r['p_tost']:.3g} | seed mean "
              f"{r['delta_seed_mean']:+.5f} sd {r['delta_seed_sd']:.5f} | TL2 {r['tl2_delta']:+.5f} "
              f"-> {r['label']} ({r['seed_check']})", flush=True)
    for sk in skipped:
        print("SKIPPED:", sk, flush=True)
    print(f"rows {n_rows} ({'complete' if complete else 'PARTIAL'}); parity: {parity}", flush=True)
    return summary


def forest_plot(df, delta_m, fig_dir, holm_m=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    holm_m = holm_m or {}
    fig_dir.mkdir(parents=True, exist_ok=True)
    arm_rows = df[df["holm_family"] == FAM_ARMS]
    lead = arm_rows["learner"].iloc[0] if len(arm_rows) else "LightGBM default"
    fam_title = {FAM_ARMS: f"{lead}: each arm vs I (Holm over {holm_m.get(FAM_ARMS, '?')})",
                 FAM_DEP: f"Learner dependence, All rebuilt (Holm over {holm_m.get(FAM_DEP, '?')}): "
                          "vs I, stacks vs the stack named",
                 FAM_DESC: "Stack contrasts, descriptive (no test)"}
    ylab, ypos, y0 = [], [], 0.0
    layout = []
    for g in dict.fromkeys(df["holm_family"]):
        layout.append(("header", fam_title.get(g, g), y0))
        y0 += 1
        for _, r in df[df["holm_family"] == g].iterrows():
            layout.append(("row", r, y0))
            y0 += 1
    fig_h = 0.42 * len(layout) + 1.3
    fig, ax = plt.subplots(figsize=(7.6, fig_h))
    ax.axvspan(-delta_m, delta_m, color=BAND, zorder=0, lw=0)
    for x in (-delta_m, delta_m):
        ax.axvline(x, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    ends, headers = [delta_m], []
    for kind, r, yv in layout:
        if kind == "header":
            headers.append((r, yv))          # drawn after the layout, so they do not widen the margin
            continue
        has_seed = bool(np.isfinite(r["seed_ci95_low"]))
        yd = yv - 0.13 if has_seed else yv
        ax.plot([r["delong_ci95_low"], r["delong_ci95_high"]], [yd] * 2, color=SLOT1, lw=1,
                solid_capstyle="butt", zorder=3)
        ax.plot([r["delong_ci90_low"], r["delong_ci90_high"]], [yd] * 2, color=SLOT1, lw=3.2,
                solid_capstyle="round", zorder=3)
        ax.plot(r["delong_delta"], yd, "o", ms=6, color=SLOT1, mec="white", mew=1, zorder=4)
        ends += [abs(r["delong_ci95_low"]), abs(r["delong_ci95_high"])]
        if has_seed:
            ys = yv + 0.15
            ax.plot([r["seed_ci95_low"], r["seed_ci95_high"]], [ys] * 2, color=SLOT2, lw=1,
                    solid_capstyle="butt", zorder=3)
            ax.plot([r["seed_ci90_low"], r["seed_ci90_high"]], [ys] * 2, color=SLOT2, lw=3.2,
                    solid_capstyle="round", zorder=3)
            ax.plot(r["delta_seed_mean"], ys, "D", ms=5, color=SLOT2, mec="white", mew=1, zorder=4)
            ends += [abs(r["seed_ci95_low"]), abs(r["seed_ci95_high"])]
        ylab.append("I + " + ARM_LABEL.get(r["arm"], r["arm"]) if r["holm_family"] == FAM_ARMS
                    else r["learner"])
        ypos.append(yv)
        ax.text(1.01, yv, r["label"], transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=8, color=INK2)
    span = max(1.5 * delta_m, 1.15 * max(ends))
    ax.set_xlim(-span, span)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: "0" if abs(v) < 1e-12 else f"{v:+.4f}".rstrip("0").replace("-", "\u2212")))
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylab, fontsize=8.5, color=INK)
    ax.set_ylim(y0 - 0.4, -0.6)
    ax.tick_params(axis="x", labelsize=8, colors=INK2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_xlabel("Δ pooled OOF AUROC vs reference (I; stack rows: the stack named)", fontsize=8.5, color=INK2)
    handles = [Line2D([0], [0], color=SLOT1, lw=3.2, marker="o", ms=6, mec="white",
                      label="DeLong, seed-averaged predictions: 90% CI (thick, TOST decision), 95% CI (thin)"),
               Line2D([0], [0], color=SLOT2, lw=3.2, marker="D", ms=5, mec="white",
                      label="seed-paired t over seeds: 90% CI (thick), 95% CI (thin)"),
               Patch(facecolor=BAND, edgecolor=INK2, ls=(0, (3, 3)), lw=0.8,
                     label=f"equivalence margin ±{delta_m:g}")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1,
              frameon=False, fontsize=7.5, labelcolor=INK2)
    fig.tight_layout()
    fig.canvas.draw()                        # family headers start where the row labels start
    x_lab = min(t.get_window_extent().x0 for t in ax.get_yticklabels())
    x_ax = ax.transAxes.inverted().transform((x_lab, 0))[0]
    for title, yv in headers:
        ax.text(x_ax, yv, title, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=8.5, color=INK, fontweight="bold").set_in_layout(False)
    for ext_ in ("pdf", "png"):
        fig.savefig(fig_dir / f"external_forest_plot.{ext_}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["fit", "analyse", "all"], default="all")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dep", choices=["all", "fast", "none"], default="all",
                    help="R1.4 learners on I and All_rebuilt: all = logistic + WoE (a)/(b) + U1; fast = no U1")
    ap.add_argument("--out", default=None,
                    help="analyse only: directory with the fold predictions (default results/external_v2)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="analyse only: analyse incomplete fit output; everything goes to <out>/partial")
    a = ap.parse_args(argv)
    if (a.out or a.allow_partial) and a.stage != "analyse":
        ap.error("--out and --allow-partial are for --stage analyse only")
    cfg, arms = load_cfg()
    seeds = list(cfg["learner_main"]["seeds"])
    n_jobs = a.n_jobs or int(cfg["learner_main"]["n_jobs"])
    if a.smoke:
        frac, folds, seeds = 0.02, [1], seeds[:2]
        out = ROOT / "results" / "smoke" / "external_v2_smoke"
        tables_dir, fig_dir = out / "tables", out / "figures"
    else:
        frac, folds = 1.0, a.folds or [1, 2, 3, 4, 5]
        out = ROOT / "results" / "external_v2"
        tables_dir, fig_dir = ROOT / "tables", ROOT / "figures"
    summary_path = None
    if a.out:
        out = Path(a.out)
    if a.allow_partial:
        tables_dir, fig_dir = out / "partial" / "tables", out / "partial" / "figures"
        summary_path = out / "partial" / "summary.json"
    out.mkdir(parents=True, exist_ok=True)
    if a.stage in ("fit", "all"):
        run_dir = make_run_dir("r1_external_ablation", sample_frac=frac, smoke=a.smoke,
                               args={**vars(a), "config": str(CFG_PATH.relative_to(ROOT))},
                               folds_sha256=ensure_folds_sha256(), seed=ENC_SEED)
        with (out / "runs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"run_dir": str(run_dir), "stage": a.stage, "n_jobs": n_jobs,
                                 "seeds": seeds, "folds": folds,
                                 "amendments": len(cfg.get("amendments") or [])}) + "\n")
        t0 = time.perf_counter()
        d = load_data(frac, arms)
        print(f"data loaded in {time.perf_counter() - t0:.0f}s; rows {len(d['y'])}", flush=True)
        fit(d, arms, seeds, folds, n_jobs, out, smoke=a.smoke, dep=a.dep)
    if a.stage in ("analyse", "all"):
        if analyse(cfg, arms, seeds, out, tables_dir, fig_dir, require_complete=not (a.smoke or a.allow_partial),
                   summary_path=summary_path) is None:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
