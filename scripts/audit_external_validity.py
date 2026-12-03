"""P0-02 External data validity audit (read-only with respect to src/ and data/).

Run from the repo root:
    .venv/Scripts/python.exe -m scripts.audit_external_validity

Loads the FULL training data (src.data_loader.load_application(sample_frac=1.0)),
applies src.external_data.add_external_features (sources A, B, C), and for every
external-derived column reports coverage (excluding rows whose value is a NaN->0
fill made by add_external_features), cardinality, variance, constancy flags,
monotone/functional dependence on a single internal feature, mutual information
with TARGET, univariate AUROC and Spearman correlation with its internal base
feature.  It also flags internal columns that add_external_features zero-fills as
a side effect of its ``ext_`` prefix rule, and scores the existing full-data
LightGBM external-ablation OOF files.

Writes ONLY:
    results/external_validity.csv
    results/external_validity_env.json
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from src.data_loader import load_application  # noqa: E402
from src.external_data import add_external_features  # noqa: E402

SEED = 42
MI_SUBSAMPLE = 100_000
OUT_CSV = REPO / "results" / "external_validity.csv"
OUT_ENV = REPO / "results" / "external_validity_env.json"

SOURCE_META = {
    "A": dict(
        source="A: World Bank WDI FP.CPI.TOTL.ZG (inflation, consumer prices, annual %)",
        join_key="none (scalar broadcast to every row; no country key exists in Home Credit)",
        time_alignment="pooled mean/std over ALL countries x years 2010-2018; not aligned to any application date (Home Credit has only relative DAYS_*)",
    ),
    "B": dict(
        source="B: ILOSTAT avg hourly earnings by occupation skill level (all countries, all periods pooled)",
        join_key="OCCUPATION_TYPE -> 3 regex skill buckets (high/medium/low); NaN occupation -> low",
        time_alignment="none: median over all countries and all reference periods in file; no country/date key in Home Credit",
    ),
    "C": dict(
        source="C: OECD average annual wages (USD PPP) all countries x years pooled median",
        join_key="none (scalar broadcast to every row)",
        time_alignment="none: median over all OECD countries x years in file; no date key in Home Credit",
    ),
    "B x internal": dict(
        source="B x internal interaction (ILOSTAT wage ratio x EXT_SOURCE mean)",
        join_key="OCCUPATION_TYPE skill bucket (via applicant_income_to_ext_occ_ratio)",
        time_alignment="inherits B (none)",
    ),
    "C x internal": dict(
        source="C x internal interaction (annuity / OECD-adjusted net income)",
        join_key="none (scalar broadcast)",
        time_alignment="inherits C (none)",
    ),
    "collateral": dict(
        source="INTERNAL (EXT_SOURCE-derived from data_loader) - zero-filled by add_external_features because name starts with 'ext_'",
        join_key="n/a (internal)",
        time_alignment="n/a (internal)",
    ),
}

# feature -> (source group, base feature description, callable(base_frame)->Series pre-fill replica, base series builder)
EXTERNAL_FEATURES = {
    "ext_cpi_mean": "A",
    "ext_cpi_volatility": "A",
    "ext_macro_stress_index": "A",
    "ext_occ_wage_index": "B",
    "ext_occ_wage_volatility": "B",
    "applicant_income_to_ext_occ_ratio": "B",
    "ext_oecd_annual_wage_benchmark": "C",
    "net_disposable_income_after_col": "C",
    "ext_source_mean_x_occ_wage_ratio": "B x internal",
    "annuity_to_net_disposable_income": "C x internal",
}


def _auc(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    mask = np.isfinite(x)
    if mask.sum() == 0 or np.unique(x[mask]).size < 2 or np.unique(y[mask]).size < 2:
        return 0.5, 0.5
    raw = float(roc_auc_score(y[mask], x[mask]))
    return raw, max(raw, 1.0 - raw)


def _oof_target_rate(y: np.ndarray, cat: pd.Series) -> np.ndarray:
    """5-fold OOF target-rate encoding of a categorical (for a fair univariate AUROC)."""
    cat = cat.astype(str).to_numpy()
    out = np.full(len(y), np.nan)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    prior = y.mean()
    for tr, va in skf.split(cat, y):
        rates = pd.Series(y[tr]).groupby(cat[tr]).mean()
        out[va] = pd.Series(cat[va]).map(rates).fillna(prior).to_numpy()
    return out


def _spearman(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce").astype(np.float64)
    b = pd.to_numeric(b, errors="coerce").astype(np.float64)
    m = a.notna() & b.notna() & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].nunique() < 2 or b[m].nunique() < 2:
        return float("nan")
    return float(spearmanr(a[m], b[m]).statistic)


def _functional_dependency(feature: pd.Series, base: pd.Series) -> bool:
    """True if feature is a deterministic function of the (categorical) base."""
    g = pd.DataFrame({"f": feature.to_numpy(), "b": base.astype(str).to_numpy()})
    return bool(g.groupby("b")["f"].nunique().max() <= 1)


def _skill_bucket(occ: pd.Series) -> pd.Series:
    o = occ.astype(str).str.lower()
    high = o.str.contains("manager|accountant|medicine|core staff|high skill", regex=True, na=False)
    med = o.str.contains("driver|sales|security|skilled", regex=True, na=False)
    return pd.Series(np.where(high, "high", np.where(med, "medium", "low")), index=occ.index)


def main() -> None:
    t0 = time.time()
    started = _dt.datetime.now().astimezone().isoformat()
    print("[audit] loading full application_train + relational tables ...", flush=True)
    base = load_application(sample_frac=1.0)
    print(f"[audit] loaded {base.shape} in {time.time() - t0:.0f}s", flush=True)
    t1 = time.time()
    ext = add_external_features(base.copy(), sources=("A", "B", "C"))
    print(f"[audit] add_external_features -> {ext.shape} in {time.time() - t1:.1f}s", flush=True)
    assert len(ext) == len(base) == 307_511
    assert (ext["SK_ID_CURR"].to_numpy() == base["SK_ID_CURR"].to_numpy()).all()
    y = base["TARGET"].to_numpy(dtype=np.int32)

    income = pd.to_numeric(base["AMT_INCOME_TOTAL"], errors="coerce").astype(np.float64)
    annuity = pd.to_numeric(base["AMT_ANNUITY"], errors="coerce").astype(np.float64)
    occ = base["OCCUPATION_TYPE"]
    esm = pd.to_numeric(base["ext_source_mean"], errors="coerce").astype(np.float64)
    occ_code = occ.astype("category").cat.codes.astype(np.float64)  # alphabetical, target-free; NaN -> -1
    bucket = _skill_bucket(occ)

    # Pre-fill replicas (float64) -> identify which zeros are NaN fills.
    occ_wage = ext["ext_occ_wage_index"].astype(np.float64)
    oecd = float(ext["ext_oecd_annual_wage_benchmark"].iloc[0])
    replica = {
        "applicant_income_to_ext_occ_ratio": income / occ_wage.replace(0, np.nan),
        "net_disposable_income_after_col": income - annuity.fillna(0) - oecd,
    }
    replica["ext_source_mean_x_occ_wage_ratio"] = esm * replica["applicant_income_to_ext_occ_ratio"]
    replica["annuity_to_net_disposable_income"] = (
        annuity / replica["net_disposable_income_after_col"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)

    # Base (internal) features for each external feature.
    base_map = {
        "ext_occ_wage_index": ("OCCUPATION_TYPE (alphabetical cat code, target-free; NaN=-1)", occ_code, occ),
        "ext_occ_wage_volatility": ("OCCUPATION_TYPE (alphabetical cat code, target-free; NaN=-1)", occ_code, occ),
        "applicant_income_to_ext_occ_ratio": ("AMT_INCOME_TOTAL", income, None),
        "net_disposable_income_after_col": ("AMT_INCOME_TOTAL - AMT_ANNUITY", income - annuity.fillna(0), None),
        "ext_source_mean_x_occ_wage_ratio": ("ext_source_mean * AMT_INCOME_TOTAL", esm * income, None),
        "annuity_to_net_disposable_income": ("AMT_ANNUITY / (AMT_INCOME_TOTAL - AMT_ANNUITY)",
                                             (annuity / (income - annuity.fillna(0)).replace(0, np.nan)), None),
    }
    secondary_base = {
        "net_disposable_income_after_col": ("AMT_INCOME_TOTAL", income),
        "ext_source_mean_x_occ_wage_ratio": ("ext_source_mean", esm),
        "annuity_to_net_disposable_income": ("AMT_ANNUITY / AMT_INCOME_TOTAL", annuity / income),
        "applicant_income_to_ext_occ_ratio": ("AMT_INCOME_TOTAL within skill bucket (max |rho| over 3 buckets)", None),
    }

    # Stratified 100k subsample for MI.
    idx_all = np.arange(len(y))
    mi_idx, _ = train_test_split(idx_all, train_size=MI_SUBSAMPLE, stratify=y, random_state=SEED)
    mi_idx = np.sort(mi_idx)

    def mi(x: pd.Series) -> float:
        v = pd.to_numeric(x, errors="coerce").astype(np.float64).to_numpy()[mi_idx]
        if np.nanstd(v) == 0 or np.unique(v[np.isfinite(v)]).size < 2:
            return 0.0
        v = np.where(np.isfinite(v), v, np.nanmedian(v))
        n_unique = np.unique(v).size
        if n_unique <= 20:
            codes = pd.Series(v).astype("category").cat.codes.to_numpy().reshape(-1, 1)
            return float(mutual_info_classif(codes, y[mi_idx], discrete_features=True, random_state=SEED)[0])
        return float(mutual_info_classif(v.reshape(-1, 1), y[mi_idx], discrete_features=False,
                                         n_neighbors=3, random_state=SEED)[0])

    rows = []

    def describe(feature: str, group: str, values: pd.Series, prefill: pd.Series | None,
                 base_name: str | None, base_vals: pd.Series | None, base_cat: pd.Series | None,
                 nan_before: int | None = None) -> dict:
        v = pd.to_numeric(values, errors="coerce").astype(np.float64)
        n = len(v)
        if prefill is not None:
            filled = int((prefill.isna() & v.eq(0)).sum())
            # sanity: replica matches module output where defined (float32 tolerance)
            m = prefill.notna()
            max_rel_err = float((np.abs(prefill[m] - v[m]) / np.maximum(1.0, np.abs(prefill[m]))).max()) if m.any() else 0.0
        elif nan_before is not None:
            filled = nan_before
            max_rel_err = float("nan")
        else:
            filled = 0
            max_rel_err = float("nan")
        non_null = int(v.notna().sum())
        coverage = 100.0 * (non_null - filled) / n
        vc = v.value_counts(dropna=False)
        top_share = float(vc.iloc[0] / n)
        n_unique = int(v.nunique(dropna=True))
        variance = float(v.var(ddof=0))
        auc_raw, auc_max = _auc(y, v.to_numpy())
        flags = []
        if n_unique <= 1:
            flags.append("CONSTANT")
        elif top_share > 0.99:
            flags.append("NEAR_CONSTANT")
        if n_unique <= 3 and n_unique > 1:
            flags.append(f"LOW_CARDINALITY({n_unique})")
        rho = float("nan")
        fd = None
        base_auc_raw = base_auc_max = float("nan")
        if base_vals is not None:
            rho = _spearman(v, base_vals)
            if base_cat is not None:
                fd = _functional_dependency(v, base_cat)
                if fd:
                    flags.append("DETERMINISTIC_FUNCTION_OF_SINGLE_INTERNAL(OCCUPATION_TYPE)")
                base_auc_raw, base_auc_max = _auc(y, _oof_target_rate(y, base_cat))
            else:
                if np.isfinite(rho) and abs(rho) > 0.99:
                    flags.append("MONOTONE_TRANSFORM_OF_INTERNAL")
                base_auc_raw, base_auc_max = _auc(y, pd.to_numeric(base_vals, errors="coerce").to_numpy())
        if filled > 0:
            flags.append(f"NAN_FILLED_WITH_0({filled})")
        row = dict(
            feature=feature,
            source=SOURCE_META[group]["source"],
            join_key=SOURCE_META[group]["join_key"],
            time_alignment=SOURCE_META[group]["time_alignment"],
            coverage_pct=round(coverage, 4),
            n_unique=n_unique,
            variance=variance,
            top_value_share=round(top_share, 6),
            flag="|".join(flags) if flags else "OK",
            mi_target=mi(v),
            auroc_raw=round(auc_raw, 6),
            auroc_max=round(auc_max, 6),
            base_feature=base_name or "none (no internal counterpart; scalar)",
            spearman_with_base=rho,
            # extra diagnostic columns
            source_group=group,
            zero_filled_rows=filled,
            base_auroc_raw=round(base_auc_raw, 6) if np.isfinite(base_auc_raw) else np.nan,
            base_auroc_max=round(base_auc_max, 6) if np.isfinite(base_auc_max) else np.nan,
            delta_auroc_max_vs_base=(round(auc_max - base_auc_max, 6) if np.isfinite(base_auc_max) else np.nan),
            functional_dependency_on_base=fd,
            replica_max_rel_err=max_rel_err,
            secondary_base="",
            spearman_with_secondary_base=np.nan,
            mean=float(v.mean()),
            min=float(v.min()),
            max=float(v.max()),
        )
        return row

    for feature, group in EXTERNAL_FEATURES.items():
        if feature not in ext:
            raise KeyError(f"expected external column missing: {feature}")
        bname, bvals, bcat = base_map.get(feature, (None, None, None))
        row = describe(feature, group, ext[feature], replica.get(feature), bname, bvals, bcat)
        if feature in secondary_base:
            sname, svals = secondary_base[feature]
            if svals is None:  # within-bucket monotonicity of income ratio
                rhos = [
                    _spearman(ext.loc[bucket.eq(b), feature], income[bucket.eq(b)])
                    for b in ("high", "medium", "low")
                ]
                row["spearman_with_secondary_base"] = float(np.nanmin(np.abs(rhos)))
                sname = "AMT_INCOME_TOTAL within each skill bucket (min |rho| over 3 buckets)"
            else:
                row["spearman_with_secondary_base"] = _spearman(ext[feature], svals)
            row["secondary_base"] = sname
        rows.append(row)
        print(f"[audit] {feature}: {row['flag']} auc_max={row['auroc_max']}", flush=True)

    # Collateral: internal ext_* columns zero-filled by add_external_features.
    collateral = [c for c in ext.columns if c.startswith("ext_") and c not in EXTERNAL_FEATURES]
    for c in collateral:
        before = pd.to_numeric(base[c], errors="coerce")
        nan_before = int(before.isna().sum())
        row = describe(c, "collateral", ext[c], None, f"{c} (pre-merge, NaN preserved)", None, None,
                       nan_before=nan_before)
        b_raw, b_max = _auc(y, before.to_numpy())
        row["base_auroc_raw"], row["base_auroc_max"] = round(b_raw, 6), round(b_max, 6)
        row["delta_auroc_max_vs_base"] = round(row["auroc_max"] - b_max, 6)
        row["spearman_with_base"] = _spearman(ext[c], before)
        row["base_feature"] = f"{c} before add_external_features (NaN kept; AUROC on non-null rows)"
        rows.append(row)
        print(f"[audit] collateral {c}: NaN->0 rows={nan_before}", flush=True)

    out = pd.DataFrame(rows)

    # Existing full-data LightGBM ablation OOF files.
    oof_dir = REPO / "results" / "oof_predictions"
    oof_files = ["lightgbm_internal_only.csv", "lightgbm_+macro.csv", "lightgbm_+occupation.csv",
                 "lightgbm_+cost-of-living.csv", "lightgbm_+all_3_external_sources.csv",
                 "lightgbm_all_features.csv"]
    oof_summary = {}
    for name in oof_files:
        p = oof_dir / name
        if not p.is_file():
            oof_summary[name] = {"missing": True}
            continue
        d = pd.read_csv(p)
        oof_summary[name] = dict(
            rows=int(len(d)),
            auroc=float(roc_auc_score(d["TARGET"], d["PREDICTION"])),
            md5=hashlib.md5(p.read_bytes()).hexdigest(),
            mtime=_dt.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(),
            full_data=bool(len(d) == 307_511),
        )

    # Group summary (incremental value vs internal base).
    groups = {}
    for g, sub in out.groupby("source_group"):
        groups[g] = dict(
            features=sub["feature"].tolist(),
            auroc_max=dict(zip(sub["feature"], sub["auroc_max"])),
            base_auroc_max=dict(zip(sub["feature"], sub["base_auroc_max"])),
            delta=dict(zip(sub["feature"], sub["delta_auroc_max_vs_base"])),
        )

    import lightgbm  # noqa: E402  (version logging only)
    env = dict(
        script="scripts/audit_external_validity.py",
        started=started,
        finished=_dt.datetime.now().astimezone().isoformat(),
        runtime_seconds=round(time.time() - t0, 1),
        python=sys.version,
        platform=platform.platform(),
        packages=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                      sklearn=sklearn.__version__, lightgbm=lightgbm.__version__),
        seed=SEED,
        n_rows=int(len(y)),
        target_rate=float(y.mean()),
        mi_method=f"sklearn mutual_info_classif on {MI_SUBSAMPLE:,}-row stratified subsample "
                  f"(train_test_split stratify=TARGET, random_state={SEED}); discrete_features=True "
                  "for <=20 unique values, else kNN estimator n_neighbors=3; NaN -> median",
        auroc_method="roc_auc_score on full 307,511 rows; auroc_max = max(auc, 1-auc); "
                     "categorical base (OCCUPATION_TYPE) scored via 5-fold OOF target-rate encoding (seed 42)",
        coverage_definition="100 * (non-null rows - rows whose 0 value is a NaN->0 fill by add_external_features) / n",
        external_files={p.name: hashlib.md5(p.read_bytes()).hexdigest()
                        for p in sorted((REPO / "data" / "external").glob("*.csv"))},
        scalar_values={c: float(ext[c].iloc[0]) for c in
                       ("ext_cpi_mean", "ext_cpi_volatility", "ext_macro_stress_index",
                        "ext_oecd_annual_wage_benchmark")},
        occ_bucket_values={b: dict(wage=float(ext.loc[bucket.eq(b), "ext_occ_wage_index"].iloc[0]),
                                   volatility=float(ext.loc[bucket.eq(b), "ext_occ_wage_volatility"].iloc[0]),
                                   share=float(bucket.eq(b).mean()),
                                   default_rate=float(y[bucket.eq(b).to_numpy()].mean()))
                           for b in ("high", "medium", "low")},
        occupation_missing_share=float(occ.isna().mean()),
        occupation_missing_default_rate=float(y[occ.isna().to_numpy()].mean()),
        net_disposable_negative_share=float((ext["net_disposable_income_after_col"] < 0).mean()),
        existing_oof_auroc=oof_summary,
        group_summary=groups,
    )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        fh.write(f"# generated by scripts/audit_external_validity.py at {env['finished']}; "
                 f"python {platform.python_version()}; numpy {np.__version__}; pandas {pd.__version__}; "
                 f"sklearn {sklearn.__version__}; scipy {scipy.__version__}; seed {SEED}; "
                 f"see external_validity_env.json\n")
        out.to_csv(fh, index=False)
    OUT_ENV.write_text(json.dumps(env, indent=2, default=str), encoding="utf-8")
    print(out[["feature", "coverage_pct", "n_unique", "top_value_share", "flag", "mi_target",
               "auroc_max", "base_auroc_max", "spearman_with_base"]].to_string())
    print(json.dumps(oof_summary, indent=2))
    print(f"[audit] wrote {OUT_CSV} and {OUT_ENV} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
