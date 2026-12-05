"""Pilot F1: same-borrower (repeat applicant) check on application_train.

(a) Full application_train: borrower keys built from raw columns by exact equality only
    (no DAYS_* -> calendar-date conversion). Counts duplicate groups, rows involved, label
    agreement within groups vs chance, groups split across the official folds, and
    train-test key overlap. Key sensitivity (loose / main / strict) and a chance-collision
    estimate (DAYS_BIRTH+GENDER-only collisions, and a permutation null that shuffles the
    extra key columns independently of DAYS_BIRTH+GENDER).
(b) 20% sample: 5-fold CV AUROC of the baseline LightGBM on raw numeric columns using the
    official folds.csv vs StratifiedGroupKFold(5, shuffle, 42) grouped by borrower key.
    Diagnostic only -- folds.csv remains the official split.

Run: .venv/Scripts/python.exe scripts/pilots/f1_same_borrower.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.pilots.common import (ROOT, SEED, baseline_lgbm, load_sample,  # noqa: E402
                                   pilot_run_dir, write_summary)
from src.metrics import calculate_metrics, delong_test  # noqa: E402

RAW = ROOT / "data" / "raw"
FOLDS = ROOT / "data" / "processed" / "folds.csv"
N_JOBS = 4

KEYS = {
    "birth_gender": ["DAYS_BIRTH", "CODE_GENDER"],
    "loose": ["DAYS_BIRTH", "CODE_GENDER", "DAYS_ID_PUBLISH"],
    "main": ["DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION", "CODE_GENDER"],
    "strict": ["DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION", "CODE_GENDER",
               "NAME_EDUCATION_TYPE", "AMT_INCOME_TOTAL"],
}
ALL_COLS = sorted({c for cols in KEYS.values() for c in cols})


def make_key(df, cols):
    # exact equality on raw values; NaN gets its own token (rare in these columns)
    return df[cols].astype(str).agg("|".join, axis=1)


def group_stats(train, key, base_rate):
    g = train.groupby(key)
    size = g["TARGET"].transform("size")
    dup = size > 1
    sizes = g.size()
    n_groups = int((sizes > 1).sum())
    out = {"n_rows": int(len(train)), "n_unique_keys": int(len(sizes)),
           "dup_groups": n_groups, "dup_rows": int(dup.sum()),
           "dup_row_share": float(dup.mean()),
           "max_group_size": int(sizes.max()),
           "group_size_counts": {int(k): int(v) for k, v in sizes[sizes > 1].value_counts().sort_index().items()}}
    if n_groups == 0:
        return out
    sub = train.loc[dup, ["TARGET", "fold"]].assign(key=key[dup])
    agg = sub.groupby("key").agg(n=("TARGET", "size"), pos=("TARGET", "sum"),
                                 nfold=("fold", "nunique"))
    # pairwise label agreement within groups
    n, k = agg["n"].to_numpy(float), agg["pos"].to_numpy(float)
    pairs = n * (n - 1) / 2
    same = k * (k - 1) / 2 + (n - k) * (n - k - 1) / 2
    pos_pos = k * (k - 1) / 2
    pairs_with_pos = pos_pos + k * (n - k)  # pairs with at least one positive
    p_dup = float(sub["TARGET"].mean())
    out.update({
        "pairs": int(pairs.sum()),
        "pair_label_agreement": float(same.sum() / pairs.sum()),
        "chance_agreement_base_rate": float(base_rate ** 2 + (1 - base_rate) ** 2),
        "chance_agreement_dup_rate": float(p_dup ** 2 + (1 - p_dup) ** 2),
        "dup_rows_positive_rate": p_dup,
        # P(other is positive | one is positive) over ordered pairs
        "p_pos_given_partner_pos": float(2 * pos_pos.sum() / max(2 * pos_pos.sum() + (k * (n - k)).sum(), 1)),
        "both_positive_pairs": int(pos_pos.sum()),
        "pairs_with_any_positive": int(pairs_with_pos.sum()),
        "groups_split_across_folds": int((agg["nfold"] > 1).sum()),
        "rows_in_split_groups": int(agg.loc[agg["nfold"] > 1, "n"].sum()),
        "share_groups_split": float((agg["nfold"] > 1).mean()),
    })
    return out


def permutation_null(train, cols_extra, n_perm=3):
    """Shuffle the extra key columns (jointly) vs DAYS_BIRTH+GENDER: chance duplicates."""
    rng = np.random.default_rng(SEED)
    counts = []
    for _ in range(n_perm):
        shuffled = train[["DAYS_BIRTH", "CODE_GENDER"]].copy()
        perm = rng.permutation(len(train))
        for c in cols_extra:
            shuffled[c] = train[c].to_numpy()[perm]
        key = make_key(shuffled, ["DAYS_BIRTH", "CODE_GENDER"] + cols_extra)
        vc = key.value_counts()
        counts.append({"dup_groups": int((vc > 1).sum()), "dup_rows": int(vc[vc > 1].sum())})
    return counts


def part_a():
    t0 = time.perf_counter()
    train = pd.read_csv(RAW / "application_train.csv", usecols=["SK_ID_CURR", "TARGET"] + ALL_COLS)
    test = pd.read_csv(RAW / "application_test.csv", usecols=["SK_ID_CURR"] + ALL_COLS)
    folds = pd.read_csv(FOLDS)
    train = train.merge(folds, on="SK_ID_CURR", how="left", validate="1:1")
    assert train["fold"].notna().all()
    base = float(train["TARGET"].mean())
    res = {"base_rate": base, "n_train": int(len(train)), "n_test": int(len(test)),
           "nan_counts": {c: int(train[c].isna().sum()) for c in ALL_COLS}}
    train_keys = {}
    for name, cols in KEYS.items():
        key = make_key(train, cols)
        train_keys[name] = key
        st = group_stats(train, key, base)
        tkey = make_key(test, cols)
        tset = set(key)
        in_train = tkey.isin(tset)
        st["test_rows_with_train_key"] = int(in_train.sum())
        st["test_share_with_train_key"] = float(in_train.mean())
        st["test_internal_dup_rows"] = int(tkey.duplicated(keep=False).sum())
        matched = key.isin(set(tkey[in_train]))
        st["train_rows_matched_by_test"] = int(matched.sum())
        st["train_matched_rows_positive_rate"] = float(train.loc[matched, "TARGET"].mean()) if matched.any() else None
        res[name] = st
        print(name, {k: v for k, v in st.items() if k != "group_size_counts"}, flush=True)
    res["permutation_null_main"] = permutation_null(train, ["DAYS_ID_PUBLISH", "DAYS_REGISTRATION"])
    res["permutation_null_loose"] = permutation_null(train, ["DAYS_ID_PUBLISH"])
    print("perm null main", res["permutation_null_main"], "loose", res["permutation_null_loose"], flush=True)
    res["seconds"] = time.perf_counter() - t0
    return res, train[["SK_ID_CURR"]].assign(key=train_keys["main"].to_numpy())


def part_b(key_table):
    t0 = time.perf_counter()
    frame, y, splits = load_sample(0.2)
    num = frame.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore").select_dtypes(include=[np.number])
    num = num.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    groups = frame[["SK_ID_CURR"]].merge(key_table, on="SK_ID_CURR", how="left")["key"].to_numpy()
    assert not pd.isna(groups).any()
    gs = pd.Series(groups)
    sample_dup = gs.duplicated(keep=False)
    info = {"n_rows": int(len(frame)), "n_features": int(num.shape[1]),
            "sample_dup_rows_main_key": int(sample_dup.sum()),
            "sample_dup_groups_main_key": int(gs[sample_dup].nunique())}
    official_fold = np.zeros(len(frame), int)
    for f, (_, va) in enumerate(splits):
        official_fold[va] = f
    info["sample_groups_split_official"] = int(
        pd.DataFrame({"g": groups, "f": official_fold})[sample_dup.to_numpy()].groupby("g")["f"].nunique().gt(1).sum())
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    group_splits = list(sgkf.split(num, y, groups))
    out = {"info": info}
    X = num.to_numpy()
    for name, spl in (("official_folds", splits), ("group_kfold", group_splits)):
        oof = np.full(len(y), np.nan)
        per_fold = []
        for tr, va in spl:
            model = baseline_lgbm(n_jobs=N_JOBS)
            model.fit(X[tr], y[tr])
            oof[va] = model.predict_proba(X[va])[:, 1]
            per_fold.append(calculate_metrics(y[va], oof[va])["AUROC"])
        out[name] = {"fold_auroc": per_fold, "mean_fold_auroc": float(np.mean(per_fold)),
                     "std_fold_auroc": float(np.std(per_fold)),
                     "pooled_oof": calculate_metrics(y, oof)}
        out[name + "_oof"] = oof
        print(name, per_fold, out[name]["pooled_oof"]["AUROC"], flush=True)
    d = delong_test(y, out["official_folds_oof"], out["group_kfold_oof"])
    out["delong_official_minus_group"] = d
    # rows that actually have a same-key partner in the sample
    m = sample_dup.to_numpy()
    if m.sum() > 0 and len(np.unique(y[m])) == 2:
        out["dup_rows_only"] = {"n": int(m.sum()), "pos": int(y[m].sum()),
                                "official_auroc": calculate_metrics(y[m], out["official_folds_oof"][m])["AUROC"],
                                "group_auroc": calculate_metrics(y[m], out["group_kfold_oof"][m])["AUROC"]}
    out.pop("official_folds_oof")
    out.pop("group_kfold_oof")
    out["seconds"] = time.perf_counter() - t0
    return out


def main():
    start = time.perf_counter()
    run_dir = pilot_run_dir("f1_same_borrower", args={"keys": KEYS, "n_jobs": N_JOBS})
    a, key_table = part_a()
    summary = {"pilot": "F1 same-borrower", "part_a_full_train": a,
               "note": "Exact-equality keys only; no DAYS_* to date conversion. Part (b) is a "
                       "single 20% sample diagnostic; folds.csv remains the official split."}
    split_groups = a["main"].get("groups_split_across_folds", 0)
    if split_groups >= 50:
        summary["part_b_sample20_cv"] = part_b(key_table)
    else:
        summary["part_b_sample20_cv"] = f"skipped: only {split_groups} cross-fold groups (main key)"
    summary["seconds"] = time.perf_counter() - start
    write_summary(run_dir, summary)
    print("run_dir", run_dir)


if __name__ == "__main__":
    main()
