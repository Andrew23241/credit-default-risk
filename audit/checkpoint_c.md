# Checkpoint C: full-data run proposal (2026-12-05)

Nothing in this document has been run on full data. Every gain below is a **pilot** number: a 20% stratified sample, fixed fold 1 (12,350 validation rows) unless stated, LightGBM baseline AUROC 0.76394 on the same rows. The pilots are noisy. All scripts are in `scripts/pilots/`; outputs are in `results/smoke/*pilot_*`.

## 1. Pilot results

| ID | Pilot | Result (vs baseline, DeLong) | Decision proposed |
|---|---|---|---|
| U1 | Tuned LightGBM (lr 0.02, AUC early stopping on an inner 10% holdout, refit) | cfgB (16 leaves, colsample 0.2), chosen on the inner holdout: **+0.0089 [0.0030, 0.0147], p=0.003**. Brier 0.138 → 0.068 | **Run in full** (new main GBDT config) |
| U2 | Train/test shift | Adversarial AUROC 0.96, driven by bureau_balance coverage (30% of train vs 87% of test applicants have it), not by contract type. Importance weighting **−0.024, p<1e-4** | **Drop the weighting.** Report Cash / Revolving subgroup AUROC (free) and the coverage finding |
| U3 | Multi-scale kNN target mean + building-missing count | kNN −0.0039 (p=0.19); missing count −0.0002 (p=0.94); both −0.0052 (p=0.09) | **Drop** (negative result) |
| F1 | Same-borrower check (full train, exact key) | 588 pairs (0.38% of rows), 96% label agreement; 914 rows split across folds; group-aware CV changes AUROC by +0.0022 (p=0.15); 1 train/test overlap | **Done** (no rerun needed; report as a finding) |
| F2 | Dependence on EXT_SOURCE | Removing all 52 EXT-derived columns costs **0.029 [0.017, 0.040]**; thin-file applicants lose 0.034 | **Run in full** (robustness row) |
| F3 | Conformal reject option | At α=0.10: 49% decided automatically, default rate among auto-approved 2.1% vs 8.1% base; per-class coverage holds | **Post-hoc on full OOF** (minutes) |
| F4 | Interpretability cost | Monotone LightGBM −0.0012 (p=0.62); WoE scorecard −0.0115 (p=0.007), but equal to LightGBM on the same 30 features (p=0.74) | **Run in full** (monotone + OOF-WoE rows) |
| Sanity | Shuffled labels through the real pipeline (5%, 5 folds, 3 seeds) | Mean pooled AUROC 0.5001 (0.485 / 0.497 / 0.519; none significant after Bonferroni) | **Pass** (no full run) |
| G1–G3 | LDA / IsolationForest ablation stages (5% smoke, 24 trees) | G1 +0.0080 (p=0.019), G2 +0.0011 (p=0.62), G3 +0.0085 (p=0.012) vs E3 | **In R4** |
| Ext | Legacy vs rebuilt external (20%, all 5 folds, 61,502 rows) | Rebuilt vs internal-only −0.0001 (p=0.94); rebuilt without the regional scenario +0.0016 (p=0.15); legacy +0.0006 (p=0.58) | **R3 full** (expected: honest negative result) |

## 2. Proposed full-data run list (307,511 rows, folds.csv)

Estimated wall-clock is sequential at n_jobs=4, extrapolated from 5%/20% timings (`scripts/pilots/timing_full_runs.py`). Running 3–4 jobs in parallel is expected to need 10–16 GB RAM per job. Deadline: 12/8 23:59.

| Priority | Run | What | Est. wall-clock | Needed for |
|---|---|---|---|---|
| 1 | R6 | predict_kaggle: LightGBM + Dual + Hybrid + cross-fitted stack, saved pipelines, submissions (no upload) | 2.6–4.0 h | Kaggle table, main comparison |
| 1 | R4 | Ablation E0–E9 + G1–G3 (cross-fitted features) | 3.5–8 h | ablation slide |
| 1 | R1 | Baselines LR / LGBM / XGB / Cat on all features and top-k tiers, plus **U1 tuned LGBM** | 4–8 h | main comparison |
| 2 | R3 | External: internal / legacy / rebuilt / rebuilt-without-scenario (compare_legacy_vs_rebuilt.py) | 1–1.5 h | external Q&A |
| 2 | F2 + F4 | No-EXT ablation; monotone LGBM; OOF-WoE scorecard | 1.5–3 h | findings |
| 2 | R5 | Literature baselines P1–P5 | 2–4 h | literature table |
| 3 | R2 | Prototype family standalone (Balanced, One-Class, FL-Median) beyond R6 | 1.7–3.5 h | prototype narrative |
| 3 | F3 | Conformal on the R1/R6 OOF predictions | < 10 min | finding |
| later | S1–S5 | Stretch tier, only if time remains after the runs above | — | — |
| skip | U2 weighting, U3, full shuffled-label, F1 rerun | negative or already answered | — | — |

Totals: about 17–35 h sequential, or about 8–14 h wall-clock with 3 jobs in parallel.

**Dev work before launch (about 1–2 h):**
- Add the U1 config as a model in run_experiments.
- Make F2/F4 5-fold runnable on full data (the pilots are fold-1 only).
- Add Cash/Revolving subgroup AUROC to the reports.

**Final Kaggle submission:** chosen by full OOF AUROC only, named here before any upload, and uploaded only with the user's OK.

## Decision (2026-12-05)

- **Approved** by the user on 2026-12-05, with up to 3 full-data jobs running in parallel.
- **R5 dropped** (user, 2026-12-05): the teammate's Stage 1–4 run already covers the literature-inspired imbalance methods (`tables/teammate_stage1_4/`, see `SOURCE.md`). The report uses those results; we do not rerun them.
- Pilot outcomes stand as in §1: U1, F2, F3, F4 promoted; U2 weighting and U3 deprioritised (reported as "tried, deprioritised"); F1 done as a finding; shuffled-label sanity check passed.
- Dev work before launch done: U1 in run_experiments and Cash/Revolving subgroup AUROC (1199641); F2/F4 5-fold full-data runner (5a803fd).
- **R4 done** (official, full data): `results/runs/20261205T065127Z_ablation_e0_e9/`.
  - Wall-clock: `run_meta.json` `created_utc` 2026-12-05T06:51:27Z (14:51:27 local) to output files written 18:49:33 local (file mtimes of `ablation_e0_e9.csv` / `ablation_timings.json`) = **3 h 58 min** (14,285 s).
  - Cross-check from `ablation_timings.json`: `load_seconds` 423 s + sum of the five `fold_seconds` 13,824 s = 14,247 s (3.96 h). Fold 1 took 6,175 s; folds 2–5 took 1,596–2,224 s each.
  - Estimate was 3.5–8 h, so the actual time is at the low end of the range. Peak process memory (`process_peak_mb`) was 13,321 MB, inside the 10–16 GB per-job assumption.
- Run order now: R6, R3, R1 running in parallel → then F2 + F4 → R2 → F3 (post-hoc on full OOF).
- **R3 done** (official, full data, 5 folds, 307,511 rows): `results/runs/20261205T105017Z_external_legacy_vs_rebuilt/summary.json`. AUROC internal-only 0.78479, legacy external 0.78512, rebuilt 0.78484, rebuilt without regional scenario 0.78483. DeLong: rebuilt−internal +0.00005 (p=0.86), rebuilt-no-scenario−internal +0.00004 (p=0.89), legacy−internal +0.00033 (p=0.21). External data adds no detectable signal (honest negative result, as the pilot predicted).
- **R1 (all-features part) done** (official, full data): `results/runs/20261205T113854Z_run_experiments_baselines/` (`oof/*.csv`, `fold_metrics.csv`). Pooled OOF AUROC: U1 tuned LightGBM **0.78988**, XGBoost 0.78476, LightGBM (default) 0.78436, CatBoost 0.77929, LR 0.77672. DeLong U1 − LightGBM **+0.0055 [0.0048, 0.0062], p=8e-53**; U1 − XGBoost +0.0051 [0.0044, 0.0058], p=2e-49. U1 ECE 0.0025 vs default LightGBM 0.2952 (fold means). Top-k tiers still running at time of writing.
- **F2 done** (full, 5 folds): `results/runs/20261205T125721Z_findings_f2_ext_source_dependence/`. Removing all EXT-derived columns (52) costs **0.0271 [0.0252, 0.0291]** (0.7851 → 0.7580). Thin-file (≥2 EXT missing) loses **0.0144**, *less* than non-thin 0.0291 — the pilot direction (thin lose more, 0.034) did **not** replicate on full data.
- **F4 done** (full, 5 folds): `results/runs/20261205T125722Z_findings_f4_interpretability_cost/`. Monotone LightGBM −0.0012 [−0.0018, −0.0007], p=4e-6 (small but significant on full data; n.s. in pilot). OOF-WoE scorecard (30 vars) 0.7619, −0.0233 vs free LightGBM; LightGBM on the same 30 features 0.7788 (−0.0064), so WoE costs ≈0.017 vs LightGBM on equal features — the pilot "equal on same 30 features" did **not** replicate.
- **R6 done** (official, full data): `results/runs/20261205T065127Z_predict_kaggle/` (OOF, test predictions, 6 validated submission files, saved pipelines; nothing uploaded). Pooled OOF AUROC: stacked 0.78560, XGBoost 0.78456, LightGBM 0.78436, CatBoost 0.77929, Hybrid prototype-GBDT 0.76136, Dual-manifold prototype 0.69188. Hybrid fold-5 fit 4,197 s. The prototype models are below plain GBDTs on full data. U1 (R1, 0.78988) has no test predictions yet.
